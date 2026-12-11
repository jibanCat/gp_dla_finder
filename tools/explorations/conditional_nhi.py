"""Fixed-count refits on GP + Voigt mocks. Run from a checkout with pip install -e ."""

import argparse

import numpy as np
from scipy.special import softmax
from scipy.stats import qmc

from gp_dla_finder import Config, load_model, multi_absorber_transmission
from gp_dla_finder.gp.evidence import assemble_model
from gp_dla_finder.gp.likelihood import log_mvnpdf_low_rank
from gp_dla_finder.gp.spectrum import Spectrum, prepare_spectrum


def make_model():
    # Preserve the DESI pixel scale. Limit the experiment to the Ly-alpha blend.
    cfg = Config.desi_y3(max_absorbers=1, min_lambda=1055.0, max_lambda=1092.0)
    wave = 10 ** (np.arange(35800, 38600) * cfg.pixel_spacing_dex)
    template = Spectrum(wave, np.ones(wave.size), np.full(wave.size, 25.0), 3.8)
    model = load_model()
    pixels = prepare_spectrum(template, model, cfg)
    return cfg, pixels, assemble_model(pixels, model, cfg)


def moments(theta, cfg, pixels, gp):
    z, log_nhi = theta[::2], theta[1::2]
    transmission = multi_absorber_transmission(
        pixels.padded_wavelength,
        10**log_nhi,
        z,
        cfg.num_lines,
        kernel=cfg.lsf_kernel,
        convolution="joint",
        include_lyman_limit=False,
    )[pixels.mask_in_window]
    return (
        gp.mean * transmission,
        gp.factor * transmission[:, None],
        gp.absorption_variance * transmission**2 + pixels.noise_variance,
    )


def points(power, dim, rng):
    # Each block has a new scramble, independent of the pilot box selection.
    seed = int(rng.integers(2**31))
    return qmc.Sobol(dim, scramble=True, seed=seed).random_base2(power)


def log_likelihood(unit_points, bounds, flux, cfg, pixels, gp):
    coords = bounds[:, 0] + unit_points * np.ptp(bounds, axis=1)
    values = np.full(len(coords), -np.inf)
    for i, theta in enumerate(coords):
        if np.any(np.diff(theta[::2]) < cfg.min_z_separation):
            continue
        mean, factor, diag = moments(theta, cfg, pixels, gp)
        values[i] = log_mvnpdf_low_rank(flux, mean, factor, diag)
    return values


def summaries(unit_points, log_weights, bounds, lo, hi):
    if not np.any(np.isfinite(log_weights)):
        raise ValueError("No supported refit points. Increase --power.")
    weights = softmax(log_weights)
    outside = np.any((unit_points < lo) | (unit_points > hi), axis=1)
    intervals = []
    for k, (left, right) in enumerate(bounds):
        order = np.argsort(unit_points[:, k])
        cdf = np.cumsum(weights[order])
        indices = order[np.searchsorted(cdf, [0.16, 0.50, 0.84])]
        intervals.append(left + (right - left) * unit_points[indices, k])
    return np.array(intervals), 1.0 / (weights @ weights), weights[outside].sum()


def refits(flux, bounds, cfg, pixels, gp, power, rng):
    dim = len(bounds)
    pilot = points(power - 2, dim, rng)
    pilot_scores = log_likelihood(pilot, bounds, flux, cfg, pixels, gp)
    if not np.any(np.isfinite(pilot_scores)):
        raise ValueError("No supported pilot points. Increase --power.")
    center = pilot[np.argmax(pilot_scores)]
    half_width = np.tile([0.10, 0.12], dim // 2)
    lo, hi = np.maximum(center - half_width, 0), np.minimum(center + half_width, 1)
    broad = points(power, dim, rng)
    local = lo + (hi - lo) * points(power, dim, rng)
    broad_scores = log_likelihood(broad, bounds, flux, cfg, pixels, gp)
    local_scores = log_likelihood(local, bounds, flux, cfg, pixels, gp)

    # Compare at the same number of post-pilot proposals. Half of each
    # Sobol block is itself balanced. q is measured on the unit prior cube.
    half = len(broad) // 2
    mix = np.vstack((broad[:half], local[:half]))
    mix_scores = np.r_[broad_scores[:half], local_scores[:half]]
    inside = np.all((lo <= mix) & (mix <= hi), axis=1)
    proposal = 0.5 + 0.5 * inside / np.prod(hi - lo)
    return {
        "broad": summaries(broad, broad_scores, bounds, lo, hi),
        "local": summaries(local, local_scores, bounds, lo, hi),
        "mixture": summaries(mix, mix_scores - np.log(proposal), bounds, lo, hi),
    }


def report(label, truth, trials):
    print(f"\n{label}: {len(trials)} independent flux draws")
    print("method  member   |dN|  N-width  N-hit  |dz|*1e3  z-width*1e3  z-hit")
    for method in trials[0]:
        intervals = np.stack([trial[method][0] for trial in trials])
        low, median, high = intervals.transpose(2, 0, 1)
        error = np.median(np.abs(median - truth), axis=0)
        width = np.median(high - low, axis=0)
        hits = ((low <= truth) & (truth <= high)).sum(axis=0)
        for j in range(len(truth) // 2):
            z, n = 2 * j, 2 * j + 1
            print(
                f"{method:7} {j + 1:3} {error[n]:8.3f} {width[n]:8.3f} {hits[n]:6}"
                f" {1e3 * error[z]:9.3f} {1e3 * width[z]:12.3f} {hits[z]:6}"
            )
    ess = [trial["mixture"][1] for trial in trials]
    outside = [trial["mixture"][2] for trial in trials]
    print(
        f"mixture ESS min/median {min(ess):.1f}/{np.median(ess):.1f}, "
        f"mass outside local box median/max "
        f"{np.median(outside):.3f}/{max(outside):.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--power", type=int, default=10, help="2**power refit points per method"
    )
    parser.add_argument(
        "--trials", type=int, default=8, help="independent mock spectra per case"
    )
    parser.add_argument("--seed", type=int, default=6486)
    parser.add_argument(
        "--sampling-seed",
        type=int,
        help="change only proposal scrambles; keep mock flux fixed",
    )
    args = parser.parse_args()
    sampling_seed = args.seed if args.sampling_seed is None else args.sampling_seed
    if args.trials < 1 or args.power < 4:
        parser.error("require at least one trial and power >= 4")
    cfg, pixels, gp = make_model()
    cases = [
        ("M1", [3.2247, 20.53], [[3.20, 3.25], [19.5, 21.7]]),
        (
            "M2",
            [3.2261, 20.83, 3.2427, 20.17],
            [[3.20, 3.235], [19.5, 21.7], [3.235, 3.270], [19.5, 21.7]],
        ),
    ]
    print(
        f"{pixels.n_pixels} pixels, GP rank {gp.rank}, "
        f"{2 ** (args.power - 2)} pilot + {2**args.power} refit points per method"
    )
    for i, (label, truth, bounds) in enumerate(cases):
        truth, bounds = np.array(truth), np.array(bounds)
        mean, factor, diag = moments(truth, cfg, pixels, gp)
        trials = []
        for j in range(args.trials):
            noise_seed = np.random.SeedSequence([args.seed, i, j], spawn_key=(0,))
            sample_seed = np.random.SeedSequence([sampling_seed, i, j], spawn_key=(1,))
            noise = np.random.default_rng(noise_seed)
            flux = (
                mean
                + factor @ noise.normal(size=gp.rank)
                + np.sqrt(diag) * noise.normal(size=len(mean))
            )
            trials.append(
                refits(
                    flux,
                    bounds,
                    cfg,
                    pixels,
                    gp,
                    args.power,
                    np.random.default_rng(sample_seed),
                )
            )
        report(label, truth, trials)


if __name__ == "__main__":
    main()

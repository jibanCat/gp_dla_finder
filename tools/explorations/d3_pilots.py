"""Recreate the M2-0001-S20 score and two D3 sets of pilot chains."""

from hashlib import sha256
from time import perf_counter

import numpy as np
import paired_fit as fit
import paired_model as model
from scipy.stats import qmc

FLUX_SHA256 = "b8fc3f9aa8d99fb6c665eaa00e8c6a1b7e8edbc00b90f4bf2c0be3c0821b2158"
ORIGINAL_DRAWS_SHA256 = (
    "61a2678da53457e0e4badf88fe353f67f2bd2254468cc41a52c3bcc8ac28e792"
)
CHAINS, WARMUP, RETAINED = 4, 2000, 4000


def digest(array) -> str:
    """SHA-256 of a C-ordered sequence of little-endian float64 values."""
    return sha256(np.asarray(array, dtype="<f8").tobytes(order="C")).hexdigest()


def make_score(reference=False) -> fit.Score:
    """Return a fresh scorer for the exact archived PW14 baseline flux."""
    gp = model.model()
    prior = model.Prior()
    _, latent, noise, _ = model.simulate(2, 1, prior, gp)
    flux = latent + noise / 20
    if digest(flux) != FLUX_SHA256:
        raise ValueError("M2-0001-S20 flux differs from the archived baseline")
    return fit.Score(gp, flux, 20, model.bounds(2), prior, reference=reference)


def _dispersed_chain(score, j):
    start = perf_counter()
    calls = score.calls
    seed = [20261216, 50, j]
    sobol = qmc.Sobol(4, scramble=True, seed=np.random.default_rng([*seed, 0]))
    unit = sobol.random_base2(fit.PILOT_POWER)
    quarter = (unit[:, 2] >= j / CHAINS) & (unit[:, 2] < (j + 1) / CHAINS)
    span = np.ptp(score.bounds, axis=1)
    candidates = score.bounds[:, 0] + span * unit[quarter]
    scores = np.array([score(theta) for theta in candidates])
    if not np.isfinite(scores).any():
        raise ValueError(f"No feasible starting point in redshift quarter {j + 1}")
    best = int(np.argmax(scores))
    initial = candidates[best]
    initial_score = float(scores[best])
    start_calls = score.calls - calls
    start_seconds = perf_counter() - start

    # Only the starting-point search uses a quarter. Both phases use score.bounds.
    sd = span.reshape(2, 2) * np.array(fit.SCALES)
    rng = np.random.default_rng([*seed, 1])
    theta, value, _, warm = fit.phase(
        initial, initial_score, sd, score, rng, WARMUP, True
    )
    _, last, draws, production = fit.phase(theta, value, sd, score, rng, RETAINED)
    return draws, {
        "initial": initial.tolist(),
        "initial_score": initial_score,
        "quarter_index": j,
        "sobol_seed": [*seed, 0],
        "chain_seed": [*seed, 1],
        "sobol_points": len(unit),
        "quarter_points": len(candidates),
        "pilot_calls": start_calls,
        "pilot_seconds": start_seconds,
        "sd": sd.tolist(),
        "warmup": warm,
        "production": production,
        "last_score": last,
        "rng_state": rng.bit_generator.state,
    }


def pilot(score: fit.Score, index: int) -> tuple[np.ndarray, dict]:
    """Return four 4k retained chains and JSON-ready pilot metadata."""
    start = perf_counter()
    calls = score.calls
    if index == 0:
        seed = [fit.SEED, 2, 1, 20, 0]
        draws, data = fit.fit(score, seed, draws=RETAINED, warmup=WARMUP, chains=CHAINS)
        data["pilot_calls"] -= calls
    elif index == 1:
        parts = [_dispersed_chain(score, j) for j in range(CHAINS)]
        draws = np.stack([chain for chain, _ in parts])
        records = [record for _, record in parts]
        data = {
            "order": [1, 0],
            "chain_records": records,
            "pilot_calls": sum(r["pilot_calls"] for r in records),
            "pilot_seconds": sum(r["pilot_seconds"] for r in records),
            "fit_seconds": perf_counter() - start,
        }
    else:
        raise ValueError("Pilot index must be 0 (archived) or 1 (dispersed starts)")
    data.update(
        pilot_index=index,
        calls=score.calls - calls,
        draws_sha256=digest(draws),
    )
    if index == 0 and data["draws_sha256"] != ORIGINAL_DRAWS_SHA256:
        raise ValueError("Original pilot draws differ from the archived baseline")
    return draws, data

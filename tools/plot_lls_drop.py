"""Plot continuous H I absorption for the two published prescriptions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gp_dla_finder.lls import LLS_EDGE_ANGSTROM, lyman_continuum_cross_section

# Vacuum edge used by Prochaska et al. (2010) and the upstream cubic routine.
CUBIC_EDGE_ANGSTROM = 911.7641


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    edge = LLS_EDGE_ANGSTROM
    edges = np.array([edge, CUBIC_EDGE_ANGSTROM])
    wave = np.unique(
        np.r_[
            np.linspace(450.0, 950.0, 1400), 800.0, edges, np.nextafter(edges, np.inf)
        ]
    )
    column = 10**17.5
    stobbe = np.exp(-column * lyman_continuum_cross_section(wave, 0.0))
    cubic_tau = (column / 10**17.2) * (wave / CUBIC_EDGE_ANGSTROM) ** 3
    cubic_tau[wave > CUBIC_EDGE_ANGSTROM] = 0.0
    cubic = np.exp(-cubic_tau)

    fig, (flux, residual) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(9.2, 5.8),
        height_ratios=(2.1, 1),
        layout="constrained",
    )
    fig.suptitle(
        r"H I Lyman-limit drop  •  $\log_{10}(N_{\rm HI}/{\rm cm}^{-2})=17.5$",
        fontsize=17,
        fontweight="bold",
    )
    flux.plot(
        wave, stobbe, color="#006b77", lw=3, label=f"Stobbe (NIST edge {edge:.5f} Å)"
    )
    flux.plot(
        wave,
        cubic,
        color="#a34713",
        lw=2,
        ls="--",
        label=f"Historical cubic (edge {CUBIC_EDGE_ANGSTROM:.4f} Å)",
    )
    flux.set(ylabel="Continuum transmission", ylim=(0, 1.08))
    flux.legend(frameon=False, loc="upper center")
    difference = 100 * (cubic - stobbe)
    common_blue = wave <= min(edges)
    residual.plot(wave[common_blue], difference[common_blue], color="#673f78", lw=2.5)
    residual.axhline(0, color="#68717a", lw=0.8)
    residual.set(
        xlabel="Absorber rest-frame wavelength (Å)",
        ylabel="Cubic − Stobbe\n(percentage points)",
        xlim=(450, 950),
    )
    i = np.searchsorted(wave, 800.0)
    residual.scatter(wave[i], difference[i], s=22, color="#673f78", zorder=3)
    residual.annotate(
        f"+{difference[i]:.2f} points at 800 Å",
        (wave[i], difference[i]),
        xytext=(10, 14),
        textcoords="offset points",
        ha="center",
    )
    # Native usable blue pixels at the published z=3.356 for the Table 1 LLS.
    for ax in (flux, residual):
        ax.axvspan(898.0742, 911.6166, color="#dac793", alpha=0.38, zorder=-1)
    residual.annotate(
        "DR16 sightline 0625\nusable blue pixels",
        (905, 0.4),
        xytext=(866, 2.9),
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#705c30"},
        fontsize=9,
    )
    for ax in (flux, residual):
        ax.axvline(edge, color="#65727a", ls=":", lw=1)
        ax.grid(axis="y", color="#e0e5e8", lw=0.8)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()

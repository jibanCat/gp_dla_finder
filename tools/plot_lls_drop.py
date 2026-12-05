"""Plot continuous H I absorption for the two published prescriptions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gp_dla_finder.lls import LLS_EDGE_ANGSTROM, lyman_continuum_cross_section


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    edge = LLS_EDGE_ANGSTROM
    blue = np.unique(np.r_[np.linspace(450.0, edge, 1300), 800.0])
    column = 10**17.5
    stobbe = np.exp(-column * lyman_continuum_cross_section(blue, 0.0))
    cubic = np.exp(-(column / 10**17.2) * (blue / edge) ** 3)
    wave = np.r_[blue, edge, 950.0]
    stobbe = np.r_[stobbe, 1.0, 1.0]
    cubic = np.r_[cubic, 1.0, 1.0]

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
        wave, stobbe, color="#006b77", lw=3, label="Stobbe analytic cross section"
    )
    flux.plot(
        wave,
        cubic,
        color="#a34713",
        lw=2,
        ls="--",
        label="Upstream cubic approximation",
    )
    flux.set(ylabel="Continuum transmission", ylim=(0, 1.08))
    flux.legend(frameon=False, loc="upper center")
    flux.annotate(
        "911.7641 Å edge",
        (edge, 0.6),
        (-15, 0),
        textcoords="offset points",
        ha="right",
        fontsize=10,
    )
    difference = 100 * (cubic - stobbe)
    residual.plot(wave, difference, color="#673f78", lw=2.5)
    residual.axhline(0, color="#68717a", lw=0.8)
    residual.set(
        xlabel="Absorber rest-frame wavelength (Å)",
        ylabel="Cubic − Stobbe\n(percentage points)",
        xlim=(450, 950),
    )
    i = np.searchsorted(blue, 800.0)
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

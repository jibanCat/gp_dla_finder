"""Frozen inputs for the PR5 integration and sampler comparison.

Archive digests cover the full pixel arrays before masking (C-order float64,
little endian). Mask digests use one byte per ordered pixel, 1 for retained.
They follow from the archived full and retained counts and the blue-end cut.
No archived fits, pilot states or injected parameter values are inputs.
"""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import paired_fit
import paired_model

MANIFEST = json.loads(Path(__file__).with_suffix(".json").read_text())
CASES = MANIFEST["cases"]


def make_score(index, reference=False):
    """Return a fresh, unscored posterior for one manifest index.

    The reference flag selects the package GP evaluation for score checks.
    It does not change the target or construct an integration reference.
    """
    if not 0 <= index < len(CASES):
        raise IndexError(index)
    if MANIFEST["sim_root"] != paired_model.SIM_ROOT or MANIFEST["prior"] != "PW14":
        raise ValueError("Unexpected simulation seed or prior")
    spec = CASES[index]
    k, edge, continuum = spec["k"], spec["edge"], spec["continuum"]
    model = paired_model.model(edge=edge)
    prior = paired_model.Prior()
    _, latent, noise, _ = paired_model.simulate(
        k,
        spec["trial"],
        prior,
        model,
        edge=edge,
        continuum=continuum,
        classes=spec["classes"],
    )
    flux = latent + noise / spec["snr"]
    mask = np.ones(spec["grid_pixels"], dtype=bool)
    if spec["rest_cut"] is not None:
        mask = model[1].rest_wavelength >= spec["rest_cut"]
    arrays = {"latent": latent, "noise": noise, "flux": flux, "mask": mask}
    for name, array in arrays.items():
        data = np.asarray(array, dtype="u1" if name == "mask" else "<f8")
        if data.shape != (spec["grid_pixels"],) or (
            sha256(data.tobytes()).hexdigest() != spec[f"{name}_sha256"]
        ):
            raise ValueError(f"{spec['id']} {name} differs from frozen input")
    if mask.sum() != spec["pixels"]:
        raise ValueError(f"{spec['id']} retained pixel count differs")
    return paired_fit.Score(
        model,
        flux,
        spec["snr"],
        paired_model.bounds(k, edge=edge),
        prior,
        continuum=continuum,
        mask=mask,
        reference=reference,
    )

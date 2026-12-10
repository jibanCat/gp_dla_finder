"""Write byte-comparable scalar traces with either the PR #3 or current package."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from parity.test_desi_filter_catalogue import SKY, TARGETID, make_spectrum

from gp_dla_finder import Config, multi
from gp_dla_finder import finder as api
from gp_dla_finder.io.fits import write_catalogue, write_legacy_catalogue
from gp_dla_finder.io.structured import write_structured_results


def snapshot(case, finder, out):
    original_one = api.one_absorber_log_evidence
    original_rungs = multi.multi_absorber_rungs

    def one(*args, **kwargs):
        evidence, scores = original_one(*args, **kwargs)
        np.save(out / f"{case}-m1.npy", scores)
        return evidence, scores

    def rungs(*args, **kwargs):
        for k, (evidence, scores, indices) in enumerate(
            original_rungs(*args, **kwargs), 2
        ):
            np.save(out / f"{case}-scores{k}.npy", scores)
            np.save(out / f"{case}-indices{k}.npy", indices)
            yield evidence, scores, indices

    spectrum = make_spectrum(case, finder.config, finder.model, finder.grid)
    with (
        patch.object(api, "one_absorber_log_evidence", one),
        patch.object(multi, "multi_absorber_rungs", rungs),
    ):
        result = finder.run(spectrum, targetid=TARGETID)
    assert result.completed
    cat = api.results_to_catalogue(
        [result], detection_threshold=0.0, sky_coordinates={TARGETID: SKY}
    )
    write_legacy_catalogue(out / f"{case}-legacy.fits", cat)
    write_catalogue(out / f"{case}-extended.fits", cat)
    write_structured_results(out / f"{case}.json", cat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    finder = api.Finder(
        Config.desi_y3(
            max_absorbers=4,
            experimental_multi_absorber=True,
            filter_low_likelihood=True,
        )
    )
    for case in ("null", "one", "four"):
        snapshot(case, finder, out)

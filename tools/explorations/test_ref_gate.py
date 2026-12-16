"""Synthetic checks for the fixed reference gate, without simulated spectra."""

import json

import numpy as np
import pytest
from ref_gate import decide


def snapshots(d=4, focal=True):
    return [
        {
            "layout": i,
            "percent": p,
            "log_mass": 0.0,
            "log_regions": [np.log(0.25), np.log(0.75)] if focal else [0.0],
            "lower": 0.25 if focal else None,
            "geometry_error": 1e-10,
            "score_error": 1e-7 if p == 100 else None,
            "node": [[0, 0.5, 1] for _ in range(d)],
            "volume": [[0, 0.5, 1] for _ in range(d)],
        }
        for i in (1, 2)
        for p in (25, 50, 100)
    ]


def test_equal_limits_pass_but_next_float_fails():
    rows = snapshots()
    rows[0]["log_mass"] = 0.01
    rows[-1]["volume"][2][0] = -0.025
    result = decide(rows[::-1])
    assert result["passed"]
    assert result["width_ratios"][2][0] == 0.025
    json.dumps(result, allow_nan=False)
    rows[0]["log_mass"] = np.nextafter(0.01, np.inf)
    rows[-1]["volume"][2][0] = np.nextafter(-0.025, -np.inf)
    result = decide(rows)
    assert result["stop_study"]
    assert result["failures"] == ["log_mass", "z2.Q16"]


def test_pooled_span_uses_narrowest_width_from_both_readouts_and_all_levels():
    rows = snapshots()
    rows[1]["node"][2][1] += 0.0124
    rows[4]["volume"][2][1] -= 0.0124
    assert decide(rows)["passed"]
    rows[0]["volume"][2][2] = 0.98
    result = decide(rows)
    assert result["failures"] == ["z2.Q50"]
    assert result["minimum_widths"][2] == 0.98
    assert result["width_ratios"][2][1] == pytest.approx(0.0248 / 0.98)


@pytest.mark.parametrize(
    "before, after, expected",
    [
        (0.25, 0.2521, ["lower_probability"]),
        (0.01, 0.011, ["log_region_A"]),
        (0.99, 0.989, ["log_region_B"]),
    ],
)
def test_separate_mass_limits(before, after, expected):
    rows = snapshots()
    for i, row in enumerate(rows):
        p = before if i else after
        row.update(lower=p, log_regions=[np.log(p), np.log1p(-p)])
    assert decide(rows)["failures"] == expected


@pytest.mark.parametrize("d", [2, 4])
def test_control_instability_excludes_only_that_case(d):
    rows = snapshots(d, focal=False)
    assert decide(rows, focal=False)["passed"]
    rows[0]["node"][1][2] += 0.03
    result = decide(rows, focal=False)
    assert not result["passed"] and not result["stop_study"]
    assert result["failures"] == ["h1.Q84"]


@pytest.mark.parametrize("key", ["geometry_error", "score_error"])
def test_integrity_failure_stops_even_on_controls(key):
    rows = snapshots(2, focal=False)
    rows[2][key] = np.nextafter(rows[2][key], np.inf)
    result = decide(rows, focal=False)
    assert result["stop_study"] and result["failures"] == [key]


@pytest.mark.parametrize(
    "broken",
    [
        {"percent": 50},
        {"log_regions": [-np.inf, 0.0]},
        {"log_mass": np.nan},
        {"lower": 1},
        {"geometry_error": -1},
        {"score_error": None},
        {"volume": [[1, 1, 1]] * 4},
        {"node": [[0, 2, 1]] * 4},
        {"volume": [[0, 1, 2]] * 2},
    ],
)
def test_incomplete_or_invalid_reference_never_passes(broken):
    rows = snapshots()
    rows[-1].update(broken)
    for data in (rows[:3], rows):
        result = decide(data)
        assert not result["passed"] and not result["complete"]
        assert result["stop_study"] and result["failures"]
        json.dumps(result, allow_nan=False)

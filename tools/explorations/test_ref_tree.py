"""Budgeting, readout and adaptive quadrature regression tests without a GP."""

import numpy as np
import pytest
import ref_run
from ref_cdf import volumes
from ref_tree import Region, global_cuts, readout, refine


class Toy:
    def __init__(self, d=4):
        self.bounds = np.array(
            [[3.2, 3.235], [17.2, 22.5], [3.235, 3.27], [17.2, 22.5]]
        )[:d]
        self.gap = 0.01
        self.calls = 0
        self.y = np.zeros(2)

    def __call__(self, point):
        self.calls += 1
        return 900.0


def test_pending_split_and_cost():
    toy = Toy(2)
    r = Region(toy.bounds, toy.gap, 1, 10000, toy)
    r.add(*toy.bounds.T)
    cuts = global_cuts([r])
    assert not r.advance(cuts, 14)
    assert r.calls == toy.calls == 5
    assert r.live.sum() == 1
    assert r.advance(cuts, 15)
    assert r.calls == toy.calls == 15
    assert r.live.sum() == 2 and not r.live[0]
    assert r.parents[1] == r.parents[2] == 0


@pytest.mark.parametrize("layout", [1, 2])
def test_replacement_and_side_normalization(layout):
    toy = Toy()
    lo, hi = toy.bounds.T
    regions = [Region(toy.bounds, toy.gap, layout, 12000, toy) for _ in range(2)]
    left, right = hi.copy(), lo.copy()
    left[2] = right[2] = 3.25
    regions[0].add(lo, left)
    regions[1].add(right, hi)
    whole = volumes(lo[None], hi[None], toy.gap)[0]
    smaller = volumes(lo[None], left[None], toy.gap)[0]
    seen = []
    for level in refine(regions, lambda: None):
        seen.append(level)
        row = readout(regions)
        assert np.isclose(row["log_mass"], 900 + np.log(whole), rtol=0, atol=1e-11)
        assert abs(row["lower"] - smaller / whole) < 1e-12
        assert toy.calls == sum(row["calls"])
        assert max(row["calls"]) <= 120 * level
        for r in regions:
            assert r.calls + r.pending[2] > 120 * level
            assert r.used == r.calls // 17
            assert r.live.sum() == r.cells - r.splits
            assert 0 < r.cut_index < r.splits
    assert seen == [25, 50, 100]


def test_abort_on_data_or_score_mismatch(monkeypatch, tmp_path):
    def broken(index):
        raise ValueError("input identity mismatch")

    for key in ref_run.THREADS:
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(ref_run.ref_inputs, "make_score", broken)
    folder = tmp_path / "fresh"
    state = ref_run.run_case(0, folder, 5)
    assert state["status"] == "inconclusive" and state["gate"]["stop_study"]
    assert "input identity mismatch" in state["exception"]
    with pytest.raises(FileExistsError):
        ref_run.run_case(0, folder, 5)
    mock = Toy(2)
    r = Region(mock.bounds, mock.gap, 1, 100, mock)
    for _ in range(4):
        r.add(*mock.bounds.T)
    with pytest.raises(ArithmeticError, match="Package score"):
        r.check(lambda p: 899.9, False)

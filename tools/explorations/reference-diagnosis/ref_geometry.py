"""Summarize existing adaptive records, without new score or integration calls.

Usage: python ref_geometry.py PATH_TO_SEALED_FOCAL > geometry.json

The regions below are post hoc subdivisions of the registered mass readout.
They serve as diagnostic bins, not new posterior or error estimates. All masses
use one numerical scale across layouts, snapshots and regions. A root index
always refers to the zero-based index within one layout and one region.
"""

import json
import sys
from pathlib import Path

import numpy as np

OFFSET = 471.0
LEVELS = np.array([0.16, 0.5, 0.84])


def read_region(root, layout, side):
    with np.load(root / f"layout-{layout}-region-{side}.npz") as f:
        return {k: f[k] for k in f.files}


def active_nodes(data, row, side):
    # The partition at a recorded snapshot consists of prefix cells that have
    # not already been replaced by children. Never include a comparator.
    n = row["cells"][side]
    parent = data["parent"][:n]
    active = np.arange(len(data["live"])) < n
    active[parent[parent >= 0]] = False
    assert active.sum() == row["leaves"][side]
    if row["percent"] == 100:
        assert np.array_equal(active, data["live"])
    keep = active[data["owner"]]
    p = data["points"][keep, :-1].reshape(-1, 4)
    s = data["scores"][keep, :-1].ravel()
    w = np.exp(data["logw"][keep, :-1].ravel() + OFFSET)
    assert abs(np.log(w.sum()) - OFFSET - row["log_regions"][side]) < 1e-10
    return p, s, w


def describe(p, s, w, mask):
    ids = np.flatnonzero(mask)
    result = {"nodes": len(ids), "mass": float(w[mask].sum())}
    if len(ids):
        best = ids[np.argmax(s[ids])]
        result.update(best_score=float(s[best]), best_point=p[best].tolist())
    return result


def root_audit(data):
    """Check the actual largest-volume choices in layout 1's unclipped B."""
    nroots = int(np.sum(data["parent"] == -1))
    lo = data["lo"][:nroots]
    hi = data["hi"][:nroots]
    width = hi - lo
    assert np.array_equal(data["owner"], np.arange(len(data["parent"])))
    # All B roots lie clear of the gap. Replay the multiplication order used
    # for the volume queue, resolving exact ties in cell creation order.
    vol = width[:, 0] * width[:, 2] * width[:, 1] * width[:, 3]
    order = np.argsort(-vol, kind="stable")
    parents = data["parent"][nroots:]
    sequence = parents[np.r_[True, np.diff(parents) != 0]]
    assert len(sequence) == len(set(sequence))
    live = np.ones(nroots, bool)
    head = 0
    for i, cell in enumerate(sequence, start=1):
        if i % 10 == 0:
            while not live[order[head]]:
                head += 1
            assert cell == order[head], f"unexpected volume selection {i}"
        if cell < nroots:
            live[cell] = False
    assert np.array_equal(live, data["live"][:nroots])
    weights = np.exp(data["logw"] + OFFSET)
    records = []
    for j in (3445, 3450, 3745, 3750):
        where = np.flatnonzero(sequence == j)
        records.append(
            {
                "id": j,
                "lo": lo[j].tolist(),
                "hi": hi[j].tolist(),
                "volume": float(vol[j]),
                "volume_rank_one_based": int(np.flatnonzero(order == j)[0] + 1),
                "gauss": float(weights[j, :-1].sum()),
                "midpoint": float(weights[j, -1]),
                "first_split_one_based": int(where[0] + 1) if len(where) else None,
            }
        )
    # Confirm the original choices for the proposed control. No branch runs.
    assert sequence[17009] == 3825 and sequence[17019] == 3827
    return {
        "region": "B",
        "layout": 1,
        "roots": nroots,
        "unsplit_roots": int(live.sum()),
        "splits": len(sequence),
        "verified_volume_choices": len(sequence[9::10]),
        "root_cells": records,
    }


def upper(p, s, w, boxes):
    """Assign each recorded Gauss node by its physical location."""
    lo, hi = boxes
    hot = ((p > lo[3445]) & (p <= hi[3450])).all(axis=1)
    adj = ((p > lo[3745]) & (p <= hi[3750])).all(axis=1)
    red_tail = p[:, 3] > hi[3445, 3]
    masks = {
        "3445+3450": hot,
        "3745+3750": adj,
        "red_tail": red_tail,
        "remainder": ~(hot | adj | red_tail),
    }
    assert np.all(sum(m.astype(int) for m in masks.values()) == 1)
    result = {key: describe(p, s, w, m) for key, m in masks.items()}
    assert abs(sum(row["mass"] for row in result.values()) - w.sum()) < 1e-12
    return result


def bridge(p, s, w):
    """Raw occupied bins across the initial blue-redshift face, with no smoothing."""
    mask = (
        (p[:, 1:] > [19.32, 3.2594, 18.02]) & (p[:, 1:] <= [19.36, 3.25955, 18.14])
    ).all(axis=1)
    edges = [3.2209, 3.22095, 3.221, 3.22105, 3.2211, 3.22115, 3.2212]
    return [
        {"z1_bin": [a, b], **describe(p, s, w, mask & (p[:, 0] > a) & (p[:, 0] <= b))}
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]


def red_band(p, s, w):
    """First weighted crossings of archived redshift nodes in log column bins."""
    edges = [17.2, 17.4, 17.6, 17.8, 18.0, 18.2, 18.4]
    rows = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        mask = (p[:, 3] > a) & (p[:, 3] <= b)
        ids = np.flatnonzero(mask)
        ids = ids[np.argsort(p[ids, 2], kind="stable")]
        cumulative = w[ids].cumsum()
        q = p[ids[np.searchsorted(cumulative, LEVELS * cumulative[-1])], 2]
        rows.append(
            {"h2_bin": [a, b], "z2_quantiles": q.tolist(), **describe(p, s, w, mask)}
        )
    return rows


def main(root):
    state = json.loads((root / "summary.json").read_text())
    assert state["case"] == "baseline/M2-0001-S20"
    assert state["status"] == "inconclusive" and len(state["rows"]) == 6
    report = {"log_weight_offset": OFFSET, "records": []}
    for layout in (1, 2):
        for side in (1, 0):
            data = read_region(root, layout, side)
            if layout == 1 and side == 1:
                boxes = data["lo"], data["hi"]
                report["volume_queue"] = root_audit(data)
            for row in state["rows"]:
                if row["layout"] != layout:
                    continue
                p, s, w = active_nodes(data, row, side)
                record = {
                    "layout": layout,
                    "region": "AB"[side],
                    "percent": row["percent"],
                    "total": describe(p, s, w, np.ones(len(p), bool)),
                }
                if side == 1:
                    record["bins"] = upper(p, s, w, boxes)
                    outside = (p[:, 2] <= boxes[0][3445, 2]) | (
                        p[:, 2] > boxes[1][3450, 2]
                    )
                    record["outside_z2_band"] = describe(p, s, w, outside)
                    if row["percent"] == 100:
                        record["bridge"] = bridge(p, s, w)
                        record["red_band"] = red_band(p, s, w)
                report["records"].append(record)
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), allow_nan=False, indent=2))

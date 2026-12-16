"""Audit a sealed focal reference from its raw NPZ partitions, without GP calls.

Usage: python audit_reference.py REFERENCE_DIRECTORY

Read-only. No imports from the fitting, integration, or reporting code. The
archived package scores are checked against the matching stored accelerated
scores. This does not independently re-evaluate the underlying likelihood.
"""

import json
import os
import sys
from pathlib import Path

THREADS = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for name in THREADS:
    os.environ[name] = "1"

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

HEAD = "3fa23810810929f915d59b05c04ab83bc05c585a"
SOURCES = {
    "paired_fit.py": "af8aacce933ead99159dad4e743bb196ba1618f502dbf67354436ed3ba2403ff",
    "paired_model.py": "db8a71d28d834276f68e0b75a661361f0b4163312e774120b016e29102090933",  # noqa: E501
    "ref_cdf.py": "bbf3c2e650410d33e8be18e085a891cdaa82cc03b05dcff60b0a68884499e939",
    "ref_gate.py": "01805e0ed3766ddc613eb0531b4d6fdd82188a9e4d5cd534b06f879a3dc9dbe1",
    "ref_inputs.json": "7759e318d24dd58bb20eca5c9dcb3bd464a1b6706e024eb7ba9fd52b2cf0cfee",  # noqa: E501
    "ref_inputs.py": "6d1896c7f1906e695f0fd7d25135db32df0e1189e87741d758e2a3daf5451ec2",
    "ref_mesh.py": "5048f8b2d1aed942752e80579c86cbea8f871f3489ab3d2ca02423aca1b17177",
    "ref_run.py": "4b427ee17c6ea8b86350a35fa59714c76afd1c1fbbb37bb06bdaa1135a3e0884",
    "ref_tree.py": "ec9b4ee1415efbaa4258a7d76ca25268df97fbac360729339adabc2e9b52dcaa",
}
CUT = 3.25
GAP = 3_000_000 / 299_792_458
Z = np.linspace(3.20, 3.27, 3)
BOUNDS = np.array([[Z[0], Z[1]], [17.2, 22.5], [Z[1], Z[2]], [17.2, 22.5]])
LEVELS = (0.16, 0.50, 0.84)
QUOTAS = {25: 300_000, 50: 600_000, 100: 1_200_000}


def require(condition, reason):
    if not np.all(condition):
        raise ValueError(reason)


def difference(x, y):
    x, y = np.asarray(x), np.asarray(y)
    require(x.shape == y.shape, "array shape mismatch")
    delta = float(np.max(np.abs(x - y)))
    require(np.isfinite(delta), "nonfinite comparison")
    return delta


def area(lo, hi):
    """Area below a diagonal in coordinates from the upper left corner.

    The gap selects points in a rectangle whose two inward distances sum
    to at most t. Integrate by triangle, trapezoid and clipped corner.
    """
    w = hi[:, 0] - lo[:, 0]
    h = hi[:, 2] - lo[:, 2]
    a, b = np.minimum(w, h), np.maximum(w, h)
    t = np.maximum(hi[:, 2] - lo[:, 0] - GAP, 0.0)
    return np.where(
        t <= a,
        t * t / 2,
        np.where(t <= b, a * (t - a / 2), a * b - np.maximum(a + b - t, 0.0) ** 2 / 2),
    )


def volume(lo, hi):
    return area(lo, hi) * (hi[:, 1] - lo[:, 1]) * (hi[:, 3] - lo[:, 3])


def expected_volume(side):
    height = (CUT - Z[1]) if side == 0 else (Z[2] - CUT)
    cutout = GAP**2 / 2 if side == 0 else 0.0
    return ((Z[1] - Z[0]) * height - cutout) * (22.5 - 17.2) ** 2


def verify_roots(lo, hi, layout, side):
    z1 = np.linspace(Z[0], Z[1], 20 + layout)
    z2 = np.linspace(Z[1], Z[2], 20 + layout)
    z2 = np.r_[z2[z2 < CUT], CUT] if side == 0 else np.r_[CUT, z2[z2 > CUT]]
    h = np.linspace(17.2, 22.5, 6)
    if layout == 2:
        h[1:-1] += (22.5 - 17.2) / 15
    axes = [z1, h, z2, h]
    lower, upper = [
        np.stack(
            np.meshgrid(*[axis[s] for axis in axes], indexing="ij"), axis=-1
        ).reshape(-1, 4)
        for s in (slice(None, -1), slice(1, None))
    ]
    feasible = upper[:, 2] - lower[:, 0] > GAP
    require(np.array_equal(lo, lower[feasible]), "incorrect root lower corners")
    require(np.array_equal(hi, upper[feasible]), "incorrect root upper corners")


def genealogy(lo, hi, parent, layout, side):
    n = len(parent)
    require(lo.shape == hi.shape == (n, 4), "bad cell arrays")
    require(hi > lo, "empty cell")
    require((parent >= -1) & (parent < np.arange(n)), "noncausal parent id")
    roots = np.count_nonzero(parent == -1)
    require(parent[:roots] == -1, "interleaved roots and descendants")
    verify_roots(lo[:roots], hi[:roots], layout, side)
    cell_volume = volume(lo, hi)
    require(cell_volume > 0, "zero feasible cell volume")
    p = parent[roots:]
    if len(p):
        left, right = lo[roots:], hi[roots:]
        a, b = lo[p], hi[p]
        require((left >= a) & (right <= b), "child outside parent")
        moved_lo = left != a
        moved_hi = right != b
        require(moved_lo.sum(1) + moved_hi.sum(1) == 1, "not a single-axis split")
        mid = (a + b) / 2
        require(left[moved_lo] == mid[moved_lo], "wrong lower cut")
        require(right[moved_hi] == mid[moved_hi], "wrong upper cut")
        ids, starts, counts = np.unique(p, return_index=True, return_counts=True)
        require(counts <= 2, "repeated split")
        pairs = starts[counts == 2]
        require(p[pairs] == p[pairs + 1], "siblings out of order")
        require(
            np.array_equal(moved_hi[pairs], moved_lo[pairs + 1]), "inconsistent cut"
        )
        require(moved_hi[pairs].any(axis=1), "left child must come first")
        child_volume = np.bincount(p, weights=cell_volume[roots:], minlength=n)
        require(
            abs(child_volume[ids] - cell_volume[ids])
            <= 1e-10 * cell_volume[ids] + 1e-20,
            "child volume mismatch",
        )
    return int(roots), cell_volume


def validate_stencils(lo, hi, owner, points, scores, archived, layout):
    """Infer all smooth slabs and reconstruct each physical point and weight."""
    m = len(owner)
    require(points.shape == (m, 17, 4), "bad point shape")
    require(scores.shape == archived.shape == (m, 17), "bad score shape")
    require(np.isfinite(scores) & np.isfinite(archived), "bad log scores")
    require(points[:, :, 2] - points[:, :, 0] >= GAP, "violated gap")
    require(
        (points >= lo[owner, None, :]) & (points <= hi[owner, None, :]),
        "point outside owning cell",
    )

    # In the inward coordinates used in area(), outer s spans [0,min(w,t)].
    # Available width is constant until t minus the inner span, then linear.
    # Restore ascending physical order for both nestings.
    outer, inner = (2, 0) if layout == 1 else (0, 2)
    if outer == 2:
        start = np.maximum(lo[:, 2], lo[:, 0] + GAP)
        stop = hi[:, 2]
        kink = hi[:, 0] + GAP
    else:
        start = lo[:, 0]
        stop = np.minimum(hi[:, 0], hi[:, 2] - GAP)
        kink = lo[:, 2] - GAP
    split = (start < kink) & (kink < stop)
    ids = np.repeat(np.arange(len(lo)), 1 + split)
    require(np.array_equal(ids, owner), "inconsistent slab count or order")
    repeated = np.diff(ids) == 0
    start, stop = start[ids], stop[ids]
    stop[:-1][repeated] = start[1:][repeated] = kink[split]

    gl = (1 + np.polynomial.legendre.leggauss(2)[0]) / 2
    grid = np.vstack(
        [
            np.stack(np.meshgrid(*[gl] * 4, indexing="ij"), axis=-1).reshape(-1, 4),
            np.full(4, 0.5),
        ]
    )
    left, right = lo[ids], hi[ids]
    outer_v = points[:, :, outer]
    base = left[:, None, inner]
    high = right[:, None, inner]
    if inner == 0:
        high = np.minimum(high, outer_v - GAP)
    else:
        base = np.maximum(base, outer_v + GAP)
    width = high - base
    require(width > 0, "nonpositive gap Jacobian")
    error = 0.0
    for j in range(4):
        origin, span = left[:, None, j], (right - left)[:, None, j]
        if j == outer:
            origin, span = start[:, None], (stop - start)[:, None]
        if j == inner:
            origin, span = base, width
        error = max(error, difference(points[:, :, j], origin + span * grid[:, j]))
    require(error <= 2e-14, "position error")
    logw = np.log(width)
    logw += np.log(stop - start)[:, None]
    logw += np.log((right - left)[:, 1::2]).sum(axis=1)[:, None]
    logw[:, :-1] -= np.log(16)
    volumes = np.exp(logw)
    logw += scores
    delta = difference(logw, archived)
    require(delta <= 1e-9, "recorded scores and physical weights disagree")
    return logw[:, :-1], volumes[:, :-1].sum(1), volumes[:, -1], error, delta


class Region:
    def __init__(self, root, layout, side, checks):
        path = root / f"layout-{layout}-region-{side}.npz"
        with np.load(path, allow_pickle=False) as values:
            self.lo, self.hi, self.parent, self.owner, self.live = [
                values[k] for k in ("lo", "hi", "parent", "owner", "live")
            ]
            points, scores, archived = [values[k] for k in ("points", "scores", "logw")]
        self.side = side
        self.roots, self.volume = genealogy(self.lo, self.hi, self.parent, layout, side)
        self.logs, self.gauss, self.mid, point_error, weight_error = validate_stencils(
            self.lo, self.hi, self.owner, points, scores, archived, layout
        )
        self.points = points[:, :-1, :]
        self.expected = expected_volume(side)
        root_slabs = self.owner < self.roots
        self.geometry = self.measure(self.parent < 0, root_slabs)

        # Check identity, selection and agreement of the already archived
        # package controls. Archived log weights determine stable tie order.
        require(len(checks["initial"]) == len(checks["final"]) == 2, "check groups")
        final_nodes = np.flatnonzero(np.repeat(self.live[self.owner], 16))
        rank = np.argsort(-archived[:, :-1].ravel()[final_nodes], kind="stable")
        final_top = final_nodes[rank[:16]]
        score_error = 0.0
        for label, nodes in (("initial", np.arange(16)), ("final", final_top)):
            records = np.asarray(checks[label][side])
            i, j = np.divmod(nodes, 16)
            require(records.shape == (16, 4), "missing score checks")
            require(np.array_equal(records[:, :2], np.c_[i, j]), "wrong checked nodes")
            errors = abs(scores[i, j] - records[:, 2])
            require(
                np.array_equal(records[:, 3], errors), "incorrect score differences"
            )
            score_error = max(score_error, float(errors.max()))
        self.details = dict(
            side=side,
            roots=self.roots,
            slabs=len(self.owner),
            checks=32,
            max_point_error=point_error,
            max_log_weight_error=weight_error,
            root_volume_error=self.geometry,
            max_score_error=score_error,
        )

    def measure(self, cells, slabs):
        actual = np.array(
            [
                self.volume[cells].sum(),
                self.gauss[slabs].sum(),
                self.mid[slabs].sum(),
            ]
        )
        return float(np.max(abs(actual / self.expected - 1)))

    def prefix(self, row):
        side = self.side
        count = row["cells"][side]
        require(self.roots <= count <= len(self.parent), "invalid prefix length")
        slabs = np.searchsorted(self.owner, count)
        calls = int(slabs) * 17
        quota = QUOTAS[row["percent"]]
        require(row["calls"][side] == calls, "call count mismatch")
        require(0 <= quota - calls < 68, "call cap exceeded or insufficient charge")
        if row["percent"] == 100:
            require(count == len(self.parent), "unused post-final cells")
        else:
            require(count < len(self.parent), "no next recorded split")
            require(self.parent[count - 1] != self.parent[count], "partial split")
            sibling = (
                count + 1 < len(self.parent)
                and self.parent[count + 1] == self.parent[count]
            )
            next_slabs = np.searchsorted(self.owner, count + 1 + int(sibling))
            require(17 * next_slabs > quota, "next complete split fits quota")

        # A cell is live at this point iff none of its children is in the prefix.
        active = np.bincount(self.parent[self.roots : count], minlength=count) == 0
        require(row["leaves"][side] == active.sum(), "leaf count mismatch")
        require(row["splits"][side] == (~active).sum(), "split count mismatch")
        if row["percent"] == 100:
            require(np.array_equal(active, self.live), "final mask mismatch")
        owner = self.owner[:slabs]
        mask = active[owner]
        geometry = self.measure(np.flatnonzero(active), np.flatnonzero(mask))
        require(geometry <= 1e-10, "leaf volume mismatches analytical volume")
        logw = self.logs[:slabs][mask]
        z = float(logsumexp(logw.ravel()))
        points = self.points[:slabs][mask].reshape(-1, 4)
        require(len(points) == logw.size, "mismatched number of node weights")
        log_leaf = np.full(count, -np.inf)
        np.logaddexp.at(log_leaf, owner[mask], logsumexp(logw, axis=1))
        return {
            "calls": calls,
            "leaves": int(active.sum()),
            "log_mass": z,
            "volume_error": geometry,
            "points": points,
            "node_logs": logw.ravel(),
            "lo": self.lo[:count][active],
            "hi": self.hi[:count][active],
            "leaf_logs": log_leaf[active],
        }


def discrete(points, weights):
    positive = weights > 0
    q = []
    for v in points[positive].T:
        x, inverse = np.unique(v, return_inverse=True)
        cumulative = np.cumsum(np.bincount(inverse.ravel(), weights[positive]))
        q.append(x[np.searchsorted(cumulative, cumulative[-1] * np.array(LEVELS))])
    return np.array(q)


def continuous(lo, hi, weights):
    """Invert the exact volume mixture by independent scalar root searches."""
    positive = weights > 0
    lo, hi, weights = lo[positive], hi[positive], weights[positive]
    v = volume(lo, hi)
    weights = weights / weights.sum()
    out = np.empty((4, 3))
    for j in range(4):

        def cdf(x, axis=j):
            top = hi.copy()
            top[:, axis] = np.clip(x, lo[:, axis], hi[:, axis])
            return np.sum(weights * (volume(lo, top) / v))

        for k, level in enumerate(LEVELS):
            out[j, k] = brentq(lambda x, t=level: cdf(x) - t, *BOUNDS[j], xtol=1e-15)
    return out


def reconstruct(regions, row):
    sides = [r.prefix(row) for r in regions]

    def combine(key):
        return np.concatenate([r[key] for r in sides])

    logs = np.array([r["log_mass"] for r in sides])
    total = float(np.logaddexp(*logs))
    lower = float(np.exp(logs[0] - total))
    with np.errstate(under="ignore"):
        node_weights = np.exp(combine("node_logs") - total)
        leaf_weights = np.exp(combine("leaf_logs") - total)
    normalization_error = max(abs(node_weights.sum() - 1), abs(leaf_weights.sum() - 1))
    q = discrete(combine("points"), node_weights)
    v = continuous(combine("lo"), combine("hi"), leaf_weights)
    deviations = {
        "log_regions": difference(logs, row["log_regions"]),
        "log_mass": difference(total, row["log_mass"]),
        "lower": difference(lower, row["lower"]),
        "node": difference(q, row["node"]),
        "volume": difference(v, row["volume"]),
    }
    require(max(deviations.values()) < 1e-9, f"snapshot mismatch {deviations}")
    require(normalization_error <= 1e-10, "posterior not normalized")
    return dict(
        layout=row["layout"],
        percent=row["percent"],
        calls=[r["calls"] for r in sides],
        leaves=[r["leaves"] for r in sides],
        max_volume_error=max(r["volume_error"] for r in sides),
        normalization_error=float(normalization_error),
        log_mass=total,
        log_regions=logs.tolist(),
        lower=lower,
        node=q.tolist(),
        volume=v.tolist(),
        abs_difference=deviations,
    )


def replay_gate(rows, geometry, score_error):
    """Use raw-reconstruction values alone for the independent decision."""
    masses = np.asarray([[r["log_mass"], *r["log_regions"], r["lower"]] for r in rows])
    q = np.array([r[method] for method in ("volume", "node") for r in rows])
    require(q.shape == (12, 4, 3), "missing readout")
    require(np.isfinite(masses), "nonfinite mass")
    require((masses[:, 3] > 0) & (masses[:, 3] < 1), "degenerate region mass")
    require(np.isfinite(q) & (q == np.sort(q, axis=2)), "nonmonotone quantiles")
    widths = np.min(q[:, :, 2] - q[:, :, 0], axis=0)
    require(widths > 0, "nonpositive width")
    spans = np.max(q, axis=0) - np.min(q, axis=0)
    ratios = spans / widths[:, None]
    changes = np.max(masses, axis=0) - np.min(masses, axis=0)
    labels = [
        "geometry_error",
        "score_error",
        "log_mass",
        "log_region_A",
        "log_region_B",
        "lower_probability",
    ]
    failed = [
        name
        for name, value, limit in zip(
            labels,
            [geometry, score_error, *changes],
            [1e-10, 1e-7, 0.01, 0.01, 0.01, 0.002],
            strict=True,
        )
        if value > limit
    ]
    for j, coord in enumerate(("z1", "h1", "z2", "h2")):
        for k, level in enumerate(("Q16", "Q50", "Q84")):
            if ratios[j, k] > 0.025:
                failed.append(f"{coord}.{level}")
    return dict(
        passed=not failed,
        failures=failed,
        max_geometry_error=geometry,
        max_score_error=score_error,
        log_mass_range=float(changes[0]),
        log_region_ranges=changes[1:3].tolist(),
        lower_range=float(changes[3]),
        minimum_widths=widths.tolist(),
        quantile_ranges=spans.tolist(),
        width_ratios=ratios.tolist(),
    )


def audit(root):
    state = json.loads((root / "summary.json").read_text())
    require(state["status"] in ("passed", "inconclusive"), "run not sealed")
    require(state["case"] == "baseline/M2-0001-S20", "wrong case")
    require(state["revision"] == HEAD, "wrong revision")
    require(all(state["sources"][k] == h for k, h in SOURCES.items()), "source hash")
    require(all(state["threads"][k] == "1" for k in THREADS[:4]), "thread settings")
    require(state["limit_s"] <= 2400, "time budget")
    if "exception" in state or len(state["rows"]) != 6:
        return {
            "audit": "incomplete",
            "reason": "Interrupted run or missing checkpoints. No full Gate R replay.",
            "recorded_status": state["status"],
            "recorded_rows": len(state["rows"]),
            "gp_calls_by_audit": 0,
        }
    require(state["elapsed_s"] <= state["limit_s"], "time overrun")
    require(state["pixels"] == 1370, "unexpected pixels")
    require(difference(BOUNDS, state["bounds"]) < 1e-14, "unexpected windows")
    require(state["gap"] == GAP, "unexpected minimum separation")
    expected = [(i, q) for i in (1, 2) for q in QUOTAS]
    require(
        [(r["layout"], r["percent"]) for r in state["rows"]] == expected,
        "incomplete or out-of-order checkpoints",
    )
    require(len(state["checks"]) == len(state["ledger"]) == 2, "missing ledgers")

    details, rows = [], []
    calls = checks = 0
    for layout in (1, 2):
        controls = state["checks"][layout - 1]
        ledger = state["ledger"][layout - 1]
        require(controls["layout"] == ledger["layout"] == layout, "wrong ledger")
        regions = [Region(root, layout, side, controls) for side in (0, 1)]
        details.extend([{"layout": layout, **r.details} for r in regions])
        for row in state["rows"]:
            if row["layout"] == layout:
                rows.append(reconstruct(regions, row))
                require(row["geometry_error"] <= 1e-10, "reported geometry failure")
                if row["percent"] == 100:
                    error = max(r.details["max_score_error"] for r in regions)
                    require(row["score_error"] == error, "score check error mismatch")
        charge = sum(rows[-1]["calls"])
        require(charge == ledger["calls"] <= 2_400_000, "wrong layout charge")
        require(ledger["checks"] == 64, "wrong number of package controls")
        calls += charge
        checks += ledger["checks"]
        del regions

    gate = replay_gate(
        rows,
        max(d["root_volume_error"] for d in details),
        max(d["max_score_error"] for d in details),
    )
    reported = state["gate"]
    require(
        gate["passed"] == reported["passed"] == (state["status"] == "passed"),
        "decision mismatch",
    )
    require(gate["failures"] == reported["failures"], "gate reasons mismatch")
    for key, value in gate.items():
        if key not in ("failures", "passed"):
            require(difference(value, reported[key]) <= 1e-8, f"gate metric {key}")
    return {
        "audit": "consistent",
        "case": state["case"],
        "revision": HEAD,
        "gp_calls_by_audit": 0,
        "recorded_calls": calls,
        "recorded_checks": checks,
        "max_abs_difference": {
            k: max(r["abs_difference"][k] for r in rows)
            for k in rows[0]["abs_difference"]
        },
        "regions": details,
        "rows": rows,
        "gate": gate,
        "scope": "Reconstruct stored partitions, weights and readouts. No likelihood "
        "reevaluation, independent blind-spot test, or morphology inference.",
    }


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise ValueError("Usage: python audit_reference.py REFERENCE_DIRECTORY")
        report = audit(Path(sys.argv[1]))
    except Exception as exc:
        report = {"audit": "error", "reason": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(report, indent=2, allow_nan=False))
    sys.exit(0 if report["audit"] == "consistent" else 1)

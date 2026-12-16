"""Budgeted bisection of disjoint cells. No random or posterior pilot inputs."""

from heapq import heappop, heappush

import numpy as np
from ref_cdf import node_quantiles, summary
from ref_mesh import rules, slabs, stencil
from scipy.special import logsumexp


class Region:
    """Append-only history. Each live cell owns one or two smooth slabs."""

    def __init__(self, bounds, gap, layout, cap, score):
        self.span = np.ptp(bounds, axis=1)
        self.d = len(bounds)
        self.gap, self.layout, self.cap, self.score = gap, layout, cap, score
        self.n = 2**self.d + 1
        size = cap // self.n
        self.points = np.empty((size, self.n, self.d))
        self.values = np.empty((size, self.n))
        self.logw = np.empty_like(self.values)
        self.owner = np.empty(size, dtype=int)
        self.lo = np.empty((size, self.d))
        self.hi = np.empty_like(self.lo)
        self.bottom = np.empty_like(self.lo)
        self.top = np.empty_like(self.lo)
        self.live = np.zeros(size, dtype=bool)
        self.parents = np.full(size, -1, dtype=int)
        self.mass = np.full(size, -np.inf)
        self.direction = np.empty(size, dtype=int)
        self.by_error, self.by_mass, self.by_volume = [], [], []
        self.cells = self.used = self.splits = self.cut_index = 0
        self.pending = None

    @property
    def calls(self):
        return self.used * self.n

    def add(self, lo, hi, parent=-1):
        x, w = rules(lo, hi, self.gap, self.layout)
        if not len(x):
            return
        if np.any(w <= 0) or self.calls + w.size > self.cap:
            raise ArithmeticError("Nonpositive volume or call cap exceeded")
        values = np.array([self.score(p) for p in x.reshape(-1, self.d)]).reshape(
            w.shape
        )
        if not np.all(np.isfinite(values)):
            raise ArithmeticError("Expected feasible scored nodes")
        logw = np.log(w) + values
        i = self.cells
        s = slice(self.used, self.used + len(x))
        self.owner[s], self.points[s], self.values[s], self.logw[s] = i, x, values, logw
        self.lo[i], self.hi[i] = lo, hi
        self.bottom[i], self.top[i] = lo, hi
        if self.d == 4:
            self.bottom[i, 2] = max(lo[2], lo[0] + self.gap)
            self.top[i, 0] = min(hi[0], hi[2] - self.gap)
        self.live[i], self.parents[i] = True, parent
        self.used += len(x)
        self.cells += 1

        # Scale each cell locally, then compare priorities on a common log scale.
        offset = logw.max()
        scaled = np.exp(logw - offset)
        gauss, midpoint = scaled[:, :-1].sum(), scaled[:, -1].sum()
        mass = offset + np.log(gauss) if gauss else logsumexp(logw[:, :-1])
        diff = abs(gauss - midpoint)
        discrepancy = offset + np.log(diff) if diff else -np.inf
        self.mass[i] = mass
        # Opposing faces have the same number of nodes along every dimension.
        contrast = values[:, :-1] @ stencil(self.d)[2]
        self.direction[i] = np.abs(contrast).max(axis=0).argmax()
        heappush(self.by_error, (-discrepancy, i))
        heappush(self.by_mass, (-mass, i))
        heappush(self.by_volume, (-w[:, :-1].sum(), i))

    def first(self, heap):
        while not self.live[heap[0][1]]:
            heappop(heap)
        return heap[0][1]

    def select(self, cuts):
        phase = self.splits % 10
        if phase == 9:
            i = self.first(self.by_volume)
            return i, int(((self.hi[i] - self.lo[i]) / self.span).argmax())
        if 6 <= phase <= 8:
            axis, level = divmod(self.cut_index % (self.d * 3), 3)
            cut = cuts[axis, level]
            self.cut_index += 1
            ok = self.live[: self.cells].copy()
            ok &= self.bottom[: self.cells, axis] < cut
            ok &= self.top[: self.cells, axis] > cut
            idx = np.flatnonzero(ok)
            if len(idx):
                return idx[self.mass[idx].argmax()], axis
        i = self.first(self.by_mass if phase in (4, 5) else self.by_error)
        return i, self.direction[i]

    def advance(self, cuts, quota):
        """Preflight the entire replacement, preserving the next choice if paused."""
        if self.pending is None:
            i, axis = self.select(cuts)
            a, b = self.lo[i], self.hi[i]
            left, right = b.copy(), a.copy()
            mid = (a[axis] + b[axis]) / 2
            if not a[axis] < mid < b[axis]:
                raise ArithmeticError("Bisection at floating-point resolution")
            left[axis] = right[axis] = mid
            children = [(a, left), (right, b)]
            cost = self.n * sum(
                len(slabs(x, y, self.gap, self.layout)) for x, y in children
            )
            self.pending = i, children, cost
        i, children, cost = self.pending
        if self.calls + cost > quota:
            return False
        before = self.calls
        for lo, hi in children:
            self.add(lo, hi, i)
        if not cost or self.calls != before + cost:
            raise ArithmeticError("Incomplete partition")
        self.live[i] = False
        self.splits += 1
        self.pending = None
        return True

    def nodes(self):
        active = self.live[self.owner[: self.used]]
        return (
            self.points[: self.used, :-1][active].reshape(-1, self.d),
            self.logw[: self.used, :-1][active].ravel(),
        )

    def check(self, package, final):
        if final:
            active = np.flatnonzero(self.live[self.owner[: self.used]])
            logw = self.logw[active, :-1].ravel()
            top = np.argsort(-logw, kind="stable")[:16]
            slab, node = np.divmod(top, self.n - 1)
            slab = active[slab]
        else:
            slab, node = np.divmod(np.arange(16), self.n - 1)
        checks = []
        for i, j in zip(slab, node, strict=True):
            value = package(self.points[i, j])
            error = abs(value - self.values[i, j])
            if not np.isfinite(error) or error > 1e-7:
                raise ArithmeticError(f"Package score mismatch {error} at {i}, {j}")
            checks.append([int(i), int(j), float(value), float(error)])
        return checks

    def save(self, path):
        """Save every scored slab, including discarded parents and comparators."""
        n, m = self.cells, self.used
        np.savez(
            path,
            lo=self.lo[:n],
            hi=self.hi[:n],
            parent=self.parents[:n],
            owner=self.owner[:m],
            live=self.live[:n],
            points=self.points[:m],
            scores=self.values[:m],
            logw=self.logw[:m],
        )


def global_cuts(regions):
    """Use every positive floating-point node weight on the same log scale."""
    data = [r.nodes() for r in regions]
    logw = np.concatenate([pair[1] for pair in data])
    weights = np.exp(logw - logw.max())
    keep = weights > 0
    points = np.concatenate([pair[0] for pair in data])[keep]
    return node_quantiles(points, weights[keep])


def refine(regions, report):
    """Visit both regions alternately, yielding three complete partitions."""
    cuts = global_cuts(regions)
    splits = 0
    for level in (25, 50, 100):
        paused = set()
        while len(paused) < len(regions):
            for j, region in enumerate(regions):
                if j in paused:
                    continue
                if not region.advance(cuts, region.cap * level // 100):
                    paused.add(j)
                    continue
                splits += 1
                if splits % 100 == 0:
                    cuts = global_cuts(regions)
                    report()
        yield level


def readout(regions):
    """Summarize live cells only, retaining side as well as marginal masses."""
    lo = np.concatenate([r.lo[r.live] for r in regions])
    hi = np.concatenate([r.hi[r.live] for r in regions])
    cell_logs = [r.mass[r.live] for r in regions]
    log_regions = np.array([logsumexp(v) for v in cell_logs])
    total = logsumexp(log_regions)
    data = [r.nodes() for r in regions]
    points = np.concatenate([pair[0] for pair in data])
    logw = np.concatenate([pair[1] for pair in data])
    if abs(logsumexp(logw) - total) > 1e-10:
        raise ArithmeticError("Inconsistent live mass")
    focal = len(regions) == 2
    result = summary(
        lo,
        hi,
        regions[0].gap,
        np.exp(np.concatenate(cell_logs) - total),
        points,
        np.exp(logw - total),
        focal,
    )
    result.update(
        log_regions=log_regions.tolist(),
        log_mass=float(total),
        lower=float(np.exp(log_regions[0] - total)) if focal else None,
        calls=[r.calls for r in regions],
        leaves=[int(r.live.sum()) for r in regions],
        splits=[r.splits for r in regions],
        cells=[r.cells for r in regions],
    )
    return result

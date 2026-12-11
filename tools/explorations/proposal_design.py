"""Finite-grid M2 proposal designs. Only the evaluation callback can see pair scores."""

import numpy as np
from scipy.special import logsumexp


def inclusion_probabilities(weights, sample_size):
    """First-order probabilities min(1, c * weight) summing to the fixed size."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("every remaining pair needs a finite positive weight")
    if not 1 <= sample_size <= weights.size:
        raise ValueError("sample size must be between one and the population size")
    if sample_size == weights.size:
        return np.ones_like(weights)

    rho = np.ones_like(weights)
    remaining = np.arange(weights.size)
    slots = sample_size
    while True:
        mass = weights[remaining]
        scaled = slots * (mass / mass.sum())
        certain = scaled >= 1
        if not certain.any():
            rho[remaining] = scaled
            return rho
        slots -= np.count_nonzero(certain)
        remaining = remaining[~certain]


def sample_distinct(weights, sample_size, rng):
    """Randomized-order systematic sampling with prescribed inclusion probabilities.

    Collect probability-one items, randomly order the rest, and give each an
    interval of length rho. A unit-spaced lattice with a uniform random offset
    hits a given interval with probability rho, at most once.
    """
    rho = inclusion_probabilities(weights, sample_size)
    certainty_ids = np.flatnonzero(rho == 1)
    count = sample_size - certainty_ids.size
    if count:
        order = rng.permutation(np.flatnonzero(rho < 1))
        edges = np.cumsum(rho[order])
        edges[-1] = count  # close the final interval at the exact integer total
        positions = rng.random() + np.arange(count)
        positions = np.minimum(positions, np.nextafter(float(count), 0.0))
        draws = order[np.searchsorted(edges, positions, side="right")]
        ids = np.concatenate((certainty_ids, draws))
    else:
        ids = certainty_ids
    return ids, rho[ids]


class PairDesign:
    """Uniform unordered-pair target with proposals informed by M1 and a paid pilot.

    pair_i and pair_j list each admissible unordered pair once. A pair's
    one-dimensional ID is its position in these arrays. Every atom must have
    at least one valid partner. M1 likelihoods correspond to equal-mass atoms.
    """

    def __init__(self, log_m1, atom_redshifts, pair_i, pair_j):
        log_m1 = np.asarray(log_m1, dtype=float)
        wave_z = np.asarray(atom_redshifts, dtype=float)
        pair_i, pair_j = np.asarray(pair_i), np.asarray(pair_j)
        if wave_z.ndim != 1 or wave_z.shape != log_m1.shape:
            raise ValueError("supply one redshift and one M1 score per atom")
        if pair_i.ndim != 1 or pair_i.shape != pair_j.shape or pair_i.size == 0:
            raise ValueError("supply a nonempty list of admissible pairs")
        degree = np.bincount(np.concatenate((pair_i, pair_j)), minlength=log_m1.size)
        if degree.size != log_m1.size or np.any(degree == 0):
            raise ValueError("each anchor must have at least one admissible partner")
        weights = np.exp(log_m1 - logsumexp(log_m1))
        self.m1_proposal = (
            weights[pair_i] / degree[pair_i] + weights[pair_j] / degree[pair_j]
        )
        self.size = pair_i.size

        # Split the ordered redshift nodes into four equal-rank bands. Sorting
        # the two band labels gives unordered, nonoverlapping strata.
        nodes, ranks = np.unique(wave_z, return_inverse=True)
        bands = 4 * ranks // nodes.size
        lo = np.minimum(bands[pair_i], bands[pair_j])
        hi = np.maximum(bands[pair_i], bands[pair_j])
        _, self.stratum = np.unique(4 * lo + hi, return_inverse=True)
        self.stratum_sizes = np.bincount(self.stratum)
        self.members = [
            np.flatnonzero(self.stratum == h) for h in range(len(self.stratum_sizes))
        ]

    def _pilot(self, pilot_size, rng):
        """Balanced draws without replacement, respecting each stratum's capacity."""
        if not self.stratum_sizes.size <= pilot_size <= self.size:
            raise ValueError("pilot must cover every nonempty stratum")
        allocation = np.zeros_like(self.stratum_sizes)
        left = pilot_size
        while left:
            available = np.flatnonzero(allocation < self.stratum_sizes)[:left]
            allocation[available] += 1
            left -= available.size
        ids = np.concatenate(
            [
                rng.choice(members, size=count, replace=False)
                for members, count in zip(self.members, allocation, strict=True)
            ]
        )
        inclusion = allocation / self.stratum_sizes
        return ids, inclusion[self.stratum[ids]]

    def _pilot_proposal(self, ids, inclusion, scores):
        """Spread each estimated stratum total uniformly across its valid pairs."""
        corrected = scores - np.log(inclusion)
        strata = self.stratum[ids]
        log_mass = np.array(
            [logsumexp(corrected[strata == h]) for h in range(len(self.members))]
        )
        if np.all(np.isneginf(log_mass)):
            return np.full(self.size, 1 / self.size)
        mass = np.exp(log_mass - logsumexp(log_mass))
        return (mass / self.stratum_sizes)[self.stratum]

    def run(self, method, rng, evaluate, budget=1024, pilot_size=256):
        """Return log Z2, distinct queried IDs, and largest contribution fraction.

        evaluate(ids) returns natural-log pair likelihoods for exactly those
        IDs. All methods use the same uniform pair prior. The adaptive design
        adds the paid pilot's exact contribution once, then estimates only
        the complement with its conditional first-order inclusion weights.
        """
        if not 1 <= budget <= self.size:
            raise ValueError("budget must lie between one and the number of pairs")
        if method == "uniform":
            ids = rng.choice(self.size, size=budget, replace=False)
            terms = np.asarray(evaluate(ids)) - np.log(budget / self.size)
        elif method == "m1":
            proposal = 0.20 / self.size + 0.80 * self.m1_proposal
            ids, rho = sample_distinct(proposal, budget, rng)
            terms = np.asarray(evaluate(ids)) - np.log(rho)
        elif method == "adaptive":
            if pilot_size >= budget:
                raise ValueError("adaptive budget must leave room for a second phase")
            pilot, pilot_rho = self._pilot(pilot_size, rng)
            pilot_scores = np.asarray(evaluate(pilot))
            refined = self._pilot_proposal(pilot, pilot_rho, pilot_scores)
            proposal = 0.20 / self.size + 0.40 * self.m1_proposal + 0.40 * refined
            available = np.ones(self.size, dtype=bool)
            available[pilot] = False
            local_ids, rho = sample_distinct(
                proposal[available], budget - pilot_size, rng
            )
            rest = np.flatnonzero(available)[local_ids]
            ids = np.concatenate((pilot, rest))
            terms = np.concatenate(
                (pilot_scores, np.asarray(evaluate(rest)) - np.log(rho))
            )
        else:
            raise ValueError(f"unknown pair design {method!r}")
        log_total = logsumexp(terms)
        peak = np.exp(terms.max() - log_total) if np.isfinite(log_total) else np.nan
        return log_total - np.log(self.size), ids, peak

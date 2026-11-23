"""Simulated Annealing for lattice protein folding.

Search-space reduction used here:
  1. self-avoiding walk only: colliding proposals are rejected by early exit,
  2. mirror-symmetry reduction (canonical form) when no gene is fixed,
  3. duplicate-state cache (string -> energy),
  4. rooted/oriented chain (residues 0,1 fixed) removes translation + rotation.

Complexity: one iteration = propose O(n) + build O(n) + energy O(n) (hash map)
  -> O(I * n) time for I iterations; O(n + C) memory (C = cache size, capped).
"""
import math
import random

from energy import EnergyParams, build_coords, total_energy
from moves import canonical, propose, random_valid
from metrics import FoldResult, Stats, now
from protein import Constraints

CACHE_MAX = 100_000


def simulated_annealing(seq, params=None, constraints=None, max_iters=200_000,
                        time_limit=None, t0=1.5, t_min=0.1, cycles=1, seed=None, init=None):
    params = params or EnergyParams()
    constraints = constraints or Constraints()
    n = len(seq)
    if n < 3:
        raise ValueError("Sequence must contain at least 3 residues")
    rng = random.Random(seed)
    forbidden = frozenset(constraints.forbidden)
    fixed = dict(constraints.fixed_genes)
    fixed_set = set(fixed)
    free = [i for i in range(n - 2) if i not in fixed_set]
    if not free:
        raise ValueError("All genes are fixed - nothing to optimise")
    use_canonical = not fixed and not forbidden  # mirroring would break fixed genes / forbidden cells

    stats = Stats(algo="SA")
    cache = {}
    start = now()

    def score(genes):
        stats.explored += 1
        if genes in cache:
            stats.cache_hits += 1
            e = cache[genes]
            if e is None:
                stats.invalid += 1
            else:
                stats.valid += 1
            return e
        coords, _ = build_coords(genes, forbidden, True)
        if coords is None:
            stats.invalid += 1
            stats.early_rejected += 1
            e = None
        else:
            stats.valid += 1
            e = total_energy(coords, seq, params)
        if len(cache) >= CACHE_MAX:
            cache.clear()
        cache[genes] = e
        return e

    best = best_e = None
    if init is not None and all(init[i] == g for i, g in fixed.items()):
        best = canonical(init) if use_canonical else init
        best_e = score(best)
        if best_e is None:
            best = None
    if best is None:
        best = random_valid(n, rng, forbidden, fixed)
        best_e = score(best)
    assert best_e is not None, "start structure must be valid"
    stats.history.append((0, 0.0, best_e))
    stats.trace.append((0, best_e, best))

    per_cycle = max(1, max_iters // cycles)
    time_per_cycle = time_limit / cycles if time_limit else None

    for _ in range(cycles):
        cur, cur_e = best, best_e          # re-heat from the best state found so far
        c_start = now()
        T, it = t0, 0
        while it < per_cycle:
            if it & 63 == 0:
                el = now() - c_start
                if time_per_cycle is not None and el >= time_per_cycle:
                    break
                prog = it / per_cycle
                if time_per_cycle is not None:
                    prog = max(prog, el / time_per_cycle)
                T = t0 * (t_min / t0) ** prog
            it += 1
            stats.iterations += 1
            cand = propose(cur, rng, free, fixed_set)
            if use_canonical:
                cand = canonical(cand)
            e = score(cand)
            if e is None:
                continue
            d = e - cur_e
            if d <= 0 or rng.random() < math.exp(-d / T):
                cur, cur_e = cand, e
                stats.accepted += 1
                if cur_e < best_e:
                    best, best_e = cur, cur_e
                    t = now() - start
                    stats.history.append((stats.iterations, t, best_e))
                    stats.trace.append((stats.iterations, best_e, best))
                    stats.iter_to_best, stats.time_to_best_s = stats.iterations, t

    stats.time_s = now() - start
    coords, _ = build_coords(best, forbidden, True)
    return FoldResult(best, coords, best_e, stats)
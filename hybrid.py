"""Hybrid:  Genetic Algorithm  ->  Beam selection  ->  Simulated Annealing.

Stage 1  GA explores globally and produces a population of candidate structures.
Stage 2  Beam selection: from the final population only the B strongest DISTINCT
         candidates are kept (beam width B); the rest are cut (counted as pruned).
Stage 3  Local improvement: SA (low start temperature) refines each of the B candidates;
         the best result is the final structure.
The budget (iterations and/or time) is split: ga_share for the GA, the rest for the SA runs.
"""
import random

from energy import EnergyParams, build_coords
from ga import genetic_algorithm
from metrics import FoldResult, Stats, merge_stats, now
from protein import Constraints
from sa import simulated_annealing


def hybrid(seq, params=None, constraints=None, max_iters=200_000, time_limit=None, seed=None,
           pop_size=60, ga_share=0.35, beam_width=10, sa_t0=0.8, sa_tmin=0.1):
    params = params or EnergyParams()
    constraints = constraints or Constraints()
    rng = random.Random(seed)
    stats = Stats(algo="HYBRID")
    start = now()

    # ---- stage 1: GA ----
    g = genetic_algorithm(seq, params, constraints, pop_size=pop_size,
                          max_iters=max(pop_size, int(max_iters * ga_share)),
                          time_limit=time_limit * ga_share if time_limit else None,
                          seed=rng.randrange(2 ** 31))
    merge_stats(stats, g.stats)
    stats.history = list(g.stats.history)
    stats.time_to_best_s, stats.iter_to_best = g.stats.time_to_best_s, g.stats.iter_to_best
    best, best_e = g.genes, g.energy

    # ---- stage 2: beam selection (strongest distinct candidates) ----
    population = g.extra["population"]
    cands = []
    for e, genes in population:                  # population is sorted and duplicate-free
        if genes not in {c for _, c in cands}:
            cands.append((e, genes))
        if len(cands) == beam_width:
            break
    stats.beam_cut += len(population) - len(cands)

    # ---- stage 3: SA refinement from every candidate ----
    K = len(cands)
    per_iters = max(100, int(max_iters * (1 - ga_share) / K))
    per_time = time_limit * (1 - ga_share) / K if time_limit else None
    for _, genes in cands:
        r = simulated_annealing(seq, params, constraints, max_iters=per_iters,
                                time_limit=per_time, t0=sa_t0, t_min=sa_tmin, cycles=1,
                                seed=rng.randrange(2 ** 31), init=genes)
        off_e, off_t = stats.explored, now() - start
        merge_stats(stats, r.stats)
        if r.energy < best_e:
            best, best_e = r.genes, r.energy
            stats.history.append((off_e + r.stats.iter_to_best, off_t + r.stats.time_to_best_s, best_e))
            stats.time_to_best_s = off_t + r.stats.time_to_best_s
            stats.iter_to_best = off_e + r.stats.iter_to_best

    stats.time_s = now() - start
    coords, _ = build_coords(best, frozenset(constraints.forbidden), True)
    return FoldResult(best, coords, best_e, stats, {"candidates": K})
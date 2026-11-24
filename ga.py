"""Genetic Algorithm for lattice protein folding.

Individual  : move string (F/L/R) of length n-2  (same encoding as SA/Beam).
Fitness     : energy (lower is better); every individual in the population is VALID.
Selection   : tournament (size k).
Crossover   : one-point on the move string (the tail is re-oriented automatically,
              i.e. a pivot of the second parent's tail onto the first parent's head).
Mutation    : pivot / double / swap moves from moves.py.
Repair      : a child with a collision is repaired greedily (colliding moves replaced);
              if the repair fails the child is replaced by a copy of its parent,
              so invalid individuals never enter the population.
Elitism     : the best `elite` individuals survive unchanged.

Search-space reduction: mirror symmetry (canonical form), duplicate-state cache,
duplicate elimination inside the population, early collision rejection.
Complexity: O(G * P * n) time (G generations, P population size), O(P * n) space.
"""
import random

from energy import EnergyParams, build_coords
from evaluator import Evaluator
from metrics import FoldResult, Stats, now
from moves import canonical, propose, random_valid, repair
from protein import Constraints


def genetic_algorithm(seq, params=None, constraints=None, pop_size=100, max_iters=200_000,
                      time_limit=None, crossover_rate=0.8, mutation_rate=0.3, elite=2,
                      tournament=3, seed=None):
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
    use_canon = not fixed and not forbidden
    stats = Stats(algo="GA")
    ev = Evaluator(seq, params, forbidden, stats)
    start = now()
    pop_size = max(4, pop_size)
    elite = min(elite, pop_size - 1)

    def out_of_budget():
        return stats.explored >= max_iters or (time_limit is not None and now() - start >= time_limit)

    # ---- initial population: random self-avoiding structures (duplicates removed) ----
    pop, seen = [], set()
    tries = 0
    while len(pop) < pop_size and tries < pop_size * 20:
        tries += 1
        g = random_valid(n, rng, forbidden, fixed)
        if g in seen:
            continue
        seen.add(g)
        pop.append((ev.score(g), g))
    pop.sort()
    best_e, best = pop[0]
    stats.history.append((stats.explored, now() - start, best_e))

    def pick():
        i = min(rng.randrange(len(pop)) for _ in range(tournament))   # pop is sorted
        return pop[i]

    while not out_of_budget():
        new = list(pop[:elite])
        in_new = {g for _, g in new}
        while len(new) < pop_size and not out_of_budget():
            (e1, p1), (e2, p2) = pick(), pick()
            child = p1
            if n - 2 >= 2 and rng.random() < crossover_rate:
                c = rng.randrange(1, n - 2)
                child = p1[:c] + p2[c:]
            if rng.random() < mutation_rate:
                child = propose(child, rng, free, fixed_set)
            if fixed:
                child = "".join(fixed.get(i, ch) for i, ch in enumerate(child))
            if use_canon:
                child = canonical(child)
            e = ev.score(child)
            if e is None:                       # collision -> try to repair
                r = repair(child, rng, forbidden, fixed)
                if r is None:
                    child, e = p1, e1
                else:
                    child = canonical(r) if use_canon else r
                    e = ev.score(child)
                    if e is None:
                        child, e = p1, e1
            tries = 0
            while child in in_new and tries < 5:   # keep the population diverse
                tries += 1
                cand = propose(child, rng, free, fixed_set)
                cand = canonical(cand) if use_canon else cand
                ce = ev.score(cand)
                if ce is not None:
                    child, e = cand, ce
            new.append((e, child))
            in_new.add(child)
        pop = sorted(new)
        stats.generations += 1
        if pop[0][0] < best_e:
            best_e, best = pop[0]
            t = now() - start
            stats.history.append((stats.explored, t, best_e))
            stats.time_to_best_s, stats.iter_to_best = t, stats.explored

    stats.time_s = now() - start
    stats.iterations = stats.generations
    coords, _ = build_coords(best, forbidden, True)
    return FoldResult(best, coords, best_e, stats, {"population": pop})
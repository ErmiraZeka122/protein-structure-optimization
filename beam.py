"""Beam Search: the chain is built residue by residue; only the B best partial
structures survive each level.

Search-space reduction:
  1. self-avoidance pruning : a placement on an occupied/forbidden cell is dropped at once
     (and with it the whole subtree below it),
  2. beam width B           : at most B partial structures per level (the main reduction),
  3. mirror symmetry        : before the first turn only F/L are allowed (no R),
  4. optional widening      : B is doubled while the time budget allows.

Ranking of partial structures: (energy of the residues placed so far, bounding-box area,
random tie-break).  The energy increment of a new residue is computed in O(1) from a
hash map of occupied cells.

Complexity (per run, n residues, width B):
  time  O(n * (B log B + B * n))   (expansion 3B, selection, dict copy O(n) per survivor)
  space O(B * n)
The full tree has 3^(n-2) leaves; beam search looks at <= 3*B*(n-2) partial structures.
"""
import heapq
import random

from energy import DIRS, build_coords, total_energy
from metrics import FoldResult, Stats, now
from moves import random_valid
from protein import Constraints
from energy import EnergyParams


def _run(seq, table, forbidden, fixed, use_sym, B, rng, stats, deadline):
    n = len(seq)
    # state: (energy, genes, pos, x, y, heading, turned, minx, maxx, miny, maxy)
    beam = [(0.0, "", {(0, 0): 0, (1, 0): 1}, 1, 0, 0, False, 0, 1, 0, 0)]
    for k in range(n - 2):
        if deadline is not None and now() > deadline:
            return None
        r = k + 2
        cands = []
        for st in beam:
            e0, genes, pos, x, y, h, turned, minx, maxx, miny, maxy = st
            moves = fixed[k] if k in fixed else ("FL" if (use_sym and not turned) else "FLR")
            for g in moves:
                nh = (h + 1) & 3 if g == "L" else (h - 1) & 3 if g == "R" else h
                dx, dy = DIRS[nh]
                px, py = x + dx, y + dy
                stats.explored += 1
                if (px, py) in pos or (px, py) in forbidden:
                    stats.invalid += 1
                    stats.early_rejected += 1
                    continue
                stats.valid += 1
                de = 0.0
                for ddx, ddy in DIRS:
                    j = pos.get((px + ddx, py + ddy))
                    if j is not None and j < r - 1:
                        de += table[(seq[r], seq[j])]
                area = ((max(maxx, px) - min(minx, px) + 1) * (max(maxy, py) - min(miny, py) + 1))
                cands.append(((e0 + de, area, rng.random()), st, g, px, py, nh, de))
        if not cands:
            return []
        if len(cands) > B:
            stats.beam_cut += len(cands) - B
            cands = heapq.nsmallest(B, cands, key=lambda c: c[0])
        new = []
        for key, st, g, px, py, nh, de in cands:
            e0, genes, pos, x, y, h, turned, minx, maxx, miny, maxy = st
            npos = dict(pos)
            npos[(px, py)] = r
            new.append((e0 + de, genes + g, npos, px, py, nh, turned or g != "F",
                        min(minx, px), max(maxx, px), min(miny, py), max(maxy, py)))
        beam = new
        stats.generations += 1
    return [s[1] for s in beam]


def beam_search(seq, params=None, constraints=None, beam_width=200, time_limit=None,
                widen=False, seed=None, start_width=8, max_width=1 << 20):
    params = params or EnergyParams()
    constraints = constraints or Constraints()
    n = len(seq)
    if n < 3:
        raise ValueError("Sequence must contain at least 3 residues")
    rng = random.Random(seed)
    forbidden = frozenset(constraints.forbidden)
    fixed = dict(constraints.fixed_genes)
    use_sym = not fixed and not forbidden
    table = params.table()
    stats = Stats(algo="BEAM")
    start = now()
    deadline = start + time_limit if (widen and time_limit) else None

    widths, w = [], (start_width if widen else beam_width)
    while True:
        widths.append(w)
        if not widen or w >= max_width:
            break
        w *= 2

    best, best_e, used_B, last_t = None, None, None, None
    for B in widths:
        if widen and best is not None and deadline is not None:
            if last_t * 2.2 > deadline - now():
                break
        t_run = now()
        out = _run(seq, table, forbidden, fixed, use_sym, B, rng, stats,
                   deadline if best is not None else None)
        if out is None:           # deadline reached inside a run: discard it
            break
        last_t = now() - t_run
        for genes in out:
            coords, _ = build_coords(genes, forbidden, True)
            if coords is None:
                continue
            e = total_energy(coords, seq, params)
            if best_e is None or e < best_e:
                best, best_e, used_B = genes, e, B
                stats.history.append((stats.explored, now() - start, e))
                stats.time_to_best_s, stats.iter_to_best = now() - start, stats.explored

    if best is None:                       # every partial structure got trapped
        best = random_valid(n, rng, forbidden, fixed)
        best_e = total_energy(build_coords(best, forbidden, True)[0], seq, params)
    stats.time_s = now() - start
    stats.iterations = stats.generations
    coords, _ = build_coords(best, forbidden, True)
    return FoldResult(best, coords, best_e, stats, {"beam_width": used_B})
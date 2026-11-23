"""Local-improvement moves on the relative-move encoding.

Every move returns a NEW string (same length). Validity (self-avoidance) is checked
by the caller through build_coords; invalid proposals are counted and rejected.
  pivot  : change one gene -> rotates the whole tail of the chain around residue i+1
  double : change two consecutive genes (corner flips / segment re-routing)
  swap   : swap two different neighbouring genes (kink / crankshaft-like shift)
"""
import random

MOVES = "FLR"
_MIRROR = str.maketrans("LR", "RL")


def canonical(genes: str) -> str:
    """Mirror symmetry reduction: first non-F gene is always L."""
    for g in genes:
        if g == "F":
            continue
        return genes.translate(_MIRROR) if g == "R" else genes
    return genes


def _other(rng, g):
    return rng.choice([c for c in MOVES if c != g])


def propose(genes: str, rng: random.Random, free: list, fixed: set) -> str:
    n = len(genes)
    r = rng.random()
    if n >= 2 and r >= 0.60:
        i = rng.randrange(n - 1)
        if i not in fixed and (i + 1) not in fixed:
            if r < 0.85:  # double mutation
                a, b = genes[i], genes[i + 1]
                while True:
                    na, nb = rng.choice(MOVES), rng.choice(MOVES)
                    if (na, nb) != (a, b):
                        break
                return genes[:i] + na + nb + genes[i + 2:]
            if genes[i] != genes[i + 1]:  # swap
                return genes[:i] + genes[i + 1] + genes[i] + genes[i + 2:]
    i = rng.choice(free)  # pivot (default / fallback)
    return genes[:i] + _other(rng, genes[i]) + genes[i + 1:]


def random_valid(n, rng, forbidden=frozenset(), fixed=None, max_tries=2000):
    """Random self-avoiding structure grown residue by residue (restart if stuck)."""
    from energy import DIRS
    fixed = fixed or {}
    for _ in range(max_tries):
        occ = {(0, 0), (1, 0)}
        x, y, h = 1, 0, 0
        genes = []
        ok = True
        for k in range(n - 2):
            opts = [fixed[k]] if k in fixed else rng.sample(MOVES, 3)
            for g in opts:
                nh = (h + 1) & 3 if g == "L" else (h - 1) & 3 if g == "R" else h
                dx, dy = DIRS[nh]
                p = (x + dx, y + dy)
                if p not in occ and p not in forbidden:
                    genes.append(g)
                    occ.add(p)
                    x, y, h = p[0], p[1], nh
                    break
            else:
                ok = False
                break
        if ok:
            s = "".join(genes)
            return s if (fixed or forbidden) else canonical(s)
    raise ValueError("Could not build a valid start structure (constraints too tight?)")


def repair(genes, rng, forbidden=frozenset(), fixed=None):
    """Greedy repair of an invalid structure: walk along the chain and, where a move
    would collide, replace it by another move that does not.  Returns the repaired
    string, or None if the walk gets trapped."""
    from energy import DIRS
    fixed = fixed or {}
    occ = {(0, 0), (1, 0)}
    x, y, h = 1, 0, 0
    out = []
    for k, g in enumerate(genes):
        opts = [fixed[k]] if k in fixed else [g] + rng.sample([c for c in MOVES if c != g], 2)
        for c in opts:
            nh = (h + 1) & 3 if c == "L" else (h - 1) & 3 if c == "R" else h
            dx, dy = DIRS[nh]
            p = (x + dx, y + dy)
            if p not in occ and p not in forbidden:
                out.append(c)
                occ.add(p)
                x, y, h = p[0], p[1], nh
                break
        else:
            return None
    return "".join(out)
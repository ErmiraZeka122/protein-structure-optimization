"""Geometry + energy function.

E(S) = E_interaction + E_collision + E_structure
  E_interaction : sum of eps(type_i, type_j) over topological contacts, i.e.
                  residues adjacent on the lattice but not adjacent in the chain
                  (|i-j| > 1).  Default HH = -1, HP = PP = 0.
  E_collision   : collision_penalty * (number of residues placed on an occupied or
                  forbidden cell).  Valid structures always have E_collision = 0.
  E_structure   : compact_weight * Rg^2 (squared radius of gyration) - an optional
                  compactness term (weight 0 by default = pure HP model).
"""
from dataclasses import dataclass

DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))  # heading 0..3, left turn = +1


@dataclass
class EnergyParams:
    eps_hh: float = -1.0
    eps_hp: float = 0.0
    eps_pp: float = 0.0
    collision_penalty: float = 10.0
    compact_weight: float = 0.0
    matrix: dict = None   # matricë 20x20 {(a,b): energji}; nëse është None -> modeli HP

    def table(self):
        if self.matrix is not None:
            return self.matrix
        return {("H", "H"): self.eps_hh, ("H", "P"): self.eps_hp,
                ("P", "H"): self.eps_hp, ("P", "P"): self.eps_pp}


def build_coords(genes, forbidden=frozenset(), stop_on_collision=True):
    """Turn a move string into lattice coordinates.

    Returns (coords, collisions). With stop_on_collision=True the build is aborted
    at the first overlap and (None, 1) is returned - this early exit is the
    cheapest form of pruning for invalid structures.
    """
    coords = [(0, 0), (1, 0)]
    occupied = {(0, 0), (1, 0)}
    x, y, h = 1, 0, 0
    collisions = 0
    for g in genes:
        if g == "L":
            h = (h + 1) & 3
        elif g == "R":
            h = (h - 1) & 3
        dx, dy = DIRS[h]
        x += dx
        y += dy
        p = (x, y)
        if p in occupied or p in forbidden:
            collisions += 1
            if stop_on_collision:
                return None, collisions
        occupied.add(p)
        coords.append(p)
    return coords, collisions


def interaction_energy(coords, seq, table):
    pos = {c: i for i, c in enumerate(coords)}
    e = 0.0
    contacts = 0
    for i, (x, y) in enumerate(coords):
        a = seq[i]
        for dx, dy in DIRS:
            j = pos.get((x + dx, y + dy))
            if j is not None and j > i + 1:
                v = table[(a, seq[j])]
                e += v
                if v < 0:
                    contacts += 1
    return e, contacts


def structure_energy(coords, weight):
    if weight == 0.0:
        return 0.0
    n = len(coords)
    cx = sum(c[0] for c in coords) / n
    cy = sum(c[1] for c in coords) / n
    rg2 = sum((c[0] - cx) ** 2 + (c[1] - cy) ** 2 for c in coords) / n
    return weight * rg2


def total_energy(coords, seq, params):
    """Energy of a VALID structure (no collisions)."""
    e_int, _ = interaction_energy(coords, seq, params.table())
    return e_int + structure_energy(coords, params.compact_weight)


def evaluate(genes, seq, params, forbidden=frozenset()):
    """Full evaluation that also handles invalid structures (penalised).

    Returns (valid, energy, collisions, coords).  Needed by population-based
    methods (GA) that may want to rank invalid individuals.
    """
    coords, col = build_coords(genes, forbidden, stop_on_collision=False)
    if col == 0:
        return True, total_energy(coords, seq, params), 0, coords
    return False, params.collision_penalty * col, col, coords


def contact_summary(coords, seq, table):
    """Kthen (kontakte tërheqëse, kontakte zmbrapsëse, gjithsej) mes mbetjeve
    fqinje në rrjetë por jo në zinxhir."""
    pos = {c: i for i, c in enumerate(coords)}
    att = rep = tot = 0
    for i, (x, y) in enumerate(coords):
        for dx, dy in DIRS:
            j = pos.get((x + dx, y + dy))
            if j is not None and j > i + 1:
                v = table[(seq[i], seq[j])]
                tot += 1
                att += v < 0
                rep += v > 0
    return att, rep, tot
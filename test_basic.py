"""Run with:  python test_basic.py"""
from benchmarks import BENCHMARKS
from energy import EnergyParams, build_coords, evaluate, total_energy
from moves import canonical
from protein import prepare_sequence, to_hp
from matrices import build_aa_matrix, hydrophobic_letters
from sa import simulated_annealing

P = EnergyParams()

# 2x2 square: one H-H contact between residue 0 and 3
coords, col = build_coords("LL")
assert coords == [(0, 0), (1, 0), (1, 1), (0, 1)] and col == 0
assert total_energy(coords, "HHHH", P) == -1

# collision detected: LLL returns to (0,0)
assert build_coords("LLL")[0] is None
valid, e, col, _ = evaluate("LLL", "HHHHH", P)
assert not valid and col == 1 and e == P.collision_penalty

# forbidden cell counts as a collision
assert build_coords("L", forbidden=frozenset({(1, 1)}))[0] is None

# mirror symmetry: mirrored structures have the same energy
assert canonical("FRRL") == "FLLR"
for g in ("LFLRRL", "LLRFRR"):
    m = g.translate(str.maketrans("LR", "RL"))
    c1, c2 = build_coords(g)[0], build_coords(m)[0]
    assert (c1 is None) == (c2 is None)
    if c1:
        sq = "H" * len(c1)
        assert total_energy(c1, sq, P) == total_energy(c2, sq, P)

# conversion
assert to_hp("HPHP") == "HPHP"
assert len(to_hp("ACDEFGHIKLMNPQRSTVWY")) == 20

# benchmark lengths
for k, n in zip(sorted(BENCHMARKS), (20, 24, 25, 36, 48, 50, 60, 64)):
    assert len(BENCHMARKS[k][0]) == n, (k, len(BENCHMARKS[k][0]))

# SA never returns an invalid structure and reproduces with the same seed
r1 = simulated_annealing(BENCHMARKS["S1"][0], max_iters=20000, seed=1)
r2 = simulated_annealing(BENCHMARKS["S1"][0], max_iters=20000, seed=1)
assert r1.genes == r2.genes and r1.energy == r2.energy
assert build_coords(r1.genes)[0] is not None
assert r1.stats.valid + r1.stats.invalid == r1.stats.explored
# ---- matrica 20x20 ----
M = build_aa_matrix()
assert all(M[(a, b)] == M[(b, a)] for a in "ACDEFGHIKLMNPQRSTVWY" for b in "ACDEFGHIKLMNPQRSTVWY")
assert M[("I", "I")] == -1.0                  # hidrofobik maksimal
assert M[("K", "D")] == -0.5                  # ngarkesa te kundërta -> tërheqje
assert M[("K", "R")] == 0.5 and M[("D", "E")] == 0.5   # te njëjta -> zmbrapsje
assert M[("S", "T")] == 0.0                   # polar-polar neutral
PA = EnergyParams(matrix=M)
c, _ = build_coords("LL")                     # katror 2x2: kontakt mes mbetjes 0 dhe 3
assert total_energy(c, "KAAD", PA) == -0.5
assert total_energy(c, "KAAR", PA) == 0.5

# zgjedhja e modelit
assert prepare_sequence("HPHP") == ("HPHP", "hp")
assert prepare_sequence("ACDEFGHIKLMNPQRSTVWY")[1] == "aa"
assert prepare_sequence("ACDEFGHIKLMNPQRSTVWY", "hp")[1] == "hp"
assert prepare_sequence("HPHP", "aa") == ("HPHP", "aa")

# SA me matricën e plotë jep strukturë të vlefshme
ra = simulated_annealing("ACDEFGHIKLMNPQRSTVWY", EnergyParams(matrix=M), max_iters=20000, seed=1)
assert build_coords(ra.genes)[0] is not None and ra.energy <= 0
# kufizimet: qelizat e ndaluara dhe gjenet e fiksuar respektohen
from protein import Constraints
rf = simulated_annealing(BENCHMARKS["S1"][0], constraints=Constraints({}, frozenset({(2, 1), (3, 1)})),
                         max_iters=20000, seed=1)
assert not ({(2, 1), (3, 1)} & set(rf.coords))
rx = simulated_annealing(BENCHMARKS["S1"][0], constraints=Constraints({3: "L", 4: "F"}), max_iters=20000, seed=1)
assert rx.genes[3] == "L" and rx.genes[4] == "F"
# ---- Dita 2: Beam, GA, Hybrid ----
from beam import beam_search
from ga import genetic_algorithm
from hybrid import hybrid
S1 = BENCHMARKS["S1"][0]
ALG = {
    "beam": lambda s, **k: beam_search(s, beam_width=60, **k),
    "ga": lambda s, **k: genetic_algorithm(s, pop_size=40, max_iters=8000, **k),
    "hybrid": lambda s, **k: hybrid(s, max_iters=8000, pop_size=30, **k),
}
for name, f in ALG.items():
    r = f("HHHH", seed=1)                                   # katror 2x2 -> -1
    assert r.energy == -1.0, (name, r.energy)
    r = f(S1, seed=3)
    assert build_coords(r.genes)[0] is not None, name       # strukturë e vlefshme
    assert r.stats.valid + r.stats.invalid == r.stats.explored, name
    assert r.energy == total_energy(build_coords(r.genes)[0], S1, P), name
    assert f(S1, seed=3).genes == r.genes, name             # riprodhueshmëri me seed
    rf = f(S1, seed=2, constraints=Constraints({}, frozenset({(2, 1), (3, 1)})))
    assert not ({(2, 1), (3, 1)} & set(rf.coords)), name    # qelizat e ndaluara
    rx = f(S1, seed=2, constraints=Constraints({3: "L", 4: "F"}))
    assert rx.genes[3] == "L" and rx.genes[4] == "F", name  # gjenet e fiksuar
    ra = f("ACDEFGHIKLMNPQRSTVWY", seed=1, params=PA)       # matrica 20x20
    assert build_coords(ra.genes)[0] is not None and ra.energy <= 0, name
print("All tests passed.")
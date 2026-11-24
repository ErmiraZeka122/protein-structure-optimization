"""Command-line entry point.

Examples:
  python main.py --benchmark S1 --time 5                      (Simulated Annealing)
  python main.py --benchmark S4 --algo beam --beam-width 500
  python main.py --benchmark S4 --algo ga --time 10
  python main.py --benchmark S4 --algo hybrid --time 10
  python main.py --benchmark S4 --algo all --time 10          (compare all algorithms)
  python main.py --seq ACDEFGHIKLMNPQRSTVWY --algo all --time 10 --plot out.png
  python main.py --seq HPHPPHHPHPPHPHHPPHPH --fixed 3:L,4:F --forbidden "2,1;3,1"
  python main.py --seq ACDEFGHIKLMNPQRSTVWY --model hp        (HP reduction)
  python main.py --seq ACDEFGHIKLMNPQRSTVWY --matrix my.csv   (own 20x20 matrix)
"""
import argparse
import sys

from beam import beam_search
from benchmarks import BENCHMARKS
from energy import EnergyParams, contact_summary
from ga import genetic_algorithm
from hybrid import hybrid
from matrices import build_aa_matrix, hydrophobic_letters, load_matrix_csv
from metrics import measured
from protein import Constraints, prepare_sequence
from sa import simulated_annealing
from visualize import ascii_render, plot

NAMES = {"sa": "SA", "beam": "BEAM", "ga": "GA", "hybrid": "HYBRID"}


def parse_args():
    p = argparse.ArgumentParser(description="Lattice protein folding (2D)")
    p.add_argument("--seq", help="amino-acid or H/P sequence")
    p.add_argument("--benchmark", choices=sorted(BENCHMARKS), help="use a standard HP benchmark")
    p.add_argument("--model", choices=["auto", "hp", "aa"], default="auto",
                   help="hp = H/P; aa = 20 aminoacids with a 20x20 matrix; auto = decide")
    p.add_argument("--matrix", help="CSV with the 20x20 energy matrix (model aa)")
    p.add_argument("--hyd-weight", type=float, default=1.0)
    p.add_argument("--charge-weight", type=float, default=0.5)
    p.add_argument("--length", type=int, help="protein length (truncates the sequence)")
    p.add_argument("--algo", choices=sorted(NAMES) + ["all"], default="sa")
    p.add_argument("--time", type=float, default=None, help="time budget in seconds")
    p.add_argument("--iters", type=int, default=None,
                   help="iteration/evaluation budget (default 200000; unlimited with --algo all)")
    p.add_argument("--seed", type=int, default=None)
    # SA
    p.add_argument("--cycles", type=int, default=1, help="SA re-heating cycles")
    p.add_argument("--t0", type=float, default=1.5)
    p.add_argument("--tmin", type=float, default=0.1)
    # Beam
    p.add_argument("--beam-width", type=int, default=200)
    p.add_argument("--beam-widen", action="store_true",
                   help="double the beam width until the time budget is used")
    # GA / hybrid
    p.add_argument("--pop-size", type=int, default=100)
    # energy
    p.add_argument("--eps-hh", type=float, default=-1.0)
    p.add_argument("--eps-hp", type=float, default=0.0)
    p.add_argument("--eps-pp", type=float, default=0.0)
    p.add_argument("--collision", type=float, default=10.0, help="collision penalty")
    p.add_argument("--compact", type=float, default=0.0, help="compactness weight (E_structure)")
    # constraints / output
    p.add_argument("--fixed", default="", help="fixed moves, e.g. 3:L,4:F (gene index:move)")
    p.add_argument("--forbidden", default="", help="forbidden cells, e.g. '2,1;3,1'")
    p.add_argument("--plot", help="save a PNG of the (best) structure")
    p.add_argument("--no-memory", action="store_true", help="skip tracemalloc (faster)")
    return p.parse_args()


def parse_constraints(a):
    fixed = {}
    if a.fixed:
        for item in a.fixed.split(","):
            k, v = item.split(":")
            if v.upper() not in ("F", "L", "R"):
                sys.exit(f"Invalid fixed move: {item}")
            fixed[int(k)] = v.upper()
    forb = set()
    if a.forbidden:
        for item in a.forbidden.split(";"):
            x, y = item.split(",")
            forb.add((int(x), int(y)))
    if (0, 0) in forb or (1, 0) in forb:
        sys.exit("Cells (0,0) and (1,0) hold the first two residues and cannot be forbidden")
    return Constraints(fixed, frozenset(forb))


def run_one(name, seq, params, cons, a, time_limit, iters, memory, compare):
    if name == "sa":
        fn, kw = simulated_annealing, dict(max_iters=iters, time_limit=time_limit, t0=a.t0,
                                           t_min=a.tmin, cycles=a.cycles, seed=a.seed)
    elif name == "beam":
        fn, kw = beam_search, dict(beam_width=a.beam_width, time_limit=time_limit,
                                   widen=a.beam_widen or (compare and time_limit is not None),
                                   seed=a.seed)
    elif name == "ga":
        fn, kw = genetic_algorithm, dict(pop_size=a.pop_size, max_iters=iters,
                                         time_limit=time_limit, seed=a.seed)
    else:
        fn, kw = hybrid, dict(max_iters=iters, time_limit=time_limit, seed=a.seed,
                              pop_size=max(20, a.pop_size // 2))
    return measured(fn, seq, params, cons, memory=memory, **kw)


def search_space_line(n, s):
    total = 3 ** (n - 2)
    examined = s.explored - s.cache_hits
    pct = 100.0 * examined / total
    return (f"3^{n - 2} = {total:,} encodings; {examined:,} fully evaluated "
            f"({pct:.2e}% examined, {100 - pct:.6f}% of the space eliminated)")


def report_single(name, res, a, seq, raw, model, table, best_known, memory):
    s = res.stats
    n = len(seq)
    print(f"Input sequence : {raw}")
    print(f"Model          : {'HP (H/P)' if model == 'hp' else '20 aminoacide, matricë 20x20'}")
    print(f"Sequence used  : {seq}   (length {n})")
    print(f"Algorithm      : {NAMES[name]}" +
          (f"   (beam width {res.extra['beam_width']})" if name == "beam" else ""))
    print(f"Moves (L/R/F)  : {res.genes}")
    print(f"Coordinates    : {res.coords}")
    print(f"Final energy   : {round(res.energy, 4)}" +
          (f"   (best known: {best_known})" if best_known is not None else ""))
    att, rep, tot = contact_summary(res.coords, seq, table)
    print(f"Contacts       : {tot} total ({att} attractive, {rep} repulsive)")
    print(f"Explored       : {s.explored}  (valid {s.valid}, invalid {s.invalid})")
    print(f"Pruned/cached  : {s.pruned} ({100 * s.pruned_ratio:.1f}% of candidates avoided "
          f"further evaluation: {s.early_rejected} collisions, {s.cache_hits} duplicates, "
          f"{s.beam_cut} cut by beam)")
    print(f"Search space   : {search_space_line(n, s)}")
    print(f"Time           : {s.time_s:.3f} s   (best found at {s.time_to_best_s:.3f} s)")
    print("Peak memory    : " + (f"{s.peak_mem_kb:.1f} KiB" if memory else "n/a"))


def report_compare(results, memory):
    print("\nCOMPARISON (same time budget)\n")
    head = f"{'Algorithm':<9}{'Energy':>9}{'Explored':>11}{'Valid':>10}{'Invalid':>10}" \
           f"{'Pruned%':>9}{'Time(s)':>9}{'ToBest(s)':>10}{'Mem(KiB)':>10}"
    print(head)
    print("-" * len(head))
    for name, res in results:
        s = res.stats
        mem = f"{s.peak_mem_kb:.0f}" if memory else "n/a"
        print(f"{NAMES[name]:<9}{res.energy:>9.3f}{s.explored:>11}{s.valid:>10}{s.invalid:>10}"
              f"{100 * s.pruned_ratio:>9.1f}{s.time_s:>9.2f}{s.time_to_best_s:>10.2f}{mem:>10}")


def main():
    a = parse_args()
    best_known = None
    if a.benchmark:
        raw, best_known = BENCHMARKS[a.benchmark]
    elif a.seq:
        raw = a.seq
    else:
        sys.exit("Provide --seq or --benchmark")
    if a.length:
        if a.length > len(raw):
            sys.exit(f"--length {a.length} is longer than the sequence ({len(raw)})")
        raw = raw[:a.length]
    try:
        seq, model = prepare_sequence(raw, a.model)
    except ValueError as err:
        sys.exit(f"Gabim në sekuencë: {err}")
    n = len(seq)
    cons = parse_constraints(a)
    bad = [i for i in cons.fixed_genes if not 0 <= i < n - 2]
    if bad:
        sys.exit(f"Fixed gene indices out of range 0..{n - 3}: {bad}")
    matrix = None
    if model == "aa":
        matrix = load_matrix_csv(a.matrix) if a.matrix else build_aa_matrix(a.hyd_weight, a.charge_weight)
    params = EnergyParams(a.eps_hh, a.eps_hp, a.eps_pp, a.collision, a.compact, matrix)
    table = params.table()
    dark = frozenset("H") if model == "hp" else hydrophobic_letters()
    memory = not a.no_memory

    if a.algo == "all":
        time_limit = a.time if a.time else 5.0
        iters = a.iters if a.iters else 10 ** 9
        results = []
        for name in ("sa", "beam", "ga", "hybrid"):
            print(f"running {NAMES[name]} ...", flush=True)
            results.append((name, run_one(name, seq, params, cons, a, time_limit, iters, memory, True)))
        print(f"\nInput: {raw}   model {model.upper()}   length {n}   budget {time_limit}s each"
              + (f"   best known {best_known}" if best_known is not None else ""))
        report_compare(results, memory)
        name, res = min(results, key=lambda t: (t[1].energy, t[1].stats.time_to_best_s))
        print(f"\nBest structure: {NAMES[name]}  (E = {round(res.energy, 4)})")
        print(f"Moves: {res.genes}\n")
        print(ascii_render(res.coords, seq))
    else:
        iters = a.iters if a.iters else 200_000
        res = run_one(a.algo, seq, params, cons, a, a.time, iters, memory, False)
        report_single(a.algo, res, a, seq, raw, model, table, best_known, memory)
        print("\nStructure (first residue in lowercase):\n")
        print(ascii_render(res.coords, seq))
        name = a.algo
    if a.plot and plot(res.coords, seq, a.plot, f"{NAMES[name]}  E={round(res.energy, 4)}", table, dark):
        print(f"\nImage saved to {a.plot}")


if __name__ == "__main__":
    main()
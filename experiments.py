"""Eksperimentet: ekzekuton SA, BEAM, GA, HYBRID mbi disa sekuenca me shumë seed-e,
ruan rezultatet në CSV dhe gjeneron grafikët + tabelat.

  python experiments.py                       # gjithçka (rreth 20-25 min me --time 5)
  python experiments.py --quick               # provë e shpejtë (2-3 min)
  python experiments.py --time 5 --seeds 5
  python experiments.py --plot-only           # vetëm grafikët, nga rezultatet e ruajtura
Rezultatet shkruhen në folderin results/ . Nëse ndërpritet, përsëri e ekzekutuar vazhdon
nga ku e la (kalon ekzekutimet e kryera). Gjatë ekzekutimit mos përdor kompjuterin për gjëra
të rënda, që të mos ndikohen kohët.
"""
import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

from beam import beam_search
from benchmarks import BENCHMARKS
from energy import EnergyParams
from ga import genetic_algorithm
from hybrid import hybrid
from matrices import build_aa_matrix
from metrics import measured
from sa import simulated_annealing

ALGOS = ["SA", "BEAM", "GA", "HYBRID"]
FIELDS = ["seq", "n", "model", "algo", "seed", "kind", "energy", "explored", "valid", "invalid",
          "pruned_pct", "time_s", "time_to_best_s", "peak_mem_kb", "best_known"]
AA_LETTERS = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_SEQS = "S1,S2,S3,S4,S5,S6,S7,S8,P20,R30,R40,R50"


def build_sequences():
    seqs = {k: dict(seq=s, best=bk, model="hp") for k, (s, bk) in BENCHMARKS.items()}
    seqs["P20"] = dict(seq="ACDEFGHIKLMNPQRSTVWY", best=None, model="aa")   # sekuenca e detyrës
    rng = random.Random(12345)                                              # sekuenca të rastësishme (fikse)
    for L in (30, 40, 50):
        seqs[f"R{L}"] = dict(seq="".join(rng.choice(AA_LETTERS) for _ in range(L)), best=None, model="aa")
    return seqs


def run(algo, seq, params, T, seed, memory):
    if algo == "SA":
        fn, kw = simulated_annealing, dict(max_iters=10 ** 9, time_limit=T, seed=seed)
    elif algo == "BEAM":
        fn, kw = beam_search, dict(time_limit=T, widen=True, seed=seed)
    elif algo == "GA":
        fn, kw = genetic_algorithm, dict(pop_size=100, max_iters=10 ** 9, time_limit=T, seed=seed)
    else:
        fn, kw = hybrid, dict(max_iters=10 ** 9, time_limit=T, seed=seed, pop_size=50)
    return measured(fn, seq, params, None, memory=memory, **kw)


def load_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_all(a):
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.out, "meta.json")
    runs_exist = os.path.exists(os.path.join(a.out, "runs.csv"))
    if os.path.exists(meta_path):
        old = json.load(open(meta_path))["time"]
        if old != a.time:
            sys.exit(f"Folderi '{a.out}' përmban rezultate me --time {old}, por tani kërkove --time {a.time}. "
                     f"Nuk lejohet përzierja. Fshije folderin '{a.out}' ose përdor --out tjetër.")
    elif runs_exist:
        sys.exit(f"Folderi '{a.out}' përmban rezultate nga një ekzekutim i mëparshëm (pa kufi të regjistruar "
                 f"kohe). Fshije folderin '{a.out}' dhe ekzekuto përsëri, që rezultatet të mos përzihen.")
    json.dump({"time": a.time}, open(meta_path, "w"))
    runs_path, hist_path = os.path.join(a.out, "runs.csv"), os.path.join(a.out, "histories.jsonl")
    seqs = build_sequences()
    names = [s.strip() for s in a.seqs.split(",")]
    done = {(r["seq"], r["algo"], int(r["seed"]), r["kind"]) for r in load_rows(runs_path)}
    new_file = not os.path.exists(runs_path)
    f = open(runs_path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    hf = open(hist_path, "a")
    jobs = [(s, seed, algo, "time") for s in names for seed in range(a.seeds) for algo in ALGOS]
    jobs += [(s, 0, algo, "memory") for s in names for algo in ALGOS]
    todo = [j for j in jobs if (j[0], j[2], j[1], j[3]) not in done]
    print(f"{len(todo)} ekzekutime për t'u bërë (kufi {a.time}s secili), rreth "
          f"{len(todo) * a.time / 60:.0f} min maksimumi\n", flush=True)
    t_start = time.time()
    for i, (s, seed, algo, kind) in enumerate(todo, 1):
        info = seqs[s]
        params = EnergyParams(matrix=build_aa_matrix() if info["model"] == "aa" else None)
        res = run(algo, info["seq"], params, a.time, seed, memory=(kind == "memory"))
        st = res.stats
        w.writerow(dict(seq=s, n=len(info["seq"]), model=info["model"], algo=algo, seed=seed, kind=kind,
                        energy=round(res.energy, 4), explored=st.explored, valid=st.valid,
                        invalid=st.invalid, pruned_pct=round(100 * st.pruned_ratio, 2),
                        time_s=round(st.time_s, 3), time_to_best_s=round(st.time_to_best_s, 3),
                        peak_mem_kb=round(st.peak_mem_kb, 1), best_known=info["best"] if info["best"] is not None else ""))
        f.flush()
        if kind == "time":
            hf.write(json.dumps(dict(seq=s, algo=algo, seed=seed, history=st.history)) + "\n")
            hf.flush()
        el = time.time() - t_start
        print(f"[{i}/{len(todo)}] {s:<4} {algo:<7} seed {seed} {kind:<6} E={res.energy:8.3f}   "
              f"({el / 60:.1f} min kaluan, ~{el / i * (len(todo) - i) / 60:.1f} min mbeten)", flush=True)
    f.close()
    hf.close()


# ------------------------------------------------------------------ përmbledhja + grafikët
def summarize(out):
    rows = load_rows(os.path.join(out, "runs.csv"))
    seqs = build_sequences()
    order = {s: k for k, s in enumerate(seqs)}
    ref = {}
    for r in rows:                                       # energjia referuese për çdo sekuencë
        s = r["seq"]
        e = float(r["energy"])
        ref[s] = min(ref.get(s, 0.0), e)
    for s, info in seqs.items():
        if info["best"] is not None:
            ref[s] = info["best"]
    summ = []
    for s in sorted({r["seq"] for r in rows}, key=lambda x: order[x]):
        for algo in ALGOS:
            tr = [r for r in rows if r["seq"] == s and r["algo"] == algo and r["kind"] == "time"]
            mr = [r for r in rows if r["seq"] == s and r["algo"] == algo and r["kind"] == "memory"]
            if not tr:
                continue
            E = [float(r["energy"]) for r in tr]
            g = lambda k: statistics.mean(float(r[k]) for r in tr)
            gap = 100 * (statistics.mean(E) - ref[s]) / abs(ref[s]) if ref[s] else 0.0
            summ.append(dict(seq=s, n=int(tr[0]["n"]), model=tr[0]["model"], algo=algo, runs=len(E),
                             best=min(E), mean=statistics.mean(E),
                             std=statistics.pstdev(E) if len(E) > 1 else 0.0, ref=ref[s], gap_pct=gap,
                             explored=g("explored"), pruned_pct=g("pruned_pct"), time_s=g("time_s"),
                             to_best=g("time_to_best_s"),
                             mem_kb=float(mr[0]["peak_mem_kb"]) if mr else float("nan")))
    return summ


def write_summary(summ, out):
    cols = ["seq", "n", "algo", "runs", "ref", "best", "mean", "std", "gap_pct", "explored",
            "pruned_pct", "time_s", "to_best", "mem_kb"]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in summ:
            w.writerow([round(r[c], 3) if isinstance(r[c], float) else r[c] for c in cols])
    hdr = ["Seq", "n", "Algo", "Ref", "Best", "Mean ± std", "Gap %", "Explored", "Pruned %", "T-best (s)", "Mem (KiB)"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in summ:
        lines.append(f"| {r['seq']} | {r['n']} | {r['algo']} | {r['ref']:.1f} | {r['best']:.1f} | "
                     f"{r['mean']:.2f} ± {r['std']:.2f} | {r['gap_pct']:.1f} | {r['explored']:.0f} | "
                     f"{r['pruned_pct']:.1f} | {r['to_best']:.2f} | {r['mem_kb']:.0f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def make_plots(summ, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    spec = [("mean", "Energjia mesatare (sa më e ulët, aq më mirë)", "energy", False, True),
            ("gap_pct", "Largësia nga referenca (%)", "gap", False, False),
            ("to_best", "Koha deri te zgjidhja më e mirë (s)", "time_to_best", False, False),
            ("mem_kb", "Memoria maksimale (KiB)", "memory", False, False),
            ("explored", "Konfigurime të eksploruara", "explored", True, False),
            ("pruned_pct", "Kandidatë të shmangur / të prerë (%)", "pruned", False, False)]
    for model, label in (("hp", "Benchmark HP (S1-S8)"), ("aa", "Aminoacide (matricë 20x20)")):
        sub = [r for r in summ if r["model"] == model]
        if not sub:
            continue
        for key, ylabel, fname, logy, err in spec:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            for algo in ALGOS:
                pts = sorted((r["n"], r[key], r["std"]) for r in sub if r["algo"] == algo)
                if not pts:
                    continue
                x, y, e = zip(*pts)
                if err:
                    ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=algo)
                else:
                    ax.plot(x, y, marker="o", label=algo)
            ax.set_xlabel("Gjatësia e proteinës n")
            ax.set_ylabel(ylabel)
            ax.set_title(label)
            if logy:
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"{model}_{fname}.png"), dpi=150)
            plt.close(fig)
    # konvergjenca: energjia më e mirë deri tani kundrejt kohës (mesatare mbi seed-e)
    hp = os.path.join(out, "histories.jsonl")
    if os.path.exists(hp):
        H = [json.loads(l) for l in open(hp)]
        T = max((h["history"][-1][1] for h in H if h["history"]), default=1.0)
        grid = np.linspace(0.0, T * 1.02, 120)
        for s in sorted({h["seq"] for h in H}):
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            for algo in ALGOS:
                curves = []
                for h in H:
                    if h["seq"] != s or h["algo"] != algo or not h["history"]:
                        continue
                    t = np.array([p[1] for p in h["history"]])
                    e = np.array([p[2] for p in h["history"]])
                    idx = np.searchsorted(t, grid, side="right") - 1
                    c = np.where(idx >= 0, e[np.clip(idx, 0, None)], np.nan)
                    curves.append(c)
                if curves:
                    ax.plot(grid, np.nanmean(np.array(curves), axis=0), label=algo)
            ax.set_xlabel("Koha (s)")
            ax.set_ylabel("Energjia më e mirë deri tani (mesatare)")
            ax.set_title(f"Konvergjenca - {s}")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"convergence_{s}.png"), dpi=150)
            plt.close(fig)
    print(f"\nGrafikët dhe tabelat janë te folderi {out}/")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--time", type=float, default=5.0, help="kohë për çdo ekzekutim (s)")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seqs", default=DEFAULT_SEQS)
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true", help="provë e shpejtë: 2 s, 3 seed-e, 5 sekuenca")
    p.add_argument("--plot-only", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.time, a.seeds, a.seqs = 2.0, 3, "S1,S3,S4,P20,R30"
        if a.out == "results":
            a.out = "results_quick"      # provat e shpejta ruhen veçmas, nuk përzihen me të plotat
    if not a.plot_only:
        run_all(a)
    summ = summarize(a.out)
    write_summary(summ, a.out)
    make_plots(summ, a.out)


if __name__ == "__main__":
    main()
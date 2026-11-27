"""Kompleksiteti teorik kundrejt atij të matur.

Mat kohën e një njësie pune kur rritet gjatësia n:
  SA   : kohë për iteracion         teori: O(n)
  BEAM : kohë për një ekzekutim     teori: O(B * n^2)   (B fiks)
  GA   : kohë për brezni            teori: O(P * n)     (P fiks)
Për secilin del eksponenti i matur (pjerrësia në grafikun log-log) dhe grafiku me kurbën
teorike të shkallëzuar. Përdor: python complexity.py   (rreth 1-2 min)
"""
import argparse
import os
import random
import statistics

from beam import beam_search
from ga import genetic_algorithm
from sa import simulated_annealing


def rand_hp(n, seed=1):
    rng = random.Random(seed)
    return "".join(rng.choice("HP") for _ in range(n))


def best_time(f, reps):
    return statistics.median(f() for _ in range(reps))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    ns = [20, 30, 40, 60, 80, 100, 150, 200] if not a.quick else [20, 40, 80]
    reps = 3 if not a.quick else 1
    os.makedirs(a.out, exist_ok=True)
    B, P = 30, 50
    data = {"SA": [], "BEAM": [], "GA": []}
    for n in ns:
        s = rand_hp(n)
        iters = 20000
        data["SA"].append(best_time(lambda: simulated_annealing(s, max_iters=iters, seed=1).stats.time_s / iters, reps))
        data["BEAM"].append(best_time(lambda: beam_search(s, beam_width=B, seed=1).stats.time_s, reps))

        def ga_gen():
            r = genetic_algorithm(s, pop_size=P, max_iters=P * 25, seed=1)
            return r.stats.time_s / max(1, r.stats.generations)
        data["GA"].append(best_time(ga_gen, reps))
        print(f"n={n:<4} SA {data['SA'][-1] * 1e6:8.1f} us/iter   BEAM {data['BEAM'][-1]:7.3f} s   "
              f"GA {data['GA'][-1] * 1e3:8.2f} ms/gen", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    theory = {"SA": (1, "O(n)", "koha për iteracion (s)"), "BEAM": (2, "O(B·n²)", "koha e një ekzekutimi (s)"),
              "GA": (1, "O(P·n)", "koha për brezni (s)")}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    print("\nEksponenti i matur (pjerrësia log-log) kundrejt atij teorik:")
    for ax, (name, ys) in zip(axs, data.items()):
        k, form, yl = theory[name]
        x = np.array(ns, float)
        y = np.array(ys)
        slope = np.polyfit(np.log(x), np.log(y), 1)[0]
        c = np.exp(np.mean(np.log(y) - k * np.log(x)))
        ax.loglog(x, y, "o-", label="e matur")
        ax.loglog(x, c * x ** k, "--", label=f"teori {form}")
        ax.set_title(f"{name}: eksponent i matur {slope:.2f} (teori {k})")
        ax.set_xlabel("n")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3, which="both")
        ax.legend()
        print(f"  {name:<5} i matur {slope:.2f}   teorik {k}   ({form})")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "complexity.png"), dpi=150)
    with open(os.path.join(a.out, "complexity.csv"), "w") as f:
        f.write("n,SA_s_per_iter,BEAM_s_per_run,GA_s_per_generation\n")
        for i, n in enumerate(ns):
            f.write(f"{n},{data['SA'][i]:.8f},{data['BEAM'][i]:.5f},{data['GA'][i]:.6f}\n")
    print(f"\nRuajtur: {a.out}/complexity.png dhe complexity.csv")


if __name__ == "__main__":
    main()
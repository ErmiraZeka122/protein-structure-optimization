"""Vizaton strukturat e palosura të parashikuara nga çdo algoritëm.

  python structures.py                    # sekuencat S1, S4, S7, P20, R40  (rreth 1-2 min)
  python structures.py --seqs S1,P20 --time 2

Krijon në results/structures/ :
  <seq>_krahasim.png      katër strukturat (SA, BEAM, GA, HYBRID) krah për krah
  <seq>_<algo>.png        çdo strukturë veç e veç
  <seq>_SA_palosja.gif    animacion: nga zinxhiri i shtrirë te struktura e palosur (si ndryshon SA strukturën)
  index.html              faqe që i tregon të gjitha (hape me dy klikime në shfletues)
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from energy import EnergyParams, build_coords, contact_summary, total_energy
from experiments import build_sequences, run
from matrices import build_aa_matrix, hydrophobic_letters
from visualize import draw_structure

ALGOS = ["SA", "BEAM", "GA", "HYBRID"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seqs", default="S1,S4,S7,P20,R40")
    p.add_argument("--time", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join("results", "structures"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seqs = build_sequences()
    html = ["<html><head><meta charset='utf-8'><title>Strukturat e palosura</title></head>",
            "<body style='font-family:sans-serif;max-width:1000px;margin:auto'>",
            "<h1>Strukturat e palosura të parashikuara</h1>",
            "<p><b>Si lexohet:</b> rrathët e zinj = aminoacide hidrofobike, të bardhë = polare, "
            "rrethi jeshil = aminoacidi i parë, vijat gri = zinxhiri, "
            "<span style='color:red'>vijat e kuqe të ndërprera = kontakte tërheqëse</span> "
            "(këto e ulin energjinë), vijat blu me pika = kontakte zmbrapsëse.</p>"]
    for name in [s.strip() for s in a.seqs.split(",")]:
        info = seqs[name]
        seq, n = info["seq"], len(info["seq"])
        params = EnergyParams(matrix=build_aa_matrix() if info["model"] == "aa" else None)
        table = params.table()
        dark = frozenset("H") if info["model"] == "hp" else hydrophobic_letters()
        results = {}
        for algo in ALGOS:
            print(f"{name}: {algo} ...", flush=True)
            results[algo] = run(algo, seq, params, a.time, a.seed, memory=False)
        # 1) çdo strukturë veç
        for algo, r in results.items():
            fig, ax = plt.subplots(figsize=(5.5, 5.5))
            att, rep, tot = contact_summary(r.coords, seq, table)
            draw_structure(ax, r.coords, seq, table, dark,
                           f"{name} - {algo}   E = {r.energy:.3f}   ({att} kontakte tërheqëse)")
            fig.savefig(os.path.join(a.out, f"{name}_{algo}.png"), dpi=140, bbox_inches="tight")
            plt.close(fig)
        # 2) krahasimi krah për krah
        fig, axs = plt.subplots(2, 2, figsize=(11, 11))
        for ax, algo in zip(axs.flat, ALGOS):
            r = results[algo]
            draw_structure(ax, r.coords, seq, table, dark, f"{algo}   E = {r.energy:.3f}")
        fig.suptitle(f"{name} (n = {n}, modeli {info['model'].upper()}): strukturat e parashikuara", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"{name}_krahasim.png"), dpi=130)
        plt.close(fig)
        # 3) animacioni: nga zinxhiri i shtrirë te struktura e palosur (rruga e SA)
        trace = results["SA"].stats.trace
        straight = [(i, 0) for i in range(n)]
        frames = [("Zinxhiri i shtrirë (pa palosje)", straight, total_energy(straight, seq, params))]
        idx = sorted(set(int(round(k)) for k in
                         [i * (len(trace) - 1) / max(1, min(40, len(trace)) - 1)
                          for i in range(min(40, len(trace)))]))
        for k in idx:
            it, e, genes = trace[k]
            frames.append((f"SA: përmirësim në iteracionin {it}", build_coords(genes)[0], e))
        frames += [(f"Struktura përfundimtare e SA", frames[-1][1], frames[-1][2])] * 6
        fig, ax = plt.subplots(figsize=(5.5, 5.5))

        def update(f):
            ax.clear()
            label, coords, e = frames[f]
            draw_structure(ax, coords, seq, table, dark, f"{name}\n{label}\nE = {e:.3f}")

        ani = FuncAnimation(fig, update, frames=len(frames), interval=400)
        ani.save(os.path.join(a.out, f"{name}_SA_palosja.gif"), writer=PillowWriter(fps=3))
        plt.close(fig)
        html.append(f"<h2>{name} (n = {n})</h2>"
                    f"<img src='{name}_krahasim.png' style='width:100%'>"
                    f"<h3>Animacion: nga zinxhiri i shtrirë te struktura e palosur (SA)</h3>"
                    f"<img src='{name}_SA_palosja.gif' style='width:55%'>")
    html.append("</body></html>")
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8").write("\n".join(html))
    print(f"\nGati. Hape skedarin {os.path.join(a.out, 'index.html')} në shfletues (dy klikime).")


if __name__ == "__main__":
    main()
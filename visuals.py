"""Pamje për kërkesat e detyrës që nuk kanë ende foto.  Ekzekuto:  python visuals.py   (rreth 20 sekonda)

Krijon në results/requirements/ :
  req1_paraqitja.png        si kthehet kodi F/L/R në strukturë, dhe si zbulohet një përplasje
  req3_matrica.png          matrica 20x20 si hartë me ngjyra (blu = tërheqje, e kuqe = zmbrapsje)
  req3_energjia.png         shembulli HHHH: forma e shtrirë (E = 0) kundrejt formës së palosur (E = -1)
  req6_hapesira.png         sa pjesë e hapësirës u vlerësua vërtet nga secili algoritëm
  index.html                faqe me të gjitha, me shpjegime
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks import BENCHMARKS
from energy import EnergyParams, build_coords, total_energy
from experiments import run
from matrices import AMINO_ACIDS, build_aa_matrix
from visualize import draw_structure


def fig_representation(out):
    fig, axs = plt.subplots(1, 3, figsize=(14, 5))
    seq4 = "HHHH"
    c, _ = build_coords("LL")
    draw_structure(axs[0], c, seq4, None, frozenset("H"), "Kodi  LL\nL = kthehu majtas  →  katror 2×2")
    c, _ = build_coords("FF")
    draw_structure(axs[1], c, seq4, None, frozenset("H"), "Kodi  FF\nF = vazhdo drejt  →  zinxhir i shtrirë")
    ax = axs[2]
    c, col = build_coords("LLL", stop_on_collision=False)
    xs, ys = [p[0] for p in c], [p[1] for p in c]
    ax.plot(xs, ys, "-", color="gray", lw=2, zorder=1)
    for i, (x, y) in enumerate(c[:4]):
        ax.scatter(x, y, s=500, c="black", zorder=3)
        ax.text(x, y, str(i + 1), color="white", ha="center", va="center", zorder=5)
    ax.scatter(0, 0, s=1100, facecolors="none", edgecolors="red", linewidths=3, zorder=6)
    ax.text(0, -0.35, "aminoacidet 1 dhe 5\nnë të njëjtin vend", color="red", ha="center", va="top", fontsize=10)
    ax.set_xlim(-0.8, 1.8)
    ax.set_ylim(-1.1, 1.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Kodi  LLL  (5 aminoacide)\nPËRPLASJE → struktura refuzohet", fontsize=10, color="red")
    fig.suptitle("Kërkesa 1: sekuenca kthehet në strukturë në rrjetë, dhe përplasjet zbulohen", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "req1_paraqitja.png"), dpi=140)
    plt.close(fig)


def fig_matrix(out):
    m = build_aa_matrix()
    L = list(AMINO_ACIDS)
    data = [[m[(a, b)] for b in L] for a in L]
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(data, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(20))
    ax.set_yticks(range(20))
    ax.set_xticklabels(L)
    ax.set_yticklabels(L)
    for i in range(20):
        for j in range(20):
            if abs(data[i][j]) > 1e-9:
                ax.text(j, i, f"{data[i][j]:.2f}", ha="center", va="center", fontsize=5.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("energjia e kontaktit   (negative = tërheqje, pozitive = zmbrapsje)")
    ax.set_title("Kërkesa 3: matrica e energjisë 20×20\nblu = tërheqje (e mirë), e kuqe = zmbrapsje, gri = asnjë efekt")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "req3_matrica.png"), dpi=140)
    plt.close(fig)


def fig_energy_example(out):
    P = EnergyParams()
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    for ax, genes, name in ((axs[0], "FF", "zinxhir i shtrirë"), (axs[1], "LL", "zinxhir i palosur në katror")):
        c, _ = build_coords(genes)
        e = total_energy(c, "HHHH", P)
        draw_structure(ax, c, "HHHH", None, frozenset("H"), f"{name}\nE = {e:.0f}")
    fig.suptitle("Kërkesa 3: energjia = numri i kontakteve tërheqëse (vija e kuqe e ndërprerë) × (−1)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "req3_energjia.png"), dpi=140)
    plt.close(fig)


def fig_search_space(out, T):
    seq, _ = BENCHMARKS["S1"]
    n = len(seq)
    total = 3 ** (n - 2)
    labels, vals = ["Hapësira e plotë\n(3^18)", "Pas simetrisë\n(rreth gjysma)"], [total, total // 2]
    for algo in ("SA", "BEAM", "GA", "HYBRID"):
        r = run(algo, seq, EnergyParams(), T, 0, memory=False)
        labels.append(f"{algo}\nvlerësoi")
        vals.append(max(1, r.stats.explored - r.stats.cache_hits))
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#999999", "#bbbbbb", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    bars = ax.bar(labels, vals, color=colors)
    ax.set_yscale("log")
    ax.set_ylabel("numri i strukturave (shkallë logaritmike)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}", ha="center", fontsize=8)
    ax.set_ylim(1, total * 10)
    ax.set_title(f"Kërkesa 6: nga {total:,} strukturat e mundshme, secili algoritëm vlerëson vetëm një pjesë shumë të vogël\n"
                 f"(proteina S1, {n} aminoacide, {T:.0f} sekonda secili)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "req6_hapesira.png"), dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join("results", "requirements"))
    p.add_argument("--time", type=float, default=3.0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_representation(a.out)
    fig_matrix(a.out)
    fig_energy_example(a.out)
    fig_search_space(a.out, a.time)
    items = [("req1_paraqitja.png", "Kërkesa 1: paraqitja e strukturës dhe zbulimi i përplasjeve",
              "Çdo shkronjë (F, L, R) është një hap. Nëse një aminoacid bie mbi një tjetër, struktura është e pavlefshme."),
             ("req3_energjia.png", "Kërkesa 3: energjia e një strukture të vogël",
              "Forma e palosur ka një kontakt H–H (vija e kuqe e ndërprerë), pra energji −1. E shtrira ka 0."),
             ("req3_matrica.png", "Kërkesa 3: matrica e energjisë 20×20",
              "Blu = tërheqje, e kuqe = zmbrapsje, gri = asnjë efekt."),
             ("req6_hapesira.png", "Kërkesa 6: zvogëlimi i hapësirës së kërkimit",
              "Hapësira e plotë është qindra miliona struktura; secili algoritëm vlerëson vetëm një pjesë shumë të vogël.")]
    html = ["<html><head><meta charset='utf-8'><title>Pamje për kërkesat</title></head>",
            "<body style='font-family:sans-serif;max-width:1000px;margin:auto'><h1>Pamje për kërkesat e detyrës</h1>"]
    for f, t, d in items:
        html.append(f"<h2>{t}</h2><p>{d}</p><img src='{f}' style='width:100%'>")
    html.append("</body></html>")
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8").write("\n".join(html))
    print(f"Gati. Hape {os.path.join(a.out, 'index.html')} ose fotot në folderin {a.out}.")


if __name__ == "__main__":
    main()
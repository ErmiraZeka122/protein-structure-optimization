"""Text and (optional) matplotlib visualisation of a predicted structure."""


def ascii_render(coords, seq):
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    x0, y0 = min(xs), min(ys)
    W = 2 * (max(xs) - x0) + 1
    H = 2 * (max(ys) - y0) + 1
    grid = [[" "] * W for _ in range(H)]
    for i, (x, y) in enumerate(coords):
        ch = seq[i] if i else seq[i].lower()      # first residue in lowercase
        grid[2 * (y - y0)][2 * (x - x0)] = ch
        if i:
            px, py = coords[i - 1]
            gx, gy = (x + px) - 2 * x0, (y + py) - 2 * y0
            grid[gy][gx] = "-" if y == py else "|"
    rows = ["".join(r).rstrip() for r in reversed(grid)]
    return "\n".join(rows)


def plot(coords, seq, path, title="", table=None, dark=frozenset("H")):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[matplotlib not installed - skipping image]")
        return False
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(xs, ys, "-", color="gray", zorder=1)
    pos = {c: i for i, c in enumerate(coords)}
    for i, (x, y) in enumerate(coords):          # topological H-H contacts
        for dx, dy in ((1, 0), (0, 1)):
            j = pos.get((x + dx, y + dy))
            if j is not None and abs(i - j) > 1:
                val = table[(seq[i], seq[j])] if table else (-1 if seq[i] == seq[j] == "H" else 0)
                if val < 0:      # kontakt tërheqës
                    ax.plot([x, x + dx], [y, y + dy], "r--", zorder=2)
                elif val > 0:    # kontakt zmbrapsës
                    ax.plot([x, x + dx], [y, y + dy], "b:", zorder=2)
    for i, (x, y) in enumerate(coords):
        isdark = seq[i] in dark
        ax.scatter(x, y, s=300, c="black" if isdark else "white",
                   edgecolors="black", zorder=3)
        ax.text(x, y, seq[i], ha="center", va="center", fontsize=7,
                color="white" if isdark else "black", zorder=5)
    ax.scatter(*coords[0], s=60, c="lime", zorder=4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def draw_structure(ax, coords, seq, table=None, dark=frozenset("H"), title=""):
    """Vizaton një strukturë në boshtin ax: rrathë të zinj = hidrofobikë, të bardhë = polarë,
    jeshile = aminoacidi i parë, vija e kuqe e ndërprerë = kontakt tërheqës,
    vija blu me pika = kontakt zmbrapsës."""
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    ax.plot(xs, ys, "-", color="gray", zorder=1, lw=2)
    pos = {c: i for i, c in enumerate(coords)}
    for i, (x, y) in enumerate(coords):
        for dx, dy in ((1, 0), (0, 1)):
            j = pos.get((x + dx, y + dy))
            if j is not None and abs(i - j) > 1:
                val = table[(seq[i], seq[j])] if table else (-1 if seq[i] == seq[j] == "H" else 0)
                if val < 0:
                    ax.plot([x, x + dx], [y, y + dy], "r--", lw=2, zorder=2)
                elif val > 0:
                    ax.plot([x, x + dx], [y, y + dy], "b:", lw=2, zorder=2)
    size = max(60, min(420, 9000 // max(1, len(coords))))
    for i, (x, y) in enumerate(coords):
        isdark = seq[i] in dark
        ax.scatter(x, y, s=size, c="black" if isdark else "white", edgecolors="black", zorder=3)
        ax.text(x, y, seq[i], ha="center", va="center", fontsize=max(4, size // 55),
                color="white" if isdark else "black", zorder=5)
    ax.scatter(*coords[0], s=size * 0.35, c="lime", zorder=6)
    span = max(max(xs) - min(xs), max(ys) - min(ys)) + 2
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    ax.set_xlim(cx - span / 2, cx + span / 2)
    ax.set_ylim(cy - span / 2, cy + span / 2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)
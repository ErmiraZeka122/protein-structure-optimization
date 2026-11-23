"""Protein representation: sequence handling, HP conversion, optional constraints.

A structure is encoded as a string of *relative moves* over {F, L, R}
(Forward, turn Left, turn Right) of length n-2:
  - residue 0 sits at (0,0), residue 1 at (1,0)  (fixes translation + rotation),
  - every further residue is placed one step ahead after applying the turn.
Mirror symmetry is removed by canonicalisation (first turn is always L).
Search space: 3^(n-2) encodings -> about 3^(n-2)/2 distinct shapes before
self-avoidance is applied.
"""
from dataclasses import dataclass, field

AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
# Simplified hydrophobic set used for the HP reduction (G is treated as neutral/polar).
HYDROPHOBIC = frozenset("ACFILMVWY")


def to_hp(seq: str) -> str:
    """Convert an amino-acid sequence to an H/P string.

    A string that only contains the letters H and P is taken as an HP sequence
    already (the letters are also histidine/proline, but this is the usual
    convention for HP benchmarks).
    """
    seq = seq.strip().upper()
    if not seq:
        raise ValueError("Empty sequence")
    if set(seq) <= {"H", "P"}:
        return seq
    bad = set(seq) - AMINO_ACIDS
    if bad:
        raise ValueError(f"Invalid amino-acid letters: {sorted(bad)}")
    return "".join("H" if a in HYDROPHOBIC else "P" for a in seq)


@dataclass
class Constraints:
    """Optional structural constraints.

    fixed_genes : {gene_index: 'F'|'L'|'R'}  (gene index 0 = move at residue 2)
    forbidden   : set of (x, y) grid cells that no residue may occupy
    """
    fixed_genes: dict = field(default_factory=dict)
    forbidden: frozenset = frozenset()

    def is_empty(self) -> bool:
        return not self.fixed_genes and not self.forbidden


def prepare_sequence(raw: str, model: str = "auto"):
    """Kthen (sekuenca, modeli).

    model = 'hp'  : sekuenca kthehet në H/P (thjeshtim),
    model = 'aa'  : mbahen 20 aminoacidet e vërteta (matricë 20x20),
    model = 'auto': 'hp' nëse sekuenca ka vetëm shkronjat H e P, përndryshe 'aa'.
    """
    raw = raw.strip().upper()
    if not raw:
        raise ValueError("Sekuencë bosh")
    if model == "auto":
        model = "hp" if set(raw) <= {"H", "P"} else "aa"
    if model == "hp":
        return to_hp(raw), "hp"
    bad = set(raw) - AMINO_ACIDS
    if bad:
        raise ValueError(f"Shkronja të pavlefshme për aminoacide: {sorted(bad)}")
    return raw, "aa"
"""Matrica e energjisë së ndërveprimit mes aminoacideve (20 x 20).

Ideja (e thjeshtë dhe e shpjegueshme): energjia e një kontakti mes dy aminoacideve
a dhe b ka dy pjesë fizike:

  1) EFEKTI HIDROFOBIK (tërheqje):  -hyd_weight * s(a) * s(b)
       s(x) = forca hidrofobike e aminoacidit, nga shkalla Kyte-Doolittle,
       e normalizuar në [0,1] (vetëm vlerat pozitive; polarët kanë s = 0).
       Dy aminoacide hidrofobike pranë njëri-tjetrit -> energji negative (mirë).

  2) ELEKTROSTATIKA (tërheqje ose zmbrapsje):  +charge_weight * q(a) * q(b)
       q = +1 për K, R ; -1 për D, E ; 0 për të tjerët.
       Ngarkesa të kundërta -> negative (tërheqje); të njëjta -> pozitive (zmbrapsje).

  E(a,b) = -hyd_weight * s(a)*s(b) + charge_weight * q(a)*q(b)

Kjo është një matricë DIDAKTIKE (e thjeshtuar), jo matrica e plotë empirike
Miyazawa-Jernigan. Nëse ke një matricë tjetër, ngarkoje nga CSV me load_matrix_csv.
Modeli HP është rast i veçantë: vetëm H-H = -1.
"""
import csv

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Shkalla e hidrofobicitetit Kyte-Doolittle (1982)
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGE = {"K": 1, "R": 1, "D": -1, "E": -1}


def hydrophobic_strength(a):
    """s(a) në [0,1]: 0 për aminoacidet jo-hidrofobike, 1 për izoleucinën."""
    return max(0.0, KYTE_DOOLITTLE[a]) / 4.5


def hydrophobic_letters():
    return frozenset(a for a in AMINO_ACIDS if hydrophobic_strength(a) > 0)


def hp_matrix(eps_hh=-1.0, eps_hp=0.0, eps_pp=0.0):
    return {("H", "H"): eps_hh, ("H", "P"): eps_hp,
            ("P", "H"): eps_hp, ("P", "P"): eps_pp}


def build_aa_matrix(hyd_weight=1.0, charge_weight=0.5):
    m = {}
    for a in AMINO_ACIDS:
        for b in AMINO_ACIDS:
            e = (-hyd_weight * hydrophobic_strength(a) * hydrophobic_strength(b)
                 + charge_weight * CHARGE.get(a, 0) * CHARGE.get(b, 0))
            m[(a, b)] = round(e, 4) + 0.0   # +0.0 heq "-0.0"
    return m


def load_matrix_csv(path):
    """Ngarkon matricë nga CSV. Rreshti i parë: shkronjat (qeliza e parë mund të jetë bosh);
    çdo rresht tjetër: shkronja + vlerat. Matrica duhet të jetë simetrike."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    header = [c.strip().upper() for c in rows[0]]
    cols = header[1:] if header[0] == "" or header[0] not in AMINO_ACIDS else header
    m = {}
    for r in rows[1:]:
        a = r[0].strip().upper()
        vals = r[1:] if len(r) == len(cols) + 1 else r
        for b, v in zip(cols, vals):
            m[(a, b)] = float(v)
    for (a, b), v in m.items():
        if (b, a) in m and abs(m[(b, a)] - v) > 1e-9:
            raise ValueError(f"Matrica nuk është simetrike: {a}-{b}")
    return m


if __name__ == "__main__":      # python matrices.py  -> shfaq matricën
    m = build_aa_matrix()
    print("    " + "".join(f"{b:>6}" for b in AMINO_ACIDS))
    for a in AMINO_ACIDS:
        print(f"{a:>3} " + "".join(f"{m[(a, b)]:6.2f}" for b in AMINO_ACIDS))
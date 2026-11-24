"""Evaluator with a duplicate-state cache (shared by GA and the hybrid)."""
from energy import build_coords, total_energy

CACHE_MAX = 100_000


class Evaluator:
    def __init__(self, seq, params, forbidden, stats):
        self.seq, self.params, self.forbidden, self.stats = seq, params, forbidden, stats
        self.cache = {}

    def score(self, genes):
        """Energy of a structure, or None if it is invalid (collision / forbidden cell)."""
        st = self.stats
        st.explored += 1
        if genes in self.cache:
            st.cache_hits += 1
            e = self.cache[genes]
            if e is None:
                st.invalid += 1
            else:
                st.valid += 1
            return e
        coords, _ = build_coords(genes, self.forbidden, True)
        if coords is None:
            st.invalid += 1
            st.early_rejected += 1
            e = None
        else:
            st.valid += 1
            e = total_energy(coords, self.seq, self.params)
        if len(self.cache) >= CACHE_MAX:
            self.cache.clear()
        self.cache[genes] = e
        return e
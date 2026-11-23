"""Counters, timing and memory measurement shared by every algorithm."""
import time
import tracemalloc
from dataclasses import dataclass, field


@dataclass
class Stats:
    algo: str = ""
    explored: int = 0          # candidate configurations generated/evaluated
    valid: int = 0             # ... of which valid (self-avoiding)
    invalid: int = 0           # ... of which invalid (collision / forbidden cell)
    cache_hits: int = 0        # duplicate states answered from the cache
    early_rejected: int = 0    # invalid states detected by early exit (no full build)
    accepted: int = 0          # accepted moves (SA)
    beam_cut: int = 0          # valid candidates discarded by the beam width / beam selection
    generations: int = 0       # GA generations / beam levels
    iterations: int = 0
    time_s: float = 0.0
    peak_mem_kb: float = 0.0
    time_to_best_s: float = 0.0
    iter_to_best: int = 0
    history: list = field(default_factory=list)  # (iteration, seconds, best_energy)
    trace: list = field(default_factory=list)    # (iteration, energy, genes) për çdo përmirësim (SA)

    @property
    def pruned(self):
        """Candidates removed without being expanded/evaluated further:
        early-rejected (collision) + cached duplicates + cut by the beam."""
        return self.early_rejected + self.cache_hits + self.beam_cut

    @property
    def pruned_ratio(self):
        return self.pruned / self.explored if self.explored else 0.0


@dataclass
class FoldResult:
    genes: str
    coords: list
    energy: float
    stats: Stats
    extra: dict = None         # algorithm-specific data (GA population, beam width, ...)


def measured(fn, *args, memory=True, **kwargs):
    """Run fn(*args, **kwargs); fill stats.peak_mem_kb using tracemalloc.

    tracemalloc slows Python down noticeably, so for pure timing experiments call
    with memory=False and measure memory in a separate run.
    """
    if memory:
        tracemalloc.start()
    try:
        result = fn(*args, **kwargs)
        if memory:
            _, peak = tracemalloc.get_traced_memory()
            result.stats.peak_mem_kb = peak / 1024
    finally:
        if memory:
            tracemalloc.stop()
    return result


def now():
    return time.perf_counter()


def merge_stats(dst, src):
    """Add the counters of a sub-run (src) to the total (dst)."""
    for f in ("explored", "valid", "invalid", "cache_hits", "early_rejected",
              "accepted", "beam_cut", "generations", "iterations"):
        setattr(dst, f, getattr(dst, f) + getattr(src, f))
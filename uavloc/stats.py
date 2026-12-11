"""Paired statistics used by the offline analysis scripts: exact McNemar,
Wilcoxon signed-rank, Holm correction and (block) bootstrap intervals."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.stats import binomtest, wilcoxon


def mcnemar_exact(a_ok: np.ndarray, b_ok: np.ndarray) -> tuple[int, int, float]:
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return b, c, p


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    if np.allclose(a - b, 0):
        return 1.0
    return float(wilcoxon(a, b, zero_method="wilcox").pvalue)


def holm(p: Sequence[float]) -> list[float]:
    p = np.asarray(p, float)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def diff_medians(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.median(x) - np.median(y))


def median_paired(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.median(x - y))


class Bootstrap:
    """Resampling index sets drawn once and reused for every statistic.

    blocks=None draws n items with replacement. With blocks, whole blocks are
    drawn with replacement: from all blocks (pooled) or, when strata is given,
    within each stratum as many blocks as that stratum holds."""

    def __init__(
        self,
        n: int,
        n_boot: int,
        seed: int,
        blocks: np.ndarray | None = None,
        strata: np.ndarray | None = None,
    ) -> None:
        rng = np.random.default_rng(seed)
        if blocks is None:
            self.idx = [rng.integers(0, n, n) for _ in range(n_boot)]
            return
        labels = np.unique(blocks)
        members = [np.flatnonzero(blocks == b) for b in labels]
        if strata is None:
            self.idx = [
                np.concatenate([members[j] for j in rng.integers(0, len(labels), len(labels))]) for _ in range(n_boot)
            ]
            return
        stratum_of = np.array([strata[m[0]] for m in members])
        groups = [np.flatnonzero(stratum_of == s) for s in np.unique(stratum_of)]
        self.idx = [
            np.concatenate([members[j] for g in groups for j in g[rng.integers(0, len(g), len(g))]])
            for _ in range(n_boot)
        ]

    def distribution(self, stat: Callable[..., float], arrays: Sequence[np.ndarray]) -> np.ndarray:
        return np.array([stat(*[a[i] for a in arrays]) for i in self.idx])

    def ci(self, stat: Callable[..., float], arrays: Sequence[np.ndarray]) -> tuple[float, float]:
        lo, hi = np.percentile(self.distribution(stat, arrays), [2.5, 97.5])
        return float(lo), float(hi)

"""Multi-probe random-hyperplane LSH over the page keys (plan, Jan 7; tenth note: reported only).

  * Keys are centred by their mean; each of L tables hashes a vector to b bits, the signs of b random
    Gaussian projections (one generator, seed 0, drawn table by table).
  * Multi-probe: besides its own bucket, a query probes, in each table, the buckets reached by
    flipping one of its T bits nearest their hyperplanes, nearest first: bits ranked by
    |projection| / ||plane||, the distance to the hyperplane (query-directed probing, Lv et al.,
    VLDB 2007, restricted to single-bit flips). The plane lengths enter only this ranking, so the
    sign bits, and the buckets, are those of the raw planes exactly.
  * The union of probed buckets is re-ranked by exact L2 distance to the keys; the k nearest are
    returned, padded with -1 when fewer pages were found.
"""
from __future__ import annotations

import numpy as np


class MultiProbeLSH:
    def __init__(self, keys: np.ndarray, bits: int, tables: int, seed: int = 0):
        if not 1 <= bits <= 62:
            raise ValueError("bits must be in 1..62")
        self.keys = np.ascontiguousarray(keys, dtype=np.float32)
        self.bits, self.tables = bits, tables
        self.center = self.keys.mean(axis=0)
        rng = np.random.default_rng(seed)
        self.planes = rng.standard_normal((tables, self.keys.shape[1], bits)).astype(np.float32)
        # (L, b) lengths of the planes: |projection| / length is the distance to the hyperplane
        self.plane_norms = np.linalg.norm(self.planes.astype(np.float64), axis=1)
        self.weights = (np.int64(1) << np.arange(bits, dtype=np.int64))
        self.buckets = []
        codes = self._codes(self._project(self.keys))           # (n, L)
        for t in range(tables):
            order = np.argsort(codes[:, t], kind="stable")
            uniq, start = np.unique(codes[order, t], return_index=True)
            ends = np.append(start[1:], len(order))
            self.buckets.append({int(c): order[s:e] for c, s, e in zip(uniq, start, ends)})

    def _project(self, x: np.ndarray) -> np.ndarray:
        """(n, L, b) projections of centred vectors."""
        return np.einsum("nd,ldb->nlb", np.asarray(x, dtype=np.float32) - self.center, self.planes)

    def _codes(self, proj: np.ndarray) -> np.ndarray:
        return ((proj > 0).astype(np.int64) * self.weights).sum(-1)

    def candidates(self, q: np.ndarray, probes: int) -> np.ndarray:
        """Page ids in the probed buckets of one query vector."""
        proj = self._project(q[None])[0]                         # (L, b)
        codes = self._codes(proj[None])[0]
        found = []
        for t in range(self.tables):
            table = self.buckets[t]
            keys = [int(codes[t])]
            if probes:
                for bit in np.argsort(np.abs(proj[t]) / self.plane_norms[t], kind="stable")[:probes]:
                    keys.append(int(codes[t]) ^ (1 << int(bit)))
            found += [table[c] for c in keys if c in table]
        return np.unique(np.concatenate(found)) if found else np.zeros(0, dtype=np.int64)

    def search(self, queries: np.ndarray, k: int, probes: int) -> tuple[np.ndarray, np.ndarray]:
        """(m, k) page ids nearest first (-1 padded) and (m,) candidate counts."""
        queries = np.asarray(queries, dtype=np.float32)
        out = np.full((len(queries), k), -1, dtype=np.int64)
        n_cand = np.zeros(len(queries), dtype=np.int64)
        for i, q in enumerate(queries):
            cand = self.candidates(q, probes)
            n_cand[i] = len(cand)
            if len(cand):
                d = ((self.keys[cand] - q) ** 2).sum(axis=1)
                top = cand[np.lexsort((cand, d))[:k]]
                out[i, :len(top)] = top
        return out, n_cand

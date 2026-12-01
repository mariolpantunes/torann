r"""torann — TORoidal Approximate Nearest Neighbours (public wrapper).

Contract:

* **Metric**: toroidal L1 on the unit torus $[0,1)^d$, and nothing else.
  The hash family's guarantee is an L1 guarantee, so L1 is the public
  contract.
* **Hash** (validated in exploration/): per sampled dimension, an integer
  resolution $B$ and offset $u \sim U[0,1)$ give the cell

  $$c(x) = \lfloor B\,((x+u) \bmod 1) \rfloor$$

  with collision probability **exactly**
  $P[c(x){=}c(y)] = \max(0,\, 1 - B\delta)$ — seamless on the torus. A
  table concatenates $K$ sampled dimensions, each with its own offset:
  a pair collides with probability $\prod_j \max(0, 1-B\delta_j) \le
  e^{-B \sum_j \delta_j}$, the L1 over the table's own coordinates.
  Averaged over the dimension draw, a pair at toroidal L1 distance $r$
  collides with probability $(1 - Br/d)^K \le e^{-BKr/d}$ while every
  $\delta_i \le 1/B$ (the `p1` that tunes $L$). A uniformly
  random pair collides per dimension with probability exactly $1/B$
  (bucket load $n/B^K$), and a point that moves by $s$ changes a cell
  with probability $B s$ (churn is proportional to movement).
* **Two tiers**: a *static tier*, hashed and key-sorted once, that grows only
  by promotion (a linear merge, never a re-sort), and a small *candidate
  tier* refreshed per epoch. Queries default to "each candidate against
  everything" — the ESS inner loop.
* **Selective updates**: ``update`` re-places only the points that moved far
  enough to change a cell, by delete + merge — never a full re-sort. The
  index is always exact after an update: fast *and* accurate.
* **No brute-force fallback in LSH mode**: an under-filled query widens its
  buckets by *prefix relaxation* (keys are digit-concatenations; dropping
  low-order digits turns a bucket into a contiguous sorted-key range), so k
  results are structurally guaranteed without a distance scan.
* **Tuning**: ``fit(..., k=...)`` or ``radius=...`` feeds ESS's own query
  heuristic into the index — $B$ from the neighbour scale, $K$ from the
  closed-form bucket load $K = \operatorname{round}(\log_B(n/\text{target}))$,
  $L$ from a recall target and the per-dimension gaps of sampled neighbours,
  which predict each table's hit rate on the real hash and probe rule for
  any $p$. Explicit constructor arguments always win over tuning.

This class owns validation, tuning, hash-parameter drawing and *selection*;
the search itself lives in interchangeable implementations of
``base.BaseIndex``: exact brute force (``brute.py``) below the measured
crossover threshold, and above it an LSH implementation — Rust
(``torann._native``) when the compiled module is present, the pure-Python
reference (``lsh.py``) otherwise — ``lsh.py`` is the specification the
native core is validated against, byte-identical tables included.

**Input contract** (checked here, before any state changes, so a rejected
call leaves the index as it was): coordinates may be any finite real
numbers and are reduced mod 1, with a result of exactly ``1.0`` stored as
``0.0`` (the same torus point); NaN or inf raises ``ValueError``. Every
result row is sorted by distance, equal distances by ascending id, on
every backend and path -- callers may rely on that order. At $p < 1$ an LSH
distance is a float32 sum of roots, which no two summation orders round alike,
so the backends can rank points whose distances tie within float32 rounding
differently; they never differ otherwise.

Note the compiled core is gated on AVX2 (see ``torann.rust``): published
x86-64 wheels are built with that floor, and a CPU without it falls back
to ``lsh.py`` rather than crashing.
"""

from __future__ import annotations

import logging
from math import comb
from time import perf_counter
from typing import Any, Literal, overload

import numpy as np

from . import rust
from .base import CSRNeighbours, IdArray, Neighbours, csr_to_padded
from .brute import BruteIndex, knn_scan, radius_scan
from .lsh import PythonLshIndex


def _to_torus(points: Any) -> np.ndarray:
    """Coordinates as float64 on the unit torus, ``[0, 1)``.

    Every input reaches the index through here. Non-finite values are
    refused before anything is stored. ``np.mod`` returns exactly ``1.0``
    for tiny negatives (``-1e-20``), which is the same torus point as
    ``0.0``, so it is stored as ``0.0``: the arena never holds a ``1.0``.
    """
    X = np.asarray(points, dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("coordinates must be finite (no NaN or inf)")
    X = np.mod(X, 1.0)
    X[X == 1.0] = 0.0
    return X


logger = logging.getLogger(__name__)

__all__ = ["ToroidalNN", "available_backends", "tune_thresholds"]

# Sampling caps for the tune() estimate of the neighbour scale.
_TUNE_QUERIES = 256
_TUNE_REFERENCE = 8192
# recall="auto" targets for the k-th neighbour, calibrated so the defaults keep
# the recall they had under the older, pessimistic model, which over-built p < 1.
_AUTO_RECALL = 0.96
_AUTO_RECALL_LP = 0.98
_MAX_TABLES = 24
_DEFAULT_PROBES = 4
_DEEP_PROBES = 8  # worth its lookups only where the table cap would bind
_WALL_GRID = 64
_DRIFT_FRACTION = 0.15  # retune update() when median candidate drift reaches 15% of neighbour scale
_PROMOTE_GROWTH = 1.5  # retune promote() / add() when live points grow by >= 50% since last tune
_TOMBSTONE_RATIO = 0.25  # compact and retune when deleted slots reach 25% of capacity
_BRUTE_PYTHON = 12288
# Rust brute/LSH crossover: (largest d, n up to which exact search serves), from
# the smallest n where LSH is faster with recall >= 0.95 at every larger n tried
# (Slurm crossover_wide on EPYC 9534, 8 threads, d=2..128, n=512..65536).
# Keyed by (mode, p < 1).
_CROSSOVER: dict[tuple[str, bool], tuple[tuple[float, int], ...]] = {
    ("knn", False): ((4, 512), (32, 2048), (float("inf"), 4096)),
    ("knn", True): ((16, 512), (float("inf"), 1024)),
    ("radius", False): ((4, 1024), (32, 2048), (float("inf"), 4096)),
    ("radius", True): ((float("inf"), 512),),
}

_AUTO_ORDER = ("rust", "python")


def _lsh_class(name: str):
    """The LSH implementation class for ``name``; ImportError if absent."""
    if name == "python":
        return PythonLshIndex
    if name == "rust":
        # Test the class itself, not the parallel `AVAILABLE` flag: they can
        # drift, and the class is what the caller is about to instantiate.
        if rust.RustLshIndex is None:
            raise ImportError(
                "torann._native is not available (not built, or this CPU is "
                "below the AVX2 floor the published wheels are built with)"
            )
        return rust.RustLshIndex
    raise ValueError(f"unknown backend {name!r}; expected 'auto', {', '.join(map(repr, _AUTO_ORDER))}")


def _torus_gaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-dimension toroidal distance of two point arrays."""
    diff = np.abs(a - b)
    return np.minimum(diff, 1.0 - diff)


def _ball_gaps(q: np.ndarray, ref: np.ndarray, radius: float, p: float) -> np.ndarray:
    """Gaps to the farthest other point within ``radius`` of each query: its hardest neighbour."""
    indptr, ids, dst = radius_scan(ref, q, radius, None, p=p)
    far = np.empty(q.shape[0], dtype=np.int64)
    found = np.zeros(q.shape[0], dtype=bool)
    for i in range(q.shape[0]):
        row = indptr[i + 1] - 1
        if row >= indptr[i] and dst[row] > 0.0:
            far[i] = ids[row]
            found[i] = True
    if not found.any():
        return np.zeros((1, q.shape[1]))
    return _torus_gaps(q[found], ref[far[found]])


def _wall_hit_rate(gaps: np.ndarray, B: int, K: int, m: int) -> np.ndarray:
    r"""Per-pair probability that one table finds the pair, for ``gaps`` (pairs, d).

    A table draws its K dimensions i.i.d. from the pair's d gaps, so with
    $u = B\,\delta$ and $G(t) = P[u > t]$ over those d values, a query at
    distance $w \sim U[0, 1/2]$ from its nearest wall keeps the neighbour in
    its cell with probability $s(w) = 1 - (G(w) + G(1-w))/2$, and has it one
    step across that wall with probability $a(w) = (G(w) - G(1+w))/2$; at
    $B = 2$ both walls lead to the same cell, so $a(w) = 1 - s(w)$.

    A probe flips one of the closest walls up to $K$, and then pairs of the
    closest walls in colexicographic order $(r_1 < r_2)$ when $m > K$:

    $$P = \bar s^K + K \int_0^{1/2} 2\,a(w) \sum_{i<m_1} \binom{K-1}{i}
          A(w)^i D(w)^{K-1-i}\, dw + K(K-1) \int_{0 \le w_1 < w_2 \le 1/2}
          4\,a(w_1)\,a(w_2)\,W_2(w_1, w_2)\, dw_1\, dw_2$$

    with $A(w) = \int_0^w 2 s$, $D(w) = \int_w^{1/2} 2 s$ and $\bar s = A(1/2)$.
    See exploration/exp_tune_model.py for the check against the real hash.
    """
    return _hit_rate(_wall_profile(gaps, B), K, m)


def _wall_profile(gaps: np.ndarray, B: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The per-pair wall integrands of `_wall_hit_rate`: everything that does not depend on K or m."""
    u = B * gaps
    w = (np.arange(_WALL_GRID) + 0.5) / (2 * _WALL_GRID)
    dw = 0.5 / _WALL_GRID

    def tail(t: np.ndarray) -> np.ndarray:
        return (u[:, :, None] > t[None, None, :]).mean(axis=1)

    near, far = tail(w), tail(1.0 - w)
    same = 1.0 - 0.5 * (near + far)
    adjacent = 1.0 - same if B == 2 else 0.5 * (near - tail(1.0 + w))
    mass = 2.0 * same * dw
    closer = np.cumsum(mass, axis=1) - 0.5 * mass
    return 2.0 * adjacent * dw, closer, mass.sum(axis=1)


def _hit_rate(wall: tuple[np.ndarray, np.ndarray, np.ndarray], K: int, m: int) -> np.ndarray:
    """`_wall_hit_rate` from a `_wall_profile`, for one hash depth and probe count."""
    adjacent, closer, total = wall
    if m <= 0:
        return total**K
    m1 = min(m, K)
    farther = total[:, None] - closer
    ways1 = sum(comb(K - 1, i) * closer**i * farther ** (K - 1 - i) for i in range(m1))
    hit = total**K + K * (adjacent * ways1).sum(axis=1)
    m2 = min(max(0, m - K), comb(K, 2))
    if m2 == 0 or K < 2:
        return hit
    adj_cum = np.cumsum(adjacent, axis=1) - 0.5 * adjacent
    ways2 = np.zeros_like(closer)
    for r2 in range(1, K):
        rem = m2 - r2 * (r2 - 1) // 2
        if rem <= 0:
            break
        r1_max = min(r2, rem)
        outer = comb(K - 2, r2 - 1) * (farther ** (K - 1 - r2))
        part = adj_cum * (closer ** (r2 - 1))
        for k in range(r1_max, r2):
            c_k = comb(r2 - 1, k) * comb(k - 1, r1_max - 1) * ((-1) ** (k - r1_max + 1))
            ak = adjacent * (closer**k)
            part = part + c_k * (closer ** (r2 - 1 - k)) * (np.cumsum(ak, axis=1) - 0.5 * ak)
        ways2 = ways2 + outer * part
    return hit + K * (K - 1) * (adjacent * ways2).sum(axis=1)


def _resolve(name: str = "auto"):
    """``(name, class)``, resolving 'auto' to the fastest installed."""
    if name != "auto":
        return name, _lsh_class(name)
    for cand in _AUTO_ORDER:
        try:
            return cand, _lsh_class(cand)
        except ImportError:
            continue
    raise ImportError("no LSH implementation available (not even 'python')")


def available_backends() -> list[str]:
    """Names of the LSH implementations importable in this environment."""
    out = []
    for name in _AUTO_ORDER:
        try:
            _lsh_class(name)
        except ImportError:
            continue
        out.append(name)
    return out


def _validate_threshold(val: int | Literal["auto"] | None, name: str) -> int | None:
    if val is None or val == "auto":
        return None
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer >= 0, 'auto', or None, got {type(val).__name__}")
    out = int(val)
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


def _validate_opt_int(val: int | Literal["auto"] | None, name: str, minimum: int) -> int | None:
    if val is None or val == "auto":
        return None
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer >= {minimum}, 'auto', or None, got {type(val).__name__}")
    out = int(val)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return out


def _parse_id_arg(ids: Any) -> tuple[np.ndarray, bool]:
    """Validate a scalar int ID or 1-D sequence/array of int IDs -> (int64 array, is_scalar)."""
    if isinstance(ids, bool):
        raise TypeError("point id must be an integer, got bool")
    if isinstance(ids, (int, np.integer)):
        return np.array([int(ids)], dtype=np.int64), True
    arr = np.asarray(ids)
    if arr.ndim == 0:
        raise TypeError(f"point id must be an integer, got {type(ids).__name__}")
    if arr.ndim != 1:
        raise ValueError(f"ids must be an int or 1-D sequence of ints, got shape {arr.shape}")
    if arr.size == 0:
        return np.empty(0, dtype=np.int64), False
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == object:
            for item in arr:
                if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                    raise TypeError(f"point ids must be integers, got {type(item).__name__}")
            return np.array([int(x) for x in arr], dtype=np.int64), False
        raise TypeError(f"point ids must be integers, got dtype {arr.dtype}")
    return arr.astype(np.int64, copy=False), False


class ToroidalNN:
    r"""Exact + approximate toroidal L1 k-NN with an ESS-shaped lifecycle.

    Lifecycle::

        nn = ToroidalNN(seed=0)
        nn.fit(static_pts, candidate_pts, k=2*d)  # build + tune from zero
        for epoch in range(E):
            idx, dist = nn.query()                # candidates vs everything
            new = move(nn.candidates, idx, dist)  # ESS force step
            nn.update(new)                        # selective refresh
        nn.promote(next_batch)                    # candidates -> static

    Args:
        seed: Seed for hash functions and tuning samples (default ``None``).
        brute_threshold: Exact search while total points <= this. ``"auto"``
            (default; ``None`` accepted as alias) picks the measured brute/LSH
            crossover from ``_CROSSOVER`` (calibrated on Slurm benchmarks and
            re-measurable via :func:`tune_thresholds`): 12288 for python; for
            rust, 512–4096 by dimension, mode, and $p$.
        num_tables: Hash tables $L$. ``"auto"`` (default; ``None`` alias) tunes
            $L \in [4, 24]$ via the analytical wall-crossing model to reach
            ``recall``.
        resolution: Cells per dimension $B \ge 2$. ``"auto"`` (default;
            ``None`` alias) selects $B \in [2, 8]$ from the data distribution.
        dims_per_table: Sampled dimensions $K$. ``"auto"`` (default; ``None``
            alias) uses the closed-form bucket-load rule
            $K = \operatorname{round}(\log_B(n / \text{target}))$, capped and
            adjusted when $L$ hits 24.
        target_bucket_size: Bucket-load target for the $K$ rule. ``"auto"``
            (default; ``None`` alias) uses ``max(32, k_hint)``.
        probes: Neighbour-cell probes per table per query. ``"auto"`` (default)
            selects 0–8 (default 4, 2-wall up to 8 when $L$ caps) jointly with
            $K$ and $L$ when tables are tuned, and 4 otherwise.
        query_block_size: Queries per block of the batched join. ``"auto"``
            (default; ``None`` alias) uses one block per worker thread for
            bucket reuse. ``1`` selects the per-query path.
        backend: LSH implementation — ``"auto"`` (default; first installed of
            ``"rust"``, ``"python"``), or an explicit backend name.
        recall: Target chance in ``(0, 1)`` of finding a query's k-th nearest
            neighbour (the hardest of its k), used to size $L$. ``"auto"``
            (default) targets 0.96 for $p = 1$ and 0.98 for $p < 1$.
            :attr:`expected_recall` reports what the tuned index predicts.
        p: Toroidal $L^p$ exponent in ``(0, 1]`` (default ``1.0``, toroidal L1).
        brute_threshold_knn: Mode-specific override for :meth:`query` exact/LSH
            crossover; ``"auto"`` (default; ``None`` alias) defers to
            ``brute_threshold`` or ``_CROSSOVER``.
        brute_threshold_radius: Mode-specific override for :meth:`query_radius`
            and :meth:`query_radius_csr`; ``"auto"`` (default; ``None`` alias)
            defers to ``brute_threshold`` or ``_CROSSOVER``.
        auto_optimize: When ``True`` (default), automatically retunes and
            compacts on candidate drift ($\ge 0.15\times$ scale), growth
            ($\ge 1.5\times$), or tombstone ratio ($\ge 0.25$).
    """

    def __init__(
        self,
        seed: int | None = None,
        brute_threshold: int | Literal["auto"] | None = "auto",
        num_tables: int | Literal["auto"] | None = "auto",
        resolution: int | Literal["auto"] | None = "auto",
        dims_per_table: int | Literal["auto"] | None = "auto",
        target_bucket_size: int | Literal["auto"] | None = "auto",
        probes: int | Literal["auto"] = "auto",
        query_block_size: int | Literal["auto"] | None = "auto",
        backend: str = "auto",
        recall: float | str = "auto",
        p: float = 1.0,
        brute_threshold_knn: int | Literal["auto"] | None = "auto",
        brute_threshold_radius: int | Literal["auto"] | None = "auto",
        auto_optimize: bool = True,
    ):
        resolution_v = _validate_opt_int(resolution, "resolution", 2)
        num_tables_v = _validate_opt_int(num_tables, "num_tables", 1)
        dims_per_table_v = _validate_opt_int(dims_per_table, "dims_per_table", 1)
        target_bucket_size_v = _validate_opt_int(target_bucket_size, "target_bucket_size", 1)
        query_block_size_v = _validate_opt_int(query_block_size, "query_block_size", 1)
        if probes != "auto" and (isinstance(probes, (str, bool)) or probes < 0):
            raise ValueError(f"probes must be 'auto' or >= 0, got {probes!r}")
        if recall == "auto":
            self.recall: float | str = "auto"
        elif (
            not isinstance(recall, bool)
            and isinstance(recall, (int, float))
            and np.isfinite(recall)
            and 0.0 < float(recall) < 1.0
        ):
            self.recall = float(recall)
        else:
            raise ValueError(f"recall must be 'auto' or a float in (0, 1), got {recall!r}")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not np.isfinite(p) or not (0.0 < float(p) <= 1.0):
            raise ValueError(f"p must be a float in (0, 1], got {p!r}")

        self.p = float(p)
        self.auto_optimize = bool(auto_optimize)
        self.brute_threshold = _validate_threshold(brute_threshold, "brute_threshold")
        self.brute_threshold_knn = _validate_threshold(brute_threshold_knn, "brute_threshold_knn")
        self.brute_threshold_radius = _validate_threshold(brute_threshold_radius, "brute_threshold_radius")
        self.num_tables = num_tables_v
        self.resolution = resolution_v
        self.dims_per_table = dims_per_table_v
        self.target_bucket_size = target_bucket_size_v
        self._auto_probes = probes == "auto"
        self.probes = _DEFAULT_PROBES if probes == "auto" else int(probes)
        self.query_block_size = query_block_size_v
        self.backend = backend
        self.backend_name: str | None = None

        self._rng = np.random.default_rng(seed)
        self._arena = np.empty((0, 0))
        self._alive: np.ndarray | None = None
        self._ext_ids: np.ndarray | None = None
        self._id_to_slot: dict[int, int] | None = None
        self._ids_monotonic = True
        self._next_id = 0
        self._n_deleted = 0
        self._expected_recall: float | None = None
        self._n_static = 0
        self._d = 0
        self._use_lsh = False
        self._k_hint: int | None = None
        self._radius_hint: float | None = None
        self._cand_ref: np.ndarray | None = None
        self._drift_limit = 0.0
        self._tuned_n = 0
        self._impl: Any = None  # BaseIndex instance; set at fit()

    # ------------------------------------------------------------------ #
    # Lifecycle & CRUD
    # ------------------------------------------------------------------ #

    @classmethod
    def create(
        cls,
        points: np.ndarray,
        *,
        k: int | None = None,
        radius: float | None = None,
        **kwargs: Any,
    ) -> ToroidalNN:
        """Create and fit a new index from a single ``(d,)`` point or ``(n, d)`` batch."""
        return cls(**kwargs).fit(points, k=k, radius=radius)

    def fit(
        self,
        static_points: np.ndarray,
        candidate_points: np.ndarray | None = None,
        k: int | None = None,
        radius: float | None = None,
    ) -> ToroidalNN:
        """Build the index from zero. Hash functions are drawn (and tuned)
        here and retuned automatically if candidate drift or batch promotion
        later outgrows the initial scale.

        Args:
            static_points: ``(n, d)`` or ``(d,)`` anchors; never move. May be
                empty (shape ``(0, d)``) when ``candidate_points`` is given.
            candidate_points: ``(c, d)`` or ``(d,)`` points that move each epoch.
            k: Tuning hint for the k-NN workload (default ``2 * d`` when
                omitted). If omitted or inaccurate, every returned distance is
                still exact; only LSH table sizing may be sub-optimal until
                :meth:`optimize` is called with the actual ``k``.
            radius: Alternative tuning hint for range queries. When omitted,
                LSH tunes from ``k`` (or ``2 * d``); if inaccurate for later
                ``query_radius*`` calls, pass ``exact=True`` or call
                ``optimize(radius=...)``.
        """
        S = np.atleast_2d(_to_torus(static_points))
        if S.ndim != 2:
            raise ValueError("static_points must be an (n, d) or (d,) array")
        C = np.atleast_2d(_to_torus(candidate_points)) if candidate_points is not None else None
        if S.shape[0] == 0:
            if C is None or C.shape[0] == 0:
                raise ValueError("fit needs at least one point (static or candidate)")
            S = np.empty((0, C.shape[1]))
        if C is None:
            C = np.empty((0, S.shape[1]))
        if C.ndim != 2 or C.shape[1] != S.shape[1]:
            raise ValueError(f"points must have {S.shape[1]} dimensions")
        self._d = S.shape[1]
        self._arena = np.vstack([S, C])
        self._alive = None
        self._ext_ids = None
        self._id_to_slot = None
        self._ids_monotonic = True
        self._next_id = self._arena.shape[0]
        self._n_deleted = 0
        self._n_static = S.shape[0]
        self._k_hint = int(k) if k is not None else 2 * self._d
        self._radius_hint = float(radius) if radius is not None else None

        fit_thr = self._threshold("radius") if self._radius_hint is not None else self._threshold("knn")
        if self.n_points > fit_thr:
            self._build_lsh(self._radius_hint)
        else:
            self._use_lsh = False
            self._cand_ref = None
            self._impl = BruteIndex(p=self.p)
            self._impl.build(self._arena, self._n_static)
        return self

    def add(self, points: np.ndarray) -> int | IdArray:
        """Insert a single ``(d,)`` point (returns ``int``) or ``(m, d)`` batch (returns ``IdArray``)."""
        raw = _to_torus(points)
        if raw.ndim == 1:
            is_scalar = True
            P = raw[None, :]
        elif raw.ndim == 2:
            is_scalar = False
            P = raw
        else:
            raise ValueError(f"points must be (d,) or (m, d); got shape {raw.shape}")
        m, d = P.shape
        if self._d == 0:
            if m == 0:
                raise ValueError("cannot initialize an empty index with zero points")
            self.fit(P)
            return 0 if is_scalar else np.arange(m, dtype=np.int64)
        if d != self._d:
            raise ValueError(f"points must have {self._d} dimensions, got {d}")
        if m == 0:
            return np.empty(0, dtype=np.int64)

        start_id = self._next_id
        new_ids = np.arange(start_id, start_id + m, dtype=np.int64)
        old_slots = self._arena.shape[0]
        self._arena = np.vstack([self._arena, P])
        self._next_id += m
        if self._alive is not None:
            self._alive = np.concatenate([self._alive, np.ones(m, dtype=bool)])
        if self._ext_ids is not None:
            self._ext_ids = np.concatenate([self._ext_ids, new_ids])
            assert self._id_to_slot is not None
            for offset, ext_id in enumerate(new_ids):
                self._id_to_slot[int(ext_id)] = old_slots + offset

        was_lsh = self._use_lsh
        self._impl.promote(np.ascontiguousarray(P))
        self._n_static = old_slots
        fit_thr = self._threshold("radius") if self._radius_hint is not None else self._threshold("knn")
        if not was_lsh and self.n_points > fit_thr:
            self._build_lsh(self._radius_hint)
        elif was_lsh:
            if (
                self.auto_optimize
                and self._can_retune()
                and self._tuned_n > 0
                and self.n_points >= _PROMOTE_GROWTH * self._tuned_n
            ):
                self.optimize()
            else:
                self._snapshot_candidates()
        return int(start_id) if is_scalar else new_ids

    def update(self, ids_or_coordinates: Any, points: np.ndarray | None = None) -> None:
        """Update point coordinates in place.

        Two stable public call forms:
        - ``update(ids, points)``: ID-based update; ``ids`` is a single
          ``int`` (with a ``(d,)`` point) or a 1-D sequence of IDs (with an
          ``(m, d)`` array). Raises ``KeyError`` for unknown/deleted IDs and
          ``ValueError`` for duplicate IDs or mismatched lengths.
        - ``update(coordinates)``: candidate-tier replacement form (stable
          public API), replacing the entire candidate tier in place in
          :attr:`candidate_ids` order.
        """
        self._check_fitted()
        if points is None:
            new = np.atleast_2d(_to_torus(ids_or_coordinates))
            if new.shape != (self.n_candidates, self._d):
                raise ValueError(f"expected coordinates of shape {(self.n_candidates, self._d)}")
            self._arena[self._n_static :] = new
            if self.auto_optimize and self._use_lsh and self._can_retune() and self._cand_ref is not None:
                disp = float(np.median(_torus_gaps(new[: len(self._cand_ref)], self._cand_ref).sum(axis=1)))
                if disp >= self._drift_limit:
                    self.optimize()
                    return
            self._impl.update(np.ascontiguousarray(new))
            return

        ext_ids, is_scalar = _parse_id_arg(ids_or_coordinates)
        raw = _to_torus(points)
        if is_scalar:
            if raw.ndim != 1 or raw.shape[0] != self._d:
                raise ValueError(f"expected a ({self._d},) point for scalar id, got shape {raw.shape}")
            P = raw[None, :]
        else:
            if raw.ndim == 1 and ext_ids.size == 1:
                P = raw[None, :]
            elif raw.ndim == 2:
                P = raw
            else:
                raise ValueError(f"points must have shape ({ext_ids.size}, {self._d}), got {raw.shape}")
            if P.shape != (ext_ids.size, self._d):
                raise ValueError(f"points must have shape ({ext_ids.size}, {self._d}), got {P.shape}")
        if ext_ids.size == 0:
            return
        slots = self._resolve_live_slots(ext_ids)
        if np.unique(slots).size != slots.size:
            raise ValueError("duplicate ids in update()")

        self._arena[slots] = P
        # Fast path: all updated slots are inside the candidate tier
        if slots.min() >= self._n_static:
            cand = self._arena[self._n_static :]
            if self.auto_optimize and self._use_lsh and self._can_retune() and self._cand_ref is not None:
                disp = float(np.median(_torus_gaps(cand[: len(self._cand_ref)], self._cand_ref).sum(axis=1)))
                if disp >= self._drift_limit:
                    self.optimize()
                    return
            self._impl.update(np.ascontiguousarray(cand))
            return
        # Static-tier coordinates moved: rebuild backend tables cleanly
        if self._use_lsh:
            if self.auto_optimize and self._can_retune():
                self.optimize()
            else:
                self._make_lsh()
        else:
            self._impl.build(self._arena, self._n_static)

    def delete(self, ids: Any) -> None:
        """Delete one ``int`` ID or a 1-D sequence of IDs (raises ``KeyError`` if absent)."""
        self._check_fitted()
        ext_ids, _ = _parse_id_arg(ids)
        if ext_ids.size == 0:
            return
        slots = self._resolve_live_slots(ext_ids)
        unique_slots = np.unique(slots)
        if self._alive is None:
            self._alive = np.ones(self._arena.shape[0], dtype=bool)
        self._alive[unique_slots] = False
        self._n_deleted += int(unique_slots.size)
        if self.auto_optimize and self.n_points > 0 and self._n_deleted >= _TOMBSTONE_RATIO * self._arena.shape[0]:
            self.optimize()

    def optimize(self, *, k: int | None = None, radius: float | None = None) -> None:
        """Compact deleted slots (preserving external IDs), retune, and rebuild tables."""
        self._check_fitted()
        if k is not None:
            self._k_hint = int(k)
        if radius is not None:
            self._radius_hint = float(radius)
        if self._alive is not None and self._n_deleted > 0:
            keep = np.flatnonzero(self._alive)
            cur_ext = self._ext_ids if self._ext_ids is not None else np.arange(self._arena.shape[0], dtype=np.int64)
            self._arena = np.ascontiguousarray(self._arena[keep])
            self._ext_ids = np.ascontiguousarray(cur_ext[keep])
            self._id_to_slot = {int(eid): i for i, eid in enumerate(self._ext_ids)}
            self._ids_monotonic = bool(np.all(np.diff(self._ext_ids) > 0)) if self._ext_ids.size > 1 else True
            self._n_static = int(np.count_nonzero(keep < self._n_static))
            self._alive = None
            self._n_deleted = 0

        fit_thr = self._threshold("radius") if self._radius_hint is not None else self._threshold("knn")
        if self.n_points > fit_thr:
            self._build_lsh(self._radius_hint)
        else:
            self._use_lsh = False
            self._cand_ref = None
            self._expected_recall = None
            self._impl = BruteIndex(p=self.p)
            self._impl.build(self._arena, self._n_static)

    def promote(self, new_candidates: np.ndarray | None = None) -> None:
        """Freeze the candidate tier into the static tier and install a new
        batch. The merge is linear (searchsorted + insert) unless the index
        crosses the LSH threshold or grows by ``_PROMOTE_GROWTH`` over the
        last tuned size, in which case it retunes.
        """
        self._check_fitted()
        C = self._as_batch(new_candidates)
        was_lsh = self._use_lsh
        old_slots = self._arena.shape[0]
        self._impl.promote(np.ascontiguousarray(C))
        self._n_static = old_slots  # old candidates are static now
        if C.size:
            m = C.shape[0]
            new_ids = np.arange(self._next_id, self._next_id + m, dtype=np.int64)
            self._arena = np.vstack([self._arena, C])
            self._next_id += m
            if self._alive is not None:
                self._alive = np.concatenate([self._alive, np.ones(m, dtype=bool)])
            if self._ext_ids is not None:
                self._ext_ids = np.concatenate([self._ext_ids, new_ids])
                assert self._id_to_slot is not None
                for offset, ext_id in enumerate(new_ids):
                    self._id_to_slot[int(ext_id)] = old_slots + offset
        fit_thr = self._threshold("radius") if self._radius_hint is not None else self._threshold("knn")
        if not was_lsh and self.n_points > fit_thr:
            # Crossed the threshold: first full LSH build.
            self._build_lsh(self._radius_hint)
        elif was_lsh:
            if (
                self.auto_optimize
                and self._can_retune()
                and self._tuned_n > 0
                and self.n_points >= _PROMOTE_GROWTH * self._tuned_n
            ):
                self.optimize()
            else:
                self._snapshot_candidates()

    def demote(self, ids: Any) -> None:
        """Move static-tier points into the candidate tier without refitting or retuning.

        External IDs and coordinates of every point are preserved. Points already
        in the candidate tier are left in place. In brute mode this is O(n) memory
        reorder with O(1) index update; in LSH mode it reuses existing tuned
        parameters ``(B, K, L, probes)`` without re-running tuning.

        Args:
            ids: A single live ``int`` point ID or a 1-D sequence/array of live IDs.

        Raises:
            RuntimeError: If the index is empty.
            TypeError: If ``ids`` contains non-integers or booleans.
            KeyError: If any ID is unknown or already deleted.
            ValueError: If ``ids`` contains duplicate IDs.
        """
        self._check_fitted()
        ext_ids, _ = _parse_id_arg(ids)
        if ext_ids.size == 0:
            return
        slots = self._resolve_live_slots(ext_ids)
        if np.unique(slots).size != slots.size:
            raise ValueError("duplicate ids in demote()")

        moving = [int(s) for s in slots if int(s) < self._n_static]
        if not moving:
            return
        moving_set = set(moving)
        n_slots = self._arena.shape[0]
        stay_static = [s for s in range(self._n_static) if s not in moving_set]
        existing_cand = list(range(self._n_static, n_slots))
        perm = np.array(stay_static + existing_cand + moving, dtype=np.int64)

        cur_ext = self._ext_ids if self._ext_ids is not None else np.arange(n_slots, dtype=np.int64)
        self._arena = np.ascontiguousarray(self._arena[perm])
        if self._alive is not None:
            self._alive = np.ascontiguousarray(self._alive[perm])
        self._ext_ids = np.ascontiguousarray(cur_ext[perm])
        self._id_to_slot = {int(eid): i for i, eid in enumerate(self._ext_ids)}
        self._ids_monotonic = bool(np.all(np.diff(self._ext_ids) > 0)) if self._ext_ids.size > 1 else True
        self._n_static = len(stay_static)

        if self._use_lsh:
            self._make_lsh()
            self._snapshot_candidates()
        else:
            self._impl.build(self._arena, self._n_static)

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def query(
        self,
        k: int | None = None,
        queries: np.ndarray | None = None,
        exclude_ids: int | IdArray | None = None,
        exact: bool = False,
    ) -> Neighbours:
        """Batch toroidal-``L^p`` k-NN (``0 < p <= 1``).

        With no arguments this is the ESS inner loop: every candidate point
        queries the whole index (both tiers), **excluding itself by default**.

        Args:
            k: Neighbours per query, an integer >= 1 (``int`` or a NumPy
                integer; a float or bool raises ``TypeError``); defaults
                to the fit-time hint (2*d).
            queries: Optional ``(m, d)`` explicit queries, or one ``(d,)``
                query; default is the candidate tier (with self excluded).
            exclude_ids: Optional **per-query** point id to skip (not a global
                blacklist): ``int`` (for 1 query) or ``(m,)`` ids where
                ``exclude_ids[i]`` is skipped only for query ``i``; ``-1``
                excludes nothing. Set automatically for the default self-join.
            exact: Force the exact scan even in LSH mode (default ``False``).

        Returns:
            `Neighbours` of shape ``(m, k)``, guaranteed sorted by ascending
            toroidal ``L^p`` distance with equal-distance ties broken by
            ascending point id; rows are padded with ``-1`` / ``inf`` only when
            fewer than ``k`` live points exist.
        """
        self._check_fitted()
        if k is not None and (isinstance(k, bool) or not isinstance(k, (int, np.integer))):
            raise TypeError(f"k must be an integer, got {type(k).__name__}")
        kq = int(k) if k is not None else (self._k_hint or 2 * self._d)
        if kq < 1:
            raise ValueError("k must be >= 1")
        Q, ex = self._resolve_queries(queries, exclude_ids)
        # If deleted tombstones exist, over-fetch so stripping dead slots still fills k
        ask_k = min(self._arena.shape[0], kq + self._n_deleted) if self._n_deleted > 0 else kq
        if not exact and self.is_approximate_knn:
            if not self._use_lsh:
                self._build_lsh(self._radius_hint)
            ids, dst = self._impl.query_knn(np.ascontiguousarray(Q), ask_k, ex)
        elif self._use_lsh:
            ids, dst = knn_scan(self._arena, Q, ask_k, ex, p=self.p)
        else:
            ids, dst = self._impl.query_knn(np.ascontiguousarray(Q), ask_k, ex)
        return self._finish_knn_output(ids, dst, kq)

    @overload
    def query_radius(
        self,
        radius: float,
        queries: np.ndarray | None = ...,
        exact: bool = ...,
        *,
        pad: Literal[True],
        exclude_ids: int | IdArray | None = ...,
    ) -> Neighbours: ...

    @overload
    def query_radius(
        self,
        radius: float,
        queries: np.ndarray | None = ...,
        exact: bool = ...,
        pad: Literal[False] = ...,
        exclude_ids: int | IdArray | None = ...,
    ) -> list[Neighbours]: ...

    def query_radius(
        self,
        radius: float,
        queries: np.ndarray | None = None,
        exact: bool = False,
        pad: bool = False,
        exclude_ids: int | IdArray | None = None,
    ) -> list[Neighbours] | Neighbours:
        """Batch range query: live points within closed toroidal ``L^p`` ball ``<= radius``.

        Args:
            radius: Inclusive toroidal-``L^p`` cutoff (``>= 0``; ``inf``
                returns every live point; NaN or negative raises ``ValueError``).
            queries: Optional ``(m, d)`` or ``(d,)`` queries; default is the
                candidate tier.
            exact: Force the exact scan even in LSH mode.
            pad: Return dense ``(m, width)`` `Neighbours` instead of a ragged
                list. For zero-padding overhead prefer :meth:`query_radius_csr`.
            exclude_ids: Optional **per-query** point id to skip (not a global
                blacklist): ``int`` or ``(m,)`` where ``exclude_ids[i]`` is
                skipped only for query ``i`` (``-1`` excludes nothing).

        Returns:
            With ``pad=True``: one `Neighbours` of shape ``(m, width)``.
            Otherwise one `Neighbours` per query, ragged and sorted by
            ascending ``L^p`` distance (ties by ascending id).
        """
        csr = self.query_radius_csr(radius, queries=queries, exact=exact, exclude_ids=exclude_ids)
        m = csr.indptr.shape[0] - 1
        if pad:
            return csr_to_padded(csr.indptr, csr.ids, csr.distances, m)
        return [
            Neighbours(csr.ids[csr.indptr[i] : csr.indptr[i + 1]], csr.distances[csr.indptr[i] : csr.indptr[i + 1]])
            for i in range(m)
        ]

    def query_radius_csr(
        self,
        radius: float,
        queries: np.ndarray | None = None,
        exact: bool = False,
        exclude_ids: int | IdArray | None = None,
    ) -> CSRNeighbours:
        """Batch range query returning CSR ``CSRNeighbours(indptr, ids, distances)``.

        Each row slice ``indptr[i] : indptr[i + 1]`` is sorted by ascending
        toroidal ``L^p`` distance with ties broken by ascending point id.
        ``exclude_ids`` is **per-query, not a global blacklist** (``exclude_ids[i]``
        is skipped only for query ``i``; ``-1`` skips nothing).
        """
        self._check_fitted()
        radius = float(radius)
        if not radius >= 0.0:  # also catches NaN
            raise ValueError(f"radius must be >= 0 (inf allowed), got {radius}")
        Q, ex = self._resolve_queries(queries, exclude_ids)
        if not exact and self.is_approximate_radius:
            if not self._use_lsh:
                self._build_lsh(radius)
            indptr, ids, dst = self._impl.query_radius(np.ascontiguousarray(Q), radius, ex)
        elif self._use_lsh:
            indptr, ids, dst = radius_scan(self._arena, Q, radius, ex, p=self.p)
        else:
            indptr, ids, dst = self._impl.query_radius(np.ascontiguousarray(Q), radius, ex)
        return self._finish_csr_output(indptr, ids, dst)

    # ------------------------------------------------------------------ #
    # Tuning and implementation selection
    # ------------------------------------------------------------------ #

    def _tune(self, radius: float | None) -> None:
        """Set (B, K, L) from the workload hints; explicit args always win."""
        n, d, k = self.n_points, self._d, self._k_hint or 2 * self._d

        q = self._arena[self._rng.choice(n, min(_TUNE_QUERIES, n), replace=False)]
        ref = self._arena[self._rng.choice(n, min(_TUNE_REFERENCE, n), replace=False)]
        if radius is not None:
            r_hat = float(radius)
            delta = (
                max(1e-9, r_hat / d) if self.p == 1.0 else max(1e-9, (r_hat / (d ** (1.0 / self.p))) * (self.p**-0.32))
            )
            gaps = None if self.num_tables is not None else _ball_gaps(q, ref, r_hat, self.p)
        else:
            # Neighbour scale: k-th NN distance of a sample against a sample.
            # This is a k-NN query, so it is served by the k-NN kernel.
            #
            # It used to compute the full (256 x 8192) distance block in
            # NumPy and partition it, and that was **95% of an LSH fit** --
            # 1.975 s of 2.078 s at n=16384, d=100, against 31 ms for the
            # Rust index build it exists to configure. The LSH machinery was
            # never the slow part; choosing its radius was.
            #
            # The per-dimension gaps come from the neighbours' ids, not from
            # a distance: a hash collision depends on the 1-D gaps whatever
            # the metric that ranked the neighbour.
            #
            # `r_hat` is quantised because the two paths must agree exactly.
            # `brute_knn` reassociates (the algebraic float methods) where
            # `exact_knn` sums in NumPy's order, so they differ in the last
            # bits -- and `r_hat` feeds `round(0.3 / delta)`, where a boundary
            # case would pick a different `B` and build entirely different
            # tables. A wheel with the compiled kernel would then disagree
            # with a pure-Python install, which is the one contract this file
            # cannot break. Twelve digits is far below anything a radius
            # estimated from a random sample can resolve and far above where
            # the two paths part.
            kk = min(k, ref.shape[0] - 1)
            ids = knn_scan(ref, q, kk + 1, p=self.p)[0]
            r_hat = float(f"{float(np.median(_torus_gaps(q, ref[ids[:, kk]]).sum(axis=1))):.12e}")
            delta = max(1e-9, r_hat / d)  # mean per-dimension neighbour distance
            # `ref` is a sample of the index, so its k-th neighbour is farther
            # out than the index's: the same rank scaled by the sampling rate.
            rank = int(np.clip(round(k * ref.shape[0] / n), 1, kk))
            gaps = _torus_gaps(q, ref[ids[:, rank]])

        # B: want per-dim collision 1-B*delta comfortably positive; high-d
        # concentration (large delta) pushes B to its coarsest value 2.
        B = self.resolution if self.resolution is not None else int(np.clip(round(0.3 / delta), 2, 8))

        target = self.target_bucket_size if self.target_bucket_size is not None else max(32, k)
        if self.dims_per_table is not None:
            K = self.dims_per_table
        else:
            K = round(np.log(max(2.0, n / target)) / np.log(B))
        K = max(1, min(K, int(62 // np.log2(B))))  # key fits in int64

        if self.num_tables is not None:
            L = self.num_tables
        else:
            auto = _AUTO_RECALL if self.p == 1.0 else _AUTO_RECALL_LP
            goal = auto if self.recall == "auto" else float(self.recall)
            assert gaps is not None  # set on every path that reaches tuning L
            K, L = self._plan_tables(_wall_profile(gaps, B), K, goal)
        self._B, self._K, self._L = B, K, L
        self._tuned_n = n
        self._drift_limit = _DRIFT_FRACTION * d * delta

        self._S = self._rng.integers(0, d, size=(L, K))
        self._U = self._rng.random((L, K))
        self._pw = B ** np.arange(K, dtype=np.int64)
        logger.info("tuned: n=%d d=%d r_hat=%.3f -> B=%d K=%d L=%d", n, d, r_hat, B, K, L)

    def _reach(self, wall: Any, K: int, m: int, goal: float) -> tuple[int, float]:
        """Fewest tables, up to `_MAX_TABLES`, reaching ``goal``; and the recall they predict."""
        hit = _hit_rate(wall, K, m)
        tables = np.arange(1, _MAX_TABLES + 1)
        # Rounded so the last bits of a sampled gap cannot move L across backends.
        reach = np.round((1.0 - (1.0 - hit[None, :]) ** tables[:, None]).mean(axis=1), 9)
        L = int(np.searchsorted(reach, goal) + 1)
        L = min(max(L, 4 if self.recall == "auto" else 1), _MAX_TABLES)
        return L, float(reach[L - 1])

    def _plan_tables(self, wall: Any, K: int, goal: float) -> tuple[int, int]:
        """Choose (K, L), and the probe count when it is ``"auto"``, for ``goal``.

        Past the table cap a shallower hash is the cheap way back to the goal:
        buckets double per digit dropped, but the tables needed fall faster,
        and the memory falls with them. When 1-wall probing across the allowed
        depths still caps, ``_DEEP_PROBES`` adds 2-wall probes. Below the cap,
        probes that the goal does not need are dropped; a probe costs a bucket
        scan per table.
        """
        depths = [K] if self.dims_per_table is not None else [k for k in range(K, K - 4, -1) if k >= 1]
        if self._auto_probes:
            cands = [(k, m) for k in depths for m in dict.fromkeys((min(_DEFAULT_PROBES, k), min(_DEEP_PROBES, k)))]
            cands += [(k, _DEEP_PROBES) for k in depths if _DEEP_PROBES > k]
        else:
            cands = [(k, self.probes) for k in depths]
        best: tuple[int, int, int, float] | None = None
        for k, m in cands:
            L, reach = self._reach(wall, k, m, goal)
            plan = (k, m, L, reach)
            if reach >= goal:
                best = plan
                break
            if best is None or reach > best[3]:
                best = plan
        assert best is not None
        k, m, L, reach = best
        if self._auto_probes and (k, m) == (K, min(_DEFAULT_PROBES, K)):
            for fewer in range(m):
                L_f, reach_f = self._reach(wall, K, fewer, goal)
                if L_f <= L and reach_f >= reach - 0.01:
                    m, L, reach = fewer, L_f, reach_f
                    break
        self.probes = m
        self._expected_recall = reach
        return k, L

    def _threshold(self, mode: Literal["knn", "radius"] | None = None) -> int:
        """Mode-specific or global brute_threshold, else the backend's crossover."""
        if mode == "knn" and self.brute_threshold_knn is not None:
            return self.brute_threshold_knn
        if mode == "radius" and self.brute_threshold_radius is not None:
            return self.brute_threshold_radius
        if self.brute_threshold is not None:
            return self.brute_threshold
        if _resolve(self.backend)[0] == "python":
            return _BRUTE_PYTHON
        rows = _CROSSOVER[(mode or "knn", self.p < 1.0)]
        return next(n for top, n in rows if self._d <= top)

    def _can_retune(self) -> bool:
        """Whether at least one LSH parameter is auto-tuned rather than pinned."""
        return self.resolution is None or self.dims_per_table is None or self.num_tables is None

    def _snapshot_candidates(self) -> None:
        """Record a candidate reference slice to measure subsequent update drift."""
        if self.n_candidates > 0:
            take = min(_TUNE_QUERIES, self.n_candidates)
            self._cand_ref = self._arena[self._n_static : self._n_static + take].copy()
        else:
            self._cand_ref = None

    def _build_lsh(self, radius: float | None) -> None:
        """Tune and instantiate the LSH backend from the current arena."""
        self._use_lsh = True
        self._tune(radius)
        self._make_lsh()
        self._snapshot_candidates()

    def _make_lsh(self) -> None:
        """Instantiate the LSH implementation and build both tiers."""
        name, cls = _resolve(self.backend)
        self.backend_name = name
        if self.p == 1.0:
            self._impl = cls(self._B, self._K, self._L, self.probes, self._S, self._U, self.query_block_size or 0)
        else:
            self._impl = cls(
                self._B, self._K, self._L, self.probes, self._S, self._U, self.query_block_size or 0, self.p
            )
        self._impl.build(np.ascontiguousarray(self._arena), self._n_static)
        logger.info("LSH implementation: %s", name)

    # ------------------------------------------------------------------ #
    # Helpers & introspection
    # ------------------------------------------------------------------ #

    def _resolve_live_slots(self, ext_ids: np.ndarray) -> np.ndarray:
        """Map external IDs to internal arena slots; raise KeyError if any ID is absent/deleted."""
        n_slots = self._arena.shape[0]
        slots = np.empty(ext_ids.size, dtype=np.int64)
        if self._id_to_slot is None:
            for i, eid in enumerate(ext_ids):
                v = int(eid)
                if v < 0 or v >= n_slots or (self._alive is not None and not self._alive[v]):
                    raise KeyError(f"point id {v} not in index")
                slots[i] = v
        else:
            for i, eid in enumerate(ext_ids):
                v = int(eid)
                s = self._id_to_slot.get(v)
                if s is None or (self._alive is not None and not self._alive[s]):
                    raise KeyError(f"point id {v} not in index")
                slots[i] = s
        return slots

    def _finish_knn_output(self, ids: np.ndarray, dst: np.ndarray, kq: int) -> Neighbours:
        """Filter deleted slots and remap internal slots -> external IDs (zero-copy fast path)."""
        if self._alive is None and self._ext_ids is None:
            return Neighbours(ids, dst)
        m = ids.shape[0]
        if self._alive is not None:
            out_ids = np.full((m, kq), -1, dtype=np.int64)
            out_dst = np.full((m, kq), np.inf, dtype=np.float64)
            for i in range(m):
                row_id = ids[i]
                valid = (row_id >= 0) & self._alive[np.maximum(row_id, 0)]
                kept = np.flatnonzero(valid)[:kq]
                cnt = kept.size
                if cnt:
                    out_ids[i, :cnt] = row_id[kept]
                    out_dst[i, :cnt] = dst[i, kept]
            ids, dst = out_ids, out_dst
        if self._ext_ids is not None:
            mapped = np.where(ids >= 0, self._ext_ids[np.maximum(ids, 0)], -1)
            if not self._ids_monotonic:
                for i in range(m):
                    valid = mapped[i] >= 0
                    cnt = int(np.count_nonzero(valid))
                    if cnt > 1:
                        order = np.lexsort((mapped[i, :cnt], dst[i, :cnt]))
                        mapped[i, :cnt] = mapped[i, :cnt][order]
                        dst[i, :cnt] = dst[i, :cnt][order]
            return Neighbours(mapped, dst)
        return Neighbours(ids, dst)

    def _finish_csr_output(self, indptr: np.ndarray, ids: np.ndarray, dst: np.ndarray) -> CSRNeighbours:
        """Filter deleted slots and remap internal slots -> external IDs in CSR output."""
        if self._alive is None and self._ext_ids is None:
            return CSRNeighbours(indptr, ids, dst)
        if self._alive is not None:
            keep = self._alive[ids] if ids.size else np.empty(0, dtype=bool)
            m = indptr.shape[0] - 1
            new_indptr = np.zeros(m + 1, dtype=np.int64)
            if keep.size:
                csum = np.empty(keep.size + 1, dtype=np.int64)
                csum[0] = 0
                np.cumsum(keep, out=csum[1:])
                new_indptr = csum[indptr]
            ids = ids[keep]
            dst = dst[keep]
            indptr = new_indptr
        if self._ext_ids is not None and ids.size:
            ids = self._ext_ids[ids]
            if not self._ids_monotonic:
                m = indptr.shape[0] - 1
                ids = ids.copy()
                dst = dst.copy()
                for i in range(m):
                    s, e = int(indptr[i]), int(indptr[i + 1])
                    if e - s > 1:
                        order = np.lexsort((ids[s:e], dst[s:e]))
                        ids[s:e] = ids[s:e][order]
                        dst[s:e] = dst[s:e][order]
        return CSRNeighbours(indptr, ids, dst)

    def _resolve_queries(self, queries, exclude_ids):
        if queries is None:
            if self.n_candidates == 0:
                raise ValueError("no candidate tier; pass explicit queries")
            Q = self._arena[self._n_static :]
            ex = np.arange(self._n_static, self._arena.shape[0], dtype=np.int64)
        else:
            Q = np.atleast_2d(_to_torus(queries))
            if Q.ndim != 2:
                raise ValueError(f"queries must be (m, d) or (d,); got shape {Q.shape}")
            if Q.shape[1] != self._d:
                raise ValueError(f"queries must have {self._d} dimensions")
            ex = None
        if exclude_ids is not None:
            ex_ext, _ = _parse_id_arg(exclude_ids)
            if ex_ext.shape != (Q.shape[0],):
                raise ValueError("exclude_ids must have one id per query")
            if self._id_to_slot is None:
                n_slots = self._arena.shape[0]
                if ex_ext.size and (ex_ext.min() < -1 or ex_ext.max() >= n_slots):
                    raise ValueError(f"exclude_ids must be in [-1, {n_slots}); -1 excludes nothing")
                ex = ex_ext
            else:
                ex = np.full(ex_ext.shape, -1, dtype=np.int64)
                for i, eid in enumerate(ex_ext):
                    v = int(eid)
                    if v == -1:
                        continue
                    slot = self._id_to_slot.get(v)
                    if slot is None:
                        raise ValueError(f"exclude_ids entry {v} is not a known point id (-1 excludes nothing)")
                    ex[i] = slot
        return Q, ex

    def _as_batch(self, points) -> np.ndarray:
        if points is None:
            return np.empty((0, self._d))
        P = np.atleast_2d(_to_torus(points))
        if P.ndim != 2 or P.shape[1] != self._d:
            raise ValueError(f"points must have {self._d} dimensions")
        return P

    def _check_fitted(self) -> None:
        if self._arena.size == 0 or self.n_points == 0:
            raise RuntimeError("index is empty; call fit(), create(), or add() first")

    # ------------------------------------------------------------------ #
    # Collection protocol & properties
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return self._arena.shape[0] - self._n_deleted

    def __bool__(self) -> bool:
        return len(self) > 0

    def __contains__(self, point_id: object) -> bool:
        if isinstance(point_id, bool) or not isinstance(point_id, (int, np.integer)):
            return False
        v = int(point_id)
        if self._id_to_slot is None:
            return 0 <= v < self._arena.shape[0] and (self._alive is None or bool(self._alive[v]))
        slot = self._id_to_slot.get(v)
        return slot is not None and (self._alive is None or bool(self._alive[slot]))

    def __getitem__(self, point_ids: Any) -> np.ndarray:
        self._check_fitted()
        ext_ids, is_scalar = _parse_id_arg(point_ids)
        slots = self._resolve_live_slots(ext_ids)
        return self._arena[slots[0]] if is_scalar else self._arena[slots]

    def __delitem__(self, point_ids: Any) -> None:
        self.delete(point_ids)

    def __iter__(self):
        return (int(eid) for eid in self.ids)

    def __repr__(self) -> str:
        return (
            f"ToroidalNN(n={len(self)}, d={self._d}, p={self.p}, "
            f"backend={self.backend_name or self.backend!r}, L={self.n_tables})"
        )

    @property
    def ids(self) -> IdArray:
        """Live external point IDs (``static_ids`` followed by ``candidate_ids``)."""
        if self._arena.size == 0:
            return np.empty(0, dtype=np.int64)
        all_ids = self._ext_ids if self._ext_ids is not None else np.arange(self._arena.shape[0], dtype=np.int64)
        return all_ids[self._alive] if self._alive is not None else all_ids.copy()

    @property
    def static_ids(self) -> IdArray:
        """Live external point IDs in the static tier, in tier order."""
        if self._n_static == 0:
            return np.empty(0, dtype=np.int64)
        all_ids = (
            self._ext_ids[: self._n_static] if self._ext_ids is not None else np.arange(self._n_static, dtype=np.int64)
        )
        return all_ids[self._alive[: self._n_static]] if self._alive is not None else all_ids.copy()

    @property
    def candidate_ids(self) -> IdArray:
        """Live external point IDs in the candidate tier, in :attr:`candidates` order."""
        n_slots = self._arena.shape[0]
        if self._n_static >= n_slots:
            return np.empty(0, dtype=np.int64)
        all_ids = (
            self._ext_ids[self._n_static :]
            if self._ext_ids is not None
            else np.arange(self._n_static, n_slots, dtype=np.int64)
        )
        return all_ids[self._alive[self._n_static :]] if self._alive is not None else all_ids.copy()

    @property
    def points(self) -> np.ndarray:
        """Coordinates of all live indexed points, shape ``(len(self), d)``."""
        if self._arena.size == 0:
            return np.empty((0, self._d), dtype=np.float64)
        return self._arena[self._alive] if self._alive is not None else self._arena

    @property
    def n_points(self) -> int:
        """Total live indexed points."""
        return self._arena.shape[0] - self._n_deleted

    @property
    def n_static(self) -> int:
        """Points in the static tier (anchors; never move)."""
        return self._n_static

    @property
    def n_candidates(self) -> int:
        """Points in the candidate tier (moved by ``update``)."""
        return self._arena.shape[0] - self._n_static

    @property
    def candidates(self) -> np.ndarray:
        """Current candidate-tier coordinates (view)."""
        return self._arena[self._n_static :]

    @property
    def dimensions(self) -> int:
        """Dimensionality ``d`` of the indexed space."""
        return self._d

    @property
    def is_approximate(self) -> bool:
        """True when LSH tables are currently built; False while only the exact brute index is active."""
        return self._use_lsh

    @property
    def is_approximate_knn(self) -> bool:
        """True when :meth:`query` (with ``exact=False``) routes through LSH (``n_points > threshold('knn')``)."""
        return self._arena.size > 0 and self.n_points > self._threshold("knn")

    @property
    def is_approximate_radius(self) -> bool:
        """True when :meth:`query_radius` / :meth:`query_radius_csr` (with ``exact=False``) route through LSH."""
        return self._arena.size > 0 and self.n_points > self._threshold("radius")

    @property
    def expected_recall(self) -> float | None:
        """Predicted chance of finding a query's hardest neighbour, None while exact or with explicit tables."""
        return self._expected_recall

    @property
    def n_tables(self) -> int:
        """Hash tables in use (0 in exact mode)."""
        return self._L if self._use_lsh else 0


def tune_thresholds(
    points: np.ndarray,
    queries: np.ndarray | None = None,
    *,
    k: int | None = None,
    radius: float | None = None,
    p: float = 1.0,
    recall: float | str = "auto",
    backend: str = "auto",
    repeats: int = 3,
    seed: int = 0,
    min_recall: float = 0.95,
    epochs: int | None = None,
) -> dict[str, int]:
    """Measure the brute/LSH crossover on a workload and return threshold overrides.

    Times exact search against the LSH backend on random subsets of ``points``
    of doubling size, up to ``len(points)``, for both k-NN and range search.
    LSH wins a size when it is faster and its recall is at least ``min_recall``.
    Each threshold is the largest size below the run of wins that reaches
    ``len(points)``, ready to splat into :class:`ToroidalNN`:

    * ``0`` when LSH wins every size.
    * ``len(points)`` when exact search wins at ``len(points)``. Nothing is
      known above that size, so exact search keeps serving up to it.

    Args:
        points: ``(n, d)`` workload points.
        queries: ``(m, d)`` queries; default is a self-join of a candidate
            slice of each subset.
        k: Neighbours per query; default ``2 * d``.
        radius: Range-query radius; default the median k-th distance of each
            subset.
        p, recall, backend: As in :class:`ToroidalNN`.
        repeats: Timing repeats per measurement; the fastest counts.
        seed: Seeds the subsets and the indexes.
        min_recall: Recall LSH must reach to win a size.
        epochs: Queries served per fit, when the index is rebuilt that often:
            a fit's time is shared among them. Default ignores fit time.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or int(repeats) < 1:
        raise ValueError(f"repeats must be an integer >= 1, got {repeats!r}")
    if epochs is not None and (isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 1):
        raise ValueError(f"epochs must be an integer >= 1, got {epochs!r}")
    rep = int(repeats)
    P = np.atleast_2d(_to_torus(points))
    if P.ndim != 2 or P.shape[0] < 2:
        raise ValueError("points must be an (n, d) array with n >= 2")
    n, d = P.shape
    if k is not None and k < 1:
        raise ValueError("k must be >= 1")
    Q = None
    if queries is not None:
        Q = np.atleast_2d(_to_torus(queries))
        if Q.ndim != 2 or Q.shape[1] != d:
            raise ValueError(f"queries must have {d} dimensions")

    def timed(call: Any, *args: Any, **kwargs: Any) -> tuple[float, Any]:
        fastest, out = float("inf"), None
        for _ in range(rep):
            t0 = perf_counter()
            out = call(*args, **kwargs)
            fastest = min(fastest, perf_counter() - t0)
        return fastest, out

    def hit_rate(got: Any, want: Any) -> float:
        hits = sum(np.intersect1d(g, w).size for g, w in zip(got, want, strict=True))
        return hits / max(1, sum(w.size for w in want))

    def build(pts: np.ndarray, m: int, threshold: int, kq: int, r: float | None) -> tuple[ToroidalNN, float]:
        nn = ToroidalNN(seed=seed, brute_threshold=threshold, backend=backend, recall=recall, p=p)
        cand = None if m == 0 else pts[pts.shape[0] - m :]
        t0 = perf_counter()
        nn.fit(pts[: pts.shape[0] - m], cand, k=kq, radius=r)
        return nn, perf_counter() - t0

    order = np.random.default_rng(seed).permutation(n)
    sizes = [n]
    while sizes[-1] // 2 >= 256:
        sizes.append(sizes[-1] // 2)

    knn_wins = radius_wins = True
    best = {"brute_threshold_knn": 0, "brute_threshold_radius": 0}
    for size in sizes:  # largest first: a threshold is the first size LSH loses
        pts = P[order[:size]]
        m = 0 if Q is not None else min(256, max(1, size // 4))
        kq = min(int(k) if k is not None else 2 * d, size - 1)
        brute, _ = build(pts, m, size + 1, kq, None)

        lsh, fit_s = build(pts, m, 0, kq, None)
        t_exact, (want_ids, want_dst) = timed(brute.query, k=kq, queries=Q)
        t_lsh, (got_ids, _) = timed(lsh.query, k=kq, queries=Q)
        share = 0.0 if epochs is None else fit_s / epochs
        knn_wins = knn_wins and t_lsh + share < t_exact and hit_rate(got_ids, want_ids) >= min_recall
        if not knn_wins and best["brute_threshold_knn"] == 0:
            best["brute_threshold_knn"] = size

        r_q = float(radius) if radius is not None else float(np.median(want_dst[:, -1]))
        lsh, fit_s = build(pts, m, 0, kq, r_q)
        t_exact, want = timed(brute.query_radius, r_q, queries=Q)
        t_lsh, got = timed(lsh.query_radius, r_q, queries=Q)
        share = 0.0 if epochs is None else fit_s / epochs
        radius_wins = (
            radius_wins
            and t_lsh + share < t_exact
            and hit_rate([g.ids for g in got], [w.ids for w in want]) >= min_recall
        )
        if not radius_wins and best["brute_threshold_radius"] == 0:
            best["brute_threshold_radius"] = size
    return best

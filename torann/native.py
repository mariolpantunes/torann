"""Public backend-agnostic geometric kernels (Rust-accelerated with NumPy fallbacks).

Callers should import from ``torann.native`` instead of ``torann.rust``: every
function here uses the compiled Rust extension when available and transparently
falls back to an equivalent NumPy implementation otherwise, so callers never
need to check ``torann.rust.AVAILABLE`` or maintain parallel fallback code.
"""

from __future__ import annotations

import numpy as np

from . import brute, rust

__all__ = ["pairwise_lp", "weighted_directions", "weighted_directions_csr"]


def _weighted_directions_numpy(
    points: np.ndarray,
    queries: np.ndarray,
    ids: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for dense weighted toroidal-L1 unit directions."""
    n, d = points.shape
    m, k = ids.shape
    nw = weights.shape[0]
    if nw == 0 or m == 0 or d == 0 or k == 0:
        return np.zeros((nw, m, d), dtype=np.float64)
    valid = (ids >= 0) & (ids < n)
    safe = np.where(valid, ids, 0)
    disp = queries[:, None, :] - points[safe]
    disp -= np.round(disp)
    grad = np.sign(disp)
    norms = np.abs(grad).sum(axis=2, keepdims=True)
    dirs = grad / np.maximum(norms, 1e-9)
    out = np.empty((nw, m, d), dtype=np.float64)
    for t in range(nw):
        ww = np.where(valid, weights[t], 0.0)
        np.sum(dirs * ww[..., None], axis=1, out=out[t])
    return out


def _weighted_directions_csr_numpy(
    points: np.ndarray,
    queries: np.ndarray,
    indptr: np.ndarray,
    ids: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for CSR weighted toroidal-L1 unit directions."""
    n, d = points.shape
    m = queries.shape[0]
    nw = weights.shape[0]
    nnz = ids.shape[0]
    out = np.zeros((nw, m, d), dtype=np.float64)
    if nw == 0 or m == 0 or d == 0 or nnz == 0:
        return out
    counts = np.diff(indptr)
    row_idx = np.repeat(np.arange(m, dtype=np.int64), counts)
    valid = (ids >= 0) & (ids < n)
    if not np.any(valid):
        return out
    v_rows = row_idx[valid]
    v_ids = ids[valid]
    disp = queries[v_rows] - points[v_ids]
    disp -= np.round(disp)
    grad = np.sign(disp)
    norms = np.abs(grad).sum(axis=1, keepdims=True)
    dirs = grad / np.maximum(norms, 1e-9)
    for t in range(nw):
        ww = weights[t, valid]
        np.add.at(out[t], v_rows, dirs * ww[:, None])
    return out


def weighted_directions(
    points: np.ndarray,
    queries: np.ndarray,
    ids: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Weighted sum of toroidal-L1 unit directions over a dense ``(m, k)`` neighbour table.

    For each query ``i`` and valid neighbour ``j = ids[i, c]`` (entries ``< 0``
    or ``>= n`` are ignored as padding), computes the wrapped displacement
    ``disp = q[i] - points[j] - round(q[i] - points[j])`` (half-to-even),
    the L1 unit direction ``sign(disp) / max(||sign(disp)||_1, 1e-9)``, and
    accumulates it with ``weights``.

    Args:
        points: ``(n, d)`` float64 point coordinates.
        queries: ``(m, d)`` float64 query coordinates.
        ids: ``(m, k)`` int64 neighbour indices (``-1`` for padding).
        weights: ``(w, m, k)`` or ``(m, k)`` float64 weights.

    Returns:
        ``(w, m, d)`` float64 when ``weights`` is 3-D, or ``(m, d)`` when
        ``weights`` is 2-D.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    qs = np.ascontiguousarray(queries, dtype=np.float64)
    idv = np.ascontiguousarray(ids, dtype=np.int64)
    wv = np.ascontiguousarray(weights, dtype=np.float64)
    if pts.ndim != 2 or qs.ndim != 2:
        raise ValueError("points and queries must be 2-D arrays")
    if idv.ndim != 2:
        raise ValueError("ids must be a 2-D (m, k) array")
    squeeze = wv.ndim == 2
    if squeeze:
        wv = wv[None, :, :]
    elif wv.ndim != 3:
        raise ValueError("weights must be (w, m, k) or (m, k)")
    if qs.shape[1] != pts.shape[1]:
        raise ValueError("points and queries must have the same number of columns")
    if idv.shape[0] != qs.shape[0]:
        raise ValueError("ids must have one row per query")
    if wv.shape[1:] != idv.shape:
        raise ValueError("weights must match ids shape (m, k)")

    if rust.weighted_directions is not None:
        res = rust.weighted_directions(pts, qs, idv, wv)
    else:
        res = _weighted_directions_numpy(pts, qs, idv, wv)
    return res[0] if squeeze else res


def weighted_directions_csr(
    points: np.ndarray,
    queries: np.ndarray,
    indptr: np.ndarray,
    ids: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Weighted sum of toroidal-L1 unit directions directly over a CSR neighbour list.

    Eliminates dense padding and Python repacking for :meth:`ToroidalNN.query_radius_csr`
    outputs. Uses the exact same wrap (half-to-even), sign, and ``1e-9`` norm
    floor as :func:`weighted_directions`. Empty rows (degree 0) return a zero
    vector. Parallelism is managed internally by the Rust kernel.

    Args:
        points: ``(n, d)`` float64 point coordinates.
        queries: ``(m, d)`` float64 query coordinates.
        indptr: ``(m + 1,)`` int64 CSR row offsets.
        ids: ``(nnz,)`` int64 flat neighbour indices.
        weights: ``(nnz,)`` or ``(w, nnz)`` float64 weights.

    Returns:
        ``(m, d)`` float64 when ``weights`` is 1-D, or ``(w, m, d)`` when
        ``weights`` is 2-D.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    qs = np.ascontiguousarray(queries, dtype=np.float64)
    ip = np.ascontiguousarray(indptr, dtype=np.int64)
    idv = np.ascontiguousarray(ids, dtype=np.int64)
    wv = np.ascontiguousarray(weights, dtype=np.float64)
    if pts.ndim != 2 or qs.ndim != 2:
        raise ValueError("points and queries must be 2-D arrays")
    if qs.shape[1] != pts.shape[1]:
        raise ValueError("points and queries must have the same number of columns")
    if ip.ndim != 1 or ip.shape[0] != qs.shape[0] + 1:
        raise ValueError("indptr must be 1-D of length m + 1")
    if idv.ndim != 1:
        raise ValueError("ids must be a 1-D (nnz,) array")
    squeeze = wv.ndim == 1
    if squeeze:
        wv = wv[None, :]
    elif wv.ndim != 2:
        raise ValueError("weights must be (nnz,) or (w, nnz)")
    if wv.shape[1] != idv.shape[0]:
        raise ValueError("weights length must match ids (nnz)")
    if ip.size > 1 and (int(ip[0]) < 0 or bool(np.any(np.diff(ip) < 0)) or int(ip[-1]) > idv.shape[0]):
        raise ValueError("indptr entries must be monotonic within [0, nnz]")

    if rust.weighted_directions_csr is not None:
        res = rust.weighted_directions_csr(pts, qs, ip, idv, wv)
    else:
        res = _weighted_directions_csr_numpy(pts, qs, ip, idv, wv)
    return res[0] if squeeze else res


def pairwise_lp(
    queries: np.ndarray,
    points: np.ndarray,
    p: float = 1.0,
    *,
    rooted: bool = True,
) -> np.ndarray:
    r"""Pairwise toroidal ``L^p`` distance matrix between ``queries`` and ``points``.

    Args:
        queries: ``(m, d)`` float64 query coordinates in ``[0, 1)``.
        points: ``(n, d)`` float64 point coordinates in ``[0, 1)``.
        p: Finite positive exponent (default ``1.0``).
        rooted: When ``True`` (default), returns the true toroidal ``L^p``
            distance $(\sum_k \delta_k^p)^{1/p}$. When ``False``, returns the
            rank-equivalent un-rooted sum $\sum_k \delta_k^p$.

    Returns:
        ``(m, n)`` float64 distance matrix.
    """
    p_val = brute._validate_p(p)
    qs = np.ascontiguousarray(queries, dtype=np.float64)
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if qs.ndim != 2 or pts.ndim != 2:
        raise ValueError("queries and points must be 2-D arrays")
    if qs.shape[1] != pts.shape[1]:
        raise ValueError(f"points must have {qs.shape[1]} dimensions, got {pts.shape[1]}")
    if rust.pairwise_lp is not None:
        return rust.pairwise_lp(qs, pts, p_val, bool(rooted))
    return brute.pairwise_lp(qs, pts, p=p_val, rooted=bool(rooted))

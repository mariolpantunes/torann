"""ESS contract, torann.native, and API-hardening tests (issues #6 and #7)."""

from __future__ import annotations

import unittest
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

import torann
from torann import CSRNeighbours, ToroidalNN, native, rust


def _dense_ref_directions(pts: np.ndarray, q: np.ndarray, ids: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Reference toroidal L1 unit-direction weighted sum matching Rust."""
    valid = ids >= 0
    safe = np.where(valid, ids, 0)
    disp = q[:, None, :] - pts[safe]
    disp -= np.round(disp)
    grad = np.sign(disp)
    norms = np.abs(grad).sum(axis=2, keepdims=True)
    dirs = grad / np.maximum(norms, 1e-9)
    out = []
    for t in range(w.shape[0]):
        ww = np.where(valid, w[t], 0.0)
        out.append(np.sum(dirs * ww[..., None], axis=1))
    return np.stack(out)


def _csr_from_dense(ids: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack dense (m, k) ids with -1 padding and (nw, m, k) weights into CSR."""
    m = ids.shape[0]
    nw = w.shape[0]
    indptr = np.zeros(m + 1, dtype=np.int64)
    flat_ids: list[np.ndarray] = []
    flat_w: list[list[np.ndarray]] = [[] for _ in range(nw)]
    for i in range(m):
        mask = ids[i] >= 0
        row_ids = ids[i, mask]
        flat_ids.append(row_ids)
        for t in range(nw):
            flat_w[t].append(w[t, i, mask])
        indptr[i + 1] = indptr[i] + row_ids.size
    cid = np.concatenate(flat_ids) if flat_ids else np.empty(0, dtype=np.int64)
    cw = np.stack([np.concatenate(fw) if fw else np.empty(0) for fw in flat_w])
    return indptr, cid, cw


class TestNativeNamespace(unittest.TestCase):
    """Public backend-agnostic torann.native kernels (Rust + NumPy fallback)."""

    def test_public_exports_and_all(self):
        self.assertIn("native", torann.__all__)
        for name in (
            "weighted_directions",
            "weighted_directions_all",
            "weighted_directions_csr",
            "pairwise_lp",
            "min_lp_distance",
        ):
            self.assertIn(name, native.__all__)
            self.assertTrue(callable(getattr(native, name)))

    def test_weighted_directions_csr_matches_dense_rust_and_fallback(self):
        rng = np.random.default_rng(123)
        for n, m, d, k, nw in (
            (120, 40, 10, 6, 1),
            (300, 100, 64, 16, 2),
            (250, 80, 100, 20, 1),
            (50, 15, 3, 5, 2),
        ):
            pts = np.ascontiguousarray(rng.random((n, d)))
            q = np.ascontiguousarray(rng.random((m, d)))
            ids = rng.integers(-1, n, (m, k)).astype(np.int64)
            # Force some completely empty rows (degree 0)
            ids[0, :] = -1
            ids[-1, :] = -1
            w = rng.standard_normal((nw, m, k))
            expected = _dense_ref_directions(pts, q, ids, w)
            indptr, cid, cw = _csr_from_dense(ids, w)

            # Multi-weight (nw, nnz) -> (nw, m, d)
            got = native.weighted_directions_csr(pts, q, indptr, cid, cw)
            np.testing.assert_allclose(got, expected, atol=1e-12)
            np.testing.assert_array_equal(got[:, 0, :], 0.0)
            np.testing.assert_array_equal(got[:, -1, :], 0.0)

            # Single-weight 1-D (nnz,) -> (m, d)
            got_1d = native.weighted_directions_csr(pts, q, indptr, cid, cw[0])
            self.assertEqual(got_1d.shape, (m, d))
            np.testing.assert_allclose(got_1d, expected[0], atol=1e-12)

            # Pure-NumPy fallback parity
            with patch.object(rust, "weighted_directions_csr", None):
                got_py = native.weighted_directions_csr(pts, q, indptr, cid, cw)
                np.testing.assert_allclose(got_py, expected, atol=1e-12)
                got_py_1d = native.weighted_directions_csr(pts, q, indptr, cid, cw[0])
                np.testing.assert_allclose(got_py_1d, expected[0], atol=1e-12)

    def test_weighted_directions_csr_edge_cases(self):
        # Coincident points give zero vector
        pts = np.array([[0.3, 0.4], [0.7, 0.8]])
        indptr = np.array([0, 1, 1], dtype=np.int64)
        cid = np.array([0], dtype=np.int64)
        w = np.array([2.5])
        out = native.weighted_directions_csr(pts, pts.copy(), indptr, cid, w)
        np.testing.assert_array_equal(out, 0.0)

        # All empty rows (nnz == 0)
        empty_indptr = np.zeros(4, dtype=np.int64)
        empty_ids = np.empty(0, dtype=np.int64)
        empty_w = np.empty(0, dtype=np.float64)
        out_empty = native.weighted_directions_csr(pts, np.zeros((3, 2)), empty_indptr, empty_ids, empty_w)
        self.assertEqual(out_empty.shape, (3, 2))
        np.testing.assert_array_equal(out_empty, 0.0)

        # Half-to-even wrap tie-breaking matches dense kernel
        pts_tie = np.array([[0.25], [0.75]])
        q_tie = np.array([[0.75]])
        indptr_tie = np.array([0, 2], dtype=np.int64)
        cid_tie = np.array([0, 1], dtype=np.int64)
        w_tie = np.ones(2)
        got_csr = native.weighted_directions_csr(pts_tie, q_tie, indptr_tie, cid_tie, w_tie)
        got_dense = native.weighted_directions(pts_tie, q_tie, np.array([[0, 1]], dtype=np.int64), np.ones((1, 1, 2)))[
            0
        ]
        np.testing.assert_array_equal(got_csr, got_dense)

    def test_csr_neighbours_method(self):
        rng = np.random.default_rng(7)
        for p in (1.0, 0.5):
            pts = rng.random((80, 8))
            nn = ToroidalNN(p=p, seed=0).fit(pts[:60], pts[60:])
            csr = nn.query_radius_csr(2.5)
            self.assertIsInstance(csr, CSRNeighbours)
            w = rng.standard_normal(csr.ids.size)
            via_method = csr.weighted_directions(nn.points, nn.candidates, w)
            via_func = native.weighted_directions_csr(nn.points, nn.candidates, csr.indptr, csr.ids, w)
            np.testing.assert_allclose(via_method, via_func, atol=1e-12)

    def test_weighted_directions_dense_fallback(self):
        rng = np.random.default_rng(9)
        pts = rng.random((40, 6))
        q = rng.random((12, 6))
        ids = rng.integers(-1, 40, (12, 5)).astype(np.int64)
        w = rng.standard_normal((2, 12, 5))
        expected = _dense_ref_directions(pts, q, ids, w)
        np.testing.assert_allclose(native.weighted_directions(pts, q, ids, w), expected, atol=1e-12)
        with patch.object(rust, "weighted_directions", None):
            np.testing.assert_allclose(native.weighted_directions(pts, q, ids, w), expected, atol=1e-12)
        # 2-D weights convenience -> (m, d)
        np.testing.assert_allclose(native.weighted_directions(pts, q, ids, w[0]), expected[0], atol=1e-12)

    def test_pairwise_lp_rooted_and_unrooted_with_fallback(self):
        rng = np.random.default_rng(42)
        q = rng.random((15, 10))
        pts = rng.random((25, 10))
        gap = np.abs(q[:, None, :] - pts[None, :, :])
        gap = np.minimum(gap, 1.0 - gap)
        for p in (0.25, 0.5, 1.0, 2.0):
            unrooted = (gap**p).sum(-1)
            rooted = unrooted ** (1.0 / p) if p != 1.0 else unrooted
            np.testing.assert_allclose(native.pairwise_lp(q, pts, p=p), rooted, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(native.pairwise_lp(q, pts, p=p, rooted=False), unrooted, rtol=1e-12, atol=1e-12)
            with patch.object(rust, "pairwise_lp", None):
                np.testing.assert_allclose(native.pairwise_lp(q, pts, p=p), rooted, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(
                    native.pairwise_lp(q, pts, p=p, rooted=False), unrooted, rtol=1e-12, atol=1e-12
                )

    def test_native_validation_and_empty_fallback_branches(self):
        pts = np.zeros((4, 3))
        q = np.zeros((2, 3))
        ids_d = np.zeros((2, 2), dtype=np.int64)
        w_d = np.ones((1, 2, 2))
        # Empty fallback inputs
        with patch.object(rust, "weighted_directions", None):
            out = native.weighted_directions(pts, q, np.empty((2, 0), dtype=np.int64), np.empty((1, 2, 0)))
            self.assertEqual(out.shape, (1, 2, 3))
        with patch.object(rust, "weighted_directions_csr", None):
            out0 = native.weighted_directions_csr(
                pts, q, np.zeros(3, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0)
            )
            self.assertEqual(out0.shape, (2, 3))
            # All out-of-range ids in CSR fallback
            out_oob = native.weighted_directions_csr(
                pts, q, np.array([0, 1, 2], dtype=np.int64), np.array([-1, 99], dtype=np.int64), np.ones(2)
            )
            np.testing.assert_array_equal(out_oob, 0.0)

        # Malformed shapes for weighted_directions
        for bad in (
            (np.zeros(3), q, ids_d, w_d),
            (pts, q, np.zeros(2, dtype=np.int64), w_d),
            (pts, q, ids_d, np.ones(2)),
            (pts, np.zeros((2, 4)), ids_d, w_d),
            (pts, np.zeros((3, 3)), ids_d, w_d),
            (pts, q, ids_d, np.ones((1, 2, 3))),
        ):
            with self.assertRaises(ValueError):
                native.weighted_directions(*bad)

        # Malformed shapes for weighted_directions_csr
        ip = np.array([0, 1, 2], dtype=np.int64)
        cid = np.array([0, 1], dtype=np.int64)
        cw = np.ones(2)
        for bad in (
            (np.zeros(3), q, ip, cid, cw),
            (pts, np.zeros((2, 4)), ip, cid, cw),
            (pts, q, np.array([0, 1], dtype=np.int64), cid, cw),
            (pts, q, ip, np.zeros((2, 1), dtype=np.int64), cw),
            (pts, q, ip, cid, np.ones((1, 1, 2))),
            (pts, q, ip, cid, np.ones(3)),
            (pts, q, np.array([0, 2, 1], dtype=np.int64), cid, cw),
        ):
            with self.assertRaises(ValueError):
                native.weighted_directions_csr(*bad)

        # Malformed shapes for pairwise_lp
        with self.assertRaises(ValueError):
            native.pairwise_lp(np.zeros(3), pts)
        with self.assertRaises(ValueError):
            native.pairwise_lp(q, np.zeros((4, 5)))

        # Malformed shapes for weighted_directions_all
        w_all = np.ones((1, 2, 4))
        for bad in (
            (np.zeros(3), q, w_all),
            (pts, np.zeros(3), w_all),
            (pts, np.zeros((2, 4)), w_all),
            (pts, q, np.ones(4)),
            (pts, q, np.ones((1, 3, 4))),
            (pts, q, np.ones((1, 2, 5))),
        ):
            with self.assertRaises(ValueError):
                native.weighted_directions_all(*bad)

        # Malformed shapes / p for min_lp_distance
        with self.assertRaises(ValueError):
            native.min_lp_distance(np.zeros(3), pts)
        with self.assertRaises(ValueError):
            native.min_lp_distance(q, np.zeros((4, 5)))
        for bad_p in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                native.min_lp_distance(q, pts, p=bad_p)

    def test_weighted_directions_all_matches_dense_rust_and_fallback(self):
        rng = np.random.default_rng(321)
        for n, m, d, nw in (
            (10, 1, 8, 1),
            (60, 30, 200, 1),
            (120, 40, 16, 2),
            (50, 15, 3, 2),
        ):
            pts = np.ascontiguousarray(rng.random((n, d)))
            q = np.ascontiguousarray(rng.random((m, d)))
            w = rng.standard_normal((nw, m, n))
            # Include exact zero-weight pairs to exercise skip path
            w[:, 0, 0] = 0.0
            ids = np.tile(np.arange(n, dtype=np.int64), (m, 1))
            expected_dense = native.weighted_directions(pts, q, ids, w)
            expected_ref = _dense_ref_directions(pts, q, ids, w)

            # 3-D weights -> (nw, m, d), bit-identical to weighted_directions
            got = native.weighted_directions_all(pts, q, w)
            self.assertEqual(got.shape, (nw, m, d))
            np.testing.assert_array_equal(got, expected_dense)
            np.testing.assert_allclose(got, expected_ref, atol=1e-12)

            # 2-D weights -> (m, d)
            got_2d = native.weighted_directions_all(pts, q, w[0])
            self.assertEqual(got_2d.shape, (m, d))
            np.testing.assert_array_equal(got_2d, expected_dense[0])

            # Pure-NumPy fallback parity
            with patch.object(rust, "weighted_directions_all", None):
                got_py = native.weighted_directions_all(pts, q, w)
                np.testing.assert_allclose(got_py, expected_ref, atol=1e-12)
                got_py_2d = native.weighted_directions_all(pts, q, w[0])
                np.testing.assert_allclose(got_py_2d, expected_ref[0], atol=1e-12)

    def test_weighted_directions_all_edge_cases(self):
        # Coincident points give zero vector
        pts = np.array([[0.3, 0.4], [0.7, 0.8]])
        w_diag = np.array([[2.5, 0.0], [0.0, 2.5]])
        out = native.weighted_directions_all(pts, pts.copy(), w_diag)
        np.testing.assert_array_equal(out, 0.0)

        # Half-to-even wrap tie-breaking matches dense kernel bit-identically
        pts_tie = np.array([[0.25], [0.75]])
        q_tie = np.array([[0.75]])
        w_tie = np.ones((1, 2))
        got_all = native.weighted_directions_all(pts_tie, q_tie, w_tie)
        got_dense = native.weighted_directions(pts_tie, q_tie, np.array([[0, 1]], dtype=np.int64), w_tie)
        np.testing.assert_array_equal(got_all, got_dense)

        # Empty shapes (both Rust and NumPy fallback)
        for empty_pts, empty_q, empty_w, expected_shape in (
            (np.empty((0, 3)), np.zeros((2, 3)), np.empty((2, 0)), (2, 3)),
            (np.zeros((2, 3)), np.empty((0, 3)), np.empty((0, 2)), (0, 3)),
            (np.zeros((2, 0)), np.zeros((3, 0)), np.ones((3, 2)), (3, 0)),
            (np.zeros((2, 3)), np.zeros((3, 3)), np.empty((0, 3, 2)), (0, 3, 3)),
        ):
            out_r = native.weighted_directions_all(empty_pts, empty_q, empty_w)
            self.assertEqual(out_r.shape, expected_shape)
            np.testing.assert_array_equal(out_r, 0.0)
            with patch.object(rust, "weighted_directions_all", None):
                out_p = native.weighted_directions_all(empty_pts, empty_q, empty_w)
                self.assertEqual(out_p.shape, expected_shape)
                np.testing.assert_array_equal(out_p, 0.0)

    def test_min_lp_distance_matches_pairwise_rust_and_fallback(self):
        rng = np.random.default_rng(77)
        for m, n, d in ((1, 10, 4), (15, 25, 10), (80, 120, 32)):
            q = np.ascontiguousarray(rng.random((m, d)))
            pts = np.ascontiguousarray(rng.random((n, d)))
            for p in (0.25, 0.5, 0.75, 1.0, 2.0):
                for rooted in (True, False):
                    expected = native.pairwise_lp(q, pts, p=p, rooted=rooted).min(axis=1)
                    got = native.min_lp_distance(q, pts, p=p, rooted=rooted)
                    self.assertEqual(got.shape, (m,))
                    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)
                    with patch.object(rust, "min_lp_distance", None):
                        got_py = native.min_lp_distance(q, pts, p=p, rooted=rooted)
                        self.assertEqual(got_py.shape, (m,))
                        np.testing.assert_allclose(got_py, expected, rtol=1e-12, atol=1e-12)

    def test_min_lp_distance_edge_cases(self):
        # Seam wrap-around and coincident point
        pts = np.array([[0.99, 0.5], [0.5, 0.5]])
        q = np.array([[0.01, 0.5], [0.5, 0.5]])
        got = native.min_lp_distance(q, pts, p=1.0, rooted=True)
        np.testing.assert_allclose(got, [0.02, 0.0], atol=1e-12)

        # Empty queries -> (0,); empty sources -> inf
        for patch_ctx in (
            nullcontext(),
            patch.object(rust, "min_lp_distance", None),
        ):
            with patch_ctx:
                out_empty_q = native.min_lp_distance(np.empty((0, 3)), np.zeros((4, 3)))
                self.assertEqual(out_empty_q.shape, (0,))
                out_empty_pts = native.min_lp_distance(np.zeros((3, 3)), np.empty((0, 3)))
                self.assertEqual(out_empty_pts.shape, (3,))
                np.testing.assert_array_equal(out_empty_pts, np.inf)


class TestAPIHardening(unittest.TestCase):
    """Hardening guarantees from GitHub issues #6 and #7."""

    def test_static_ids_and_candidate_ids_order(self):
        rng = np.random.default_rng(1)
        static = rng.random((30, 4))
        cands = rng.random((10, 4))
        nn = ToroidalNN(seed=0).fit(static, cands)
        np.testing.assert_array_equal(nn.static_ids, np.arange(0, 30, dtype=np.int64))
        np.testing.assert_array_equal(nn.candidate_ids, np.arange(30, 40, dtype=np.int64))
        np.testing.assert_array_equal(np.concatenate([nn.static_ids, nn.candidate_ids]), nn.ids)
        np.testing.assert_array_equal(nn[nn.candidate_ids], nn.candidates)

        # Promote moves old candidates to tail of static_ids; new batch becomes candidate_ids
        next_batch = rng.random((5, 4))
        nn.promote(next_batch)
        np.testing.assert_array_equal(nn.static_ids, np.arange(0, 40, dtype=np.int64))
        np.testing.assert_array_equal(nn.candidate_ids, np.arange(40, 45, dtype=np.int64))

        # Delete a static id and a candidate id: tier ids exclude dead slots
        nn.delete([2, 41])
        self.assertNotIn(2, nn.static_ids)
        self.assertNotIn(41, nn.candidate_ids)
        np.testing.assert_array_equal(np.concatenate([nn.static_ids, nn.candidate_ids]), nn.ids)

    def test_demote_moves_points_between_tiers_preserving_ids(self):
        rng = np.random.default_rng(2)
        for brute_thr in (1000, 10):  # brute and LSH regimes
            pts = rng.random((80, 6))
            nn = ToroidalNN(seed=0, brute_threshold=brute_thr).fit(pts[:60], pts[60:])
            orig_pts = {int(pid): nn[int(pid)].copy() for pid in nn.ids}

            # Demote 5 static points into the candidate tier
            to_demote = np.array([3, 10, 0, 59, 25], dtype=np.int64)
            nn.demote(to_demote)

            # All external IDs and coordinates preserved
            self.assertEqual(len(nn), 80)
            for pid, coord in orig_pts.items():
                np.testing.assert_array_equal(nn[pid], coord)
            for pid in to_demote:
                self.assertIn(int(pid), nn.candidate_ids)
                self.assertNotIn(int(pid), nn.static_ids)
            self.assertEqual(nn.n_static, 55)
            self.assertEqual(nn.n_candidates, 25)

            # Demoting an already-candidate ID or empty list is a no-op
            cand_before = nn.candidate_ids.copy()
            nn.demote([])
            nn.demote(int(cand_before[0]))
            np.testing.assert_array_equal(nn.candidate_ids, cand_before)

            # query_radius_csr after demote preserves tie ordering
            csr_after = nn.query_radius_csr(1.5, queries=pts[:3])
            self.assertEqual(csr_after.indptr.shape, (4,))

            # Updating demoted points via candidate fast path works
            new_cands = rng.random((nn.n_candidates, 6))
            nn.update(nn.candidate_ids, new_cands)
            np.testing.assert_allclose(nn[nn.candidate_ids], new_cands % 1.0)

            # Error contract (atomic)
            with self.assertRaises(KeyError):
                nn.demote(9999)
            with self.assertRaises(ValueError):
                nn.demote([1, 1])
            with self.assertRaises(TypeError):
                nn.demote(True)

    def test_demote_refreshes_cand_ref_and_drift_optimize(self):
        # Regression test for GitHub #8: demote() in LSH mode must refresh
        # _cand_ref so subsequent update() drift still triggers optimize().
        rng = np.random.default_rng(3)
        static = rng.uniform(0.0, 1.0, size=(512, 16))
        new = rng.uniform(0.0, 1.0, size=(512, 16))

        # Case 1: promote() empties candidates (_cand_ref -> None), then demote()
        # repopulates the candidate tier (ESS p<1 workflow; brute_threshold=512
        # matches native p<1 crossover so pure-Python backend also exercises LSH).
        nn = ToroidalNN(seed=3, p=0.5, brute_threshold=512).fit(static, k=16, radius=36.67)
        for lo in range(0, 512, 32):
            nn.promote(new[lo : lo + 32])
        nn.promote()
        self.assertTrue(nn.is_approximate)
        self.assertIsNone(nn._cand_ref)

        nn.demote(np.arange(512, 1024, dtype=np.int64))
        self.assertIsNotNone(nn._cand_ref)
        assert nn._cand_ref is not None
        self.assertEqual(nn._cand_ref.shape, (256, 16))
        np.testing.assert_array_equal(nn._cand_ref, nn.candidates[:256])

        s_before = nn._S.copy()
        moved = (nn.candidates + 0.5) % 1.0
        nn.update(moved)
        self.assertFalse(np.array_equal(nn._S, s_before))
        assert nn._cand_ref is not None
        np.testing.assert_allclose(nn._cand_ref, moved[:256])

        # Case 2: partial candidates before demote() -> _cand_ref grows to
        # cover the expanded candidate tier and ID-based update() triggers drift.
        pts = rng.uniform(0.0, 1.0, size=(120, 8))
        nn2 = ToroidalNN(seed=5, p=1.0, brute_threshold=10).fit(pts[:104], pts[104:], k=8)
        self.assertTrue(nn2.is_approximate)
        assert nn2._cand_ref is not None
        self.assertEqual(nn2._cand_ref.shape, (16, 8))

        nn2.demote(np.arange(40, 104, dtype=np.int64))
        assert nn2._cand_ref is not None
        self.assertEqual(nn2._cand_ref.shape, (80, 8))
        np.testing.assert_array_equal(nn2._cand_ref, nn2.candidates)

        s2_before = nn2._S.copy()
        moved2 = (nn2.candidates + 0.5) % 1.0
        nn2.update(nn2.candidate_ids, moved2)
        self.assertFalse(np.array_equal(nn2._S, s2_before))

        # Case 3: brute mode leaves _cand_ref as None.
        nn_brute = ToroidalNN(seed=0, brute_threshold=1000).fit(pts[:104], k=8)
        nn_brute.demote(np.arange(80, 104, dtype=np.int64))
        self.assertFalse(nn_brute.is_approximate)
        self.assertIsNone(nn_brute._cand_ref)

    def test_query_exact_escape_in_lsh_mode(self):
        rng = np.random.default_rng(3)
        pts = rng.random((120, 8))
        nn = ToroidalNN(seed=0, brute_threshold=10, num_tables=2, resolution=4, dims_per_table=3).fit(
            pts[:100], pts[100:], k=5
        )
        self.assertTrue(nn.is_approximate)
        self.assertTrue(nn.is_approximate_knn)
        self.assertTrue(nn.is_approximate_radius)

        ref = ToroidalNN(seed=0, brute_threshold=10_000).fit(pts[:100], pts[100:], k=5)
        got_knn = nn.query(k=5, exact=True)
        ref_knn = ref.query(k=5)
        np.testing.assert_array_equal(got_knn.ids, ref_knn.ids)
        np.testing.assert_allclose(got_knn.distances, ref_knn.distances, atol=1e-12)

        got_csr = nn.query_radius_csr(1.8, exact=True)
        ref_csr = ref.query_radius_csr(1.8)
        np.testing.assert_array_equal(got_csr.indptr, ref_csr.indptr)
        np.testing.assert_array_equal(got_csr.ids, ref_csr.ids)
        np.testing.assert_allclose(got_csr.distances, ref_csr.distances, atol=1e-12)

    def test_ascending_distance_tie_by_id_and_self_exclusion(self):
        # Construct exact ties using dyadic fractions (exact in float64)
        base = np.array(
            [
                [0.125, 0.125, 0.125, 0.125],
                [0.25, 0.125, 0.125, 0.125],  # dist 0.125 from [0.125,...]
                [0.25, 0.125, 0.125, 0.125],  # exact tie with id 1
                [0.0, 0.125, 0.125, 0.125],  # exact tie with id 1 and 2 (dist 0.125)
                [0.375, 0.125, 0.125, 0.125],  # dist 0.25
                [0.375, 0.125, 0.125, 0.125],  # exact tie with id 4
            ]
        )
        rng = np.random.default_rng(4)
        extra = rng.random((40, 4))
        static = np.vstack([base, extra])
        cands = np.array([[0.125, 0.125, 0.125, 0.125], [0.25, 0.125, 0.125, 0.125]])

        for brute_thr in (1000, 5):  # both brute and LSH
            nn = ToroidalNN(seed=0, brute_threshold=brute_thr, probes=4).fit(static, cands, k=6)
            # Self-exclusion on default candidate queries
            res_knn = nn.query(k=6)
            cand_ids = nn.candidate_ids
            for i, cid in enumerate(cand_ids):
                self.assertNotIn(int(cid), res_knn.ids[i])
                valid = res_knn.ids[i] >= 0
                d_row = res_knn.distances[i, valid]
                id_row = res_knn.ids[i, valid]
                # Non-decreasing distance; exact ties strictly ascending by ID
                self.assertTrue(np.all(np.diff(d_row) >= 0.0))
                for j in range(len(d_row) - 1):
                    if d_row[j] == d_row[j + 1]:
                        self.assertLess(id_row[j], id_row[j + 1])

            res_csr = nn.query_radius_csr(0.25)
            for i, cid in enumerate(cand_ids):
                sl = slice(res_csr.indptr[i], res_csr.indptr[i + 1])
                d_row = res_csr.distances[sl]
                id_row = res_csr.ids[sl]
                self.assertNotIn(int(cid), id_row)
                self.assertTrue(np.all(np.diff(d_row) >= 0.0))
                for j in range(len(d_row) - 1):
                    if d_row[j] == d_row[j + 1]:
                        self.assertLess(id_row[j], id_row[j + 1])

            # Also verify tie-breaking by external ID after demote() reorders slots
            nn.demote([1, 2])
            res_after = nn.query(k=6, queries=np.array([[0.125, 0.125, 0.125, 0.125]]))
            valid = res_after.ids[0] >= 0
            d_row = res_after.distances[0, valid]
            id_row = res_after.ids[0, valid]
            self.assertTrue(np.all(np.diff(d_row) >= 0.0))
            for j in range(len(d_row) - 1):
                if d_row[j] == d_row[j + 1]:
                    self.assertLess(id_row[j], id_row[j + 1])

    def test_auto_defaults_resolve_across_d_and_p(self):
        rng = np.random.default_rng(5)
        for d in (2, 8, 32, 64, 100):
            pts = rng.random((40, d))
            for p in (0.25, 0.5, 1.0):
                nn = ToroidalNN(
                    p=p,
                    seed=0,
                    brute_threshold="auto",
                    brute_threshold_knn="auto",
                    brute_threshold_radius="auto",
                    num_tables="auto",
                    resolution="auto",
                    dims_per_table="auto",
                    target_bucket_size="auto",
                    probes="auto",
                    query_block_size="auto",
                    backend="auto",
                    recall="auto",
                ).fit(pts[:30], pts[30:])
                res = nn.query(k=3)
                self.assertEqual(res.ids.shape, (10, 3))
                csr = nn.query_radius_csr(0.5 * d)
                self.assertEqual(csr.indptr.shape, (11,))
            # ToroidalNN enforces 0 < p <= 1; p=2 is supported by native.pairwise_lp
            with self.assertRaises(ValueError):
                ToroidalNN(p=2.0)
            D = native.pairwise_lp(pts[:5], pts[5:], p=2.0)
            self.assertEqual(D.shape, (5, 35))
            self.assertTrue(np.all(np.isfinite(D)))

    def test_ess_end_to_end_lifecycle_contract(self):
        """Mirrors ESS's exact call sequence across rounds and epochs."""
        rng = np.random.default_rng(99)
        d = 8
        static = rng.random((40, d))
        cands = rng.random((16, d))

        for p in (1.0, 0.5):
            nn = ToroidalNN(p=p, seed=0).fit(static, cands, k=5, radius=1.8)
            for _round in range(2):
                # Epoch loop: query_radius_csr -> weighted_directions_csr -> update(coords)
                for _epoch in range(2):
                    csr = nn.query_radius_csr(1.8)
                    weights = np.where(csr.distances > 1e-9, 1.0 / np.maximum(csr.distances, 1e-9), 0.0)
                    forces = csr.weighted_directions(nn.points, nn.candidates, weights)
                    self.assertEqual(forces.shape, (nn.n_candidates, d))
                    new_cands = (nn.candidates + 0.01 * forces) % 1.0
                    nn.update(new_cands)  # stable single-arg form

                # Re-placement of a subset of candidates by explicit candidate_ids
                sub_ids = nn.candidate_ids[:4]
                nn.update(sub_ids, rng.random((4, d)))

                # Promote candidates into static and install next batch
                nn.promote(rng.random((16, d)))

            # Demote a few promoted anchors back to candidate tier without refit
            demote_ids = nn.static_ids[-4:]
            nn.demote(demote_ids)
            self.assertEqual(nn.n_candidates, 20)
            # Pairwise distance helper (rooted by default)
            D = native.pairwise_lp(nn.candidates, nn.points, p=p)
            self.assertEqual(D.shape, (nn.n_candidates, len(nn)))

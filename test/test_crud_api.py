"""Tests for the ToroidalNN CRUD collection API, CSR range queries, and exceptions."""

from __future__ import annotations

import unittest

import numpy as np

from torann import CSRNeighbours, ToroidalNN


class TestCrudCollectionApi(unittest.TestCase):
    def test_auto_defaults_construct_and_create(self):
        nn = ToroidalNN(seed=0)
        self.assertEqual(len(nn), 0)
        self.assertFalse(bool(nn))
        self.assertIn("ToroidalNN", repr(nn))

        rng = np.random.default_rng(1)
        pts = rng.random((40, 4))
        idx = ToroidalNN.create(pts, seed=0)
        self.assertEqual(len(idx), 40)
        self.assertTrue(bool(idx))
        self.assertEqual(idx.dimensions, 4)
        np.testing.assert_array_equal(idx.ids, np.arange(40, dtype=np.int64))
        np.testing.assert_allclose(idx.points, pts)

        # Single-point create
        one = ToroidalNN.create(np.array([0.2, 0.3, 0.4]), seed=0)
        self.assertEqual(len(one), 1)
        self.assertEqual(one.dimensions, 3)

    def test_add_single_and_batch(self):
        nn = ToroidalNN(seed=0)
        id0 = nn.add(np.array([0.1, 0.2, 0.3]))
        self.assertIsInstance(id0, int)
        self.assertEqual(id0, 0)
        self.assertEqual(len(nn), 1)
        self.assertIn(0, nn)
        np.testing.assert_allclose(nn[0], [0.1, 0.2, 0.3])

        batch = np.array([[0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])
        ids = nn.add(batch)
        self.assertEqual(ids.shape, (2,))
        np.testing.assert_array_equal(ids, [1, 2])
        self.assertEqual(len(nn), 3)
        np.testing.assert_allclose(nn[ids], batch)
        self.assertEqual(list(nn), [0, 1, 2])

    def test_update_by_id_single_and_batch_brute_and_lsh(self):
        rng = np.random.default_rng(7)
        for thr in (1000, 0):  # brute and LSH
            pts = rng.random((80, 4))
            nn = ToroidalNN.create(pts, seed=3, brute_threshold=thr, num_tables=6, resolution=3, dims_per_table=3)
            # Single-point update
            nn.update(5, np.array([0.0, 0.0, 0.0, 0.0]))
            np.testing.assert_allclose(nn[5], [0.0, 0.0, 0.0, 0.0])
            res = nn.query(k=1, queries=np.array([0.0, 0.0, 0.0, 0.0]))
            self.assertEqual(int(res.ids[0, 0]), 5)
            self.assertAlmostEqual(float(res.distances[0, 0]), 0.0, places=6)

            # Batch update on arbitrary IDs
            upd_ids = np.array([2, 10, 79], dtype=np.int64)
            new_pts = np.array([[0.5, 0.5, 0.5, 0.5], [0.25, 0.25, 0.25, 0.25], [0.75, 0.75, 0.75, 0.75]])
            nn.update(upd_ids, new_pts)
            np.testing.assert_allclose(nn[upd_ids], new_pts)

    def test_delete_and_optimize_preserve_external_ids(self):
        rng = np.random.default_rng(11)
        for thr in (1000, 0):  # brute and LSH
            pts = rng.random((60, 4))
            nn = ToroidalNN.create(pts, seed=5, brute_threshold=thr, auto_optimize=False)
            nn.delete(0)
            del nn[1]
            nn.delete([2, 3, 4])
            self.assertEqual(len(nn), 55)
            for dead in range(5):
                self.assertNotIn(dead, nn)
            self.assertIn(5, nn)

            # Deleted IDs must never appear in query, query_radius, or query_radius_csr
            q = pts[:5]
            k_res = nn.query(k=5, queries=q)
            self.assertTrue(np.all(k_res.ids >= 5))
            r_csr = nn.query_radius_csr(10.0, queries=q)
            self.assertTrue(np.all(r_csr.ids >= 5))
            self.assertEqual(int(r_csr.indptr[-1]), 5 * 55)

            # Explicit optimize compacts slots while preserving external IDs 5..59
            saved_5 = nn[5].copy()
            saved_59 = nn[59].copy()
            nn.optimize()
            self.assertEqual(len(nn), 55)
            np.testing.assert_allclose(nn[5], saved_5)
            np.testing.assert_allclose(nn[59], saved_59)
            k_after = nn.query(k=1, queries=saved_59)
            self.assertEqual(int(k_after.ids[0, 0]), 59)

            # Subsequent add continues monotonic external IDs
            new_id = nn.add(np.array([0.1, 0.2, 0.3, 0.4]))
            self.assertEqual(new_id, 60)
            self.assertIn(60, nn)
            self.assertEqual(len(nn), 56)

    def test_auto_optimize_triggers_on_tombstone_ratio(self):
        rng = np.random.default_rng(13)
        pts = rng.random((40, 3))
        nn = ToroidalNN.create(pts, seed=0, brute_threshold=0, auto_optimize=True)
        nn.delete(np.arange(12))  # 30% >= 25% triggers compaction
        self.assertEqual(len(nn), 28)
        self.assertEqual(nn._n_deleted, 0)
        self.assertIn(12, nn)
        self.assertNotIn(0, nn)

    def test_query_radius_csr_matches_padded_and_ragged(self):
        rng = np.random.default_rng(17)
        for p in (1.0, 0.5):
            for thr in (1000, 0):
                pts = rng.random((120, 6))
                q = rng.random((25, 6))
                nn = ToroidalNN.create(pts, seed=2, p=p, brute_threshold=thr)
                r = 0.9 if p == 1.0 else 1.5
                csr = nn.query_radius_csr(r, queries=q)
                self.assertIsInstance(csr, CSRNeighbours)
                self.assertEqual(csr.indptr.shape, (26,))
                self.assertEqual(int(csr.indptr[0]), 0)
                self.assertEqual(int(csr.indptr[-1]), csr.ids.size)
                self.assertEqual(csr.ids.size, csr.distances.size)

                ragged = nn.query_radius(r, queries=q, pad=False)
                for i, row in enumerate(ragged):
                    s, e = int(csr.indptr[i]), int(csr.indptr[i + 1])
                    np.testing.assert_array_equal(csr.ids[s:e], row.ids)
                    np.testing.assert_allclose(csr.distances[s:e], row.distances)
                    # Sorted ascending by Lp distance
                    self.assertTrue(np.all(np.diff(csr.distances[s:e]) >= 0.0))

    def test_exclude_ids_is_per_query_not_global_blacklist(self):
        rng = np.random.default_rng(19)
        pts = rng.random((30, 4))
        nn = ToroidalNN.create(pts, seed=0, brute_threshold=1000)
        all_ids = nn.ids

        # Querying ALL points with exclude_ids=all_ids must exclude ONLY self per query
        k_res = nn.query(k=5, queries=nn.points, exclude_ids=all_ids)
        self.assertEqual(k_res.ids.shape, (30, 5))
        for i in range(30):
            self.assertNotIn(int(all_ids[i]), k_res.ids[i])
            self.assertTrue(np.all(k_res.ids[i] >= 0))

        csr = nn.query_radius_csr(10.0, queries=nn.points, exclude_ids=all_ids)
        for i in range(30):
            row_ids = csr.ids[csr.indptr[i] : csr.indptr[i + 1]]
            self.assertEqual(row_ids.size, 29)
            self.assertNotIn(int(all_ids[i]), row_ids)

        # Single-point query with scalar int exclude_ids
        one = nn.query(k=3, queries=nn[0], exclude_ids=0)
        self.assertNotIn(0, one.ids[0])
        one_csr = nn.query_radius_csr(10.0, queries=nn[0], exclude_ids=0)
        self.assertEqual(one_csr.ids.size, 29)
        self.assertNotIn(0, one_csr.ids)

    def test_exception_contract_is_clear_and_atomic(self):
        empty = ToroidalNN(seed=0)
        with self.assertRaises(RuntimeError):
            empty.query(k=1, queries=np.array([0.1, 0.2]))
        with self.assertRaises(RuntimeError):
            empty.query_radius_csr(0.5, queries=np.array([0.1, 0.2]))
        with self.assertRaises(RuntimeError):
            empty.optimize()

        nn = ToroidalNN.create(np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]), seed=0)
        snap = nn.points.copy()

        # KeyError for unknown / deleted IDs
        with self.assertRaises(KeyError):
            _ = nn[99]
        with self.assertRaises(KeyError):
            nn.delete(99)
        with self.assertRaises(KeyError):
            nn.update([0, 99], np.array([[0.9, 0.9], [0.8, 0.8]]))
        np.testing.assert_allclose(nn.points, snap)  # atomic: id 0 unchanged

        # TypeError for bool / non-int IDs
        with self.assertRaises(TypeError):
            nn.delete(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            nn.update(1.5, np.array([0.2, 0.3]))  # type: ignore[arg-type]

        # ValueError for NaN, dim mismatch, duplicate IDs in update, length mismatch
        with self.assertRaises(ValueError):
            nn.add(np.array([np.nan, 0.1]))
        with self.assertRaises(ValueError):
            nn.add(np.array([0.1, 0.2, 0.3]))
        with self.assertRaises(ValueError):
            nn.update([0, 0], np.array([[0.2, 0.2], [0.3, 0.3]]))
        with self.assertRaises(ValueError):
            nn.update([0, 1], np.array([[0.2, 0.2]]))
        np.testing.assert_allclose(nn.points, snap)
        self.assertEqual(len(nn), 3)


if __name__ == "__main__":
    unittest.main()


class TestPerfKernelContracts(unittest.TestCase):
    def test_lp_lut_prefilter_matches_per_query_exactly(self):
        rng = np.random.default_rng(101)
        for p in (0.25, 0.5, 0.6, 0.75):
            for d in (17, 24, 32, 48):
                pts = rng.random((400, d))
                q = rng.random((80, d))
                # Batched (prefilter ON, block=0) vs per-query (prefilter OFF, block=1)
                batched = ToroidalNN(seed=7, brute_threshold=0, p=p, num_tables=6, resolution=3, dims_per_table=3).fit(
                    pts, k=8
                )
                per_q = ToroidalNN(
                    seed=7, brute_threshold=0, p=p, num_tables=6, resolution=3, dims_per_table=3, query_block_size=1
                ).fit(pts, k=8)
                b_ids, b_dst = batched.query(k=8, queries=q)
                p_ids, p_dst = per_q.query(k=8, queries=q)
                np.testing.assert_array_equal(b_ids, p_ids)
                np.testing.assert_allclose(b_dst, p_dst, rtol=1e-6, atol=1e-6)

                r = float(np.median(p_dst[:, -1]))
                b_csr = batched.query_radius_csr(r, queries=q)
                p_csr = per_q.query_radius_csr(r, queries=q)
                np.testing.assert_array_equal(b_csr.indptr, p_csr.indptr)
                np.testing.assert_array_equal(b_csr.ids, p_csr.ids)
                np.testing.assert_allclose(b_csr.distances, p_csr.distances, rtol=1e-6, atol=1e-6)

    def test_batched_radius_above_d32_matches_per_query(self):
        rng = np.random.default_rng(102)
        for d in (40, 48, 64):
            pts = rng.random((350, d))
            q = rng.random((128, d))
            batched = ToroidalNN(seed=3, brute_threshold=0, num_tables=6, resolution=2, dims_per_table=5).fit(pts, k=8)
            per_q = ToroidalNN(
                seed=3, brute_threshold=0, num_tables=6, resolution=2, dims_per_table=5, query_block_size=1
            ).fit(pts, k=8)
            _, dst = per_q.query(k=8, queries=q[:16])
            r = float(np.median(dst[:, -1]))
            b_csr = batched.query_radius_csr(r, queries=q)
            p_csr = per_q.query_radius_csr(r, queries=q)
            np.testing.assert_array_equal(b_csr.indptr, p_csr.indptr)
            np.testing.assert_array_equal(b_csr.ids, p_csr.ids)
            np.testing.assert_allclose(b_csr.distances, p_csr.distances, rtol=1e-6, atol=1e-6)

    def test_s4_batched_relaxation_matches_per_query_on_clusters(self):
        rng = np.random.default_rng(103)
        centers = rng.random((8, 24))
        pts = (centers[rng.integers(0, 8, size=300)] + rng.normal(0.0, 0.003, size=(300, 24))) % 1.0
        q = (centers[rng.integers(0, 8, size=96)] + rng.normal(0.0, 0.003, size=(96, 24))) % 1.0
        batched = ToroidalNN(seed=9, brute_threshold=0, num_tables=4, resolution=8, dims_per_table=4, probes=0).fit(
            pts, k=16
        )
        per_q = ToroidalNN(
            seed=9, brute_threshold=0, num_tables=4, resolution=8, dims_per_table=4, probes=0, query_block_size=1
        ).fit(pts, k=16)
        b_ids, b_dst = batched.query(k=16, queries=q)
        p_ids, p_dst = per_q.query(k=16, queries=q)
        np.testing.assert_array_equal(b_ids, p_ids)
        np.testing.assert_allclose(b_dst, p_dst, rtol=1e-6, atol=1e-6)

    def test_rust_pairwise_lp_matches_numpy_formula(self):
        from unittest.mock import patch

        from torann import rust
        from torann.brute import pairwise_l1, pairwise_lp

        rng = np.random.default_rng(104)
        for d in (4, 16, 32, 64):
            q = rng.random((12, d))
            p_arr = rng.random((25, d))
            diff = np.abs(q[:, None, :] - p_arr[None, :, :])
            gap = np.minimum(diff, 1.0 - diff)
            np.testing.assert_allclose(pairwise_l1(q, p_arr), gap.sum(-1), rtol=1e-12, atol=1e-12)
            for p in (1.0, 0.75, 0.6, 0.5, 0.25):
                want = (gap**p).sum(-1)
                got = pairwise_lp(q, p_arr, p=p)
                np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

        # Also exercise the pure-NumPy fallback paths (d < 8, 8 <= d <= 128, d > 128)
        with patch.object(rust, "pairwise_lp", None):
            for d in (4, 18, 130):
                q = rng.random((6, d))
                p_arr = rng.random((10, d))
                diff = np.abs(q[:, None, :] - p_arr[None, :, :])
                gap = np.minimum(diff, 1.0 - diff)
                np.testing.assert_allclose(pairwise_l1(q, p_arr), gap.sum(-1), rtol=1e-12, atol=1e-12)
                for p in (1.0, 0.5, 0.25, 0.6):
                    np.testing.assert_allclose(pairwise_lp(q, p_arr, p=p), (gap**p).sum(-1), rtol=1e-12, atol=1e-12)

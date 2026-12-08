//! torann's native core: the toroidal L1 LSH index in Rust.
//!
//! Implements `torann/lsh.py` exactly: given the same parameters the
//! tables are byte-identical to that pure-NumPy reference, which is the
//! specification. The tie rules that guarantee it:
//!
//! - tier builds sort by (key, id)            [stable argsort of asc. ids]
//! - selective update merges new-before-kept  [np.searchsorted side=left]
//! - promote merges candidate-before-static   [np.searchsorted side=left]
//!
//! Keys are computed in f64 exactly as the reference:
//! `code = min((frac(x + u) * B) as i64, B - 1)`, with frac evaluated as
//! `s - s.floor()` — bit-identical to np.mod for the non-negative inputs
//! the facade guarantees (see `wrap_unit`).
//!
//! Internal acceleration (non-normative — tables and results are unchanged):
//! per-table direct-address offset arrays over the key space `[0, B^K)`
//! answer every bucket lookup and relaxation range in O(1) for both tiers
//! (`offs_s`, `offs_c`, falling back to a batched branchless binary search
//! when the key space outgrows `OFFS_BUDGET`), key computation streams
//! through per-chunk buffers with no per-point allocation, and a batch of
//! queries is answered by a **bucket-centric join** (`query_block`) that
//! loads each bucket once per block instead of once per query. Refinement
//! scores four tile rows at a time (`ROWS`) through a plain `s +=` loop
//! that LLVM vectorizes, given the reassociation freedom of the Rust 1.98
//! algebraic float methods (see [`l1`]).
//!
//! Three things about this file are load-bearing and easy to undo by
//! accident. The kernel is bound by **dependency-chain latency, not
//! instruction count** — reducing instructions made it measurably worse,
//! and the fix was ILP (`ROWS = 4`), so a "simplification" that shortens
//! the code is likely to cost time. The index is **execution-bound, not
//! memory-bound**, so optimisations justified by fewer memory loads do not
//! convert: two attempts to raise bucket reuse (bucket-major work
//! partitioning, and reordering queries by hash key) each reduced traffic
//! as designed and moved the clock by nothing or less. A proposal here
//! needs a cycle argument, not a traffic argument. And the distance kernel
//! is **written scalar on purpose** — `algebraic_add` is what makes that
//! fast, and hand-vectorizing it back (as this file did with
//! `wide::f32x8` until 1.98) costs 8-50%, most of it at the dimensions
//! where a hand-picked eight lanes are the wrong shape.

// The kernels index with `for i in 0..n` on purpose: most loops write to
// several arrays at once and were profile-tuned in this exact shape. The
// introspection API also returns a few unavoidably wide tuple types.
#![allow(clippy::needless_range_loop, clippy::type_complexity)]
// Enforced, not asserted. The crate had exactly one `unsafe` block -- an
// `_mm_prefetch` hint, which cannot fault, alias or race and was `unsafe`
// only because `core::arch` intrinsics are gated on target features. It was
// still the one thing keeping "this code is safe" a claim a reader had to
// audit rather than one the compiler checks, so it was measured and dropped:
// ~10% on the LSH query path, and nothing at all on the brute kernels, which
// is where a population-sized caller spends every cycle. See `refine_topk`.
#![forbid(unsafe_code)]

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

/// Query instrumentation, behind `stats()`: compiled into debug builds and
/// builds with the `stats` feature, and **absent from release builds**.
///
/// The index answers tens of thousands of queries per ESS epoch, so any
/// per-query cost compounds, and a counter nobody reads in production is
/// not worth a single instruction there. Both versions of this module have
/// the same interface; in the release one every type is zero-sized and every
/// method an empty `#[inline(always)]` body, so each call site -- and the
/// arithmetic feeding its arguments -- compiles to nothing. `stats()` and
/// `reset_stats()` themselves exist only where the counters do.
///
/// Build an instrumented wheel with `maturin build --release --features
/// stats`; `torann._native.STATS` says which kind was loaded.
#[cfg(any(debug_assertions, feature = "stats"))]
mod instrument {
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

    pub const ENABLED: bool = true;

    /// A started interval.
    #[derive(Clone, Copy)]
    pub struct Clock(std::time::Instant);

    impl Clock {
        #[inline(always)]
        pub fn start() -> Self {
            Clock(std::time::Instant::now())
        }

        #[inline(always)]
        pub fn ns(self) -> u64 {
            self.0.elapsed().as_nanos() as u64
        }
    }

    /// A running count of bucket rows.
    #[derive(Default, Clone, Copy)]
    pub struct Count(u64);

    impl Count {
        #[inline(always)]
        pub fn new() -> Self {
            Count(0)
        }

        #[inline(always)]
        pub fn add(&mut self, n: usize) {
            self.0 += n as u64;
        }
    }

    /// One worker's share of `QueryStats`, kept on its own stack and folded
    /// into the shared counters once per chunk of queries. Writing the
    /// shared atomics once per *query* -- eight `lock add`s on one cache
    /// line, from every worker -- measured 4-24% on the radius path.
    #[derive(Default)]
    pub struct Tally {
        gather_ns: u64,
        refine_ns: u64,
        relax_ns: u64,
        queries: u64,
        cands: u64,
        pairs: u64,
        loads: u64,
        relaxed: u64,
    }

    impl Tally {
        #[inline(always)]
        pub fn new() -> Self {
            Self::default()
        }

        #[inline(always)]
        pub fn gather(&mut self, c: Clock) {
            self.gather_ns += c.ns();
        }

        #[inline(always)]
        pub fn refine(&mut self, c: Clock) {
            self.refine_ns += c.ns();
        }

        /// Refinement since `c`, less time already booked elsewhere.
        #[inline(always)]
        pub fn refine_less(&mut self, c: Clock, booked: u64) {
            self.refine_ns += c.ns().saturating_sub(booked);
        }

        /// One relaxed query since `c`; returns its nanoseconds.
        #[inline(always)]
        pub fn relax(&mut self, c: Clock) -> u64 {
            let ns = c.ns();
            self.relax_ns += ns;
            self.relaxed += 1;
            ns
        }

        /// A batch of `count` relaxed queries since `c`; returns its nanoseconds.
        #[inline(always)]
        pub fn relax_batch(&mut self, c: Clock, count: usize) -> u64 {
            let ns = c.ns();
            self.relax_ns += ns;
            self.relaxed += count as u64;
            ns
        }

        #[inline(always)]
        pub fn queries(&mut self, n: usize) {
            self.queries += n as u64;
        }

        #[inline(always)]
        pub fn cands(&mut self, n: usize) {
            self.cands += n as u64;
        }

        #[inline(always)]
        pub fn hits(&mut self, pairs: Count, loads: Count) {
            self.pairs += pairs.0;
            self.loads += loads.0;
        }

        /// Hits that were all scored: `cands` equals `pairs`.
        #[inline(always)]
        pub fn scored(&mut self, pairs: Count, loads: Count) {
            self.cands += pairs.0;
            self.hits(pairs, loads);
        }
    }

    /// The path a query took.
    #[derive(Clone, Copy)]
    pub enum Path {
        PerQuery = 1,
        Batched = 2,
        Radius = 3,
        RadiusBatched = 4,
    }

    /// Cumulative query profile, CPU-ns summed across workers.
    ///
    /// Every field means the same thing on every query path, which is what
    /// makes two paths comparable at all. It did not use to: the batched join
    /// wrote neither `gather_ns` nor `cands`, so both read zero on the path
    /// that serves production, and the per-query path added the same number
    /// to `cands` and `pairs`. See `stats()` for the definitions.
    #[derive(Default)]
    pub struct QueryStats {
        gather_ns: AtomicU64,
        refine_ns: AtomicU64,
        relax_ns: AtomicU64,
        queries: AtomicU64,
        cands: AtomicU64,
        pairs: AtomicU64,
        loads: AtomicU64,
        relaxed: AtomicU64,
        path: AtomicU8,
    }

    impl QueryStats {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn add(&self, t: &Tally) {
            self.gather_ns.fetch_add(t.gather_ns, Relaxed);
            self.refine_ns.fetch_add(t.refine_ns, Relaxed);
            self.relax_ns.fetch_add(t.relax_ns, Relaxed);
            self.queries.fetch_add(t.queries, Relaxed);
            self.cands.fetch_add(t.cands, Relaxed);
            self.pairs.fetch_add(t.pairs, Relaxed);
            self.loads.fetch_add(t.loads, Relaxed);
            self.relaxed.fetch_add(t.relaxed, Relaxed);
        }

        #[inline(always)]
        pub fn set_path(&self, path: Path) {
            self.path.store(path as u8, Relaxed);
        }

        /// `(name, value)` of every counter, and the last path's name.
        pub fn snapshot(&self) -> ([(&'static str, u64); 8], &'static str) {
            let counters = [
                ("gather_ns", self.gather_ns.load(Relaxed)),
                ("refine_ns", self.refine_ns.load(Relaxed)),
                ("relax_ns", self.relax_ns.load(Relaxed)),
                ("queries", self.queries.load(Relaxed)),
                ("cands", self.cands.load(Relaxed)),
                ("pairs", self.pairs.load(Relaxed)),
                ("loads", self.loads.load(Relaxed)),
                ("relaxed", self.relaxed.load(Relaxed)),
            ];
            let path = match self.path.load(Relaxed) {
                1 => "per_query",
                2 => "batched",
                3 => "radius",
                4 => "radius_batched",
                _ => "none",
            };
            (counters, path)
        }

        pub fn reset(&self) {
            for c in [
                &self.gather_ns,
                &self.refine_ns,
                &self.relax_ns,
                &self.queries,
                &self.cands,
                &self.pairs,
                &self.loads,
                &self.relaxed,
            ] {
                c.store(0, Relaxed);
            }
            self.path.store(0, Relaxed);
        }
    }
}

/// The release build of `instrument`: the same interface, and no code.
#[cfg(not(any(debug_assertions, feature = "stats")))]
mod instrument {
    pub const ENABLED: bool = false;

    #[derive(Clone, Copy)]
    pub struct Clock;

    impl Clock {
        #[inline(always)]
        pub fn start() -> Self {
            Clock
        }
    }

    #[derive(Clone, Copy)]
    pub struct Count;

    impl Count {
        #[inline(always)]
        pub fn new() -> Self {
            Count
        }
        #[inline(always)]
        pub fn add(&mut self, _n: usize) {}
    }

    pub struct Tally;

    impl Tally {
        #[inline(always)]
        pub fn new() -> Self {
            Tally
        }
        #[inline(always)]
        pub fn gather(&mut self, _c: Clock) {}
        #[inline(always)]
        pub fn refine(&mut self, _c: Clock) {}
        #[inline(always)]
        pub fn refine_less(&mut self, _c: Clock, _booked: u64) {}
        #[inline(always)]
        pub fn relax(&mut self, _c: Clock) -> u64 {
            0
        }
        #[inline(always)]
        pub fn relax_batch(&mut self, _c: Clock, _count: usize) -> u64 {
            0
        }
        #[inline(always)]
        pub fn queries(&mut self, _n: usize) {}
        #[inline(always)]
        pub fn cands(&mut self, _n: usize) {}
        #[inline(always)]
        pub fn hits(&mut self, _pairs: Count, _loads: Count) {}
        #[inline(always)]
        pub fn scored(&mut self, _pairs: Count, _loads: Count) {}
    }

    #[derive(Clone, Copy)]
    pub enum Path {
        PerQuery,
        Batched,
        Radius,
        RadiusBatched,
    }

    pub struct QueryStats;

    impl QueryStats {
        pub fn new() -> Self {
            QueryStats
        }
        #[inline(always)]
        pub fn add(&self, _t: &Tally) {}
        #[inline(always)]
        pub fn set_path(&self, _path: Path) {}
    }
}

use instrument::{Clock, Count, Path, QueryStats, Tally};

/// Lower bound: first index whose value is >= v.
#[inline]
fn lower_bound(a: &[i64], v: i64) -> usize {
    a.partition_point(|&x| x < v)
}

/// `s mod 1` for non-negative s: bit-identical to fmod/np.mod on the whole
/// domain (fmod(s, 1) = s - floor(s) as reals, and the subtraction is
/// exact — floor(s) cancels exactly the leading significand bits, so the
/// fractional part is always representable). Unlike fmod this is two
/// branchless instructions (floor lowers to vroundsd), inlineable and
/// vectorizable. Negativity is the one precondition, and the facade's
/// mod-1 reduction guarantees it with room to spare.
#[inline(always)]
fn wrap_unit(s: f64) -> f64 {
    debug_assert!(s >= 0.0, "point + offset must be non-negative");
    s - s.floor()
}

/// Toroidal L1 in f32 of one pair, `D` dimensions (`D = 0`: use `d`).
///
/// `algebraic_add`/`algebraic_sub` (Rust 1.98) hand LLVM the reassociation
/// freedom that plain f32 `+` withholds, and that freedom is what lets this
/// be a plain `s +=` chain at all: the auto-vectorizer splits it into as
/// many independent accumulators as the target has registers, at the
/// target's *native* width, and folds them with a tree at the end. The
/// `wide::f32x8` kernel this replaced had to spell all of that out by hand
/// and was pinned to eight lanes on every target — which cost it the
/// dimensions below one full vector (`d < 8` never vectorized at all) and
/// the vector width above it.
///
/// `D` is the dimensionality when the caller knows it at compile time.
/// It is not a micro-optimisation: with a runtime trip count LLVM must
/// guard the vector loop and emit a scalar epilogue, and at one, two or
/// three vectors' worth of dimensions that scaffolding costs more than
/// the arithmetic it guards. Const `D` deletes both. `score_tile`'s
/// dispatch says which values earn it and why not more.
///
/// **What this gives up.** Reassociation means the summation order is the
/// compiler's to choose, so it is no longer part of the contract the way
/// the old kernel's eight fixed lanes were. These are compile-time
/// freedoms rather than runtime ones — a given machine instruction always
/// does the same thing — but the standard library is explicit that the
/// same source may be optimized differently at different call sites, so
/// bit-identity is not promised even within one binary, let alone across
/// builds or LLVM versions. Here that means the `D`-specialized
/// instantiations and the runtime-`d` one may fold the same `d` terms in
/// different orders.
///
/// The error that admits is a few ulp on a sum of `d` non-negative terms
/// each in `[0, 0.5]` — orders of magnitude inside the `atol=1e-5` the
/// cross-backend conformance test holds every backend to, and far too
/// small to move a distance a caller can observe. What it can do, rarely,
/// is reorder two candidates already within an ulp of each other, which is
/// why that test allows ids to differ on ties (it requires 99.5%
/// agreement).
///
/// That was measured rather than assumed, on fixed indexes so that no
/// converging loop could confound it: against the pre-1.98 kernel, recall
/// is *identical to five decimals* and the returned neighbour ids are
/// identical at d = 2, 8, 16, 24, 32 (k=5 and k=64) and 64, with distances
/// agreeing to ~1e-7 relative. The per-query and batched paths — which now
/// reach different instantiations of this function — still agree exactly
/// on all six shapes of the ESS suite.
///
/// The hash keys are untouched by any of this. They are computed in f64
/// with plain operators (see `point_key`), and *they* are the byte-identical
/// contract against `lsh.py` — reassociating them was measured too, and
/// bought nothing (OPTIMIZE.md), so it was not done.
#[inline(always)]
fn l1<const D: usize>(a: &[f32], b: &[f32], d: usize) -> f32 {
    let n = if D == 0 { d } else { D };
    let mut s = 0.0f32;
    for j in 0..n {
        let t = a[j].algebraic_sub(b[j]).abs();
        let w = 1.0f32.algebraic_sub(t);
        s = s.algebraic_add(if t < w { t } else { w });
    }
    s
}

/// Toroidal L1 in f32, dimensionality known only at run time.
#[inline]
fn dist_l1_32(a: &[f32], b: &[f32]) -> f32 {
    l1::<0>(a, b, a.len().min(b.len()))
}

/// Un-rooted toroidal L^p sum in f32 (`p != 1.0`; delegates to `dist_l1_32` at `p == 1.0`).
#[inline]
fn dist_lp_32(a: &[f32], b: &[f32], p: f32) -> f32 {
    if p == 1.0 {
        return dist_l1_32(a, b);
    }
    let n = a.len().min(b.len());
    let mut s = 0.0f32;
    if p == 0.5 {
        for j in 0..n {
            let t = a[j].algebraic_sub(b[j]).abs();
            let w = 1.0f32.algebraic_sub(t);
            let u = if t < w { t } else { w };
            s = s.algebraic_add(u.sqrt());
        }
    } else if p == 0.25 {
        for j in 0..n {
            let t = a[j].algebraic_sub(b[j]).abs();
            let w = 1.0f32.algebraic_sub(t);
            let u = if t < w { t } else { w };
            s = s.algebraic_add(u.sqrt().sqrt());
        }
    } else if p == 0.75 {
        for j in 0..n {
            let t = a[j].algebraic_sub(b[j]).abs();
            let w = 1.0f32.algebraic_sub(t);
            let u = if t < w { t } else { w };
            s = s.algebraic_add((u * u.sqrt()).sqrt());
        }
    } else {
        for j in 0..n {
            let t = a[j].algebraic_sub(b[j]).abs();
            let w = 1.0f32.algebraic_sub(t);
            let u = if t < w { t } else { w };
            s = s.algebraic_add(u.powf(p));
        }
    }
    s
}

/// The 8-bit cell of a coordinate: `floor(256 x) mod 256`. `x` is a float32 in
/// `[0, 1]`; `1.0` lands in cell 0, exactly where the torus puts it (1.0 and
/// 0.0 are one point), and `256 x` is exact, so no coordinate is mis-binned.
#[inline(always)]
fn code8(x: f32) -> u8 {
    ((x * 256.0) as u32 & 255) as u8
}

/// Bytes per point of the 8-bit code arrays: `d` rounded up to whole chunks
/// of 16 (up to `d = 16`) or 32 bytes, padded with cell 0. A padding byte is
/// 0 on both sides, so its circular distance is 0 and it adds nothing.
#[inline(always)]
fn stride8(d: usize) -> usize {
    d.next_multiple_of(if d <= 16 { 16 } else { 32 })
}

/// Exact lower bound, in cells of `1/256`, on the toroidal L1 distance of two
/// points from their padded 8-bit codes (see [`stride8`]).
///
/// Per dimension the codes `a`, `b` are cells of width `1/256`, so two
/// coordinates in them are at least `(c - 1)/256` apart on the circle, where
/// `c = min(a - b, b - a) mod 256` is the circular cell distance (wrapping
/// `u8` subtraction both ways, then the smaller). Cell 255 is adjacent to cell 0,
/// which is why plain `|a - b|` would overstate the bound across the seam.
///
/// The per-chunk `[u8; W]` is what lets LLVM sum with a byte-wise
/// sum-of-absolute-differences instead of widening every lane: a flat loop
/// over the bytes costs 4.8 ns per pair at d = 32, this form 2.0 ns.
#[inline(always)]
fn lb_chunks<const W: usize>(a: &[u8], b: &[u8]) -> u32 {
    let mut s = 0u32;
    for (ca, cb) in a.as_chunks::<W>().0.iter().zip(b.as_chunks::<W>().0) {
        let mut m = [0u8; W];
        for j in 0..W {
            m[j] = ca[j]
                .wrapping_sub(cb[j])
                .min(cb[j].wrapping_sub(ca[j]))
                .saturating_sub(1);
        }
        s += m.iter().map(|&v| v as u32).sum::<u32>();
    }
    s
}

#[inline(always)]
fn lb_cells(a: &[u8], b: &[u8]) -> u32 {
    if a.len().is_multiple_of(32) {
        lb_chunks::<32>(a, b)
    } else {
        lb_chunks::<16>(a, b)
    }
}

/// Largest [`lb_cells`] a candidate may have and still be able to beat a
/// current k-th best of `worst` float32 bits at dimension `d`.
///
/// The float32 kernel's value `D` is not the real distance `S`: every term is
/// rounded a few times (`|a - b|`, `1 - t`, and whatever order the compiler
/// picks under the algebraic float methods), each time by at most `2^-24` in
/// *absolute* size, and the `d` terms are then summed with `d - 1` more
/// relative roundings. Absolute, not relative: near the seam a coordinate at
/// `1 - j 2^-24` against a tiny one loses up to `2^-25` however small the
/// term is. Bounding a term by `2^-22` and the sum's own error by
/// `eps = d 2^-24` gives `S <= (D + d 2^-21) (1 + d 2^-23)` (valid for
/// `eps <= 1/2`; derivation `l1`-`l4` in `.agents/notes/math/prefilter.md`).
/// A cell bound of `LB / 256 <= S` can therefore only beat `worst` if
/// `LB <= 256 (worst + d 2^-21) (1 + d 2^-23)`, which is what is returned.
#[inline(always)]
fn lb_limit(worst: u32, d: usize) -> u32 {
    if worst == u32::MAX {
        return u32::MAX;
    }
    let d = d as f64;
    ((f32::from_bits(worst) as f64 + d * (1.0 / 2097152.0)) * (1.0 + d * (1.0 / 8388608.0)) * 256.0)
        as u32
}

/// Tile rows scored per call of [`dist_l1_rows`].
///
/// The kernel is bound by dependency-chain latency, not instruction count,
/// so what matters is having several independent accumulator chains in
/// flight; `ROWS` rows give `ROWS` of them, and the query chunk is loaded
/// once for all of them. Four was profile-tuned and eight measured worse.
const ROWS: usize = 4;

/// Build the 129-entry exact `u16` lower-bound LUT for toroidal `L^p` (`0 < p < 1`).
///
/// Circular cell distance `c = min(a - b, b - a) mod 256` lies in `0..=128`,
/// and the true 1-D toroidal gap satisfies `delta >= max(0, c - 1) / 256`.
/// Flooring `65535 * ((max(0, c - 1) / 256)^p)` yields a sound per-dimension
/// lower bound in `[0, 65535]` (`lut[0] = lut[1] = 0`).
fn build_lp_lut(p: f64) -> [u16; 129] {
    let mut lut = [0u16; 129];
    for (c, slot) in lut.iter_mut().enumerate().skip(2) {
        let gap = (c - 1) as f64 / 256.0;
        let v = (gap.powf(p) * 65535.0).floor();
        *slot = v.clamp(0.0, 65535.0) as u16;
    }
    lut
}

/// Exact lower bound (scaled by `65535`) on the un-rooted toroidal `L^p` sum
/// from padded 8-bit codes and `lut`.
#[inline(always)]
fn lb_cells_lp(a: &[u8], b: &[u8], d: usize, lut: &[u16; 129]) -> u32 {
    let mut s = 0u32;
    for j in 0..d {
        let c = a[j].wrapping_sub(b[j]).min(b[j].wrapping_sub(a[j]));
        s += lut[c as usize] as u32;
    }
    s
}

/// Largest [`lb_cells_lp`] a candidate may have and still beat `worst` (f32
/// un-rooted `L^p` sum bits) at dimension `d`, widened for f32 rounding.
#[inline(always)]
fn lb_limit_lp(worst: u32, d: usize) -> u32 {
    if worst == u32::MAX {
        return u32::MAX;
    }
    let d = d as f64;
    let bound = (f32::from_bits(worst) as f64 + d * (1.0 / 32768.0))
        * (1.0 + d * (1.0 / 4194304.0))
        * 65535.0;
    if bound >= u32::MAX as f64 {
        u32::MAX
    } else {
        bound.ceil() as u32
    }
}

/// Toroidal L1 of one query against `ROWS` consecutive tile rows.
#[inline(always)]
fn dist_l1_rows<const D: usize>(q: &[f32], tile: &[f32], d: usize) -> [f32; ROWS] {
    let n = if D == 0 { d } else { D };
    let mut out = [0.0f32; ROWS];
    for r in 0..ROWS {
        out[r] = l1::<D>(q, &tile[r * n..(r + 1) * n], n);
    }
    out
}

/// The canonical k-NN order: distance first, id as the tie-break. f32 bit
/// patterns of non-negative floats order like the floats themselves, so the
/// pair compares as the tuple it is. Ranking by (dist, id) rather than by
/// arrival makes the k-th slot independent of the order candidates are
/// scored in — which is what lets the batched join (which visits a query's
/// candidates bucket-major rather than table-major) return the same rows.
#[inline(always)]
fn hless(a: (u32, i64), b: (u32, i64)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// Sentinel worst-so-far for an under-full heap: everything beats it.
const WORST: (u32, i64) = (u32::MAX, i64::MAX);

/// Offer (bits, id) to the bounded max-heap in `h[..*len]` (capacity
/// `h.len()`), keeping the k smallest by [`hless`].
///
/// Ids already present are dropped: the batched join sees a point once per
/// table it shares with the query, and a heap must hold distinct ids. The
/// scan is O(k) but only runs on the few offers that actually beat the
/// k-th best, so it costs nothing per candidate.
#[inline]
fn heap_offer(h: &mut [(u32, i64)], len: &mut usize, bits: u32, id: i64) {
    let k = h.len();
    if k == 0 {
        return;
    }
    let e = (bits, id);
    if *len < k {
        if h[..*len].iter().any(|&(_, i)| i == id) {
            return;
        }
        h[*len] = e;
        let mut i = *len;
        *len += 1;
        while i > 0 {
            let up = (i - 1) >> 1;
            if !hless(h[up], h[i]) {
                break;
            }
            h.swap(up, i);
            i = up;
        }
    } else if hless(e, h[0]) {
        if h.iter().any(|&(_, i)| i == id) {
            return;
        }
        h[0] = e;
        let mut i = 0;
        loop {
            let (l, r) = (2 * i + 1, 2 * i + 2);
            let mut big = i;
            if l < k && hless(h[big], h[l]) {
                big = l;
            }
            if r < k && hless(h[big], h[r]) {
                big = r;
            }
            if big == i {
                break;
            }
            h.swap(i, big);
            i = big;
        }
    }
}

/// Ascending (dist, id) into one output row; pads to k with (-1, inf).
fn heap_emit(h: &mut [(u32, i64)], len: usize, out_idx: &mut [i64], out_dst: &mut [f64], p: f64) {
    h[..len].sort_unstable();
    if p == 1.0 {
        for (i, &(bits, id)) in h[..len].iter().enumerate() {
            out_idx[i] = id;
            out_dst[i] = f32::from_bits(bits) as f64;
        }
    } else {
        let inv_p = 1.0 / p;
        for (i, &(bits, id)) in h[..len].iter().enumerate() {
            out_idx[i] = id;
            out_dst[i] = (f32::from_bits(bits) as f64).powf(inv_p);
        }
    }
    for i in len..h.len() {
        out_idx[i] = -1;
        out_dst[i] = f64::INFINITY;
    }
}

/// One query's bounded top-k (the per-query path and relaxation; the
/// batched join keeps its heaps in a block-wide slab instead).
struct TopK {
    buf: Vec<(u32, i64)>,
    len: usize,
}

impl TopK {
    fn new(k: usize) -> Self {
        TopK {
            buf: vec![(0, 0); k],
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn push(&mut self, dist: f32, id: i64) {
        heap_offer(&mut self.buf, &mut self.len, dist.to_bits(), id);
    }

    fn emit(&mut self, out_idx: &mut [i64], out_dst: &mut [f64], p: f64) {
        heap_emit(&mut self.buf, self.len, out_idx, out_dst, p);
    }
}

/// Per-worker query workspace (rayon `map_init`).
struct Ws {
    stamp: Vec<u32>,
    stamp_now: u32,
    cand: Vec<i64>,
    q32: Vec<f32>,
    codes: Vec<i64>,
    frac: Vec<f64>,
    clos: Vec<f64>,
    kbuf: Vec<(u32, i64)>, // (table, key) of every probe of one query
    base: Vec<usize>,      // batched lower_bound state, aligned to kbuf
}

impl Ws {
    fn new(n: usize, d: usize, k_dims: usize) -> Self {
        Ws {
            stamp: vec![0; n],
            stamp_now: 0,
            cand: Vec::with_capacity(4096),
            q32: vec![0.0; d],
            codes: vec![0; k_dims],
            frac: vec![0.0; k_dims],
            clos: vec![0.0; k_dims],
            kbuf: Vec::new(),
            base: Vec::new(),
        }
    }
}

/// Per-worker workspace of the batched join: one query block's f32 tile,
/// top-k slab and grouping buffers. Grows to the block size on first use
/// and is then reused for every block that worker takes.
#[derive(Default)]
struct BWs {
    q32: Vec<f32>,          // nq * d, f32 copy of the block's queries
    exq: Vec<i64>,          // nq, excluded id per query (-1 = none)
    heaps: Vec<(u32, i64)>, // nq * k bounded max-heaps
    hlen: Vec<u32>,         // nq heap lengths
    codes: Vec<i64>,
    frac: Vec<f64>,
    clos: Vec<f64>,
    probe: Vec<(i64, u32)>, // (bucket key, query slot) of one table, key-sorted
    gids: Vec<i64>,         // ids of the bucket being scored
    tile: Vec<f32>,         // TILE * d gathered point coordinates
    q8: Vec<u8>,            // nq * stride8(d), padded 8-bit cells of the block's queries
    tile8: Vec<u8>,         // TILE * stride8(d), the same for the gathered points
    tids: Vec<i64>,         // TILE ids, aligned to tile rows
    rhits: Vec<Vec<u64>>,   // nq radius hit lists, packed (radius join only)
    rclean: Vec<u32>,       // nq list lengths at their last compaction
}

impl BWs {
    /// Size the buffers for a block of `nq` queries in `d` dimensions with
    /// `k` neighbours, and reset the heaps.
    fn reset(&mut self, nq: usize, d: usize, k: usize, kdim: usize, prefilter: bool) {
        self.q32.resize(nq * d, 0.0);
        self.exq.resize(nq, -1);
        self.heaps.resize(nq * k, (0, 0));
        self.hlen.clear();
        self.hlen.resize(nq, 0);
        self.codes.resize(kdim, 0);
        self.frac.resize(kdim, 0.0);
        self.clos.resize(kdim, 0.0);
        self.tile.resize(TILE * d, 0.0);
        self.tile8.clear();
        self.tile8
            .resize(if prefilter { TILE * stride8(d) } else { 0 }, 0);
        self.tids.resize(TILE, 0);
    }
}

/// Smallest `d` at which the k-NN join runs behind the 8-bit prefilter. The
/// bound costs about 2 ns per pair whatever `d`; the float32 kernel costs less
/// than that at `d = 8` and about the same at 16 (measured: +12% and +3% slower
/// with the filter), and clearly more from 32 (-16% to -47%).
#[cfg(not(feature = "bench-knobs"))]
const PREFILTER_MIN_D: usize = 17;

/// Benchmark-only build (`--features bench-knobs`): the cutoff is read at
/// compile time from `TORANN_PREFILTER_MIN_D`, so the sweep builds one arm per
/// value. A release wheel never carries the feature.
#[cfg(feature = "bench-knobs")]
const PREFILTER_MIN_D: usize = match option_env!("TORANN_PREFILTER_MIN_D") {
    Some(v) => parse_usize(v),
    None => 17,
};

#[cfg(feature = "bench-knobs")]
const fn parse_usize(s: &str) -> usize {
    let b = s.as_bytes();
    let (mut i, mut n) = (0, 0);
    while i < b.len() {
        assert!(b[i].is_ascii_digit());
        n = n * 10 + (b[i] - b'0') as usize;
        i += 1;
    }
    n
}

/// Largest `d` the prefilter serves: the error bound of [`lb_limit`] needs
/// `d 2^-24 <= 1/2`, and the cell sums are `u32` (`127 d` is far inside it).
/// Nothing realistic is near it; it makes the proof unconditional.
const PREFILTER_MAX_D: usize = 4096;

/// Points per distance tile: one slice of a bucket, small enough that it
/// stays in L1 while every query of the group scans it (128 * 32 f32 = 16 KiB).
const TILE: usize = 128;

/// Fewer queries than this and the batched join has nothing to amortise
/// (its bucket loads are shared across the block), so the per-query path —
/// which pays for a dedup stamp but scores each candidate once — wins.
const BATCH_MIN: usize = 64;

/// Widest `d` the radius join serves; above it `query_radius` keeps the
/// per-query scan. Measured against the scan (8 interleaved pairs, every W3
/// and W4 radius shape, results bit-identical): the join is 6-45% faster at
/// d = 8, 16 and 32, and 9-102% *slower* at d = 64 and 100. High `d` pushes
/// `B` to 2, so a point shares many tables with a query; the join scores
/// every copy and the scan scores it once, and at d = 100 a distance costs
/// more than the stamp dedup it saves. No shape between 32 and 64 was
/// measured, so the cut sits at the last one that won.
/// Largest dimension where unfiltered `query_radius` uses the batched join
/// (above this width, per-query dedup beats scoring duplicates without a
/// prefilter). When the exact prefilter is active (`self.prefilter()`), the
/// batched join wins up to [`PREFILTER_MAX_D`].
const RADIUS_JOIN_MAX_D: usize = 32;

/// A join drops the 8-bit prefilter for the rest of a block once more than
/// this share `(numerator, denominator)` of the pairs it judged survive it:
/// the bound then costs more than the float32 distances it spares. The
/// radius join looks after every table; the k-NN join after every
/// [`PREFILTER_WINDOW`] pairs.
const RADIUS_PREFILTER_DEAD: (usize, usize) = (1, 5);
const KNN_PREFILTER_DEAD: (usize, usize) = (2, 5);

/// Pairs the k-NN join judges between two looks at the filter's survival.
const PREFILTER_WINDOW: usize = 1 << 17;

/// Consecutive dead windows that turn the k-NN filter off. One is not enough:
/// the first window of a block sees heaps that have just filled, so their
/// k-th best is still loose and up to half the pairs survive on data where
/// the filter later prunes 95% (uniform d = 32, k = 64: 16 of 880 windows).
const PREFILTER_DEAD_RUN: usize = 3;

/// `true` when more than `max.0 / max.1` of `tested` pairs `survived`.
#[inline]
fn filter_dead(survived: usize, tested: usize, max: (usize, usize)) -> bool {
    survived as u128 * max.1 as u128 > tested as u128 * max.0 as u128
}

/// One radius hit packed as `bits << 32 | id`: the f32 distance bits above,
/// the point id below. `u64` order is then exactly the `(distance, id)` order
/// of the per-query scan, at half the size of a `(u32, i64)` pair -- and the
/// join holds every query's list at once. Ids fit: the index is limited to
/// `u32::MAX` points (its offset tables are `u32`), and the join is gated on it.
#[inline(always)]
fn pack_hit(bits: u32, id: i64) -> u64 {
    debug_assert!((0..=u32::MAX as i64).contains(&id));
    (u64::from(bits) << 32) | id as u64
}

/// Append a packed hit, growing the list by half rather than doubling: the
/// join holds every query's list at once, so `Vec`'s 2x growth slack is
/// what its peak memory is made of. Hits are ~0.5% of scored pairs, so the
/// branch costs nothing measurable.
#[inline(always)]
fn push_hit(h: &mut Vec<u64>, x: u64) {
    if h.len() == h.capacity() {
        h.reserve_exact(h.len() / 2 + 16);
    }
    h.push(x);
}

/// Deduplicate one packed hit list by id, keeping each id's smallest
/// distance, in `(distance, id)` order. Swapping the halves makes the id the
/// sort key, so `dedup_by_key` on the high half keeps the smallest distance.
fn dedup_hits(h: &mut Vec<u64>) {
    for x in h.iter_mut() {
        *x = x.rotate_left(32);
    }
    h.sort_unstable();
    h.dedup_by_key(|x| *x >> 32);
    for x in h.iter_mut() {
        *x = x.rotate_left(32);
    }
    h.sort_unstable();
}

/// What `query_radius` computed: the join's flat CSR parts, or the scan's
/// per-query rows (kept as they were: flattening them saved nothing).
enum RadiusOut {
    Flat(RadiusRows),
    Rows(Vec<(Vec<i64>, Vec<f64>)>),
}

/// Radius results in CSR parts: per-query hit counts, then every row's ids
/// and distances back to back.
struct RadiusRows {
    counts: Vec<usize>,
    ids: Vec<i64>,
    dists: Vec<f64>,
}

/// Toroidal-L1 LSH index, compiled.
///
/// Behaviourally identical to `torann.lsh.PythonLshIndex` — given the same
/// parameters the hash tables are byte-identical — at 25-75x the speed. It is
/// selected automatically by `torann.ToroidalNN`; construct that instead of
/// this, which takes pre-drawn hash parameters and validates nothing.
///
/// Two tiers: a *static* tier hashed and key-sorted once, growing only by
/// `promote`, and a *candidate* tier refreshed per epoch by `update`. The
/// index is exact after every operation — the hash decides which points are
/// compared, never how far apart they are.
#[pyclass]
struct RustLshIndex {
    b: i64,
    kdim: usize,
    l: usize,
    probes: usize,
    /// Queries per batched block; 0 = auto (see `block_size`).
    block: usize,
    /// Metric exponent `p` in `(0, 1]` (default `1.0`).
    p: f64,
    /// 129-entry `u16` exact lower-bound LUT for `p < 1` prefiltering.
    lut_lp: [u16; 129],
    s: Vec<i64>,
    u: Vec<f64>,
    pw: Vec<i64>,
    d: usize,
    n_points: usize,
    n_static: usize,
    pts: Vec<f64>,
    pts32: Vec<f32>,
    /// `code8` of every coordinate: the quantised prefilter of the k-NN join.
    pts8: Vec<u8>,
    skeys_s: Vec<i64>,
    sids_s: Vec<i64>,
    /// Direct-address bucket bounds for the static tier: per table,
    /// `B^K + 1` cumulative counts with `offs[t][v] = lower_bound(skeys_s[t], v)`
    /// — keys live in `[0, B^K)`, so one L2-resident load replaces every
    /// binary search. Empty when the key space is too large (see
    /// `OFFS_BUDGET`); all lookups then fall back to the batched search.
    offs_s: Vec<u32>,
    keys_c: Vec<i64>,
    skeys_c: Vec<i64>,
    sids_c: Vec<i64>,
    /// The candidate tier's direct-address offsets (see `build_offsets`).
    offs_c: Vec<u32>,
    stats: QueryStats,
}

/// Memory budget for the direct-address offset tables, in bytes, counted
/// over **both** tiers. The tuner keeps `B^K ~ n/64`, so real indexes use a
/// few MB; the budget only trips on hand-forced parameters, where every
/// lookup falls back to binary search.
const OFFS_BUDGET: usize = 64 << 20;

impl RustLshIndex {
    /// Append the padded 8-bit codes of points `rows` (which must be the next
    /// rows of `pts8`) from `pts32`.
    fn push_codes(&mut self, rows: std::ops::Range<usize>) {
        if !self.prefilter() {
            return;
        }
        let (d, d8) = (self.d, stride8(self.d));
        for r in rows {
            self.pts8
                .extend(self.pts32[r * d..(r + 1) * d].iter().map(|&v| code8(v)));
            self.pts8.resize((r + 1) * d8, 0);
        }
    }

    /// Whether the k-NN / radius joins run behind the 8-bit prefilter.
    ///
    /// `p == 1.0` uses the AVX2 `vpsadbw` byte lower bound (2 ns/pair).
    /// Arbitrary `p` outside the hardware `vsqrtps` fast paths (`0.25, 0.5, 0.75`)
    /// uses the 129-entry `u16` LUT bound (7.7x-9.7x faster than scalar `powf`).
    /// For `p in {0.25, 0.5, 0.75}`, AVX2 `vsqrtps` is already faster than a
    /// scalar LUT gather, so those stay unfiltered.
    #[inline]
    fn prefilter(&self) -> bool {
        let uses_prefilter = self.p == 1.0 || (self.p != 0.25 && self.p != 0.5 && self.p != 0.75);
        uses_prefilter && (PREFILTER_MIN_D..=PREFILTER_MAX_D).contains(&self.d)
    }

    #[inline]
    fn n_cand(&self) -> usize {
        self.n_points - self.n_static
    }

    /// Key-space size `B^K` when direct addressing is enabled, else 0.
    #[inline]
    fn key_space(&self) -> usize {
        let bk = self.pw[self.kdim - 1].saturating_mul(self.b);
        let entries = (bk as usize).saturating_add(1);
        // Two tiers now carry offsets, so each may claim half the budget.
        if entries.saturating_mul(self.l * 4 * 2) <= OFFS_BUDGET {
            bk as usize
        } else {
            0
        }
    }

    /// Direct-address offsets over `[0, B^K]` for one tier's sorted keys —
    /// `offs[t][v] = lower_bound(keys[t], v)`, so any bucket or prefix range
    /// is two loads instead of a binary search. O(n + B^K) per table; empty
    /// when the key space is over `OFFS_BUDGET`, which puts every lookup
    /// back on the search path.
    fn build_offsets(&self, keys: &[i64], n: usize) -> Vec<u32> {
        let bk = self.key_space();
        if bk == 0 || n == 0 {
            return Vec::new();
        }
        let mut offs = vec![0u32; self.l * (bk + 1)];
        offs.par_chunks_mut(bk + 1).enumerate().for_each(|(t, ot)| {
            let sk = &keys[t * n..(t + 1) * n];
            let mut i = 0usize;
            for v in 0..=bk {
                while i < n && sk[i] < v as i64 {
                    i += 1;
                }
                ot[v] = i as u32;
            }
        });
        offs
    }

    /// Called at build() and promote(); update() never moves the static tier.
    fn build_static_offsets(&mut self) {
        self.offs_s = self.build_offsets(&self.skeys_s, self.n_static);
    }

    /// Called wherever the candidate tier is rebuilt or re-placed — build(),
    /// update(), promote(). The candidate tier is the half of the index the
    /// ESS self-join hits every epoch, so it earns direct addressing as much
    /// as the static tier: without it every bucket group in the batched join
    /// paid two binary searches over `n_candidates` sorted keys.
    fn build_cand_offsets(&mut self) {
        self.offs_c = self.build_offsets(&self.skeys_c, self.n_cand());
    }

    /// The normative hash of one point for one table.
    #[inline]
    fn point_key(&self, x: &[f64], t: usize) -> i64 {
        let st = &self.s[t * self.kdim..(t + 1) * self.kdim];
        let ut = &self.u[t * self.kdim..(t + 1) * self.kdim];
        let mut key = 0i64;
        for j in 0..self.kdim {
            // wrap_unit matches np.mod on [0, 2); `as` truncates.
            let frac = wrap_unit(x[st[j] as usize] + ut[j]) * self.b as f64;
            let mut code = frac as i64;
            if code > self.b - 1 {
                code = self.b - 1;
            }
            key += code * self.pw[j];
        }
        key
    }

    /// keys\[t * n + i\] for point rows [row0, row0 + n).
    fn compute_keys(&self, row0: usize, n: usize) -> Vec<i64> {
        use std::sync::atomic::{AtomicI64, Ordering::Relaxed};
        let mut keys = vec![0i64; self.l * n];
        // Parallel over point chunks; each chunk fills a small t-major
        // buffer (point row stays in L1 across all tables), then lands in
        // the shared array one contiguous run per table. Chunk writes are
        // disjoint by construction — but *by construction* is an argument,
        // not a proof the compiler can check, and the shape (each worker
        // scattering into `l` separate runs of one shared buffer) is not
        // one `par_chunks_mut` can express. It used to be spelled with a
        // raw pointer behind a hand-written `unsafe impl Sync`, which
        // silences the checker for the whole buffer, not just for the
        // disjointness being claimed.
        //
        // `AtomicI64::from_mut_slice` (Rust 1.98) buys the same sharing
        // with none of that: it reborrows the `&mut [i64]` we already own
        // exclusively as `&[AtomicI64]`, which is `Sync` on its own terms,
        // so rayon takes it with no `unsafe` and no unchecked claim. The
        // stores are `Relaxed` and disjoint, and the borrow ends before
        // `keys` is returned, so there is no ordering to reason about and
        // no atomic left in the result. On x86-64 a relaxed 64-bit store
        // is a plain `mov` — see OPTIMIZE.md for what it costs (nothing
        // measurable) against the memcpy it replaced.
        //
        // Chunk size shrinks with n so small tiers (the per-epoch update)
        // still fan out over all workers.
        let chunk = (n.div_ceil(4 * rayon::current_num_threads())).clamp(16, 1024);
        let out: &[AtomicI64] = AtomicI64::from_mut_slice(&mut keys);
        (0..n.div_ceil(chunk)).into_par_iter().for_each(|c| {
            let base = c * chunk;
            let len = chunk.min(n - base);
            let mut buf = vec![0i64; self.l * len];
            for i in 0..len {
                let row = row0 + base + i;
                let x = &self.pts[row * self.d..(row + 1) * self.d];
                for t in 0..self.l {
                    buf[t * len + i] = self.point_key(x, t);
                }
            }
            for t in 0..self.l {
                let dst = &out[t * n + base..t * n + base + len];
                for (slot, &v) in dst.iter().zip(&buf[t * len..(t + 1) * len]) {
                    slot.store(v, Relaxed);
                }
            }
        });
        keys
    }

    /// Sort one tier per table by (key, id), ids starting at id0.
    fn sort_tier(&self, keys: &[i64], n: usize, id0: usize) -> (Vec<i64>, Vec<i64>) {
        let mut skeys = vec![0i64; self.l * n];
        let mut sids = vec![0i64; self.l * n];
        skeys
            .par_chunks_mut(n.max(1))
            .zip(sids.par_chunks_mut(n.max(1)))
            .enumerate()
            .for_each(|(t, (sk, si))| {
                if n == 0 {
                    return;
                }
                let mut tmp: Vec<(i64, i64)> = (0..n)
                    .map(|i| (keys[t * n + i], (id0 + i) as i64))
                    .collect();
                tmp.sort_unstable();
                for i in 0..n {
                    sk[i] = tmp[i].0;
                    si[i] = tmp[i].1;
                }
            });
        (skeys, sids)
    }

    fn build_candidate_tier(&mut self) {
        let nc = self.n_cand();
        self.keys_c = self.compute_keys(self.n_static, nc);
        let (sk, si) = self.sort_tier(&self.keys_c, nc, self.n_static);
        self.skeys_c = sk;
        self.sids_c = si;
        self.build_cand_offsets();
    }

    /// Static keys/ids of table t as slices.
    #[inline]
    fn stat(&self, t: usize) -> (&[i64], &[i64]) {
        let ns = self.n_static;
        (
            &self.skeys_s[t * ns..(t + 1) * ns],
            &self.sids_s[t * ns..(t + 1) * ns],
        )
    }

    #[inline]
    fn cand_tier(&self, t: usize) -> (&[i64], &[i64]) {
        let nc = self.n_cand();
        (
            &self.skeys_c[t * nc..(t + 1) * nc],
            &self.sids_c[t * nc..(t + 1) * nc],
        )
    }

    /// Codes + in-cell fractions of one query for one table.
    fn query_codes(&self, x: &[f64], t: usize, codes: &mut [i64], frac: &mut [f64]) -> i64 {
        let st = &self.s[t * self.kdim..(t + 1) * self.kdim];
        let ut = &self.u[t * self.kdim..(t + 1) * self.kdim];
        let mut key = 0i64;
        for j in 0..self.kdim {
            let f = wrap_unit(x[st[j] as usize] + ut[j]) * self.b as f64;
            let mut code = f as i64;
            if code > self.b - 1 {
                code = self.b - 1;
            }
            codes[j] = code;
            frac[j] = (f - code as f64).clamp(0.0, 1.0);
            key += code * self.pw[j];
        }
        key
    }

    /// The normative probe set of one query in one table: the query's own
    /// bucket key, then up to `K` 1-wall neighbour-cell keys (nearest wall
    /// first), followed by up to `K(K-1)/2` 2-wall neighbour-cell keys in
    /// colexicographic order `(r1 < r2)` of the sorted walls when `probes > K`.
    /// Emitted through a callback so both the per-query gather and the batched
    /// join build their own layout.
    #[inline]
    fn probe_keys<F: FnMut(i64)>(
        &self,
        x: &[f64],
        t: usize,
        codes: &mut [i64],
        frac: &mut [f64],
        clos: &mut [f64],
        mut emit: F,
    ) {
        let key = self.query_codes(x, t, codes, frac);
        emit(key);
        let nprobe1 = self.probes.min(self.kdim);
        if nprobe1 == 0 {
            return;
        }
        let max2 = self.kdim * self.kdim.saturating_sub(1) / 2;
        let nprobe2 = self.probes.saturating_sub(self.kdim).min(max2);
        let need_walls = if nprobe2 == 0 {
            nprobe1
        } else {
            let mut r2 = 1usize;
            while r2 < self.kdim && r2 * (r2 - 1) / 2 < nprobe2 {
                r2 += 1;
            }
            nprobe1.max(r2 + 1).min(self.kdim)
        };
        for j in 0..self.kdim {
            let f = frac[j];
            clos[j] = f.min(1.0 - f);
            let dir: i64 = if f >= 0.5 { 1 } else { -1 };
            let alt = (codes[j] + dir).rem_euclid(self.b);
            codes[j] = (alt - codes[j]) * self.pw[j];
        }
        for step in 0..need_walls {
            let mut best = 0usize;
            let mut best_c = 2.0f64;
            for j in 0..self.kdim {
                if clos[j] < best_c {
                    best_c = clos[j];
                    best = j;
                }
            }
            clos[best] = 2.0; // consume
            let delta = codes[best];
            if step < nprobe1 {
                emit(key + delta);
            }
            if nprobe2 > 0 {
                frac[step] = f64::from_bits(delta as u64);
            }
        }
        if nprobe2 > 0 {
            let mut rem = nprobe2;
            'pairs: for r2 in 1..need_walls {
                let d2 = frac[r2].to_bits() as i64;
                for r1 in 0..r2 {
                    let d1 = frac[r1].to_bits() as i64;
                    emit(key + d1 + d2);
                    rem -= 1;
                    if rem == 0 {
                        break 'pairs;
                    }
                }
            }
        }
    }

    /// Multi-probe gather across all tables into ws.cand (deduplicated).
    ///
    /// The L(1+probes) bucket lookups of one query are independent chains
    /// of random cache misses, so the static-tier binary searches run
    /// *batched*: one level-synchronous branchless lower_bound over all
    /// keys at once, keeping every miss chain in flight simultaneously
    /// (memory-level parallelism — the FAISS lesson applied to lookups).
    ///
    /// Returns the raw bucket hits before deduplication — the `pairs` of
    /// `stats()`, which is the same count the batched join reports.
    fn gather_query(&self, ws: &mut Ws, x: &[f64]) -> Count {
        let mut hits = Count::new();
        ws.stamp_now += 1;
        ws.cand.clear();
        ws.kbuf.clear();
        {
            let Ws {
                codes,
                frac,
                clos,
                kbuf,
                ..
            } = &mut *ws;
            for t in 0..self.l {
                self.probe_keys(x, t, codes, frac, clos, |key| kbuf.push((t as u32, key)));
            }
        }

        // Static tier. With direct addressing, each probe is one pair of
        // L2-resident offset loads instead of a log(n) miss chain.
        let m = ws.kbuf.len();
        let ns = self.n_static;
        if ns > 0 && !self.offs_s.is_empty() {
            let row = self.offs_s.len() / self.l;
            for i in 0..m {
                let (t, key) = ws.kbuf[i];
                let ot = &self.offs_s[t as usize * row..(t as usize + 1) * row];
                let lo = ot[key as usize] as usize;
                let hi = ot[key as usize + 1] as usize;
                hits.add(hi - lo);
                let si = &self.sids_s[t as usize * ns..(t as usize + 1) * ns];
                for &id in &si[lo..hi] {
                    if ws.stamp[id as usize] != ws.stamp_now {
                        ws.stamp[id as usize] = ws.stamp_now;
                        ws.cand.push(id);
                    }
                }
            }
        } else if ns > 0 {
            // Fallback (key space over budget): batched branchless
            // lower_bound — one level-synchronous pass keeps every miss
            // chain in flight. No prefetch here: 120 independent chains
            // already saturate the load buffers; hints measured slower.
            ws.base.clear();
            ws.base.resize(m, 0);
            let mut len = ns;
            while len > 1 {
                let half = len / 2;
                for i in 0..m {
                    let (t, key) = ws.kbuf[i];
                    let sk = &self.skeys_s[t as usize * ns..(t as usize + 1) * ns];
                    let b = ws.base[i];
                    ws.base[i] = b + usize::from(sk[b + half - 1] < key) * half;
                }
                len -= half;
            }
            for i in 0..m {
                let (t, key) = ws.kbuf[i];
                let sk = &self.skeys_s[t as usize * ns..(t as usize + 1) * ns];
                let si = &self.sids_s[t as usize * ns..(t as usize + 1) * ns];
                let mut lo = ws.base[i] + usize::from(sk[ws.base[i]] < key);
                while lo < ns && sk[lo] == key {
                    hits.add(1);
                    let id = si[lo] as usize;
                    if ws.stamp[id] != ws.stamp_now {
                        ws.stamp[id] = ws.stamp_now;
                        ws.cand.push(si[lo]);
                    }
                    lo += 1;
                }
            }
        }
        // Candidate tier, direct-addressed the same way.
        if self.n_cand() > 0 {
            for i in 0..m {
                let (t, key) = ws.kbuf[i];
                let (_, si) = self.cand_tier(t as usize);
                let (lo, hi) = self.cand_range(t as usize, key, 1);
                hits.add(hi - lo);
                for &id in &si[lo..hi] {
                    if ws.stamp[id as usize] != ws.stamp_now {
                        ws.stamp[id as usize] = ws.stamp_now;
                        ws.cand.push(id);
                    }
                }
            }
        }
        hits
    }

    // Candidate ids are effectively random, so the hardware prefetcher
    // cannot help and a software hint used to run eight rows ahead here. It
    // was the crate's only `unsafe` -- `_mm_prefetch` is an intrinsic, so it
    // is `unsafe` on target-feature grounds even though the hint itself
    // cannot fault, alias or race. Re-measured, it was worth 3-5% at d=64
    // and at n=32768/d=100, nothing at d=8, 32 and 100, and slightly
    // *negative* at d=2. That is not enough to keep the one construct
    // standing between this crate and `#![forbid(unsafe_code)]`, which is a
    // guarantee a compiler checks rather than one a comment asserts.
    //
    // `#[target_feature(enable = "sse")]` is not a way to keep it: it does
    // not remove the `unsafe` at the call site, and it cannot be combined
    // with `#[inline(always)]`, so the hint would cost a real function call.
    fn refine_topk(&self, ws: &Ws, top: &mut TopK, ex: i64) {
        let p32 = self.p as f32;
        for &id in ws.cand.iter() {
            if id == ex {
                continue;
            }
            let p = &self.pts32[id as usize * self.d..(id as usize + 1) * self.d];
            top.push(dist_lp_32(&ws.q32, p, p32), id);
        }
    }

    /// [lo, hi) of `[lo_key, lo_key + width)` in the sorted static keys;
    /// `lo_key + width <= B^K`, so the offset table answers it directly.
    #[inline]
    fn static_range(&self, t: usize, lo_key: i64, width: i64) -> (usize, usize) {
        if !self.offs_s.is_empty() {
            let row = self.offs_s.len() / self.l;
            let ot = &self.offs_s[t * row..(t + 1) * row];
            (
                ot[lo_key as usize] as usize,
                ot[(lo_key + width) as usize] as usize,
            )
        } else {
            let (sk, _) = self.stat(t);
            (lower_bound(sk, lo_key), lower_bound(sk, lo_key + width))
        }
    }

    /// [lo, hi) of `[lo_key, lo_key + width)` in the sorted candidate keys.
    #[inline]
    fn cand_range(&self, t: usize, lo_key: i64, width: i64) -> (usize, usize) {
        if !self.offs_c.is_empty() {
            let row = self.offs_c.len() / self.l;
            let ot = &self.offs_c[t * row..(t + 1) * row];
            (
                ot[lo_key as usize] as usize,
                ot[(lo_key + width) as usize] as usize,
            )
        } else {
            let (sk, _) = self.cand_tier(t);
            (lower_bound(sk, lo_key), lower_bound(sk, lo_key + width))
        }
    }

    fn range_count(&self, t: usize, lo_key: i64, width: i64) -> usize {
        let (lo, hi) = self.static_range(t, lo_key, width);
        let mut cnt = hi - lo;
        if self.n_cand() > 0 {
            let (clo, chi) = self.cand_range(t, lo_key, width);
            cnt += chi - clo;
        }
        cnt
    }

    fn gather_range(&self, ws: &mut Ws, t: usize, lo_key: i64, width: i64) {
        let (_, si) = self.stat(t);
        let (lo, hi) = self.static_range(t, lo_key, width);
        for &id in &si[lo..hi] {
            if ws.stamp[id as usize] != ws.stamp_now {
                ws.stamp[id as usize] = ws.stamp_now;
                ws.cand.push(id);
            }
        }
        if self.n_cand() > 0 {
            let (_, si) = self.cand_tier(t);
            let (lo, hi) = self.cand_range(t, lo_key, width);
            for &id in &si[lo..hi] {
                if ws.stamp[id as usize] != ws.stamp_now {
                    ws.stamp[id as usize] = ws.stamp_now;
                    ws.cand.push(id);
                }
            }
        }
    }

    /// Queries per block of the batched join: one block per worker.
    ///
    /// Reuse is everything here — a bucket is loaded once per block, so the
    /// cost of finding and gathering it is divided by the number of queries
    /// in the block that probe it. Measured on the ESS case (50k+50k, d=32,
    /// 16 workers): 782 queries/block 531 ms, 1563 445 ms, 3125 (= m/workers)
    /// **404 ms**. Keeping the block's query tile L2-resident loses to
    /// reuse, so blocks are as large as the worker count allows and nothing
    /// smaller. Explicit `query_block_size` still caps it, for A/B work.
    fn block_size(&self, m: usize) -> usize {
        let workers = rayon::current_num_threads().max(1);
        let qb = m.div_ceil(workers).max(1);
        if self.block > 0 {
            qb.min(self.block)
        } else {
            qb
        }
    }

    /// Score one tile of points against every query of a bucket group.
    ///
    /// The inner loop is the whole point of the batched shape: both
    /// operands are contiguous and cache-resident, the id is only touched
    /// when a candidate beats the query's k-th best, and the heap top is
    /// held in a register across the tile.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn score_tile<const D: usize>(
        &self,
        group: &[(i64, u32)],
        tile: &[f32],
        tids: &[i64],
        q32: &[f32],
        exq: &[i64],
        heaps: &mut [(u32, i64)],
        hlen: &mut [u32],
        k: usize,
    ) {
        if self.p != 1.0 {
            self.score_tile_lp(group, tile, tids, q32, exq, heaps, hlen, k);
            return;
        }
        let d = self.d;
        let nt = tids.len();
        for &(_, slot) in group {
            let si = slot as usize;
            let qrow = &q32[si * d..(si + 1) * d];
            let h = &mut heaps[si * k..(si + 1) * k];
            let mut len = hlen[si] as usize;
            let ex = exq[si];
            let mut worst = if len == k { h[0] } else { WORST };
            let mut i = 0;
            while i + ROWS <= nt {
                let ds = dist_l1_rows::<D>(qrow, &tile[i * d..(i + ROWS) * d], d);
                for r in 0..ROWS {
                    let (bits, id) = (ds[r].to_bits(), tids[i + r]);
                    if hless((bits, id), worst) && id != ex {
                        heap_offer(h, &mut len, bits, id);
                        worst = if len == k { h[0] } else { WORST };
                    }
                }
                i += ROWS;
            }
            while i < nt {
                let bits = l1::<D>(qrow, &tile[i * d..(i + 1) * d], d).to_bits();
                let id = tids[i];
                if hless((bits, id), worst) && id != ex {
                    heap_offer(h, &mut len, bits, id);
                    worst = if len == k { h[0] } else { WORST };
                }
                i += 1;
            }
            hlen[si] = len as u32;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn score_tile_lp(
        &self,
        group: &[(i64, u32)],
        tile: &[f32],
        tids: &[i64],
        q32: &[f32],
        exq: &[i64],
        heaps: &mut [(u32, i64)],
        hlen: &mut [u32],
        k: usize,
    ) {
        let d = self.d;
        let nt = tids.len();
        let p32 = self.p as f32;
        for &(_, slot) in group {
            let si = slot as usize;
            let qrow = &q32[si * d..(si + 1) * d];
            let h = &mut heaps[si * k..(si + 1) * k];
            let mut len = hlen[si] as usize;
            let ex = exq[si];
            let mut worst = if len == k { h[0] } else { WORST };
            for i in 0..nt {
                let bits = dist_lp_32(qrow, &tile[i * d..(i + 1) * d], p32).to_bits();
                let id = tids[i];
                if hless((bits, id), worst) && id != ex {
                    heap_offer(h, &mut len, bits, id);
                    worst = if len == k { h[0] } else { WORST };
                }
            }
            hlen[si] = len as u32;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn score_tile_lp_pruned(
        &self,
        group: &[(i64, u32)],
        tile: &[f32],
        tile8: &[u8],
        tids: &[i64],
        q32: &[f32],
        q8: &[u8],
        exq: &[i64],
        heaps: &mut [(u32, i64)],
        hlen: &mut [u32],
        k: usize,
    ) -> (usize, usize) {
        let d = self.d;
        let d8 = stride8(d);
        let nt = tids.len();
        let p32 = self.p as f32;
        let lut = &self.lut_lp;
        let (mut applied, mut passed) = (0usize, 0usize);
        for &(_, slot) in group {
            let si = slot as usize;
            let qrow = &q32[si * d..(si + 1) * d];
            let qcode = &q8[si * d8..(si + 1) * d8];
            let h = &mut heaps[si * k..(si + 1) * k];
            let mut len = hlen[si] as usize;
            let ex = exq[si];
            let mut worst = if len == k { h[0] } else { WORST };
            let mut limit = lb_limit_lp(worst.0, d);
            for i in 0..nt {
                if limit != u32::MAX {
                    applied += 1;
                    if lb_cells_lp(qcode, &tile8[i * d8..(i + 1) * d8], d, lut) > limit {
                        continue;
                    }
                    passed += 1;
                }
                let bits = dist_lp_32(qrow, &tile[i * d..(i + 1) * d], p32).to_bits();
                let id = tids[i];
                if hless((bits, id), worst) && id != ex {
                    heap_offer(h, &mut len, bits, id);
                    worst = if len == k { h[0] } else { WORST };
                    limit = lb_limit_lp(worst.0, d);
                }
            }
            hlen[si] = len as u32;
        }
        (applied, passed)
    }

    /// [`Self::score_tile`] behind the exact 8-bit prefilter ([`lb_cells`]).
    ///
    /// Only used from [`PREFILTER_MIN_D`]: below it the float32 kernel is
    /// already about as cheap as the bound.
    ///
    /// The inner loop is the whole point of the batched shape: both
    /// operands are contiguous and cache-resident, the id is only touched
    /// when a candidate beats the query's k-th best, and the heap top is
    /// held in a register across the tile.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn score_tile_pruned<const D: usize>(
        &self,
        group: &[(i64, u32)],
        tile: &[f32],
        tile8: &[u8],
        tids: &[i64],
        q32: &[f32],
        q8: &[u8],
        exq: &[i64],
        heaps: &mut [(u32, i64)],
        hlen: &mut [u32],
        k: usize,
    ) -> (usize, usize) {
        let d = self.d;
        let d8 = stride8(d);
        let nt = tids.len();
        let (mut applied, mut passed) = (0usize, 0usize);
        for &(_, slot) in group {
            let si = slot as usize;
            let qrow = &q32[si * d..(si + 1) * d];
            let qcode = &q8[si * d8..(si + 1) * d8];
            let h = &mut heaps[si * k..(si + 1) * k];
            let mut len = hlen[si] as usize;
            let ex = exq[si];
            let mut worst = if len == k { h[0] } else { WORST };
            let mut limit = lb_limit(worst.0, d);
            for i in 0..nt {
                // Exact prefilter: a candidate whose cell bound already
                // exceeds the k-th best cannot be offered, so it never pays
                // for the float32 distance. Nothing is approximated. An
                // unfilled heap has no k-th best to beat, so the bound is
                // not even computed; those pairs also stay out of the
                // counts, which judge the filter on pairs it could prune.
                if limit != u32::MAX {
                    applied += 1;
                    if lb_cells(qcode, &tile8[i * d8..(i + 1) * d8]) > limit {
                        continue;
                    }
                    passed += 1;
                }
                let bits = l1::<D>(qrow, &tile[i * d..(i + 1) * d], d).to_bits();
                let id = tids[i];
                if hless((bits, id), worst) && id != ex {
                    heap_offer(h, &mut len, bits, id);
                    worst = if len == k { h[0] } else { WORST };
                    limit = lb_limit(worst.0, d);
                }
            }
            hlen[si] = len as u32;
        }
        (applied, passed)
    }

    /// One block of the batched, bucket-centric join.
    ///
    /// Table by table, the block's probe keys are grouped by bucket (a sort
    /// on `(key, slot)`), and each bucket the block touches is loaded
    /// **once** and scored against every query that probes it — instead of
    /// once per query, as a per-query gather does. That turns the query
    /// into a sequence of dense `queries x points x d` tiles and removes
    /// the random-access dedup stamp entirely: a point shared with the
    /// query by several tables is simply offered to the heap several times,
    /// and `heap_offer` keeps ids distinct.
    ///
    /// Heaps are left in `ws` for the caller to relax and emit.
    fn query_block(
        &self,
        ws: &mut BWs,
        q: &[f64],
        nq: usize,
        k: usize,
        ex: Option<&[i64]>,
        tally: &mut Tally,
    ) {
        let (d, ns, nc) = (self.d, self.n_static, self.n_cand());
        ws.reset(nq, d, k, self.kdim, self.prefilter() && nq >= BATCH_MIN);
        for i in 0..nq * d {
            ws.q32[i] = q[i] as f32;
        }
        // The bound costs per-block setup (codes of the queries, a code tile)
        // and a second gathered row per point, which only blocks with many
        // queries per bucket repay: below BATCH_MIN a block is 7% slower.
        let mut prefilter = self.prefilter() && nq >= BATCH_MIN;
        let (mut survived, mut tested) = (0usize, 0usize);
        let (mut mark_s, mut mark_t, mut dead_run) = (0usize, 0usize, 0usize);
        let d8 = if prefilter { stride8(d) } else { 0 };
        ws.q8.clear();
        ws.q8.resize(nq * d8, 0);
        for i in 0..nq * usize::from(prefilter) {
            for j in 0..d {
                ws.q8[i * d8 + j] = code8(ws.q32[i * d + j]);
            }
        }
        for i in 0..nq {
            ws.exq[i] = ex.map_or(-1, |e| e[i]);
        }

        let (mut pairs, mut loads) = (Count::new(), Count::new());
        let BWs {
            q32,
            q8,
            exq,
            heaps,
            hlen,
            codes,
            frac,
            clos,
            probe,
            gids,
            tile,
            tile8,
            tids,
            ..
        } = ws;

        for t in 0..self.l {
            // One interval pair per table, not per tile: gather is the probe
            // hashing and the bucket grouping, refine everything after it.
            let t0 = Clock::start();
            probe.clear();
            for i in 0..nq {
                let x = &q[i * d..(i + 1) * d];
                self.probe_keys(x, t, codes, frac, clos, |key| probe.push((key, i as u32)));
            }
            // Group by bucket. The keys of one table live in [0, B^K), so
            // this is a bucket-major reordering of the block's probes.
            probe.sort_unstable();
            tally.gather(t0);
            let t1 = Clock::start();

            let (sk_s, sid_s) = (
                &self.skeys_s[t * ns..(t + 1) * ns],
                &self.sids_s[t * ns..(t + 1) * ns],
            );
            let (sk_c, sid_c) = if nc > 0 {
                self.cand_tier(t)
            } else {
                (&[][..], &[][..])
            };

            let mut gs = 0usize;
            while gs < probe.len() {
                let key = probe[gs].0;
                let mut ge = gs + 1;
                while ge < probe.len() && probe[ge].0 == key {
                    ge += 1;
                }
                let group = &probe[gs..ge];
                gs = ge;
                gids.clear();
                if ns > 0 {
                    let (lo, hi) = if !self.offs_s.is_empty() {
                        let row = self.offs_s.len() / self.l;
                        let ot = &self.offs_s[t * row..(t + 1) * row];
                        (ot[key as usize] as usize, ot[key as usize + 1] as usize)
                    } else {
                        (lower_bound(sk_s, key), lower_bound(sk_s, key + 1))
                    };
                    gids.extend_from_slice(&sid_s[lo..hi]);
                }
                if nc > 0 {
                    let (lo, hi) = if !self.offs_c.is_empty() {
                        let row = self.offs_c.len() / self.l;
                        let ot = &self.offs_c[t * row..(t + 1) * row];
                        (ot[key as usize] as usize, ot[key as usize + 1] as usize)
                    } else {
                        (lower_bound(sk_c, key), lower_bound(sk_c, key + 1))
                    };
                    gids.extend_from_slice(&sid_c[lo..hi]);
                }
                if gids.is_empty() {
                    continue;
                }
                pairs.add(gids.len() * group.len());
                loads.add(gids.len());

                for chunk in gids.chunks(TILE) {
                    if prefilter {
                        let (applied, passed) = self.score_chunk_pruned(
                            group, chunk, tile, tile8, tids, q32, q8, exq, heaps, hlen, k,
                        );
                        tested += applied;
                        survived += passed;
                        continue;
                    }
                    // Gather the scattered rows into one contiguous tile.
                    // This is where the block pays for random access, and it
                    // pays once per block rather than once per query, which
                    // is the whole reason the batched path tiles at all. A
                    // software prefetch used to run ahead of this copy; it
                    // was the crate's only `unsafe` and did not survive
                    // re-measurement (see `refine_topk`).
                    for (j, &id) in chunk.iter().enumerate() {
                        let base = id as usize * d;
                        tile[j * d..(j + 1) * d].copy_from_slice(&self.pts32[base..base + d]);
                        tids[j] = id;
                    }
                    let n = chunk.len();
                    let (tl, ti) = (&tile[..n * d], &tids[..n]);
                    // Dispatch the dimensionality into the kernel's type,
                    // once per tile (a few hundred pairs), so the match is
                    // free. **Only 8, 16 and 24 are specialized, and
                    // widening that list makes it slower.** Those three are
                    // the one-, two- and three-vector cases, where the
                    // vector loop's guard and scalar epilogue cost more
                    // than the arithmetic they guard: const `D` deletes
                    // both and is worth 20-25%. From `d = 32` up the loop amortises
                    // the guards on its own and a constant trip count
                    // instead invites LLVM to *fully unroll*, which is
                    // 41% (d=32) to 73% (d=64) slower than the vectorized
                    // loop the runtime-`d` instantiation gets. Below 8
                    // there is no vector loop to guard and const `D` costs
                    // 20% as well. Measured, all of it — see OPTIMIZE.md.
                    match d {
                        8 => self.score_tile::<8>(group, tl, ti, q32, exq, heaps, hlen, k),
                        16 => self.score_tile::<16>(group, tl, ti, q32, exq, heaps, hlen, k),
                        24 => self.score_tile::<24>(group, tl, ti, q32, exq, heaps, hlen, k),
                        _ => self.score_tile::<0>(group, tl, ti, q32, exq, heaps, hlen, k),
                    }
                }
                // Judge the bound on the pairs it was applied to since the last
                // look. Pairs met while a heap is unfilled are not counted
                // (see `score_tile_pruned`).
                if prefilter && tested - mark_t >= PREFILTER_WINDOW {
                    if filter_dead(survived - mark_s, tested - mark_t, KNN_PREFILTER_DEAD) {
                        dead_run += 1;
                        prefilter = dead_run < PREFILTER_DEAD_RUN;
                    } else {
                        dead_run = 0;
                    }
                    (mark_s, mark_t) = (survived, tested);
                }
            }
            tally.refine(t1);
        }
        // No dedup on this path: every pair is scored.
        tally.scored(pairs, loads);
    }

    /// Gather one tile of a bucket (coordinates and 8-bit codes) and score it
    /// behind the prefilter.
    ///
    /// Kept out of line: inlined next to the unfiltered gather and scoring in
    /// `query_block`, it changed the register allocation of that hot loop and
    /// cost the blocks that never use the filter 5%.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn score_chunk_pruned(
        &self,
        group: &[(i64, u32)],
        chunk: &[i64],
        tile: &mut [f32],
        tile8: &mut [u8],
        tids: &mut [i64],
        q32: &[f32],
        q8: &[u8],
        exq: &[i64],
        heaps: &mut [(u32, i64)],
        hlen: &mut [u32],
        k: usize,
    ) -> (usize, usize) {
        let (d, d8) = (self.d, stride8(self.d));
        for (j, &id) in chunk.iter().enumerate() {
            let (b, b8) = (id as usize * d, id as usize * d8);
            tile[j * d..(j + 1) * d].copy_from_slice(&self.pts32[b..b + d]);
            tile8[j * d8..(j + 1) * d8].copy_from_slice(&self.pts8[b8..b8 + d8]);
            tids[j] = id;
        }
        let n = chunk.len();
        let (tl, t8, ti) = (&tile[..n * d], &tile8[..n * d8], &tids[..n]);
        if self.p != 1.0 {
            return self.score_tile_lp_pruned(group, tl, t8, ti, q32, q8, exq, heaps, hlen, k);
        }
        match d {
            24 => self.score_tile_pruned::<24>(group, tl, t8, ti, q32, q8, exq, heaps, hlen, k),
            _ => self.score_tile_pruned::<0>(group, tl, t8, ti, q32, q8, exq, heaps, hlen, k),
        }
    }

    /// Score one tile against every query of a bucket group, keeping the
    /// points within `r32`: the radius twin of [`Self::score_tile`].
    ///
    /// The row grouping of the k-NN tile, always at runtime `d` (see the call
    /// site); nothing is ranked here, so there is no heap and no running
    /// worst to hold.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn score_tile_radius<const D: usize>(
        &self,
        group: &[(i64, u32)],
        tile: &[f32],
        tids: &[i64],
        q32: &[f32],
        exq: &[i64],
        rhits: &mut [Vec<u64>],
        r32: f32,
    ) {
        if self.p != 1.0 {
            let d = self.d;
            let nt = tids.len();
            let p32 = self.p as f32;
            for &(_, slot) in group {
                let si = slot as usize;
                let qrow = &q32[si * d..(si + 1) * d];
                let (ex, hits) = (exq[si], &mut rhits[si]);
                for i in 0..nt {
                    let dd = dist_lp_32(qrow, &tile[i * d..(i + 1) * d], p32);
                    let id = tids[i];
                    if dd <= r32 && id != ex {
                        push_hit(hits, pack_hit(dd.to_bits(), id));
                    }
                }
            }
            return;
        }
        let d = self.d;
        let nt = tids.len();
        for &(_, slot) in group {
            let si = slot as usize;
            let qrow = &q32[si * d..(si + 1) * d];
            let (ex, hits) = (exq[si], &mut rhits[si]);
            let mut i = 0;
            while i + ROWS <= nt {
                let ds = dist_l1_rows::<D>(qrow, &tile[i * d..(i + ROWS) * d], d);
                for r in 0..ROWS {
                    let id = tids[i + r];
                    if ds[r] <= r32 && id != ex {
                        push_hit(hits, pack_hit(ds[r].to_bits(), id));
                    }
                }
                i += ROWS;
            }
            while i < nt {
                let dd = l1::<D>(qrow, &tile[i * d..(i + 1) * d], d);
                let id = tids[i];
                if dd <= r32 && id != ex {
                    push_hit(hits, pack_hit(dd.to_bits(), id));
                }
                i += 1;
            }
        }
    }

    /// [`Self::score_tile_radius`] behind the exact 8-bit prefilter.
    ///
    /// The cutoff is fixed, so `limit` (see [`lb_limit`]) is computed once per
    /// block: a point whose cell bound exceeds it is farther than `r32` and
    /// never pays for the float32 distance. Always runtime `d`, like the
    /// unfiltered radius tile, so the surviving distances are the same f32s.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn score_tile_radius_pruned(
        &self,
        group: &[(i64, u32)],
        tile: &[f32],
        tile8: &[u8],
        tids: &[i64],
        q32: &[f32],
        q8: &[u8],
        exq: &[i64],
        rhits: &mut [Vec<u64>],
        r32: f32,
        limit: u32,
    ) -> usize {
        let d = self.d;
        let d8 = stride8(d);
        let mut scored = 0;
        for &(_, slot) in group {
            let si = slot as usize;
            let qrow = &q32[si * d..(si + 1) * d];
            let qcode = &q8[si * d8..(si + 1) * d8];
            let (ex, hits) = (exq[si], &mut rhits[si]);
            for (i, &id) in tids.iter().enumerate() {
                if lb_cells(qcode, &tile8[i * d8..(i + 1) * d8]) > limit {
                    continue;
                }
                scored += 1;
                let dd = l1::<0>(qrow, &tile[i * d..(i + 1) * d], d);
                if dd <= r32 && id != ex {
                    push_hit(hits, pack_hit(dd.to_bits(), id));
                }
            }
        }
        scored
    }

    /// Gather one tile of a bucket (coordinates and 8-bit codes) and score it
    /// behind the radius prefilter; out of line for the reason given on
    /// [`Self::score_chunk_pruned`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn score_chunk_radius_pruned(
        &self,
        group: &[(i64, u32)],
        chunk: &[i64],
        tile: &mut [f32],
        tile8: &mut [u8],
        tids: &mut [i64],
        q32: &[f32],
        q8: &[u8],
        exq: &[i64],
        rhits: &mut [Vec<u64>],
        r32: f32,
        limit: u32,
    ) -> usize {
        let (d, d8) = (self.d, stride8(self.d));
        for (j, &id) in chunk.iter().enumerate() {
            let (b, b8) = (id as usize * d, id as usize * d8);
            tile[j * d..(j + 1) * d].copy_from_slice(&self.pts32[b..b + d]);
            tile8[j * d8..(j + 1) * d8].copy_from_slice(&self.pts8[b8..b8 + d8]);
            tids[j] = id;
        }
        let n = chunk.len();
        let (tl, t8, ti) = (&tile[..n * d], &tile8[..n * d8], &tids[..n]);
        if self.p != 1.0 {
            return self
                .score_tile_radius_lp_pruned(group, tl, t8, ti, q32, q8, exq, rhits, r32, limit);
        }
        self.score_tile_radius_pruned(group, tl, t8, ti, q32, q8, exq, rhits, r32, limit)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn score_tile_radius_lp_pruned(
        &self,
        group: &[(i64, u32)],
        tile: &[f32],
        tile8: &[u8],
        tids: &[i64],
        q32: &[f32],
        q8: &[u8],
        exq: &[i64],
        rhits: &mut [Vec<u64>],
        r32: f32,
        limit: u32,
    ) -> usize {
        let d = self.d;
        let d8 = stride8(d);
        let p32 = self.p as f32;
        let lut = &self.lut_lp;
        let mut scored = 0;
        for &(_, slot) in group {
            let si = slot as usize;
            let qrow = &q32[si * d..(si + 1) * d];
            let qcode = &q8[si * d8..(si + 1) * d8];
            let (ex, hits) = (exq[si], &mut rhits[si]);
            for (i, &id) in tids.iter().enumerate() {
                if lb_cells_lp(qcode, &tile8[i * d8..(i + 1) * d8], d, lut) > limit {
                    continue;
                }
                scored += 1;
                let dd = dist_lp_32(qrow, &tile[i * d..(i + 1) * d], p32);
                if dd <= r32 && id != ex {
                    push_hit(hits, pack_hit(dd.to_bits(), id));
                }
            }
        }
        scored
    }

    /// One block of the batched radius join: [`Self::query_block`] with a
    /// cutoff in place of a heap.
    ///
    /// The per-query radius scan probes every table once per query and
    /// deduplicates through an `n`-sized stamp, so at ESS's d=32 shape its
    /// gather alone cost 13x the k-NN join's per query. Here each bucket a
    /// block touches is read once and scored against every query probing it,
    /// as on the k-NN path. A point a query shares through several tables is
    /// scored once per table and arrives once per table; the hit lists are
    /// deduplicated by id when the block ends, keeping each id's smallest
    /// distance (the copies are the same f32 by construction; the minimum
    /// makes that a non-assumption). Hit lists are left in `ws.rhits`, in
    /// `(distance, id)` order -- the order of the per-query scan.
    #[allow(clippy::too_many_arguments)]
    fn radius_block(
        &self,
        ws: &mut BWs,
        q: &[f64],
        nq: usize,
        r32: f32,
        ex: Option<&[i64]>,
        tally: &mut Tally,
    ) {
        let (d, ns, nc) = (self.d, self.n_static, self.n_cand());
        let mut prefilter = self.prefilter();
        ws.reset(nq, d, 0, self.kdim, prefilter);
        ws.rhits.resize_with(nq, Vec::new);
        for h in &mut ws.rhits[..nq] {
            h.clear();
        }
        ws.rclean.clear();
        ws.rclean.resize(nq, 0);
        for i in 0..nq * d {
            ws.q32[i] = q[i] as f32;
        }
        let d8 = if prefilter { stride8(d) } else { 0 };
        ws.q8.clear();
        ws.q8.resize(nq * d8, 0);
        for i in 0..nq * usize::from(prefilter) {
            for j in 0..d {
                ws.q8[i * d8 + j] = code8(ws.q32[i * d + j]);
            }
        }
        for i in 0..nq {
            ws.exq[i] = ex.map_or(-1, |e| e[i]);
        }
        let limit = if self.p == 1.0 {
            lb_limit(r32.to_bits(), d)
        } else {
            lb_limit_lp(r32.to_bits(), d)
        };
        let (mut survived, mut tested) = (0usize, 0usize);

        let (mut pairs, mut loads) = (Count::new(), Count::new());
        let BWs {
            q32,
            q8,
            exq,
            codes,
            frac,
            clos,
            probe,
            gids,
            tile,
            tile8,
            tids,
            rhits,
            rclean,
            ..
        } = ws;
        let rhits = &mut rhits[..nq];

        for t in 0..self.l {
            let t0 = Clock::start();
            probe.clear();
            for i in 0..nq {
                let x = &q[i * d..(i + 1) * d];
                self.probe_keys(x, t, codes, frac, clos, |key| probe.push((key, i as u32)));
            }
            probe.sort_unstable();
            tally.gather(t0);
            let t1 = Clock::start();

            let (sk_s, sid_s) = (
                &self.skeys_s[t * ns..(t + 1) * ns],
                &self.sids_s[t * ns..(t + 1) * ns],
            );
            let (sk_c, sid_c) = if nc > 0 {
                self.cand_tier(t)
            } else {
                (&[][..], &[][..])
            };

            let mut gs = 0usize;
            while gs < probe.len() {
                let key = probe[gs].0;
                let mut ge = gs + 1;
                while ge < probe.len() && probe[ge].0 == key {
                    ge += 1;
                }
                let group = &probe[gs..ge];
                gs = ge;
                gids.clear();
                if ns > 0 {
                    let (lo, hi) = if !self.offs_s.is_empty() {
                        let row = self.offs_s.len() / self.l;
                        let ot = &self.offs_s[t * row..(t + 1) * row];
                        (ot[key as usize] as usize, ot[key as usize + 1] as usize)
                    } else {
                        (lower_bound(sk_s, key), lower_bound(sk_s, key + 1))
                    };
                    gids.extend_from_slice(&sid_s[lo..hi]);
                }
                if nc > 0 {
                    let (lo, hi) = if !self.offs_c.is_empty() {
                        let row = self.offs_c.len() / self.l;
                        let ot = &self.offs_c[t * row..(t + 1) * row];
                        (ot[key as usize] as usize, ot[key as usize + 1] as usize)
                    } else {
                        (lower_bound(sk_c, key), lower_bound(sk_c, key + 1))
                    };
                    gids.extend_from_slice(&sid_c[lo..hi]);
                }
                if gids.is_empty() {
                    continue;
                }
                pairs.add(gids.len() * group.len());
                loads.add(gids.len());
                tested += gids.len() * group.len();

                for chunk in gids.chunks(TILE) {
                    if prefilter {
                        survived += self.score_chunk_radius_pruned(
                            group, chunk, tile, tile8, tids, q32, q8, exq, rhits, r32, limit,
                        );
                        continue;
                    }
                    for (j, &id) in chunk.iter().enumerate() {
                        let base = id as usize * d;
                        tile[j * d..(j + 1) * d].copy_from_slice(&self.pts32[base..base + d]);
                        tids[j] = id;
                    }
                    let n = chunk.len();
                    let (tl, ti) = (&tile[..n * d], &tids[..n]);
                    // Runtime `d` at every width, unlike the k-NN tile's 8/16/24
                    // specialisations: a const-`D` kernel reassociates the sum
                    // differently (the algebraic float methods allow it), and
                    // at d=16 and 24 that moved 9-13% of distances by an ulp
                    // against the per-query scan, which uses `::<0>`. A radius
                    // result is a set cut at `r`, so an ulp can move a point
                    // across it; the join must return what the scan returns.
                    self.score_tile_radius::<0>(group, tl, ti, q32, exq, rhits, r32);
                }
            }
            // A hit arrives once per table it shares with the query, so left
            // alone a list holds up to `L` copies of each id until the block
            // ends, and every query's list is live at once: on a
            // from-scratch ESS start (d=32, 60 hits per query) that was 2.5x
            // the scan's peak memory. Compact any list grown by a quarter
            // since its last compaction: amortised O(1) per hit, and with
            // `push_hit`'s 1.5x growth a list's capacity stays under ~2x its
            // distinct hits -- a packed hit is 8 bytes, the scan's row 16.
            for (h, clean) in rhits.iter_mut().zip(rclean.iter_mut()) {
                if h.len() > *clean as usize + *clean as usize / 4 + 16 {
                    dedup_hits(h);
                    *clean = h.len() as u32;
                }
            }
            // The bound pays by sparing the float32 distance of the pairs it
            // rules out. Measured (d = 24..32): survivors of 3% of the pairs
            // run 22-36% faster, 12% still 3% faster, 47% (a radius that
            // swallows a cluster) 10% slower. Once a table shows more than
            // a fifth surviving, the rest of the block scores unfiltered.
            if prefilter && filter_dead(survived, tested, RADIUS_PREFILTER_DEAD) {
                prefilter = false;
            }
            tally.refine(t1);
        }
        let t2 = Clock::start();
        for h in rhits.iter_mut() {
            dedup_hits(h);
        }
        tally.refine(t2);
        tally.scored(pairs, loads);
    }

    /// Radius over blocks of queries: the batched join, one block per worker.
    ///
    /// Two phases, so the result exists in one copy besides the hit lists:
    /// the blocks hand their packed lists back (moved, not copied), then the
    /// output is sized exactly and each block decodes straight into its own
    /// slice. A per-block flat buffer in between measured 1.6x the scan's
    /// peak RSS: the lists live in the workers' malloc arenas, are freed but
    /// stay resident, and the large buffers after them are mapped fresh.
    fn radius_batched(&self, q: &[f64], d: usize, r32: f32, ex: Option<&[i64]>) -> RadiusRows {
        let m = q.len() / d;
        let qb = self.block_size(m);
        let blocks: Vec<Vec<Vec<u64>>> = (0..m.div_ceil(qb))
            .into_par_iter()
            .map_init(BWs::default, |bws, bi| {
                let (q0, q1) = (bi * qb, ((bi + 1) * qb).min(m));
                let nq = q1 - q0;
                let mut tally = Tally::new();
                self.radius_block(
                    bws,
                    &q[q0 * d..q1 * d],
                    nq,
                    r32,
                    ex.map(|e| &e[q0..q1]),
                    &mut tally,
                );
                tally.queries(nq);
                self.stats.add(&tally);
                bws.rhits[..nq].iter_mut().map(std::mem::take).collect()
            })
            .collect();

        let counts: Vec<usize> = blocks.iter().flatten().map(Vec::len).collect();
        let total = counts.iter().sum();
        let mut ids = vec![0i64; total];
        let mut dists = vec![0.0f64; total];
        let t1 = Clock::start();
        let mut parts = Vec::with_capacity(blocks.len());
        let (mut ri, mut rd) = (&mut ids[..], &mut dists[..]);
        for b in &blocks {
            let n = b.iter().map(Vec::len).sum();
            let (hi, ti) = std::mem::take(&mut ri).split_at_mut(n);
            let (hd, td) = std::mem::take(&mut rd).split_at_mut(n);
            parts.push((hi, hd));
            (ri, rd) = (ti, td);
        }
        let p_exp = self.p;
        blocks
            .into_par_iter()
            .zip(parts)
            .for_each(|(lists, (oi, od))| {
                let hits = lists.iter().flatten();
                if p_exp == 1.0 {
                    for ((x, i), dd) in hits.zip(oi.iter_mut()).zip(od.iter_mut()) {
                        *i = (x & u64::from(u32::MAX)) as i64;
                        *dd = f32::from_bits((x >> 32) as u32) as f64;
                    }
                } else {
                    let inv_p = 1.0 / p_exp;
                    for ((x, i), dd) in hits.zip(oi.iter_mut()).zip(od.iter_mut()) {
                        *i = (x & u64::from(u32::MAX)) as i64;
                        *dd = (f32::from_bits((x >> 32) as u32) as f64).powf(inv_p);
                    }
                }
            });
        let mut tally = Tally::new();
        tally.refine(t1);
        self.stats.add(&tally);
        RadiusRows { counts, ids, dists }
    }

    /// Prefix relaxation for one under-filled query (see `lsh.py`).
    fn relax_query(&self, ws: &mut Ws, top: &mut TopK, x: &[f64], k: usize, ex: i64) {
        let mut base = vec![0i64; self.l];
        for t in 0..self.l {
            base[t] = self.query_codes(x, t, &mut ws.codes, &mut ws.frac);
        }
        let need = 4 * k;
        let mut level = self.kdim;
        for lev in 1..self.kdim {
            let width = self.pw[lev];
            let mut cnt = 0usize;
            for t in 0..self.l {
                cnt += self.range_count(t, base[t] / width * width, width);
            }
            if cnt >= need {
                level = lev;
                break;
            }
        }
        ws.stamp_now += 1;
        ws.cand.clear();
        if level < self.kdim {
            let width = self.pw[level];
            for t in 0..self.l {
                self.gather_range(ws, t, base[t] / width * width, width);
            }
        } else {
            // level K spans every point: one exhaustive pass over table 0
            let width = self.pw[self.kdim - 1] * self.b;
            self.gather_range(ws, 0, base[0] / width * width, width);
        }
        top.clear();
        self.refine_topk(ws, top, ex);
    }

    /// Batched prefix relaxation for all under-filled queries in a block (`S4`).
    ///
    /// Computes each under-filled query's exact relaxation level (identical to
    /// [`Self::relax_query`]), resets its heap, and groups queries that share a
    /// `(level, prefix)` range so each bucket range is loaded once into a tile
    /// and scored across all queries in the group behind the exact prefilter.
    #[allow(clippy::too_many_arguments)]
    fn relax_block(
        &self,
        ws: &mut BWs,
        q: &[f64],
        underfull: &[usize],
        k: usize,
        tally: &mut Tally,
    ) -> u64 {
        let tr = Clock::start();
        let (d, ns, nc) = (self.d, self.n_static, self.n_cand());
        let prefilter = self.prefilter() && underfull.len() >= BATCH_MIN;
        let d8 = if prefilter { stride8(d) } else { 0 };
        if prefilter && ws.q8.is_empty() {
            let nq = ws.hlen.len();
            ws.q8.resize(nq * d8, 0);
            ws.tile8.resize(TILE * d8, 0);
            for i in 0..nq {
                for j in 0..d {
                    ws.q8[i * d8 + j] = code8(ws.q32[i * d + j]);
                }
            }
        }
        let need = 4 * k;
        let mut bases = vec![0i64; underfull.len() * self.l];
        let mut levels = vec![self.kdim; underfull.len()];
        for (ui, &si) in underfull.iter().enumerate() {
            let x = &q[si * d..(si + 1) * d];
            let base = &mut bases[ui * self.l..(ui + 1) * self.l];
            for t in 0..self.l {
                base[t] = self.query_codes(x, t, &mut ws.codes, &mut ws.frac);
            }
            for lev in 1..self.kdim {
                let width = self.pw[lev];
                let mut cnt = 0usize;
                for (t, &bt) in base.iter().enumerate() {
                    cnt += self.range_count(t, bt / width * width, width);
                }
                if cnt >= need {
                    levels[ui] = lev;
                    break;
                }
            }
            ws.hlen[si] = 0;
        }

        let BWs {
            q32,
            q8,
            exq,
            probe,
            gids,
            tile,
            tile8,
            tids,
            heaps,
            hlen,
            ..
        } = ws;

        // 1. Queries with level < kdim: process by (level, table) grouped by prefix key.
        for lev in 1..self.kdim {
            let width = self.pw[lev];
            if !levels.contains(&lev) {
                continue;
            }
            for t in 0..self.l {
                probe.clear();
                for (ui, &si) in underfull.iter().enumerate() {
                    if levels[ui] == lev {
                        let pref = bases[ui * self.l + t] / width * width;
                        probe.push((pref, si as u32));
                    }
                }
                probe.sort_unstable();
                let (sk_s, sid_s) = (
                    &self.skeys_s[t * ns..(t + 1) * ns],
                    &self.sids_s[t * ns..(t + 1) * ns],
                );
                let (sk_c, sid_c) = if nc > 0 {
                    self.cand_tier(t)
                } else {
                    (&[][..], &[][..])
                };
                let mut gs = 0usize;
                while gs < probe.len() {
                    let pref = probe[gs].0;
                    let mut ge = gs + 1;
                    while ge < probe.len() && probe[ge].0 == pref {
                        ge += 1;
                    }
                    let group = &probe[gs..ge];
                    gs = ge;
                    gids.clear();
                    if ns > 0 {
                        let lo = lower_bound(sk_s, pref);
                        let hi = lower_bound(sk_s, pref + width);
                        gids.extend_from_slice(&sid_s[lo..hi]);
                    }
                    if nc > 0 {
                        let lo = lower_bound(sk_c, pref);
                        let hi = lower_bound(sk_c, pref + width);
                        gids.extend_from_slice(&sid_c[lo..hi]);
                    }
                    if gids.is_empty() {
                        continue;
                    }
                    for chunk in gids.chunks(TILE) {
                        if prefilter {
                            self.score_chunk_pruned(
                                group, chunk, tile, tile8, tids, q32, q8, exq, heaps, hlen, k,
                            );
                        } else {
                            for (j, &id) in chunk.iter().enumerate() {
                                let base = id as usize * d;
                                tile[j * d..(j + 1) * d]
                                    .copy_from_slice(&self.pts32[base..base + d]);
                                tids[j] = id;
                            }
                            let n = chunk.len();
                            self.score_tile::<0>(
                                group,
                                &tile[..n * d],
                                &tids[..n],
                                q32,
                                exq,
                                heaps,
                                hlen,
                                k,
                            );
                        }
                    }
                }
            }
        }

        // 2. Queries that reached level == kdim: single exhaustive pass over table 0.
        probe.clear();
        for (ui, &si) in underfull.iter().enumerate() {
            if levels[ui] == self.kdim {
                probe.push((0, si as u32));
            }
        }
        if !probe.is_empty() {
            gids.clear();
            if ns > 0 {
                gids.extend_from_slice(&self.sids_s[..ns]);
            }
            if nc > 0 {
                let (_, sid_c) = self.cand_tier(0);
                gids.extend_from_slice(sid_c);
            }
            for chunk in gids.chunks(TILE) {
                if prefilter {
                    self.score_chunk_pruned(
                        probe, chunk, tile, tile8, tids, q32, q8, exq, heaps, hlen, k,
                    );
                } else {
                    for (j, &id) in chunk.iter().enumerate() {
                        let base = id as usize * d;
                        tile[j * d..(j + 1) * d].copy_from_slice(&self.pts32[base..base + d]);
                        tids[j] = id;
                    }
                    let n = chunk.len();
                    self.score_tile::<0>(
                        probe,
                        &tile[..n * d],
                        &tids[..n],
                        q32,
                        exq,
                        heaps,
                        hlen,
                        k,
                    );
                }
            }
        }

        tally.relax_batch(tr, underfull.len())
    }

    /// k-NN over blocks of queries: the batched, bucket-centric join.
    ///
    /// Parallel over blocks, so each worker owns its block's heaps
    /// exclusively — no contention and no per-worker `n`-sized state unless
    /// a query actually needs relaxation.
    #[allow(clippy::too_many_arguments)]
    fn knn_batched(
        &self,
        q: &[f64],
        d: usize,
        k: usize,
        kk: usize,
        ex: Option<&[i64]>,
        out_idx: &mut [i64],
        out_dst: &mut [f64],
    ) {
        let m = out_idx.len() / k;
        let qb = self.block_size(m);
        out_idx
            .par_chunks_mut(qb * k)
            .zip(out_dst.par_chunks_mut(qb * k))
            .enumerate()
            .for_each_init(
                || (BWs::default(), None::<Ws>, TopK::new(k)),
                |(bws, ws, top), (bi, (oi, od))| {
                    let q0 = bi * qb;
                    let nq = oi.len() / k;
                    let mut tally = Tally::new();
                    self.query_block(
                        bws,
                        &q[q0 * d..(q0 + nq) * d],
                        nq,
                        k,
                        ex.map(|e| &e[q0..q0 + nq]),
                        &mut tally,
                    );
                    let t1 = Clock::start();
                    let mut relax_ns = 0u64;
                    let underfull: Vec<usize> =
                        (0..nq).filter(|&i| (bws.hlen[i] as usize) < kk).collect();
                    if underfull.len() >= 4 {
                        relax_ns = self.relax_block(
                            bws,
                            &q[q0 * d..(q0 + nq) * d],
                            &underfull,
                            k,
                            &mut tally,
                        );
                        for i in 0..nq {
                            let len = bws.hlen[i] as usize;
                            let (row_idx, row_dst) =
                                (&mut oi[i * k..(i + 1) * k], &mut od[i * k..(i + 1) * k]);
                            heap_emit(
                                &mut bws.heaps[i * k..(i + 1) * k],
                                len,
                                row_idx,
                                row_dst,
                                self.p,
                            );
                        }
                    } else {
                        for i in 0..nq {
                            let len = bws.hlen[i] as usize;
                            let (row_idx, row_dst) =
                                (&mut oi[i * k..(i + 1) * k], &mut od[i * k..(i + 1) * k]);
                            if len < kk {
                                let x = &q[(q0 + i) * d..(q0 + i + 1) * d];
                                let w =
                                    ws.get_or_insert_with(|| Ws::new(self.n_points, d, self.kdim));
                                for j in 0..d {
                                    w.q32[j] = x[j] as f32;
                                }
                                let tr = Clock::start();
                                self.relax_query(w, top, x, k, bws.exq[i]);
                                relax_ns += tally.relax(tr);
                                top.emit(row_idx, row_dst, self.p);
                            } else {
                                heap_emit(
                                    &mut bws.heaps[i * k..(i + 1) * k],
                                    len,
                                    row_idx,
                                    row_dst,
                                    self.p,
                                );
                            }
                        }
                    }
                    // Emitting the heaps is refinement; relaxation is booked
                    // on its own, and only for the queries that needed it.
                    tally.refine_less(t1, relax_ns);
                    tally.queries(nq);
                    self.stats.add(&tally);
                },
            );
    }

    /// k-NN one query at a time: gather a deduplicated candidate list, then
    /// refine it. Serves batches too small for the join to amortise its
    /// bucket loads over, where scoring each candidate exactly once is
    /// worth the random-access dedup stamp.
    #[allow(clippy::too_many_arguments)]
    fn knn_per_query(
        &self,
        q: &[f64],
        d: usize,
        k: usize,
        kk: usize,
        ex: Option<&[i64]>,
        out_idx: &mut [i64],
        out_dst: &mut [f64],
    ) {
        let m = out_idx.len() / k;
        let chunk = self.scan_chunk(m);
        out_idx
            .par_chunks_mut(chunk * k)
            .zip(out_dst.par_chunks_mut(chunk * k))
            .enumerate()
            .for_each(|(ci, (oi, od))| {
                let mut ws = Ws::new(self.n_points, d, self.kdim);
                let mut top = TopK::new(k);
                let mut tally = Tally::new();
                let rows = oi.chunks_mut(k).zip(od.chunks_mut(k));
                for (i, (row_idx, row_dst)) in rows.enumerate() {
                    let qi = ci * chunk + i;
                    let x = &q[qi * d..(qi + 1) * d];
                    for j in 0..d {
                        ws.q32[j] = x[j] as f32;
                    }
                    let exq = ex.map_or(-1, |e| e[qi]);
                    let t0 = Clock::start();
                    let hits = self.gather_query(&mut ws, x);
                    tally.gather(t0);
                    let t1 = Clock::start();
                    top.clear();
                    self.refine_topk(&ws, &mut top, exq);
                    tally.refine(t1);
                    // The gather deduplicated, so each distinct candidate is
                    // scored once: `cands` < `pairs` whenever tables overlap.
                    tally.cands(ws.cand.len());
                    tally.hits(hits, hits);
                    tally.queries(1);
                    if top.len < kk {
                        let t2 = Clock::start();
                        self.relax_query(&mut ws, &mut top, x, k, exq);
                        tally.relax(t2);
                    }
                    top.emit(row_idx, row_dst, self.p);
                }
                self.stats.add(&tally);
            });
    }

    /// Queries per chunk of the per-query and radius scans: four chunks per
    /// worker, so work still balances across the pool while each chunk
    /// allocates its workspace and publishes its counters once.
    fn scan_chunk(&self, m: usize) -> usize {
        m.div_ceil(4 * rayon::current_num_threads().max(1)).max(1)
    }
}

#[pymethods]
impl RustLshIndex {
    #[new]
    /// Build an empty index from drawn hash parameters.
    ///
    /// Args:
    ///     b: Cells per dimension, `B >= 2`.
    ///     k: Sampled dimensions per table, `K`.
    ///     l: Number of tables, `L`.
    ///     probes: Neighbour-cell probes per table per query.
    ///     s: `(L, K)` int64 sampled dimension indices.
    ///     u: `(L, K)` float64 per-dimension offsets in `[0, 1)`.
    ///     block: Queries per block of the batched join (k-NN and, at
    ///         `d <= 32` with 64+ queries per block, radius); `1` selects the
    ///         per-query paths, `0` sizes blocks from the worker count.
    ///     p: Toroidal L^p exponent in `(0, 1]` (default `1.0`).
    #[pyo3(signature = (b, k, l, probes, s, u, block=1024, p=1.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        b: i64,
        k: usize,
        l: usize,
        probes: usize,
        s: PyReadonlyArray2<i64>,
        u: PyReadonlyArray2<f64>,
        block: usize,
        p: f64,
    ) -> PyResult<Self> {
        if s.shape() != [l, k] || u.shape() != [l, k] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "S and U must have shape (L, K)",
            ));
        }
        let mut pw = vec![1i64; k];
        for j in 1..k {
            pw[j] = pw[j - 1] * b;
        }
        Ok(RustLshIndex {
            b,
            kdim: k,
            l,
            probes,
            block,
            p,
            lut_lp: if p == 1.0 {
                [0u16; 129]
            } else {
                build_lp_lut(p)
            },
            s: s.as_slice()?.to_vec(),
            u: u.as_slice()?.to_vec(),
            pw,
            d: 0,
            n_points: 0,
            n_static: 0,
            pts: Vec::new(),
            pts32: Vec::new(),
            pts8: Vec::new(),
            skeys_s: Vec::new(),
            sids_s: Vec::new(),
            offs_s: Vec::new(),
            keys_c: Vec::new(),
            skeys_c: Vec::new(),
            sids_c: Vec::new(),
            offs_c: Vec::new(),
            stats: QueryStats::new(),
        })
    }

    /// Hash and sort both tiers from scratch.
    ///
    /// Args:
    ///     points: `(n, d)` float64 in `[0, 1)`; the first `n_static` rows
    ///         are the static tier, the rest the candidate tier.
    ///     n_static: Size of the static tier.
    fn build(
        &mut self,
        py: Python<'_>,
        points: PyReadonlyArray2<f64>,
        n_static: usize,
    ) -> PyResult<()> {
        let shape = points.shape();
        let (n, d) = (shape[0], shape[1]);
        let pts = points.as_slice()?.to_vec();
        py.detach(|| {
            self.d = d;
            self.n_points = n;
            self.n_static = n_static;
            self.pts32 = pts.iter().map(|&v| v as f32).collect();
            self.pts8 = Vec::new();
            self.push_codes(0..n);
            self.pts = pts;
            let keys = self.compute_keys(0, n_static);
            let (sk, si) = self.sort_tier(&keys, n_static, 0);
            self.skeys_s = sk;
            self.sids_s = si;
            self.build_static_offsets();
            self.build_candidate_tier();
        });
        Ok(())
    }

    /// Selective refresh: re-place only entries whose key changed, by
    /// delete + merge (new-before-kept on equal keys).
    fn update(&mut self, py: Python<'_>, coords: PyReadonlyArray2<f64>) -> PyResult<()> {
        let c = coords.as_slice()?.to_vec();
        py.detach(|| {
            let (nc, d, off) = (self.n_cand(), self.d, self.n_static);
            self.pts[off * d..].copy_from_slice(&c);
            for (dst, &v) in self.pts32[off * d..].iter_mut().zip(c.iter()) {
                *dst = v as f32;
            }
            self.pts8.truncate(off * stride8(d));
            self.push_codes(off..self.n_points);
            let new_keys = self.compute_keys(off, nc);

            let old_keys = std::mem::take(&mut self.keys_c);
            let mut skeys_c = std::mem::take(&mut self.skeys_c);
            let mut sids_c = std::mem::take(&mut self.sids_c);
            skeys_c
                .par_chunks_mut(nc.max(1))
                .zip(sids_c.par_chunks_mut(nc.max(1)))
                .enumerate()
                .for_each(|(t, (sk, si))| {
                    let nk = &new_keys[t * nc..(t + 1) * nc];
                    let ok = &old_keys[t * nc..(t + 1) * nc];
                    let mut moved: Vec<(i64, i64)> = (0..nc)
                        .filter(|&i| nk[i] != ok[i])
                        .map(|i| (nk[i], (off + i) as i64))
                        .collect();
                    if moved.is_empty() {
                        return;
                    }
                    moved.sort_unstable();
                    let kept: Vec<(i64, i64)> = (0..nc)
                        .filter(|&i| {
                            let row = (si[i] as usize) - off;
                            nk[row] == ok[row]
                        })
                        .map(|i| (sk[i], si[i]))
                        .collect();
                    let (mut a, mut b) = (0usize, 0usize);
                    for i in 0..nc {
                        if a < moved.len() && (b >= kept.len() || moved[a].0 <= kept[b].0) {
                            sk[i] = moved[a].0;
                            si[i] = moved[a].1;
                            a += 1;
                        } else {
                            sk[i] = kept[b].0;
                            si[i] = kept[b].1;
                            b += 1;
                        }
                    }
                });
            self.skeys_c = skeys_c;
            self.sids_c = sids_c;
            self.keys_c = new_keys;
            self.build_cand_offsets();
        });
        Ok(())
    }

    /// Merge candidates into the static tier (candidate-before-static on
    /// equal keys), then install the new batch.
    fn promote(&mut self, py: Python<'_>, new_candidates: PyReadonlyArray2<f64>) -> PyResult<()> {
        let c = new_candidates.as_slice()?.to_vec();
        let m = new_candidates.shape()[0];
        py.detach(|| {
            let nc = self.n_cand();
            if nc > 0 {
                let n = self.n_points;
                let ns = self.n_static;
                let mut skeys = vec![0i64; self.l * n];
                let mut sids = vec![0i64; self.l * n];
                skeys
                    .par_chunks_mut(n)
                    .zip(sids.par_chunks_mut(n))
                    .enumerate()
                    .for_each(|(t, (dk, di))| {
                        let sk = &self.skeys_s[t * ns..(t + 1) * ns];
                        let si = &self.sids_s[t * ns..(t + 1) * ns];
                        let ck = &self.skeys_c[t * nc..(t + 1) * nc];
                        let ci = &self.sids_c[t * nc..(t + 1) * nc];
                        let (mut a, mut b) = (0usize, 0usize);
                        for i in 0..n {
                            if a < nc && (b >= ns || ck[a] <= sk[b]) {
                                dk[i] = ck[a];
                                di[i] = ci[a];
                                a += 1;
                            } else {
                                dk[i] = sk[b];
                                di[i] = si[b];
                                b += 1;
                            }
                        }
                    });
                self.skeys_s = skeys;
                self.sids_s = sids;
            }
            self.n_static = self.n_points;
            self.build_static_offsets();
            if m > 0 {
                self.pts.extend_from_slice(&c);
                self.pts32.extend(c.iter().map(|&v| v as f32));
                self.n_points += m;
                self.push_codes(self.n_points - m..self.n_points);
            }
            self.build_candidate_tier();
        });
        Ok(())
    }

    /// Exact k nearest neighbours of each query under toroidal L1.
    ///
    /// The hash selects candidates; every returned distance is exact. Rows
    /// are ascending by `(distance, id)` and padded with `-1` / `inf` when
    /// fewer than `k` points exist.
    ///
    /// Args:
    ///     queries: `(m, d)` float64 in `[0, 1)`.
    ///     k: Neighbours per query.
    ///     exclude_ids: Optional `(m,)` int64, one id excluded per query —
    ///         the self-join.
    ///
    /// Returns:
    ///     `(idx, dist)`, both `(m, k)`: int64 ids and float64 distances.
    #[pyo3(signature = (queries, k, exclude_ids=None))]
    fn query_knn<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<f64>,
        k: usize,
        exclude_ids: Option<PyReadonlyArray1<i64>>,
    ) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>)> {
        let shape = queries.shape();
        let (m, d) = (shape[0], shape[1]);
        let q = queries.as_slice()?.to_vec();
        let ex: Option<Vec<i64>> = match &exclude_ids {
            Some(e) => Some(e.as_slice()?.to_vec()),
            None => None,
        };
        let mut out_idx = vec![-1i64; m * k];
        let mut out_dst = vec![f64::INFINITY; m * k];

        py.detach(|| {
            if k == 0 || m == 0 {
                return;
            }
            let reachable = self.n_points - usize::from(ex.is_some());
            let kk = k.min(reachable);
            // block == 1 asks for one query per block, i.e. no batching:
            // the per-query path is that, without the wasted machinery.
            if m >= BATCH_MIN && self.block != 1 {
                self.stats.set_path(Path::Batched);
                self.knn_batched(&q, d, k, kk, ex.as_deref(), &mut out_idx, &mut out_dst);
            } else {
                self.stats.set_path(Path::PerQuery);
                self.knn_per_query(&q, d, k, kk, ex.as_deref(), &mut out_idx, &mut out_dst);
            }
        });
        Ok((
            PyArray1::from_vec(py, out_idx).reshape([m, k])?,
            PyArray1::from_vec(py, out_dst).reshape([m, k])?,
        ))
    }

    /// Every point within `radius` of each query, exactly.
    ///
    /// Args:
    ///     queries: `(m, d)` float64 in `[0, 1)`.
    ///     radius: Toroidal-L1 cutoff.
    ///     exclude_ids: Optional `(m,)` int64, one id excluded per query.
    ///
    /// Returns:
    ///     `(indptr, ids, dists)` in CSR form: query `i` owns
    ///     `ids[indptr[i]:indptr[i+1]]`.
    #[pyo3(signature = (queries, radius, exclude_ids=None))]
    fn query_radius<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<f64>,
        radius: f64,
        exclude_ids: Option<PyReadonlyArray1<i64>>,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let shape = queries.shape();
        let (m, d) = (shape[0], shape[1]);
        let q = queries.as_slice()?.to_vec();
        let ex: Option<Vec<i64>> = match &exclude_ids {
            Some(e) => Some(e.as_slice()?.to_vec()),
            None => None,
        };
        let r32 = if self.p == 1.0 || radius <= 0.0 {
            radius as f32
        } else {
            (radius as f32).powf(self.p as f32)
        };
        let p_exp = self.p;
        let p32 = self.p as f32;

        let out: RadiusOut = py.detach(|| {
            // BATCH_MIN queries *per block*, not per call as on the k-NN path.
            // Scan vs join in one build, interleaved (d = 8/16/32, the W4 and
            // ESS targets): the join wins from 64 queries per block (m = 1024
            // on 16 workers: 0.71-0.99x) and loses below 32 (m <= 512: up to
            // 1.21x at d = 32). A radius hit list costs more than a k-NN heap
            // slot, so the join needs more reuse before it pays. block == 1
            // asks for the scan; above RADIUS_JOIN_MAX_D the scan always wins.
            let radius_join_max_d = if self.prefilter() {
                PREFILTER_MAX_D
            } else {
                RADIUS_JOIN_MAX_D
            };
            if self.block != 1
                && d <= radius_join_max_d
                && self.block_size(m) >= BATCH_MIN
                && self.n_points <= u32::MAX as usize
            {
                self.stats.set_path(Path::RadiusBatched);
                return RadiusOut::Flat(self.radius_batched(&q, d, r32, ex.as_deref()));
            }
            self.stats.set_path(Path::Radius);
            let chunk = self.scan_chunk(m);
            let chunks = (0..m.div_ceil(chunk))
                .into_par_iter()
                .map(|c| {
                    let (lo, hi) = (c * chunk, ((c + 1) * chunk).min(m));
                    let mut ws = Ws::new(self.n_points, d, self.kdim);
                    let mut tally = Tally::new();
                    let mut out = Vec::with_capacity(hi - lo);
                    for qi in lo..hi {
                        let x = &q[qi * d..(qi + 1) * d];
                        for j in 0..d {
                            ws.q32[j] = x[j] as f32;
                        }
                        let exq = ex.as_ref().map_or(-1, |e| e[qi]);
                        let t0 = Clock::start();
                        let raw = self.gather_query(&mut ws, x);
                        tally.gather(t0);
                        let t1 = Clock::start();
                        let mut hits: Vec<(u32, i64)> = Vec::new();
                        for &id in &ws.cand {
                            if id == exq {
                                continue;
                            }
                            let p = &self.pts32[id as usize * self.d..(id as usize + 1) * self.d];
                            let dd = dist_lp_32(&ws.q32, p, p32);
                            if dd <= r32 {
                                hits.push((dd.to_bits(), id));
                            }
                        }
                        hits.sort_unstable();
                        let ids: Vec<i64> = hits.iter().map(|h| h.1).collect();
                        let ds: Vec<f64> = if p_exp == 1.0 {
                            hits.iter().map(|h| f32::from_bits(h.0) as f64).collect()
                        } else {
                            let inv_p = 1.0 / p_exp;
                            hits.iter()
                                .map(|h| (f32::from_bits(h.0) as f64).powf(inv_p))
                                .collect()
                        };
                        tally.refine(t1);
                        tally.cands(ws.cand.len());
                        tally.hits(raw, raw);
                        tally.queries(1);
                        out.push((ids, ds));
                    }
                    self.stats.add(&tally);
                    out
                })
                .collect::<Vec<Vec<(Vec<i64>, Vec<f64>)>>>();
            RadiusOut::Rows(chunks.into_iter().flatten().collect())
        });
        let rows = match out {
            RadiusOut::Flat(r) => {
                let mut indptr = vec![0i64; m + 1];
                for i in 0..m {
                    indptr[i + 1] = indptr[i] + r.counts[i] as i64;
                }
                return Ok((
                    PyArray1::from_vec(py, indptr),
                    PyArray1::from_vec(py, r.ids),
                    PyArray1::from_vec(py, r.dists),
                ));
            }
            RadiusOut::Rows(rows) => rows,
        };

        let mut indptr = vec![0i64; m + 1];
        for i in 0..m {
            indptr[i + 1] = indptr[i] + rows[i].0.len() as i64;
        }
        let total = indptr[m] as usize;
        let mut ids = Vec::with_capacity(total);
        let mut ds = Vec::with_capacity(total);
        for (ri, rd) in rows {
            ids.extend(ri);
            ds.extend(rd);
        }
        Ok((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, ids),
            PyArray1::from_vec(py, ds),
        ))
    }

    /// The raw hash tables, for cross-implementation comparison.
    ///
    /// Returns the sorted keys and ids of both tiers. These are what
    /// "byte-identical to the reference" is asserted on, so the layout is
    /// part of the contract rather than an implementation detail.
    fn tables<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let ns = self.n_static;
        let nc = self.n_cand();
        let d = PyDict::new(py);
        d.set_item(
            "static_keys",
            self.skeys_s
                .clone()
                .into_pyarray(py)
                .reshape([self.l, ns])?,
        )?;
        d.set_item(
            "static_ids",
            self.sids_s.clone().into_pyarray(py).reshape([self.l, ns])?,
        )?;
        d.set_item(
            "cand_keys",
            self.keys_c.clone().into_pyarray(py).reshape([self.l, nc])?,
        )?;
        d.set_item(
            "cand_sorted_keys",
            self.skeys_c
                .clone()
                .into_pyarray(py)
                .reshape([self.l, nc])?,
        )?;
        d.set_item(
            "cand_sorted_ids",
            self.sids_c.clone().into_pyarray(py).reshape([self.l, nc])?,
        )?;
        Ok(d)
    }

    /// Cumulative query-phase profile: CPU-ns summed across workers, plus
    /// candidate and relaxation counters. Reset with `reset_stats()`.
    ///
    /// **Instrumented builds only** -- debug builds and `--features stats`.
    /// A release build has no counters and no such method; see `instrument`.
    ///
    /// Every field has one definition on every path (k-NN per query, k-NN
    /// batched, radius), so two paths can be compared field by field:
    ///
    /// - `gather_ns`: hashing the query, locating its buckets and, per query,
    ///   deduplicating their rows. On the batched path this is the probe
    ///   hashing and bucket grouping; loading the rows into tiles happens
    ///   interleaved with scoring there, and is booked under `refine_ns`.
    /// - `refine_ns`: scoring candidates and emitting results.
    /// - `relax_ns`: prefix relaxation of under-filled k-NN queries only.
    /// - `queries`: queries answered.
    /// - `pairs`: raw bucket hits, (query, row) pairs before deduplication —
    ///   the same count on every path for the same index and queries.
    /// - `cands`: distance evaluations. Below `pairs` on the per-query and
    ///   radius paths, which deduplicate first; equal on the batched path,
    ///   which scores every pair and deduplicates in the heap.
    /// - `loads`: bucket rows read. Equal to `pairs` per query; on the
    ///   batched path a bucket is read once for all the queries of a block
    ///   that probe it, so `pairs / loads` is the join's reuse factor.
    /// - `relaxed`: queries that needed relaxation.
    /// - `block`: the constructor's `block` argument.
    /// - `path`: the path of the most recent query: `"per_query"`,
    ///   `"batched"`, `"radius"` (per-query radius scan), `"radius_batched"`
    ///   (the radius join), or `"none"` before the first.
    #[cfg(any(debug_assertions, feature = "stats"))]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let (counters, path) = self.stats.snapshot();
        for (name, value) in counters {
            d.set_item(name, value)?;
        }
        d.set_item("block", self.block)?;
        d.set_item("path", path)?;
        Ok(d)
    }

    /// Zero the counters read by `stats`. Instrumented builds only.
    #[cfg(any(debug_assertions, feature = "stats"))]
    fn reset_stats(&self) {
        self.stats.reset();
    }

    /// Points in the index, both tiers.
    #[getter]
    fn n_points(&self) -> usize {
        self.n_points
    }

    /// Points in the static tier.
    #[getter]
    fn n_static(&self) -> usize {
        self.n_static
    }

    /// Points in the candidate tier.
    #[getter]
    fn n_candidates(&self) -> usize {
        self.n_cand()
    }
}

/// Toroidal L1 in f64, for the exact-contract brute path.
///
/// f32 is right for the LSH candidate scan, where a few ulp cannot change
/// which bucket a point sits in and the width buys throughput. It is wrong
/// here: `BruteIndex` is the reference the LSH implementations are validated
/// against and what `metrics.toroidal_separation` reports with, and its tests
/// pin distances to nine decimal places. In f32 the wrap distance 0.02 comes
/// back as 0.019999980926513672, which is a real change of contract rather
/// than a rounding detail.
///
/// The algebraic methods still apply — they permit reassociation and FMA
/// contraction, not a change of width — so this is a few ulp of f64 on a sum
/// of `d` terms in `[0, 0.5]`, about 1e-16 rather than 2e-8.
#[inline(always)]
fn l1_64<const D: usize>(a: &[f64], b: &[f64], d: usize) -> f64 {
    let n = if D == 0 { d } else { D };
    let mut s = 0.0f64;
    for j in 0..n {
        let t = a[j].algebraic_sub(b[j]).abs();
        let w = 1.0f64.algebraic_sub(t);
        s = s.algebraic_add(if t < w { t } else { w });
    }
    s
}

/// Bounded max-heap over f64 distances, keyed on the bit pattern.
///
/// The f32 heap above cannot serve: `f64::to_bits` is a `u64`. Non-negative
/// floats order like their bit patterns in either width, so the comparison
/// is the same one.
#[inline]
fn heap_offer_64(h: &mut [(u64, i64)], len: &mut usize, bits: u64, id: i64) {
    let k = h.len();
    if k == 0 {
        return;
    }
    let e = (bits, id);
    if *len < k {
        h[*len] = e;
        let mut i = *len;
        *len += 1;
        while i > 0 {
            let up = (i - 1) >> 1;
            if h[up] >= h[i] {
                break;
            }
            h.swap(up, i);
            i = up;
        }
    } else if e < h[0] {
        h[0] = e;
        let mut i = 0;
        loop {
            let (l, r) = (2 * i + 1, 2 * i + 2);
            let mut big = i;
            if l < k && h[big] < h[l] {
                big = l;
            }
            if r < k && h[big] < h[r] {
                big = r;
            }
            if big == i {
                break;
            }
            h.swap(i, big);
            i = big;
        }
    }
}

/// `l1_64` with the width chosen at run time.
///
/// The const-generic specializations exist so LLVM can fully unroll the
/// widths this workload actually sees; picking between them is the only part
/// that has to know which ones are worth specializing, so both brute kernels
/// share this one copy of the decision rather than each carrying a `match`.
#[inline(always)]
fn l1_64_dyn(a: &[f64], b: &[f64], d: usize) -> f64 {
    match d {
        8 => l1_64::<8>(a, b, d),
        16 => l1_64::<16>(a, b, d),
        24 => l1_64::<24>(a, b, d),
        32 => l1_64::<32>(a, b, d),
        48 => l1_64::<48>(a, b, d),
        64 => l1_64::<64>(a, b, d),
        _ => l1_64::<0>(a, b, d),
    }
}

#[inline(always)]
fn lp_64_dyn(a: &[f64], b: &[f64], d: usize, p: f64) -> f64 {
    if p == 1.0 {
        return l1_64_dyn(a, b, d);
    }
    let mut s = 0.0f64;
    if p == 0.5 {
        for j in 0..d {
            let t = a[j].algebraic_sub(b[j]).abs();
            let w = 1.0f64.algebraic_sub(t);
            let u = if t < w { t } else { w };
            s = s.algebraic_add(u.sqrt());
        }
    } else if p == 0.25 {
        for j in 0..d {
            let t = a[j].algebraic_sub(b[j]).abs();
            let w = 1.0f64.algebraic_sub(t);
            let u = if t < w { t } else { w };
            s = s.algebraic_add(u.sqrt().sqrt());
        }
    } else if p == 0.75 {
        for j in 0..d {
            let t = a[j].algebraic_sub(b[j]).abs();
            let w = 1.0f64.algebraic_sub(t);
            let u = if t < w { t } else { w };
            s = s.algebraic_add((u * u.sqrt()).sqrt());
        }
    } else {
        for j in 0..d {
            let t = a[j].algebraic_sub(b[j]).abs();
            let w = 1.0f64.algebraic_sub(t);
            let u = if t < w { t } else { w };
            s = s.algebraic_add(u.powf(p));
        }
    }
    s
}

/// The arrays a brute kernel scans, copied out of NumPy once.
///
/// Both kernels release the GIL for the scan, so they cannot hold a
/// `PyReadonlyArray` across it and the data has to be owned. The copy and
/// the shape checks are identical either way, so they live here once.
struct BruteInputs {
    pts: Vec<f64>,
    qs: Vec<f64>,
    ex: Option<Vec<i64>>,
    n: usize,
    m: usize,
    d: usize,
}

fn brute_inputs(
    points: &PyReadonlyArray2<'_, f64>,
    queries: &PyReadonlyArray2<'_, f64>,
    exclude_ids: &Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<BruteInputs> {
    let (n, d) = (points.shape()[0], points.shape()[1]);
    let m = queries.shape()[0];
    if queries.shape()[1] != d {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "points and queries must have the same number of columns",
        ));
    }
    // Checked rather than left to index into the slice: the scan runs inside
    // rayon with the GIL released, where an out-of-range id would surface as
    // a panic unwinding through the pool instead of as a Python error.
    if let Some(e) = exclude_ids {
        if e.shape()[0] != m {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "exclude_ids must have one id per query",
            ));
        }
    }
    Ok(BruteInputs {
        pts: points.as_slice()?.to_vec(),
        qs: queries.as_slice()?.to_vec(),
        ex: match exclude_ids {
            Some(e) => Some(e.as_slice()?.to_vec()),
            None => None,
        },
        n,
        m,
        d,
    })
}

/// Exact toroidal-L1 k-NN by scanning every point, in parallel.
///
/// **Why this exists at all.** The Python `BruteIndex` is what runs below
/// `ToroidalNN`'s crossover, and until now that was the only path a caller
/// under the threshold could take — so the compiled kernel served
/// exclusively the regime a population-sized caller never enters. ESS and
/// OBLESA sit at 60-400 points and spent 90% of their initialization inside
/// that NumPy scan.
///
/// **Why it is faster than the NumPy it replaces**, which is already a good
/// implementation — per-axis accumulation, eight lanes, in place. Three
/// structural things NumPy cannot do from Python:
///
/// 1. **No `(m, n)` matrix.** NumPy must materialise every distance before
///    it can `argpartition` them, so the array is written once and read
///    again. Here the distance is consumed by the heap the instant it is
///    computed and never reaches memory.
/// 2. **One pass.** The fold is four passes over `(m, n)` in NumPy —
///    subtract, abs, subtract, minimum — against one fused pass per pair,
///    in registers.
/// 3. **Every core.** The NumPy path is single-threaded.
///
/// **What it costs.** f64, not f32 — see `l1_64` for why the width is not
/// negotiable here. Not bit-identical to the NumPy scan even so: the
/// algebraic float methods permit reassociation and FMA contraction, so this
/// is a few ulp on a sum of `d` terms in `[0, 0.5]`, around 1e-16. That can
/// still reorder two candidates already within an ulp of each other, which is
/// why the conformance test allows ids to differ on ties.
///
/// Args:
///     points: `(n, d)` float64 in `[0, 1)`.
///     queries: `(m, d)` float64 in `[0, 1)`.
///     k: Neighbours per query.
///     exclude_ids: Optional `(m,)` int64, one point id excluded per query.
///
/// Returns:
///     `(idx, dist)` of shape `(m, k)`, rows ascending by distance, padded
///     with `-1` / `inf` where fewer than `k` points qualify.
#[pyfunction]
#[pyo3(signature = (points, queries, k, exclude_ids=None, p=1.0))]
fn brute_knn<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    queries: PyReadonlyArray2<'py, f64>,
    k: usize,
    exclude_ids: Option<PyReadonlyArray1<'py, i64>>,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>)> {
    if !p.is_finite() || p <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "p must be a finite positive float",
        ));
    }
    let BruteInputs {
        pts,
        qs,
        ex,
        n,
        m,
        d,
    } = brute_inputs(&points, &queries, &exclude_ids)?;

    let kk = k.min(n);

    let rows: Vec<(Vec<i64>, Vec<f64>)> = py.detach(|| {
        (0..m)
            .into_par_iter()
            .map_init(
                || vec![(0u64, 0i64); kk],
                |heap, qi| {
                    let mut len = 0usize;
                    let q = &qs[qi * d..(qi + 1) * d];
                    let exq = ex.as_ref().map_or(-1, |e| e[qi]);
                    for id in 0..n {
                        if id as i64 == exq {
                            continue;
                        }
                        let pt = &pts[id * d..(id + 1) * d];
                        let dd = lp_64_dyn(q, pt, d, p);
                        heap_offer_64(heap, &mut len, dd.to_bits(), id as i64);
                    }
                    let mut idx = vec![-1i64; k];
                    let mut dst = vec![f64::INFINITY; k];
                    heap[..len].sort_unstable();
                    if p == 1.0 {
                        for (i, &(bits, id)) in heap[..len].iter().enumerate() {
                            idx[i] = id;
                            dst[i] = f64::from_bits(bits);
                        }
                    } else {
                        let inv_p = 1.0 / p;
                        for (i, &(bits, id)) in heap[..len].iter().enumerate() {
                            idx[i] = id;
                            dst[i] = f64::from_bits(bits).powf(inv_p);
                        }
                    }
                    (idx, dst)
                },
            )
            .collect()
    });

    let mut flat_i = Vec::with_capacity(m * k);
    let mut flat_d = Vec::with_capacity(m * k);
    for (i, dd) in rows {
        flat_i.extend_from_slice(&i);
        flat_d.extend_from_slice(&dd);
    }
    Ok((
        flat_i.into_pyarray(py).reshape([m, k])?,
        flat_d.into_pyarray(py).reshape([m, k])?,
    ))
}

/// Every point within `radius` of each query, exactly, in parallel.
///
/// The range counterpart of `brute_knn`, and it exists for the same reason:
/// `exact_radius` in NumPy has to materialise the `(m, n)` distance matrix
/// before it can threshold it, and that matrix *is* the cost -- 96-100% of
/// the call, measured by timing the block loop alone against the whole
/// function. Here the distance is compared against `radius` in the register
/// that produced it and is written only if it survives, so the matrix never
/// exists. On the shapes ESS and OBLESA give this path that is 50-70x, which
/// is the same factor `brute_knn` found and for the same three reasons: no
/// intermediate matrix, one fused pass instead of four, every core.
///
/// **Why f64, emphatically.** `brute_knn` takes f64 because `BruteIndex` is
/// the reference the LSH implementations are validated against and its tests
/// pin distances to nine decimals. A range query raises the stakes: `<=` is a
/// *threshold*, so an f32 error of ~2e-8 near the boundary does not merely
/// reorder two neighbours, it adds or drops one. The returned set would
/// change, not just its order. The algebraic float methods still apply --
/// they permit reassociation and FMA contraction, not a change of width.
///
/// So this is a few ulp of f64 away from `exact_radius`, about 1e-16 on a sum
/// of `d` terms in `[0, 0.5]`. A point sitting within 1e-16 of the cutoff can
/// still fall on either side of it; the conformance test allows exactly that
/// and nothing wider.
///
/// **Memory.** The output is the only large allocation, and it is inherent to
/// the CSR contract: a radius that matches everything returns `m * n` pairs.
/// That exposure is the caller's to manage and is unchanged from the NumPy
/// path, which additionally held the distance matrix.
///
/// Args:
///     points: `(n, d)` float64 in `[0, 1)`.
///     queries: `(m, d)` float64 in `[0, 1)`.
///     radius: Inclusive toroidal-L1 cutoff.
///     exclude_ids: Optional `(m,)` int64, one point id excluded per query.
///
/// Returns:
///     `(indptr, ids, dists)` in CSR form: query `i` owns
///     `ids[indptr[i]:indptr[i + 1]]`, ascending by distance, ties by id.
#[pyfunction]
#[pyo3(signature = (points, queries, radius, exclude_ids=None, p=1.0))]
fn brute_radius<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    queries: PyReadonlyArray2<'py, f64>,
    radius: f64,
    exclude_ids: Option<PyReadonlyArray1<'py, i64>>,
    p: f64,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    if !p.is_finite() || p <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "p must be a finite positive float",
        ));
    }
    let BruteInputs {
        pts,
        qs,
        ex,
        n,
        m,
        d,
    } = brute_inputs(&points, &queries, &exclude_ids)?;

    let thr = if p == 1.0 || radius <= 0.0 {
        radius
    } else {
        radius.powf(p)
    };

    // One `Vec` per query rather than a reusable scratch buffer: a hit list
    // is variable-length and has to outlive the closure to be assembled, so
    // a reused buffer would have to be cloned out and would allocate anyway.
    //
    // Keyed on the bit pattern like the k-NN heap, for the same reason --
    // non-negative floats order like their bits -- which also makes the sort
    // a plain tuple sort: ascending distance, then ascending id. That is the
    // order `exact_radius` produces, where a stable argsort over a row breaks
    // ties by original position, which is the id.
    let rows: Vec<Vec<(u64, i64)>> = py.detach(|| {
        (0..m)
            .into_par_iter()
            .map(|qi| {
                let q = &qs[qi * d..(qi + 1) * d];
                let exq = ex.as_ref().map_or(-1, |e| e[qi]);
                let mut hits: Vec<(u64, i64)> = Vec::new();
                let mut id = 0usize;
                while id + 4 <= n {
                    let d0 = lp_64_dyn(q, &pts[id * d..(id + 1) * d], d, p);
                    let d1 = lp_64_dyn(q, &pts[(id + 1) * d..(id + 2) * d], d, p);
                    let d2 = lp_64_dyn(q, &pts[(id + 2) * d..(id + 3) * d], d, p);
                    let d3 = lp_64_dyn(q, &pts[(id + 3) * d..(id + 4) * d], d, p);
                    let ds = [d0, d1, d2, d3];
                    for (r, &dd) in ds.iter().enumerate() {
                        let pid = (id + r) as i64;
                        if dd <= thr && pid != exq {
                            hits.push((dd.to_bits(), pid));
                        }
                    }
                    id += 4;
                }
                while id < n {
                    if id as i64 != exq {
                        let pt = &pts[id * d..(id + 1) * d];
                        let dd = lp_64_dyn(q, pt, d, p);
                        if dd <= thr {
                            hits.push((dd.to_bits(), id as i64));
                        }
                    }
                    id += 1;
                }
                hits.sort_unstable();
                hits
            })
            .collect()
    });

    let mut indptr = Vec::with_capacity(m + 1);
    let mut total = 0i64;
    indptr.push(total);
    for r in &rows {
        total += r.len() as i64;
        indptr.push(total);
    }
    let mut ids = Vec::with_capacity(total as usize);
    let mut dst = Vec::with_capacity(total as usize);
    if p == 1.0 {
        for r in rows {
            for (bits, id) in r {
                ids.push(id);
                dst.push(f64::from_bits(bits));
            }
        }
    } else {
        let inv_p = 1.0 / p;
        for r in rows {
            for (bits, id) in r {
                ids.push(id);
                dst.push(f64::from_bits(bits).powf(inv_p));
            }
        }
    }
    Ok((
        indptr.into_pyarray(py),
        ids.into_pyarray(py),
        dst.into_pyarray(py),
    ))
}

/// Weighted sum of unit toroidal directions, per query.
///
/// $$\mathrm{out}_i = \sum_j w_{ij}\,
///   \frac{\mathrm{sign}(\mathrm{wrap}(q_i - p_{\mathrm{ids}[i,j]}))}
///        {\lVert \mathrm{sign}(\cdot) \rVert_1}$$
///
/// **Why this is torann's and not the caller's.** It is the toroidal
/// displacement and its L1 normalization -- the metric's own definition,
/// applied per axis. What multiplies it is the caller's: `weights` arrives
/// already evaluated on an `(m, k)` array, so a force law stays an ordinary
/// Python callable and never enters this crate. That split is not a
/// convenience, it is what lets ESS keep a pure-Python wheel and a
/// user-supplied `metric` at the same time.
///
/// **Why it exists.** Profiled on ESS's force kernel at `d = 100`, the
/// `(rows, k, D)` tensor was **99.4%** of the call and the force law 0.6%.
/// At `k = 128` that tensor is 20.5 MB and four of them are live at once --
/// `disp`, `grad`, `norms`, `directions` -- so ~80 MB per block, well past
/// any L3, which is why doubling the neighbourhood cost 5x rather than 2x.
/// Here the direction is consumed into the accumulator as it is computed and
/// the tensor never exists: `O(m * D)` of working memory instead of
/// `O(m * k * D)`.
///
/// **Two semantics copied deliberately, not approximated.** NumPy rounds
/// half to *even*, so the wrap uses `round_ties_even` and not `round`, which
/// rounds half away from zero and would disagree on every exact half. And
/// `np.sign(±0.0)` is `0.0`, where Rust's `signum` returns `±1.0` -- so the
/// sign is written out rather than called. Either one would be a silent
/// per-axis error, not a crash.
///
/// **Accuracy.** Each term is `±w / nnz` with `nnz` a small integer count,
/// so the terms themselves are exactly rounded. The sum over `j` is
/// reassociated by the algebraic float methods where NumPy sums pairwise,
/// which is the only source of difference: a few ulp on a sum of `k` terms
/// of similar magnitude, with no cancellation to amplify it.
///
/// It happens to come out bit-identical to the NumPy expression on every
/// shape ESS runs, and that must not be relied on. The algebraic methods are
/// documented as *non-deterministic* -- the same source may fold differently
/// under a different compiler or target -- so the contract here is a few ulp
/// and the agreement is a courtesy, not a guarantee. Anything that needs
/// reproducibility across builds has to pin the wheel, not the source.
///
/// A negative id marks a missing neighbour and contributes nothing, which is
/// what the caller's `-1` padding means. Coincident points are *not* handled
/// here: a zero displacement yields a zero direction, and a caller that
/// wants to perturb those must do it itself, where its own RNG lives.
///
/// Args:
///     points: `(n, d)` float64 in `[0, 1)`.
///     queries: `(m, d)` float64 in `[0, 1)`.
///     ids: `(m, k)` int64 neighbour ids; negative means missing.
///     weights: `(w, m, k)` float64 multipliers -- `w` independent
///         weightings over one shared geometry. Every one of them reuses the
///         same wrap and the same per-axis signs, which is the point: a
///         caller with two force terms over one neighbour list (ESS has
///         exactly two, repulsion and attraction) would otherwise pay for
///         the displacement twice, and the displacement is 99% of the work.
///
/// Returns:
///     `(w, m, d)` float64.
#[pyfunction]
#[pyo3(signature = (points, queries, ids, weights))]
fn weighted_directions<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    queries: PyReadonlyArray2<'py, f64>,
    ids: PyReadonlyArray2<'py, i64>,
    weights: PyReadonlyArray3<'py, f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (n, d) = (points.shape()[0], points.shape()[1]);
    let (m, k) = (ids.shape()[0], ids.shape()[1]);
    if queries.shape()[1] != d {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "points and queries must have the same number of columns",
        ));
    }
    if queries.shape()[0] != m {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "ids must have one row per query",
        ));
    }
    let nw = weights.shape()[0];
    if weights.shape()[1] != m || weights.shape()[2] != k {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "weights must be (w, m, k) with (m, k) matching ids",
        ));
    }
    let pts = points.as_slice()?.to_vec();
    let qs = queries.as_slice()?.to_vec();
    let idv = ids.as_slice()?.to_vec();
    let wv = weights.as_slice()?.to_vec();

    let out: Vec<f64> = py.detach(|| {
        (0..m)
            .into_par_iter()
            // The per-axis signs of one pair, so the wrap is computed once
            // and not again for the accumulation pass. `d` doubles, not
            // `k * d`.
            .map_init(
                || vec![0.0f64; d],
                |sign: &mut Vec<f64>, i| {
                    // Row `i` of every weighting, laid out `(w, d)`.
                    let mut acc = vec![0.0f64; nw * d];
                    let q = &qs[i * d..(i + 1) * d];
                    for j in 0..k {
                        let id = idv[i * k + j];
                        if id < 0 || (id as usize) >= n {
                            continue;
                        }
                        // The wrap is the expensive part, so it is skipped
                        // only when *every* weighting is zero on this pair.
                        let base = i * k + j;
                        if (0..nw).all(|t| wv[t * m * k + base] == 0.0) {
                            continue;
                        }
                        let p = &pts[id as usize * d..(id as usize + 1) * d];
                        let mut nnz = 0.0f64;
                        for l in 0..d {
                            let t = q[l].algebraic_sub(p[l]);
                            let t = t.algebraic_sub(t.round_ties_even());
                            // `np.sign`, which is 0 at both zeros --
                            // `f64::signum` is +/-1 there and would put a
                            // spurious unit step on every flat axis.
                            sign[l] = if t > 0.0 {
                                1.0
                            } else if t < 0.0 {
                                -1.0
                            } else {
                                0.0
                            };
                            nnz += sign[l].abs();
                        }
                        // `np.maximum(norms, 1e-9)`: an all-zero direction
                        // divides by the floor and stays zero either way.
                        let inv = 1.0f64.algebraic_div(if nnz > 1e-9 { nnz } else { 1e-9 });
                        for t in 0..nw {
                            let coef = wv[t * m * k + base].algebraic_mul(inv);
                            if coef == 0.0 {
                                continue;
                            }
                            let row = &mut acc[t * d..(t + 1) * d];
                            for l in 0..d {
                                row[l] = row[l].algebraic_add(coef.algebraic_mul(sign[l]));
                            }
                        }
                    }
                    acc
                },
            )
            .flatten()
            .collect()
    });

    // `(m, w, d)` came out of the row-parallel loop; the caller asked for
    // `(w, m, d)`, so the two leading axes swap.
    let mut swapped = vec![0.0f64; nw * m * d];
    for i in 0..m {
        for t in 0..nw {
            swapped[(t * m + i) * d..(t * m + i + 1) * d]
                .copy_from_slice(&out[(i * nw + t) * d..(i * nw + t + 1) * d]);
        }
    }
    swapped.into_pyarray(py).reshape([nw, m, d])
}

/// Minimum `nnz * d` work before `weighted_directions_csr` fans out across rayon threads.
const CSR_DIR_PAR_MIN_WORK: usize = 32_000;

/// Compute weighted toroidal L1 unit directions for one CSR row range `start..end`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn accumulate_csr_row(
    pts: &[f64],
    q: &[f64],
    idv: &[i64],
    wv: &[f64],
    n: usize,
    d: usize,
    nw: usize,
    nnz: usize,
    start: usize,
    end: usize,
    sign: &mut [f64],
    acc: &mut [f64],
) {
    for idx in start..end {
        let id = idv[idx];
        if id < 0 || (id as usize) >= n {
            continue;
        }
        if (0..nw).all(|t| wv[t * nnz + idx] == 0.0) {
            continue;
        }
        let p = &pts[id as usize * d..(id as usize + 1) * d];
        let mut norm = 0.0f64;
        for l in 0..d {
            let t = q[l].algebraic_sub(p[l]);
            let t = t.algebraic_sub(t.round_ties_even());
            sign[l] = if t > 0.0 {
                1.0
            } else if t < 0.0 {
                -1.0
            } else {
                0.0
            };
            norm += sign[l].abs();
        }
        let inv = 1.0f64.algebraic_div(if norm > 1e-9 { norm } else { 1e-9 });
        for t in 0..nw {
            let coef = wv[t * nnz + idx].algebraic_mul(inv);
            if coef == 0.0 {
                continue;
            }
            let row = &mut acc[t * d..(t + 1) * d];
            for l in 0..d {
                row[l] = row[l].algebraic_add(coef.algebraic_mul(sign[l]));
            }
        }
    }
}

/// Fused CSR weighted toroidal-L1 unit directions: zero padding, empty rows give zero vectors.
///
/// Same geometry, half-to-even wrap, and zero-norm floor as `weighted_directions`,
/// operating directly on `(indptr, ids)` with `weights` of shape `(w, nnz)`.
/// Returns `(w, m, d)` float64.
#[pyfunction]
#[pyo3(signature = (points, queries, indptr, ids, weights))]
fn weighted_directions_csr<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    queries: PyReadonlyArray2<'py, f64>,
    indptr: PyReadonlyArray1<'py, i64>,
    ids: PyReadonlyArray1<'py, i64>,
    weights: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (n, d) = (points.shape()[0], points.shape()[1]);
    let m = queries.shape()[0];
    if queries.shape()[1] != d {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "points and queries must have the same number of columns",
        ));
    }
    if indptr.shape()[0] != m + 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "indptr must have length m + 1",
        ));
    }
    let nnz = ids.shape()[0];
    let nw = weights.shape()[0];
    if weights.shape()[1] != nnz {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "weights must have shape (w, nnz) matching ids",
        ));
    }
    let pts = points.as_slice()?;
    let qs = queries.as_slice()?;
    let ip = indptr.as_slice()?;
    let idv = ids.as_slice()?;
    let wv = weights.as_slice()?;

    for i in 0..m {
        let s = ip[i];
        let e = ip[i + 1];
        if s < 0 || e < s || (e as usize) > nnz {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "indptr entries must be monotonic within [0, nnz]",
            ));
        }
    }

    if nw == 0 || m == 0 || d == 0 || nnz == 0 {
        return vec![0.0f64; nw * m * d]
            .into_pyarray(py)
            .reshape([nw, m, d]);
    }

    let work = nnz.saturating_mul(d);
    if work < CSR_DIR_PAR_MIN_WORK || m == 1 {
        let mut out = vec![0.0f64; nw * m * d];
        py.detach(|| {
            let mut sign = vec![0.0f64; d];
            let mut acc = vec![0.0f64; nw * d];
            for i in 0..m {
                let start = ip[i] as usize;
                let end = ip[i + 1] as usize;
                if start == end {
                    continue;
                }
                acc.fill(0.0);
                let q = &qs[i * d..(i + 1) * d];
                accumulate_csr_row(
                    pts, q, idv, wv, n, d, nw, nnz, start, end, &mut sign, &mut acc,
                );
                for t in 0..nw {
                    out[(t * m + i) * d..(t * m + i + 1) * d]
                        .copy_from_slice(&acc[t * d..(t + 1) * d]);
                }
            }
        });
        return out.into_pyarray(py).reshape([nw, m, d]);
    }

    let out: Vec<f64> = py.detach(|| {
        (0..m)
            .into_par_iter()
            .map_init(
                || vec![0.0f64; d],
                |sign: &mut Vec<f64>, i| {
                    let mut acc = vec![0.0f64; nw * d];
                    let start = ip[i] as usize;
                    let end = ip[i + 1] as usize;
                    if start < end {
                        let q = &qs[i * d..(i + 1) * d];
                        accumulate_csr_row(
                            pts, q, idv, wv, n, d, nw, nnz, start, end, sign, &mut acc,
                        );
                    }
                    acc
                },
            )
            .flatten()
            .collect()
    });

    if nw == 1 {
        return out.into_pyarray(py).reshape([1, m, d]);
    }
    let mut swapped = vec![0.0f64; nw * m * d];
    for i in 0..m {
        for t in 0..nw {
            swapped[(t * m + i) * d..(t * m + i + 1) * d]
                .copy_from_slice(&out[(i * nw + t) * d..(i * nw + t + 1) * d]);
        }
    }
    swapped.into_pyarray(py).reshape([nw, m, d])
}

/// Parallel no-heap toroidal `L^p` distance matrix.
///
/// When `rooted=false` (default, matching `torann.brute.pairwise_lp`), returns the
/// un-rooted sum `sum_k delta(q[i,k], pts[j,k])^p`; when `rooted=true`, raises each
/// entry to `1 / p` to return the exact toroidal `L^p` distance.
#[pyfunction]
#[pyo3(signature = (queries, points, p=1.0, rooted=false))]
fn pairwise_lp<'py>(
    py: Python<'py>,
    queries: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    p: f64,
    rooted: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if !p.is_finite() || p <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "p must be a finite positive float",
        ));
    }
    let (q_shape, p_shape) = (queries.shape(), points.shape());
    let (m, d) = (q_shape[0], q_shape[1]);
    let n = p_shape[0];
    if p_shape[1] != d {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "points must have {d} dimensions, got {}",
            p_shape[1]
        )));
    }
    let qs = queries.as_slice()?;
    let pts = points.as_slice()?;
    let mut out = vec![0.0f64; m * n];
    let inv_p = 1.0 / p;
    py.detach(|| {
        out.par_chunks_mut(n).enumerate().for_each(|(qi, row)| {
            let q = &qs[qi * d..(qi + 1) * d];
            for (j, cell) in row.iter_mut().enumerate() {
                let s = lp_64_dyn(q, &pts[j * d..(j + 1) * d], d, p);
                *cell = if !rooted || p == 1.0 {
                    s
                } else if p == 0.5 {
                    s * s
                } else {
                    s.powf(inv_p)
                };
            }
        });
    });
    PyArray1::from_vec(py, out).reshape([m, n])
}

/// Compute weighted toroidal L1 unit directions for one query against all `n` sources.
#[allow(clippy::too_many_arguments)]
#[inline]
fn accumulate_all_row(
    pts: &[f64],
    q: &[f64],
    wv: &[f64],
    m: usize,
    n: usize,
    d: usize,
    nw: usize,
    i: usize,
    sign: &mut [f64],
    acc: &mut [f64],
) {
    let row_base = i * n;
    for j in 0..n {
        let base = row_base + j;
        if (0..nw).all(|t| wv[t * m * n + base] == 0.0) {
            continue;
        }
        let p = &pts[j * d..(j + 1) * d];
        let mut nnz = 0.0f64;
        for l in 0..d {
            let t = q[l].algebraic_sub(p[l]);
            let t = t.algebraic_sub(t.round_ties_even());
            sign[l] = if t > 0.0 {
                1.0
            } else if t < 0.0 {
                -1.0
            } else {
                0.0
            };
            nnz += sign[l].abs();
        }
        let inv = 1.0f64.algebraic_div(if nnz > 1e-9 { nnz } else { 1e-9 });
        for t in 0..nw {
            let coef = wv[t * m * n + base].algebraic_mul(inv);
            if coef == 0.0 {
                continue;
            }
            let row = &mut acc[t * d..(t + 1) * d];
            for l in 0..d {
                row[l] = row[l].algebraic_add(coef.algebraic_mul(sign[l]));
            }
        }
    }
}

/// Dense all-pairs weighted toroidal-L1 unit directions without an `ids` matrix.
///
/// Sequential contiguous scan over `points[0..n]` for every query in `queries`,
/// avoiding `ids` allocation and random gather indirection. Bit-identical to
/// `weighted_directions(points, queries, tile(arange(n), (m, 1)), weights)`.
/// Returns `(w, m, d)` float64.
#[pyfunction]
#[pyo3(signature = (points, queries, weights))]
fn weighted_directions_all<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    queries: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray3<'py, f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (n, d) = (points.shape()[0], points.shape()[1]);
    let m = queries.shape()[0];
    if queries.shape()[1] != d {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "points and queries must have the same number of columns",
        ));
    }
    let nw = weights.shape()[0];
    if weights.shape()[1] != m || weights.shape()[2] != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "weights must be (w, m, n) matching (queries, points)",
        ));
    }
    if nw == 0 || m == 0 || d == 0 || n == 0 {
        return vec![0.0f64; nw * m * d]
            .into_pyarray(py)
            .reshape([nw, m, d]);
    }
    let pts = points.as_slice()?;
    let qs = queries.as_slice()?;
    let wv = weights.as_slice()?;

    let work = m.saturating_mul(n).saturating_mul(d);
    if work < CSR_DIR_PAR_MIN_WORK || m == 1 {
        let mut out = vec![0.0f64; nw * m * d];
        py.detach(|| {
            let mut sign = vec![0.0f64; d];
            let mut acc = vec![0.0f64; nw * d];
            for i in 0..m {
                acc.fill(0.0);
                let q = &qs[i * d..(i + 1) * d];
                accumulate_all_row(pts, q, wv, m, n, d, nw, i, &mut sign, &mut acc);
                for t in 0..nw {
                    out[(t * m + i) * d..(t * m + i + 1) * d]
                        .copy_from_slice(&acc[t * d..(t + 1) * d]);
                }
            }
        });
        return out.into_pyarray(py).reshape([nw, m, d]);
    }

    let out: Vec<f64> = py.detach(|| {
        (0..m)
            .into_par_iter()
            .map_init(
                || vec![0.0f64; d],
                |sign: &mut Vec<f64>, i| {
                    let mut acc = vec![0.0f64; nw * d];
                    let q = &qs[i * d..(i + 1) * d];
                    accumulate_all_row(pts, q, wv, m, n, d, nw, i, sign, &mut acc);
                    acc
                },
            )
            .flatten()
            .collect()
    });

    if nw == 1 {
        return out.into_pyarray(py).reshape([1, m, d]);
    }
    let mut swapped = vec![0.0f64; nw * m * d];
    for i in 0..m {
        for t in 0..nw {
            swapped[(t * m + i) * d..(t * m + i + 1) * d]
                .copy_from_slice(&out[(i * nw + t) * d..(i * nw + t + 1) * d]);
        }
    }
    swapped.into_pyarray(py).reshape([nw, m, d])
}

/// Fused nearest-point toroidal `L^p` distance per query row, avoiding `O(m * n)` allocation.
///
/// Matches `pairwise_lp(queries, points, p=p, rooted=rooted).min(axis=1)` to
/// machine precision for non-empty `points`. Returns `inf` per query when
/// `points` is empty.
#[pyfunction]
#[pyo3(signature = (queries, points, p=1.0, rooted=true))]
fn min_lp_distance<'py>(
    py: Python<'py>,
    queries: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    p: f64,
    rooted: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if !p.is_finite() || p <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "p must be a finite positive float",
        ));
    }
    let (q_shape, p_shape) = (queries.shape(), points.shape());
    let (m, d) = (q_shape[0], q_shape[1]);
    let n = p_shape[0];
    if p_shape[1] != d {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "points must have {d} dimensions, got {}",
            p_shape[1]
        )));
    }
    if m == 0 {
        return Ok(PyArray1::from_vec(py, Vec::new()));
    }
    if n == 0 {
        return Ok(PyArray1::from_vec(py, vec![f64::INFINITY; m]));
    }
    let qs = queries.as_slice()?;
    let pts = points.as_slice()?;
    let mut out = vec![f64::INFINITY; m];
    let inv_p = 1.0 / p;
    let work = m.saturating_mul(n).saturating_mul(d);
    py.detach(|| {
        let compute_row = |(qi, cell): (usize, &mut f64)| {
            let q = &qs[qi * d..(qi + 1) * d];
            let mut best = f64::INFINITY;
            for j in 0..n {
                let s = lp_64_dyn(q, &pts[j * d..(j + 1) * d], d, p);
                if s < best {
                    best = s;
                }
            }
            *cell = if !rooted || p == 1.0 {
                best
            } else if p == 0.5 {
                best * best
            } else {
                best.powf(inv_p)
            };
        };
        if work < CSR_DIR_PAR_MIN_WORK || m == 1 {
            out.iter_mut().enumerate().for_each(compute_row);
        } else {
            out.par_iter_mut().enumerate().for_each(compute_row);
        }
    });
    Ok(PyArray1::from_vec(py, out))
}

#[pymodule]
#[pyo3(name = "_native")]
fn torann_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustLshIndex>()?;
    // Whether this build carries the query instrumentation (`stats()`).
    m.add("STATS", instrument::ENABLED)?;
    m.add_function(wrap_pyfunction!(brute_knn, m)?)?;
    m.add_function(wrap_pyfunction!(brute_radius, m)?)?;
    m.add_function(wrap_pyfunction!(pairwise_lp, m)?)?;
    m.add_function(wrap_pyfunction!(min_lp_distance, m)?)?;
    m.add_function(wrap_pyfunction!(weighted_directions, m)?)?;
    m.add_function(wrap_pyfunction!(weighted_directions_all, m)?)?;
    m.add_function(wrap_pyfunction!(weighted_directions_csr, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Coordinates that stress the 8-bit grid: every cell wall `j/256`, one
    /// float32 ulp either side of it, the seam values `0.0` and `1.0`, and
    /// a few interior points.
    fn awkward() -> Vec<f32> {
        let mut v = vec![0.0f32, 1.0, 0.5, 0.3, 0.7, 1.0 - f32::EPSILON / 2.0];
        for j in 0..=256u32 {
            let w = j as f32 / 256.0;
            v.extend([w, f32::from_bits(w.to_bits() + 1), w - 2.0f32.powi(-16)]);
            if w > 0.0 {
                v.push(f32::from_bits(w.to_bits() - 1));
            }
        }
        v.retain(|&x| (0.0..=1.0).contains(&x));
        v
    }

    #[test]
    fn codes_wrap_the_seam() {
        assert_eq!(code8(0.0), 0);
        assert_eq!(code8(1.0), 0);
        assert_eq!(code8(1.0 - f32::EPSILON / 2.0), 255);
        assert_eq!(code8(0.5), 128);
        assert_eq!(code8(1.0 / 256.0), 1);
    }

    /// The bound never exceeds the float32 distance the kernel computes, and
    /// never prunes a candidate whose own distance is the k-th best: exhaustive
    /// over every pair of awkward coordinates in one dimension.
    #[test]
    fn bound_is_a_lower_bound_exhaustive_1d() {
        let vals = awkward();
        for &a in &vals {
            for &b in &vals {
                let dist = l1::<0>(&[a], &[b], 1);
                let lb = lb_cells(&padded(&[a], 16), &padded(&[b], 16));
                assert!(
                    lb as f64 / 256.0 <= dist as f64,
                    "a={a} b={b} lb={lb} dist={dist}"
                );
                assert!(
                    lb <= lb_limit(dist.to_bits(), 1),
                    "a={a} b={b} lb={lb} dist={dist}"
                );
            }
        }
    }

    /// The same in `d` dimensions across the stride boundaries (padding on
    /// both sides), with the per-term rounding of the float32 sum in play.
    #[test]
    fn bound_is_a_lower_bound_multi_dim() {
        let vals = awkward();
        let mut x = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for d in [1usize, 8, 16, 17, 24, 31, 32, 33, 64, 100] {
            for _ in 0..4000 {
                let a: Vec<f32> = (0..d)
                    .map(|_| vals[(next() % vals.len() as u64) as usize])
                    .collect();
                let b: Vec<f32> = if next() % 4 == 0 {
                    a.iter().map(|&v| (v + 0.5).fract()).collect() // antipodal
                } else {
                    (0..d)
                        .map(|_| vals[(next() % vals.len() as u64) as usize])
                        .collect()
                };
                let dist = l1::<0>(&a, &b, d);
                let lb = lb_cells(&padded(&a, stride8(d)), &padded(&b, stride8(d)));
                assert!(
                    lb as f64 / 256.0 <= dist as f64 * (1.0 + 1e-6),
                    "d={d} lb={lb} dist={dist}"
                );
                assert!(
                    lb <= lb_limit(dist.to_bits(), d),
                    "d={d} lb={lb} dist={dist}"
                );
            }
        }
    }

    /// The float32 distance as the compiler is allowed to evaluate it: other
    /// term forms (`(1 - a) + b` for `1 - (a - b)`, sign-flipped `t`) and other
    /// summation orders. `lb_limit` must hold for every one of them, since the
    /// kernel uses the algebraic float methods and may be lowered either way.
    fn variants(a: &[f32], b: &[f32]) -> Vec<f32> {
        let term = |x: f32, y: f32, alt: bool| {
            let t = (x - y).abs();
            let w = if alt {
                (1.0 - x.max(y)) + x.min(y)
            } else {
                1.0 - t
            };
            if t < w {
                t
            } else {
                w
            }
        };
        let mut out = Vec::new();
        for alt in [false, true] {
            let ts: Vec<f32> = a.iter().zip(b).map(|(&x, &y)| term(x, y, alt)).collect();
            out.push(ts.iter().sum());
            out.push(ts.iter().rev().sum());
            let mut sorted = ts.clone();
            sorted.sort_by(f32::total_cmp);
            out.push(sorted.iter().sum());
            let mut level = ts;
            while level.len() > 1 {
                level = level.chunks(2).map(|c| c.iter().sum()).collect();
            }
            out.push(level[0]);
        }
        out
    }

    /// Seam pairs with the largest float32 term error (a coordinate at
    /// `1 - j 2^-24` against a tiny one, where `a - b` is inexact) mixed with
    /// pairs two cells apart at the cell edges (the bound's tightest case), at
    /// every dimension across the stride boundaries and tolerant of every
    /// evaluation order. The cell bound must never exceed `lb_limit` of any of
    /// the computed distances.
    #[test]
    fn limit_covers_seam_rounding_and_evaluation_order() {
        let tiny = [
            1e-9f32,
            3e-8,
            6e-8,
            1e-6,
            1e-4,
            2.0f32.powi(-25) * 1.01,
            2.0f32.powi(-24) * 1.5,
        ];
        let mut x = 0xD1B54A32D192ED03u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for d in [17usize, 24, 32, 33, 64, 100, 256] {
            for _ in 0..3000 {
                let (mut a, mut b) = (vec![0.0f32; d], vec![0.0f32; d]);
                for j in 0..d {
                    match next() % 3 {
                        0 => {
                            // seam pair with an inexact subtraction
                            a[j] = 1.0 - (1 + next() % 40) as f32 * 2.0f32.powi(-24);
                            b[j] = tiny[(next() % tiny.len() as u64) as usize];
                        }
                        1 => {
                            // two cells apart, at the cell edges
                            let c = (next() % 250) as f32;
                            a[j] = f32::from_bits(((c + 1.0) / 256.0).to_bits() - 1);
                            b[j] = (c + 2.0) / 256.0;
                        }
                        _ => {
                            a[j] = (next() % 65536) as f32 / 65536.0;
                            b[j] = (next() % 65536) as f32 / 65536.0;
                        }
                    }
                }
                let (qa, pb) = (padded(&a, stride8(d)), padded(&b, stride8(d)));
                let lb = lb_cells(&qa, &pb);
                for dist in variants(&a, &b) {
                    assert!(
                        lb <= lb_limit(dist.to_bits(), d),
                        "d={d} lb={lb} dist={dist}"
                    );
                }
            }
        }
    }

    /// `lb_limit` is at least the analytic bound `256 (w + d 2^-21)(1 + d 2^-23)`
    /// rounded down, never smaller, and monotone in `worst`.
    #[test]
    fn limit_is_monotone_and_matches_the_bound() {
        for d in [17usize, 32, 64, 4096] {
            let mut prev = 0u32;
            for step in 0..2000u32 {
                let w = step as f32 * (d as f32 / 2.0) / 2000.0;
                let got = lb_limit(w.to_bits(), d);
                let want = 256.0
                    * (w as f64 + d as f64 * 2.0f64.powi(-21))
                    * (1.0 + d as f64 * 2.0f64.powi(-23));
                assert!(
                    got as f64 >= want.floor() - 1.0,
                    "d={d} w={w} got={got} want={want}"
                );
                assert!(got >= prev, "not monotone at d={d} w={w}");
                prev = got;
            }
        }
        assert_eq!(lb_limit(0.0f32.to_bits(), 32), 0); // a zero k-th best prunes only beyond the slack
    }

    #[test]
    fn filter_is_dead_only_above_its_share() {
        // exactly at the share is alive; one pair over is dead
        assert!(!filter_dead(40, 100, KNN_PREFILTER_DEAD));
        assert!(filter_dead(41, 100, KNN_PREFILTER_DEAD));
        assert!(!filter_dead(20, 100, RADIUS_PREFILTER_DEAD));
        assert!(filter_dead(21, 100, RADIUS_PREFILTER_DEAD));
        // nothing judged, nothing dead; everything survived, dead
        assert!(!filter_dead(0, 0, KNN_PREFILTER_DEAD));
        assert!(filter_dead(
            PREFILTER_WINDOW,
            PREFILTER_WINDOW,
            KNN_PREFILTER_DEAD
        ));
        // no overflow at counts a 64-bit usize product would wrap on
        let big = usize::MAX / 2;
        assert!(!filter_dead(big / 3, big, KNN_PREFILTER_DEAD));
        assert!(filter_dead(big, big, KNN_PREFILTER_DEAD));
    }

    #[test]
    fn padding_adds_nothing_and_an_empty_heap_prunes_nothing() {
        assert_eq!(stride8(1), 16);
        assert_eq!(stride8(16), 16);
        assert_eq!(stride8(17), 32);
        assert_eq!(stride8(33), 64);
        assert_eq!(lb_limit(u32::MAX, 32), u32::MAX);
        let a = padded(&[0.25; 20], 32);
        assert_eq!(lb_cells(&a, &a), 0);
    }

    fn padded(x: &[f32], stride: usize) -> Vec<u8> {
        let mut v: Vec<u8> = x.iter().map(|&c| code8(c)).collect();
        v.resize(stride, 0);
        v
    }

    #[test]
    fn lp_kernels_match_l1_at_one_and_respect_seam() {
        let a32 = [0.02f32, 0.98, 0.50, 0.25];
        let b32 = [0.98f32, 0.02, 0.50, 0.75];
        assert!((dist_lp_32(&a32, &b32, 1.0) - l1::<0>(&a32, &b32, 4)).abs() < 1e-6);
        for p in [0.25f32, 0.5, 0.75, 0.6] {
            let expected: f32 = [0.04f32, 0.04, 0.0, 0.5].iter().map(|u| u.powf(p)).sum();
            assert!((dist_lp_32(&a32, &b32, p) - expected).abs() < 1e-5);
        }
        let a64 = [0.02f64, 0.98, 0.50, 0.25];
        let b64 = [0.98f64, 0.02, 0.50, 0.75];
        assert!((lp_64_dyn(&a64, &b64, 4, 1.0) - l1_64::<0>(&a64, &b64, 4)).abs() < 1e-12);
        for p in [0.25f64, 0.5, 0.75, 0.6, 2.0] {
            let expected: f64 = [0.04f64, 0.04, 0.0, 0.5].iter().map(|u| u.powf(p)).sum();
            assert!((lp_64_dyn(&a64, &b64, 4, p) - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn lp_lut_prefilter_is_sound_on_seam_and_grid_walls() {
        let vals = [
            0.0f32,
            1e-7,
            1.0 / 256.0 - 1e-6,
            1.0 / 256.0,
            0.25,
            0.5 - 1e-6,
            0.5,
            0.9999999,
        ];
        for p in [0.1f64, 0.25, 0.5, 0.6, 0.75, 0.9] {
            let lut = build_lp_lut(p);
            let p32 = p as f32;
            for d in [17usize, 32, 64] {
                let mut a = vec![0.0f32; d];
                let mut b = vec![0.0f32; d];
                for j in 0..d {
                    a[j] = vals[(j * 3) % vals.len()];
                    b[j] = vals[(j * 5 + 1) % vals.len()];
                }
                let ca: Vec<u8> = a.iter().map(|&x| code8(x)).collect();
                let cb: Vec<u8> = b.iter().map(|&x| code8(x)).collect();
                let dist = dist_lp_32(&a, &b, p32);
                let lb = lb_cells_lp(&ca, &cb, d, &lut);
                let lim = lb_limit_lp(dist.to_bits(), d);
                assert!(
                    lb <= lim,
                    "unsound Lp LUT bound at p={p}, d={d}: lb={lb} > lim={lim} (dist={dist})"
                );
            }
        }
    }
}

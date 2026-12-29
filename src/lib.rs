//! tapuwae — a footprint: a mark that is recognisably one source's, drawn from a hash.
//!
//! The mark: the Julia set of z² + c seen through an inversion about its root spiral's eye, with c placed by the descent and the eye found on J(c), both drawn from a hash of (salt, text).
//!
//! The salt (on the phone, the device's own, sealed under its ira; here a stand-in) fixes the colouring method and the theme: one soft, low-contrast scheme for every device, varied widely in tone, polarity, edge, hue relations and saturation (see `Theme`).
//!
//! Placement, the descent: pick x in [−2, X_RIGHT ≈ 0.4715], the set's whole real extent, evenly (x = −2 + span·u; slanted toward the right by √u until 2026-11-01), and come straight down the line Re c = x from Im c = 2, each step the proven lower bound on the distance to the Mandelbrot set (see `descend`), until within 2⁻¹² of the set — the set's skyline seen from above, its outermost contact on that line, from the antenna through the bulb tops and seahorse valley to the cusp.
//! Lines between the cusp (0.25) and the cardioid's own rightmost point (0.375) that pass beside the bulbs reach the real axis just outside the set, in the parabolic-implosion region, which is kept; past 0.375 they land on the decorations of the bulbs near the top right.
//! c is the landing point raised by 2^−(4..12) back up the line it came down (see HEIGHT_STOPS). Every point of that line above the landing was proven outside the set by the steps that crossed it, so c is always outside, J(c) is a Cantor dust with no inside to go flat, and near the boundary J(c) resembles the Mandelbrot set around c.
//!
//! The eye: a repelling periodic point of J(c) is the eye of a spiral whose multiplier λ = (f^p)′ says how it repeats (zooming by |λ| and turning by arg λ maps it onto itself), and the ROOT whorl, the largest, is the cycle closest to neutral (smallest ln|λ|).
//! Candidates: the cycle that is attracting in the Mandelbrot component beneath the descent's landing, Newton-closed at c (near-neutral when that component is close); the α fixed point in closed form; and 2⁵ sprayed cycles. The eye is one of the winner's own points (the hash picks which), never a preimage, which would be a sub-spiral.
//!
//! The view: dead centre on the eye, the whorl's radius R filling the plain window (`render`), or spherized into a disc (`render_disc`): a screen point p in the unit disc shows z = eye + R·p/√(1 − |p|²).
//! That is the plane wrapped onto a hemisphere seen from above (gnomonic onto the sphere, orthographic to the eye): the centre is nearly the plain view, and the rim is the plane's infinity, the outer field fading to black, so J(c) closes into a ball with no edge to crop.
//! It cannot also be conformal (no conformal map takes the disc onto the whole plane), so near the rim shapes stretch radially; the distance estimate converts to pixels through the map's area scale, R/(1 − |p|²) per disc unit, so the rim of the set keeps about its width.
//! A thumbnail still rejects views that show too little of the set, redrawing with the next counter.
//!
//! Precision: placement and the eye are f64 (a few dozen points per key, and the descent, the Newton classifier and the landing work near 2⁻¹²); the per-pixel render is f32 (the whorl's radius is kept at least 2⁻⁸, so even at the screen's edge, where the inversion packs z tightest, a pixel spans many f32 steps).
//!
//! Shading: the distance estimate (|z|·ln|z| over the derivative's magnitude, in pixels) separates the set from the field around it, because near the set the escape count changes chaotically from pixel to pixel and reads as static.
//! The set's body is dark with the colouring faintly inside it, its edge is a luminous rim a few pixels wide, and the field outside is the colouring method, dimmed and fading to black far out.
//! The colouring method is one of four: smooth iteration bands, a swirl of the potential's gradient direction, an orbit trap (distance to a hash-chosen point: rings and petals), or the flame (mandelbrot-exploder's weighted orbit means); every method also carries soft contours of the real distance estimate.
//! Nothing compares the text against anything, so the picture says nothing about whether the text is right.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

use alloc::{vec, vec::Vec};
use core::f64::consts::TAU;
#[cfg(feature = "std")]
use rayon::prelude::*;

mod fm;
use fm::Fast;
mod lanes;
#[cfg(feature = "gpu")]
pub mod gpu;
use lanes::{live, pick, select, Bits, Lane, Mask, F4};
#[cfg(not(feature = "std"))]
mod nostd;
#[cfg(not(feature = "std"))]
use nostd::{F32Math, F64Math};

/// The rows of `buf` (`w` wide) with their indices: across the cores with std (rayon), one after another without.
macro_rules! rows {
    ($buf:expr, $w:expr) => {{
        #[cfg(feature = "std")]
        let it = $buf.par_chunks_mut($w).enumerate();
        #[cfg(not(feature = "std"))]
        let it = $buf.chunks_mut($w).enumerate();
        it
    }};
}

/// The rows' sample histograms added together (`rows!` mapped to one histogram a row), from `zero`.
macro_rules! add_rows {
    ($hists:expr, $zero:expr) => {{
        let add = |a: Vec<u64>, b: Vec<u64>| -> Vec<u64> { a.iter().zip(&b).map(|(x, y)| x + y).collect() };
        #[cfg(feature = "std")]
        let total = $hists.reduce(|| $zero, add);
        #[cfg(not(feature = "std"))]
        let total = $hists.fold($zero, add);
        total
    }};
}

/// Iteration cap for the render: deep enough for the windows used here.
const MAX_ITER: u32 = 1 << 10;
/// The placement's escape (f64): |z|² past √(f64::MAX), as the render's is past √(f32::MAX), so the descent's distance estimates use every clean bit.
const BAIL_SQ: f64 = 1.340_780_792_994_259_7e154;
/// The render's escape: |z|² past 2⁶², so the next square stays finite with room to spare (at most 2¹²⁴, against f32's 2¹²⁸), and the smooth count, the distance estimate and the flames get nearly every clean bit of the escape.
/// WHY not √(f32::MAX) (mandelbrot-exploder's rule, used here until 2026-10-29): an orbit just under it squares to just under f32::MAX, and the + c and the rounding of x² + y² carried |z|² to ∞, which made the smooth count −∞ and the flame NaN; about one sample in 2²⁶ (measured), each poisoning its pixel.
const BAIL_SQ_F32: f32 = (1u64 << 62) as f32;
/// Stops of height for c above its landing point, from 2⁻⁴ down: much above 2⁻⁴ J(c) thins into sparse dust, and below 2⁻¹² the landing's own tolerance (2⁻¹²) dominates, so the 2³ stops between are the ones that matter.
const HEIGHT_STOPS: u32 = 1 << 3;
/// Periods sprayed for a spiral's cycle: 1 to 2⁴.
const PERIODS: u32 = 1 << 4;
/// Cycles sprayed as candidates for the root whorl.
const SPIRAL_TRIES: u32 = 1 << 5;
/// The smallest window half-span kept, so the f32 render still has many representable steps per pixel.
const MIN_HALF: f64 = 1. / (1 << 8) as f64;
/// The engraving's radius, squared: level lines and rays are read where the orbit first passes |z| = 2⁸, close enough to the set that the rays' angle has not yet turned too fast to draw.
const ENGRAVE_SQ: f32 = (1u32 << 16) as f32;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// The Julia set of z² + c.
    Julia,
    /// The parameter plane of z² + c, z starting at 0 (the locator panes).
    Plane,
}

/// Everything one picture needs, in the plane's terms (f64: placement and framing).
#[derive(Clone, Copy)]
pub struct Params {
    kind: Kind,
    c: (f64, f64),
    centre: (f64, f64),
    /// Half the window's span, in the plane.
    half: f64,
    /// The view's rotation as (cos, sin): plane = centre + rot·(u + iv) for screen offsets (u, v), v downward.
    rot: (f64, f64),
    /// The device's theme within the one soft scheme (see `Theme`), from the salt.
    theme: Theme,
    /// Colouring method: 0 smooth bands, 1 escape angle, 2 orbit trap, 3 flame.
    mode: u8,
    /// The orbit trap's point, for mode 2.
    trap: (f64, f64),
    /// The key's nudged features (see `Keyed`).
    keyed: Keyed,
    /// The device's attest-only choices (see `Attest`), drawn under their own domain so they never move an avatar.
    attest: Attest,
    /// The root whorl's radius in the plane: the plain window's half-span, and the disc's scale.
    radius: f64,
}

/// The same picture in the render's precision (f32).
#[derive(Clone, Copy)]
struct View {
    kind: Kind,
    c: (f32, f32),
    centre: (f32, f32),
    rot: (f32, f32),
    theme: Theme,
    mode: u8,
    trap: (f32, f32),
    keyed: Keyed,
    attest: Attest,
}

impl Params {
    fn view(&self) -> View {
        let f = |v: (f64, f64)| (v.0 as f32, v.1 as f32);
        View { kind: self.kind, c: f(self.c), centre: f(self.centre), rot: f(self.rot), theme: self.theme, mode: self.mode, trap: f(self.trap), keyed: self.keyed, attest: self.attest }
    }
}

/// 32 bits of a hash as a fraction in [0, 1).
fn unit(b: &[u8]) -> f64 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 / (1u64 << 32) as f64
}

/// A keyed BLAKE3 of the salt over a domain byte, a counter and any extra bytes.
fn draw(salt: &[u8; 32], domain: u8, counter: u32, extra: &[u8]) -> [u8; 32] {
    *blake3::Hasher::new_keyed(salt).update(&[domain]).update(&counter.to_le_bytes()).update(extra).finalize().as_bytes()
}

fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// What one orbit did, per lane: iterations until escape (MAX_ITER if it never did), z at escape, the derivative's magnitude, and the closest approach to the trap point (squared).
/// The counts (`n`, `dm_exp`) are whole numbers held as floats, exact far past any count here, so four lanes keep them in one register beside the rest.
/// The orbit's state round its loop (`orbit`, through `Lane::iterate`): every field a lane or a mask, so a GPU lane type carries it as a row of handles. `x2`, `y2`, `r2` are the head's, for the tail.
#[derive(Clone, Copy)]
struct Carry<L: Lane> {
    z: (L, L),
    plus: L,
    dm: L,
    dm_exp: L,
    dir: (L, L),
    trap_sq: L,
    fq: (L, L),
    fq_w: L,
    fc: (L, L),
    fc_w: L,
    /// Where the orbit first passed |z|² = 2⁸ (ENGRAVE_SQ), as the loop found it: the pass, |z|², z, and the derivative's magnitude and exponent then. The engraving's level, angle and turn are worked out from these once, after the loop (they took two logs and an atan2 on every pass of a GPU invocation, which runs every guarded block).
    e_n: L,
    e_r2: L,
    e_z: (L, L),
    e_dm: L,
    e_exp: L,
    engraved: L::M,
    running: L::M,
    n_esc: L,
    x2: L,
    y2: L,
    r2: L,
}

/// Which of the orbit's optional results a look reads (`orbit`): the engraving's crossing (an engraving or the enamel's cells), the trap's closest approach (colouring mode 2).
#[derive(Clone, Copy)]
struct Need {
    engrave: bool,
    trap: bool,
}

impl Need {
    /// Everything, as the orbit always worked it out.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    const ALL: Need = Need { engrave: true, trap: true };
}

struct Orbit<L> {
    n: L,
    x: L,
    y: L,
    dm: L,
    trap_sq: L,
    /// |dz/dz₀| = dm · 2^dm_exp: the magnitude is rescaled by 2⁻⁶⁴ whenever it passes 2⁶⁴, so it never overflows f32 however long the orbit stays near the set (an overflowed derivative read as distance 0, a band of false "on the set" pixels).
    dm_exp: L,
    /// The flames, from mandelbrot-exploder (compute/mandelbrot_f64.rs, OrbitTrackerf64): weighted means over the orbit, `fq` of z (weight iter²/|z|, tapered as the orbit escapes) and `fc` of 1/z (weight 1/|z|).
    fq: (L, L),
    fc: (L, L),
    /// The direction of z / (dz/dz₀) at escape, a unit complex number: the outward normal of the potential's level line, the "slope" the set's relief would have there (Julia sets only; (0, 0) in the parameter plane).
    ux: L,
    uy: L,
    /// The orbit where it first passed |z| = 2⁸ (`ENGRAVE_SQ`): its level `lv` (that crossing's smooth count, m + 1 − log₂(ln|z_m|² / ln 2¹⁶), an integer exactly on the crossing), its angle `ray` in turns, and ln of how fast that angle turns per plane unit, ln(|dz_m/dz₀| / |z_m|). All 0 if it never got there.
    lv: L,
    ray: L,
    ln_turn: L,
}

/// Iterate z² + c from the plane point (px, py): z₀ = that point in a Julia set, c = that point in the parameter plane.
/// The derivative is tracked by magnitude only (|dz| ← 2·|z|·|dz|, plus 1 in the parameter plane), which is all the distance estimate needs.
/// It can overflow to infinity near the set, which the distance estimate reads, correctly, as "on the set".
/// Four lanes iterate together until the last of them escapes (or MAX_ITER): a lane that has escaped is frozen (`live`), so what it returns is its state at its own escape, exactly as one lane alone returns at it.
/// `need` says which optional results the look reads (the engraving's crossing, the trap's approach); one it does not read stays at its starting value and costs nothing, the rest are as they always were.
#[inline]
fn orbit<L: Lane>(px: L, py: L, v: &View, need: Need) -> Orbit<L> {
    let (zero, one) = (L::splat(0.), L::splat(1.));
    let (z, c, plus, dm) = match v.kind {
        Kind::Plane => ((zero, zero), (px, py), one, zero),
        Kind::Julia => ((px, py), (L::splat(v.c.0), L::splat(v.c.1)), zero, one),
    };
    let julia = v.kind == Kind::Julia;
    let trap_sq = L::splat(f32::MAX);
    // The derivative's direction, a unit complex number: dz ← 2·z·dz turns it by arg z each step. Kept apart from its magnitude (dm) so it never overflows, however close to the set.
    let dir = (one, zero);
    // The flame sums and weights.
    let (fq, fq_w, fc, fc_w) = ((zero, zero), zero, (zero, zero), zero);
    // The taper's scale: ln ln of the escape.
    let lnln_bail = BAIL_SQ_F32.fln().fln();
    let ln_2ln2 = (2. * 2f32.fln()).fln();
    let dm_exp = zero;
    let engraved = L::M::splat(false);
    // The lanes still iterating, and the iteration each escaped at; the loop through `Lane::iterate` (the head up to where a lane that escapes leaves, the tail after it), so a GPU lane type records it once.
    let s = Carry { z, plus, dm, dm_exp, dir, trap_sq, fq, fq_w, fc, fc_w, e_n: zero, e_r2: zero, e_z: (zero, zero), e_dm: zero, e_exp: zero, engraved, running: L::M::splat(true), n_esc: L::splat(MAX_ITER as f32), x2: zero, y2: zero, r2: zero };
    let s = L::iterate(
        MAX_ITER,
        s,
        |n, mut s| {
            s.x2 = s.z.0 * s.z.0;
            s.y2 = s.z.1 * s.z.1;
            s.r2 = s.x2 + s.y2;
            let esc = s.running & s.r2.gt(L::splat(BAIL_SQ_F32));
            if esc.any() {
                s.n_esc = select(esc, n, s.n_esc);
                s.running = s.running & !esc;
            }
            (s, s.running)
        },
        |n, mut s| {
            let (x2, y2, r2, running, z) = (s.x2, s.y2, s.r2, s.running, s.z);
            if need.engrave {
                let first = running & !s.engraved & r2.gt(L::splat(ENGRAVE_SQ));
                if first.any() {
                    s.engraved = s.engraved | first;
                    s.e_n = select(first, n, s.e_n);
                    s.e_r2 = select(first, r2, s.e_r2);
                    s.e_z = select(first, z, s.e_z);
                    s.e_dm = select(first, s.dm, s.e_dm);
                    s.e_exp = select(first, s.dm_exp, s.e_exp);
                }
            }
            if need.trap {
                let (tx, ty) = (z.0 - v.trap.0, z.1 - v.trap.1);
                s.trap_sq = live::<L, _>(running, s.trap_sq.min(tx * tx + ty * ty), s.trap_sq);
            }
            let rz = r2.sqrt();
            // One reciprocal a step serves every term that divides by |z| or |z|² (the flames' weights and means, the direction's turn): a vector divide is among the slowest instructions, and this loop took seven a step.
            let inv = one / rz;
            let inv2 = inv * inv;
            // Flames: iter² weights; past |z|² = 4 the z-flame tapers as (1 − ((ln ln |z|² − ln(2 ln 2)) / ln ln bail)²)⁶, which is in [0, 1] there because |z|² > 4 makes ln ln |z|² > ln(2 ln 2).
            let it = n + 1.;
            let it2 = it * it;
            let taper = pick(running & r2.gt(L::splat(4.)), || { let t = (r2.fln().fln() - ln_2ln2) / lnln_bail; let t = one - t * t; let t = t * t; t * t * t }, one);
            let wq = taper * it2;
            s.fq_w = live::<L, _>(running, s.fq_w + wq, s.fq_w);
            let wq_inv = wq * inv;
            s.fq = live::<L, _>(running, (s.fq.0 + z.0 * wq_inv, s.fq.1 + z.1 * wq_inv), s.fq);
            s.fc_w = live::<L, _>(running, s.fc_w + inv, s.fc_w);
            s.fc = live::<L, _>(running, (s.fc.0 + z.0 * inv2, s.fc.1 - z.1 * inv2), s.fc);
            let dm_next = rz * 2. * s.dm + s.plus;
            // Only a running lane rescales: a frozen one's derivative would keep growing and move its dm_exp after its escape.
            let big = running & dm_next.gt(L::splat((1u64 << 63) as f32 * 2.));
            s.dm = live::<L, _>(running, dm_next, s.dm);
            if big.any() {
                let sc = 1. / ((1u64 << 63) as f32 * 2.);
                s.dm = select(big, s.dm * sc, s.dm);
                s.plus = select(big, s.plus * sc, s.plus);
                s.dm_exp = select(big, s.dm_exp + 64., s.dm_exp);
            }
            // The direction turns by z/|z|, a unit number: a product of unit numbers stays unit to rounding, so it needs no root or divide a step; it is made unit once more where it is read.
            if julia {
                let (zx, zy) = (z.0 * inv, z.1 * inv);
                let d = (s.dir.0 * zx - s.dir.1 * zy, s.dir.0 * zy + s.dir.1 * zx);
                s.dir = live::<L, _>(running, d, s.dir);
            }
            s.z = live::<L, _>(running, (x2 - y2 + c.0, z.0 * 2. * z.1 + c.1), z);
            s
        },
    );
    let Carry { z, dm, dm_exp, dir, trap_sq, fq, fq_w, fc, fc_w, e_n, e_r2, e_z, e_dm, e_exp, engraved, n_esc, .. } = s;
    // The engraving at the crossing, from what the loop kept there: the same arithmetic on the same values the crossing pass used to work it out with.
    let (lv, ray, ln_turn) = if need.engrave {
        pick(
            engraved,
            || (e_n + 1. - (e_r2.fln() / ENGRAVE_SQ.fln()).flog2(), e_z.1.fatan2(e_z.0) * (1. / TAU as f32), e_dm.fln() + e_exp * core::f32::consts::LN_2 - e_r2.fln() * 0.5),
            (zero, zero, zero),
        )
    } else {
        (zero, zero, zero)
    };
    let escaped = n_esc.lt(L::splat(MAX_ITER as f32));
    // u = z / dz, as a direction: z/|z| times the conjugate of dz's direction.
    let (ux, uy) = if julia {
        pick(escaped, || {
            let rz = (z.0 * z.0 + z.1 * z.1).sqrt();
            let (zx, zy) = (z.0 / rz, z.1 / rz);
            let dl = (dir.0 * dir.0 + dir.1 * dir.1).sqrt();
            let (dx, dy) = (dir.0 / dl, dir.1 / dl);
            (zx * dx + zy * dy, zy * dx - zx * dy)
        }, (zero, zero))
    } else {
        (zero, zero)
    };
    let (fq, fc) = ((fq.0 / fq_w, fq.1 / fq_w), (fc.0 / fc_w, fc.1 / fc_w));
    Orbit { n: n_esc, x: z.0, y: z.1, dm, dm_exp, trap_sq, fq, fc, ux, uy, lv, ray, ln_turn }
}

/// The plane point under pixel (px, py) of a `w × h` window, `k` plane units per pixel: centre + rot·(u + is).
#[inline]
fn plane(v: &View, px: usize, py: usize, w: usize, h: usize, k: f32) -> (f32, f32) {
    let (u, s) = ((px as f32 + 0.5 - w as f32 * 0.5) * k, (py as f32 + 0.5 - h as f32 * 0.5) * k);
    (v.centre.0 + u * v.rot.0 - s * v.rot.1, v.centre.1 + u * v.rot.1 + s * v.rot.0)
}

/// Plane units per pixel for a `w × h` window: half the span covers `half`.
fn scale(half: f64, w: usize, h: usize) -> f32 {
    let span = 2. * (w * h) as f64 / (w + h) as f64;
    (half / (span * 0.5)) as f32
}

/// One inverse branch of z² + c: ±√(z − c), the principal root, negated when `negate`.
fn inverse(c: (f64, f64), z: (f64, f64), negate: bool) -> (f64, f64) {
    let (ax, ay) = (z.0 - c.0, z.1 - c.1);
    let r = (ax * ax + ay * ay).sqrt();
    let (mut sx, mut sy) = (((r + ax) * 0.5).sqrt(), ((r - ax) * 0.5).sqrt());
    if ay < 0. {
        sy = -sy;
    }
    if negate {
        (sx, sy) = (-sx, -sy);
    }
    (sx, sy)
}

/// Address bit i (bit 0 is the coarsest: which half of J).
fn bit(bits: &[u8; 32], i: usize) -> bool {
    (bits[i >> 3] >> (i & 7)) & 1 == 1
}

/// The point of J(c) whose address is `bits`: inverse iteration applies the branches finest first, so bit 0, applied last, picks the half of J.
fn address_point(c: (f64, f64), bits: &[u8; 32]) -> (f64, f64) {
    let mut z = (0.5f64, 0.);
    for i in (0..(1 << 8)).rev() {
        z = inverse(c, z, bit(bits, i));
    }
    z
}

/// How many address points `j_extent` takes.
pub const EXTENT_POINTS: usize = 1 << 7;

/// Address point `i` of J(c) for `j_extent` (its address the hash of i): independent of the others, so a caller with threads can fill them side by side (`Params::new_placed_with`).
pub fn extent_point(c: (f64, f64), i: u32) -> (f64, f64) {
    address_point(c, blake3::hash(&i.to_le_bytes()).as_bytes())
}

/// The address points one after another.
pub fn extent_points_in_turn(c: (f64, f64), pts: &mut [(f64, f64); EXTENT_POINTS]) {
    for (i, p) in pts.iter_mut().enumerate() {
        *p = extent_point(c, i as u32);
    }
}

/// J(c)'s half-extent along its principal axis, from 2⁷ address points (J = −J, so its centre is 0); `fill` puts point i in slot i.
fn j_extent(c: (f64, f64), fill: &mut dyn FnMut((f64, f64), &mut [(f64, f64); EXTENT_POINTS])) -> f64 {
    let mut pts = [(0f64, 0f64); EXTENT_POINTS];
    fill(c, &mut pts);
    let (mut sxx, mut syy, mut sxy) = (0., 0., 0.);
    for p in &pts {
        sxx += p.0 * p.0;
        syy += p.1 * p.1;
        sxy += p.0 * p.1;
    }
    let axis = 0.5 * (2. * sxy).atan2(sxx - syy);
    let (ca, sa) = (axis.cos(), axis.sin());
    pts.iter().map(|p| (p.0 * ca + p.1 * sa).abs()).fold(0., f64::max)
}

/// Newton on f^period(w) = w from `guess`: the cycle point it closes on, with ln|λ| and arg λ of the multiplier λ = (f^period)′ there, kept only if f^period carries it back onto itself and it repels (every cycle of a Cantor Julia set does; a non-finite derivative means Newton wandered off to infinity).
fn close_cycle(c: (f64, f64), guess: (f64, f64), period: u32) -> Option<((f64, f64), f64, f64)> {
    // f^period and its derivative at w.
    let run = |w: (f64, f64)| {
        let (mut u, mut du) = (w, (1f64, 0f64));
        for _ in 0..period {
            du = cmul((2. * du.0, 2. * du.1), u);
            let uu = cmul(u, u);
            u = (uu.0 + c.0, uu.1 + c.1);
        }
        (u, du)
    };
    let mut w = guess;
    for _ in 0..NEWTON_STEPS {
        let (u, du) = run(w);
        // Newton step: w ← w − (u − w) / (du − 1).
        let (nr, ni) = (u.0 - w.0, u.1 - w.1);
        let (dr, di) = (du.0 - 1., du.1);
        let dd = dr * dr + di * di;
        let step = ((nr * dr + ni * di) / dd, (ni * dr - nr * di) / dd);
        w = (w.0 - step.0, w.1 - step.1);
        if step.0 * step.0 + step.1 * step.1 < (-80f64).exp2() {
            break;
        }
    }
    let (u, du) = run(w);
    let closed = (u.0 - w.0).abs() + (u.1 - w.1).abs() < 1. / (1 << 24) as f64;
    let mag_sq = du.0 * du.0 + du.1 * du.1;
    (closed && mag_sq > 1. && mag_sq.is_finite()).then(|| (w, 0.5 * mag_sq.ln(), du.1.atan2(du.0)))
}

/// A repelling cycle point of J(c) of period dividing `period`, Newton-closed from the point whose address repeats the first `period` bits of `bits`.
/// The repeated address is only the starting guess: the bits choose principal or negated square roots, and the principal root's cut can cross J, so a repeating bit pattern is not a true itinerary there.
fn cycle_point(c: (f64, f64), bits: &[u8; 32], period: u32) -> Option<((f64, f64), f64, f64)> {
    let mut rep = [0u8; 32];
    for i in 0..(1usize << 8) {
        if bit(bits, i % period as usize) {
            rep[i >> 3] |= 1 << (i & 7);
        }
    }
    close_cycle(c, address_point(c, &rep), period)
}

/// The root whorl of J(c): the cycle that is attracting inside the hyperbolic component beneath c's landing, now just repelling at c (|λ| a little over 1, arg λ near the component's internal angle), which makes it the slowest and largest spiral in the picture.
/// Found from the Mandelbrot side: keep going down the descent's line past the landing, which is usually a hair or decoration, until the Newton classifier proves a point inside; the component found is the one the hairs hang from. Below the landing the line crosses gaps (stepped by the same proven distance bound as the descent, at least 2⁻¹²) and hair the classifier cannot decide (stepped 2⁻¹⁰); at most 2¹⁰ steps, and not past the real axis.
/// The attracting cycle the classifier finds there is then Newton-closed at c itself. None when nothing inside is reached.
pub fn root_cycle(c: (f64, f64), land: (f64, f64)) -> Option<((f64, f64), f64, f64, u32)> {
    let x = land.0;
    let mut y = land.1;
    for _ in 0..(1 << 10) {
        match classify((x, y)) {
            Class::Inside { period, attractor } => {
                let (w, ln_mag, arg) = close_cycle(c, attractor, period)?;
                // The classifier's period can be a multiple of the cycle's own: walk the cycle until it returns.
                let mut z = w;
                let mut own = period;
                for q in 1..=period {
                    let zz = cmul(z, z);
                    z = (zz.0 + c.0, zz.1 + c.1);
                    if (z.0 - w.0).abs() + (z.1 - w.1).abs() < 1. / (1 << 20) as f64 {
                        own = q;
                        break;
                    }
                }
                return Some((w, ln_mag, arg, own));
            }
            Class::Outside { n, r, dm } => {
                let d = r * r.ln() / dm;
                let g = r.ln() * (-(n as f64)).exp2();
                let factor = if g > 0. { -(-2. * g).exp_m1() / (4. * g) } else { 0.5 };
                // WHY/PROOF: below the landing the line runs between hairs, where the proven step can shrink without bound; the floor keeps the probe moving, and at 2⁻¹² it is the descent's own landing tolerance.
                y -= (d * factor).max(1. / (1 << 12) as f64);
            }
            Class::Undecided => y -= 1. / (1 << 10) as f64,
        }
        if y < 0. {
            return None;
        }
    }
    None
}

/// The Mandelbrot set's rightmost real extent, measured with `descend` (the last line that lands, on a 2⁻¹² grid, is Re c = 0.47132, on the bulbs' decorations near Im 0.36), rounded up a hair: past the cardioid's own rightmost point (0.375) by the decorations of the 1/5, 1/6 and 1/7 bulbs.
pub const X_RIGHT: f64 = 0.4715;

/// Newton steps when solving for an attracting cycle.
const NEWTON_STEPS: u32 = 1 << 5;
/// Iteration cap for classifying a point of the parameter plane.
const CLASSIFY_ITER: u32 = 1 << 12;

/// Is there an attracting cycle of period `period` near `guess`? Newton on f^period(w) = w; a converged cycle with |multiplier| < 1 proves c is inside the set.
/// Ported from mandelbrot-exploder (compute/mandelbrot_f64.rs, find_interior_attractor).
fn attracting_cycle(c: (f64, f64), guess: (f64, f64), period: u32) -> Option<(f64, f64)> {
    let mut w = guess;
    for _ in 0..NEWTON_STEPS {
        let (mut u, mut du) = (w, (1., 0.));
        for _ in 0..period {
            du = cmul((2. * du.0, 2. * du.1), u);
            let uu = cmul(u, u);
            u = (uu.0 + c.0, uu.1 + c.1);
        }
        // Newton step: w ← w − (u − w) / (du − 1).
        let (nr, ni) = (u.0 - w.0, u.1 - w.1);
        let (dr, di) = (du.0 - 1., du.1);
        let dd = dr * dr + di * di;
        let step = ((nr * dr + ni * di) / dd, (ni * dr - nr * di) / dd);
        w = (w.0 - step.0, w.1 - step.1);
        if step.0 * step.0 + step.1 * step.1 < (-53f64).exp2() {
            return (du.0 * du.0 + du.1 * du.1 < 1.).then_some(w);
        }
    }
    None
}

/// Where c is with respect to the Mandelbrot set.
enum Class {
    /// Escaped at iteration n with |z| = r and |dz/dc| = dm.
    Outside { n: u32, r: f64, dm: f64 },
    /// Proven inside: an attracting cycle of this period was found, through this point.
    Inside { period: u32, attractor: (f64, f64) },
    /// Neither within the cap.
    Undecided,
}

/// Classify c, ported from mandelbrot-exploder's classify_point: iterate from z = c, and whenever |z|² falls below a quarter of its previous minimum, try Newton for an attracting cycle of the period reached so far.
fn classify(c: (f64, f64)) -> Class {
    let (mut z, mut dz) = (c, (1f64, 0f64));
    let mut smallest = f64::MAX;
    for n in 1..CLASSIFY_ITER {
        let r2 = z.0 * z.0 + z.1 * z.1;
        if r2 > BAIL_SQ {
            // hypot, not √(x² + y²): near the escape dz's components reach about 10¹⁶⁰, whose squares overflow f64 though dz does not, and an infinite derivative reads as distance 0, a false landing (it put the "set" at Re 0.49).
            return Class::Outside { n, r: r2.sqrt(), dm: dz.0.hypot(dz.1) };
        }
        if r2 < smallest {
            let ratio = r2 / smallest;
            smallest = r2;
            if ratio < 0.25 {
                if let Some(attractor) = attracting_cycle(c, z, n) {
                    return Class::Inside { period: n, attractor };
                }
            }
        }
        let zdz = cmul(z, dz);
        dz = (2. * zdz.0 + 1., 2. * zdz.1);
        let zz = cmul(z, z);
        z = (zz.0 + c.0, zz.1 + c.1);
    }
    Class::Undecided
}

/// The descent: down the line Re c = x from Im c = 2, until within 2⁻¹² of the set, onto it (proven inside or undecided), or onto the real axis; at most 2⁹ steps, and a descent that uses them all lands on the axis (owner, 2026-11-01: "if it limits out, just set i=0"): still coming down that close to the needle or a filament, the real line beneath it, which is in the set from −2 to ¼ (and only there: the flag says so).
/// Each step is the PROVEN lower bound on the distance to the set (Koebe, via Milnor): with G = ln|z|/2ⁿ the Green's function and d = |z|·ln|z|/|dc| the estimate (= G/|G′|), the true distance is at least sinh G / (2·e^G·|G′|) = d·(1 − e^(−2G))/(4G).
/// That factor is ½ next to the set and smaller far out (about 0.22 at G = 1), so the step never jumps past anything, not even a hair-thin filament, and the descent stops at the first, outermost contact along the line.
/// Returns the landing point, whether it is on the set (false when the line missed it and reached the axis), and every point it checked, in order.
pub fn descend(x: f64) -> ((f64, f64), bool, Vec<(f64, f64)>) {
    let mut y = 2.;
    let mut trail = Vec::new();
    for _ in 0..(1 << 9) {
        trail.push((x, y));
        let Class::Outside { n, r, dm } = classify((x, y)) else {
            return ((x, y), true, trail);
        };
        let d = r * r.ln() / dm;
        if d < 1. / (1 << 12) as f64 {
            return ((x, y), true, trail);
        }
        // G underflows to 0 for orbits longer than about 2¹⁰ steps, where the factor's limit, ½, is exact enough.
        let g = r.ln() * (-(n as f64)).exp2();
        let factor = if g > 0. { -(-2. * g).exp_m1() / (4. * g) } else { 0.5 };
        y -= d * factor;
        if y <= 0. {
            trail.push((x, 0.));
            return ((x, 0.), false, trail);
        }
    }
    trail.push((x, 0.));
    ((x, 0.), x <= 0.25, trail)
}

/// A progressive walk in [0, 1): the device's own starting value (the hash of the empty text), then for the i-th character (from 1) a nudge of up to ±2^−(i+1), from the hash of the text up to and including it, so the first characters move the picture a lot and each later one half as much as the one before; by the 25th a nudge is under 2⁻²⁵.
/// A retry (`n`) redraws only the newest character's nudge (or the start, with no text), so it never undoes the characters before it.
/// The walk folds back at the ends (a triangle wave), so it stays continuous and never jumps from one end to the other; `wraps` instead wraps it round, for a value that is an angle.
fn walk(salt: &[u8; 32], domain: u8, text: &str, n: u32, wraps: bool) -> f64 {
    walk_at(salt, domain, text, n, wraps, 0.5)
}

/// As `walk`, with the i-th character's nudge up to ±½·rate^i instead of ±2^−(i+1): a slower rate keeps a feature moving for more characters, a faster one settles it within the first few.
fn walk_at(salt: &[u8; 32], domain: u8, text: &str, n: u32, wraps: bool, rate: f64) -> f64 {
    let ends: Vec<usize> = text.char_indices().map(|(i, ch)| i + ch.len_utf8()).collect();
    let mut v = unit(&draw(salt, domain, if ends.is_empty() { n } else { 0 }, &[])[0..4]);
    for (i, &end) in ends.iter().enumerate() {
        let last = i + 1 == ends.len();
        let h = unit(&draw(salt, domain, if last { n } else { 0 }, &text.as_bytes()[..end])[0..4]);
        v += (h - 0.5) * rate.powi(i as i32 + 1);
    }
    if wraps {
        v.rem_euclid(1.)
    } else {
        let r = v.rem_euclid(2.);
        if r > 1. { 2. - r } else { r }
    }
}

/// The features a key nudges beside the placement, each walking from the device's own with its own falloff (`walk_at`'s rate), so some settle within a few characters and others keep shifting for longer.
#[derive(Clone, Copy)]
struct Keyed {
    /// The ripple's four phases (turns): the field's contour waves slide as you type. Rate ¾: they keep moving the longest.
    phase: [f32; 4],
    /// A complex offset of the colouring coordinate, added to the look's. Rate 1/√2.
    offset: (f32, f32),
    /// A turn of the lamps across the screen, up to ±1/16 of a turn from the device's own. Rate ¼: it settles within the first few characters.
    light_turn: f32,
    /// A scale of the relief, 2^−½ to 2^½. Rate ¼.
    relief: f32,
}

impl Keyed {
    fn new(salt: &[u8; 32], text: &str, progressive: bool) -> Self {
        let pick = |domain: u8, wraps: bool, rate: f64| (if progressive { walk_at(salt, domain, text, 0, wraps, rate) } else { unit(&draw(salt, domain, 0, text.as_bytes())[0..4]) }) as f32;
        let slow = 0.75;
        let mid = core::f64::consts::FRAC_1_SQRT_2;
        let fast = 0.25;
        Keyed {
            phase: [pick(32, true, slow), pick(33, true, slow), pick(34, true, slow), pick(35, true, slow)],
            offset: (pick(36, true, mid), pick(37, true, mid)),
            light_turn: (pick(38, false, fast) - 0.5) * 0.125,
            relief: (pick(39, false, fast) - 0.5).exp2(),
        }
    }
}

/// A device's attest-only features, all from the salt alone (never the text), so they hold still while the handle is typed and the device is recognisable from the first frame: banded into a few nameable kinds each.
#[derive(Clone, Copy)]
struct Attest {
    /// The ball's material: 0 matte, 1 satin, 2 gloss, 3 glass.
    material: u8,
    /// The engraving: 0 none, 1 level lines, 2 rays, 3 both (a net).
    engrave: u8,
    /// Mirrored (the conjugate Julia set, J(c̄)): the whorl turns the other way.
    mirror: bool,
    /// Level lines per level of the potential: ¼, ½ or 1.
    levels: f32,
    /// Rays per turn at each level: 2², 2³ or 2⁴.
    rays: f32,
    /// How the picture is made: 0 the avatars' soft colours, 1 a medal (the set in bas-relief, struck in metal), 2 enamel (cloisonné: the engraving's cells filled with colour, the set and the wires in metal), 3 lacquer (the avatars' colouring, deeper and glazed, the set raised in metal). A device draws 1, 2 or 3, never the avatars' 0.
    style: u8,
    /// The metals (indices into `METALS`): `metal_a` for the set and the wires, `metal_b` for a medal's field and the button's bezel; the same metal for half of devices, two for the rest (a bimetal).
    metal_a: u8,
    metal_b: u8,
    /// The enamel's cell colours: a seed for which of the four each cell takes.
    cells: u32,
    /// How densely the electric flame arcs: its contours at 2², 2³ or 2⁴ times the flame's scale (sparse, medium, a web).
    arcs: f32,
}

impl Attest {
    fn new(salt: &[u8; 32]) -> Self {
        let a = draw(salt, 64, 0, &[]);
        let metal_a = a[6] & 7;
        Attest {
            material: a[0] & 3,
            engrave: a[1] & 3,
            mirror: a[2] & 1 == 1,
            levels: ((a[3] % 3) as f32 - 2.).exp2(),
            rays: ((2 + a[4] % 3) as f32).exp2(),
            style: 1 + a[5] % 3,
            metal_a,
            metal_b: if a[7] & 1 == 0 { metal_a } else { (metal_a + 1 + (a[7] >> 1) % 7) & 7 },
            cells: u32::from_le_bytes([a[9], a[10], a[11], a[12]]),
            arcs: ((2 + a[13] % 3) as f32).exp2(),
        }
    }
}

/// How a pixel is sampled (the button; the plain disc keeps `Linear`).
#[derive(Clone, Copy, PartialEq)]
pub enum Aa {
    /// One sample at a time: two always, then another while the newest moved more than m − 1 levels from the mean of the m before it, up to `MAX_SAMPLES`.
    Linear,
    /// Passes that double the count (1, 1, 2, 4, … samples, so totals 1, 2, 4, 8, …): after each, the new pass's mean against the mean of all before it, in 8-bit display levels; stop once they agree within `threshold`, or at 2^`max_log2` samples; never before 2^`min_log2` (a pixel's first two samples agreeing by luck on either side of a thin arc stopped it early, the scheme's worst errors). A pass's mean is far steadier than one sample, so the test can be tight and still stop early where the pixel is plain.
    Doubling { threshold: f32, min_log2: u32, max_log2: u32 },
    /// Exactly n samples (a ground truth to measure the others against).
    Fixed(u32),
    /// k × k samples, one at a jittered point in each cell of a k × k grid over the pixel (stratified): the pixel covered evenly, with no two samples crowding the same corner, and no regular pattern to alias.
    Stratified(u32),
}

/// Whether a look shows an attest feature: never (Photon's avatars), as the device drew it, or one kind forced (for comparing kinds side by side).
#[derive(Clone, Copy, PartialEq)]
pub enum Pick {
    Off,
    Device,
    Force(u8),
}

impl Pick {
    fn of(self, device: u8) -> u8 {
        match self {
            Pick::Off => 0,
            Pick::Device => device,
            Pick::Force(k) => k,
        }
    }
}

impl Params {
    /// The picture for this device salt and this textbox content.
    pub fn new(salt: &[u8; 32], text: &str) -> Self {
        Self::new_placed(salt, text, true)
    }

    /// As `new`, choosing whether the key's continuous choices (the descent's x, c's height, the whorl's zoom and the turn) walk progressively from the device's own (`progressive`, see `walk`) or are drawn afresh for every key; either way x is slanted toward the right (see the crate's doc).
    pub fn new_placed(salt: &[u8; 32], text: &str, progressive: bool) -> Self {
        Self::new_placed_with(salt, text, progressive, &mut extent_points_in_turn)
    }

    /// As `new_placed`, with J(c)'s address points (half the work here: 2⁷ points of 2⁸ inverse steps) filled by `fill`, point i in slot i ([`extent_point`]): a caller with idle threads splits them (ferros ahau, 2026-11-05). The same points summed in the same order, so the same picture.
    pub fn new_placed_with(salt: &[u8; 32], text: &str, progressive: bool, fill: &mut dyn FnMut((f64, f64), &mut [(f64, f64); EXTENT_POINTS])) -> Self {
        let f = draw(salt, 1, 0, &[]);
        let span = X_RIGHT + 2.;
        // A key's continuous choices: progressive (`walk`) or each key free.
        let pick = |domain: u8, n: u32, wraps: bool| if progressive { walk(salt, domain, text, n, wraps) } else { unit(&draw(salt, domain, n, text.as_bytes())[0..4]) };
        let theme = Theme::from_bytes(&f);
        let mode = f[12] & 3;
        let trap = ((unit(&f[16..20]) - 0.5) * 2., (unit(&f[20..24]) - 0.5) * 2.);
        let keyed = Keyed::new(salt, text, progressive);
        let attest = Attest::new(salt);
        let base = Params { kind: Kind::Julia, c: (0., 0.), centre: (0., 0.), half: 2., rot: (1., 0.), theme, mode, trap, keyed, attest, radius: 1. };

        // One c and one framing from (salt, text): every landing is on the set, so every pick stands (owner, 2026-11-01). Until then a framing showing less than a quarter edge in a thumbnail was drawn again, up to 2⁵ times, and the needle's Julia sets (hairlines in a smooth field, 0.007-0.14 of edge) never stood: no key of 256 kept one left of −1.5.
        // The discrete choices (which sprayed cycles, which point of the winning cycle) are the device's own, so only c moves them.
        let n = 0;
        let t = draw(salt, 3, n, if progressive { &[] } else { text.as_bytes() });
        // Even across the span (owner, 2026-11-01): every stretch of the line as likely as any other, the needle's included. Until then √u, a density rising from 0 at the antenna's tip.
        let x = -2. + pick(16, n, false) * span;
        let (land, _, _) = descend(x);
        let c = (land.0, land.1 + (-(4. + pick(17, n, false) * HEIGHT_STOPS as f64)).exp2());
        let along = j_extent(c, fill);
        // Every key sits on the ROOT whorl's eye, dead centre, never a preimage of it (a preimage is a smaller copy: a sub-spiral).
        // The root is the cycle closest to neutral (smallest ln|λ|): it turns slowest and grows slowest, so its whorl is the largest in the picture. Candidates: the cycle of the component beneath the landing (`root_cycle`, near-neutral when that component is close, and losing on its own when it is far), the α fixed point in closed form (the root near the main cardioid), and 2⁵ sprayed cycles of periods 1 to 2⁴.
        // The hash picks which of the cycle's own points to sit on: each is a root, mapped onto the next by f.
        let spiral = {
            // The α fixed point, z = (1 − √(1 − 4c))/2 with λ = 2z: the root near the main cardioid.
            let alpha = {
                let s = {
                    let (ax, ay) = (1. - 4. * c.0, -4. * c.1);
                    let r = (ax * ax + ay * ay).sqrt();
                    let (sx, sy) = (((r + ax) * 0.5).sqrt(), ((r - ax) * 0.5).sqrt());
                    (sx, if ay < 0. { -sy } else { sy })
                };
                let z = ((1. - s.0) * 0.5, -s.1 * 0.5);
                close_cycle(c, z, 1).map(|(w, l, g)| (w, l, g, 1))
            };
            let sprayed = (0..SPIRAL_TRIES).filter_map(|i| {
                let period = 1 + (i & (PERIODS - 1));
                cycle_point(c, &draw(salt, 4, (n << 5) | i, if progressive { &[] } else { text.as_bytes() }), period).map(|(w, l, g)| (w, l, g, period))
            });
            root_cycle(c, land).into_iter().chain(alpha).chain(sprayed).fold(None, |best: Option<((f64, f64), f64, f64, u32)>, e| if best.map_or(true, |b| e.1 < b.1) { Some(e) } else { best })
        };
        // α always closes for c outside the set (it repels there); if even that failed, the whole of J(c), straight.
        let Some((first, _, _, period)) = spiral else {
            return Params { c, half: along * 1.125, radius: along * 1.125, ..base };
        };
        let mut eye = first;
        for _ in 0..(t[6] as u32 % period) {
            let ee = cmul(eye, eye);
            eye = (ee.0 + c.0, ee.1 + c.1);
        }
        // The whorl's radius R: 2⁻¹ to 2⁻³ of J's half-extent, or larger until the f32 render resolves it.
        let mut stops = 1. + pick(18, n, false) * 2.;
        let radius = loop {
            let radius = along * (-stops).exp2();
            if radius >= MIN_HALF || stops <= 1. {
                break radius;
            }
            stops -= 1.;
        };
        let turn = pick(19, n, true) * TAU;
        Params { c, centre: eye, half: radius, radius, rot: (turn.cos(), turn.sin()), ..base }
    }
}

/// A device's theme within the one soft scheme: every colour is a lightness l (gamma 2: photopic luminance l²) at a hue in VSF RGB's triangle, mixed from white toward it by MIX·sat, sat at most 2⁻³ + 2⁻⁵ (0.156), which keeps it soft; `soft` holds it under white at every lightness and `soft_colours_stay_in_gamut` checks it.
/// The salt varies far more than the colours: the ground's tone (pale, light, mid or dusk), which way the set sits against it (darker on pale grounds, lighter on dusk ones, either on mid), how strongly, whether its edge glows or is inked, how far the set's hue turns from the ground's (none, a sixth, a quarter, a third, a half, either way), how far the ground's hue drifts from the centre to the far field, and how saturated each layer is.
#[derive(Clone, Copy)]
struct Theme {
    /// The ground's base hue, radians.
    hue: f32,
    /// How far the colouring swings the hue either side of the base, radians.
    spread: f32,
    /// The set's hue turn from the ground's, radians.
    accent: f32,
    /// The ground's hue drift from near the set to the far field, radians.
    drift: f32,
    /// Lightness of the ground, the set's body and its edge.
    ground_l: f32,
    body_l: f32,
    rim_l: f32,
    /// Saturation (C/L) of the ground, the body and the edge.
    ground_s: f32,
    body_s: f32,
    rim_s: f32,
    /// The device's lighting (see `Lighting`).
    lighting: Lighting,
    /// The field's ripple: four waves across log₂ of the distance to the set, `ripple_f` turns per doubling and `ripple_a` amplitude; waves 0 and 1 move the lightness, 2 and 3 the two axes of the hue's plane (toward red, and across green–blue), so the contours shift colour as well as tone.
    ripple_f: [f32; 4],
    ripple_a: [f32; 4],
    /// Each VSF RGB primary's share of photopic luminance, through LMS (`vsf_rgb_to_photopic_f32` of each primary; white is 1): what brings a hue to a brightness.
    photopic: [f32; 3],
}

/// One lamp: where it shines from (x right, y down across the screen, z up out of the picture, a unit vector), how strongly it moves the lightness, and the tint it gives the faces it lights (a direction in the hue's plane, unit length, scaled at use).
#[derive(Clone, Copy)]
struct Lamp {
    dir: (f32, f32, f32),
    strength: f32,
    tint: (f32, f32),
}

/// A device's lighting, all from its salt: a key lamp somewhere in the top-left quarter (from straight left to straight above, 2⁻² to ¾ of the way up), an optional fill lamp from roughly the opposite side, weaker and lower, a tint for each, a tint for the shadows, and how deep the relief is.
#[derive(Clone, Copy)]
struct Lighting {
    key: Lamp,
    fill: Lamp,
    shadow: (f32, f32),
    /// The relief's scale s in pixels (2⁰ to 2³): the surface is H = −s·ln G.
    relief: f32,
}

impl Lighting {
    fn from_bytes(f: &[u8; 32]) -> Self {
        // A second 32 bytes for the rest, a third for the band jitter.
        let g = *blake3::hash(f).as_bytes();
        let j = *blake3::Hasher::new().update(f).update(b"lighting jitter").finalize().as_bytes();
        let u = |i: usize, n: u32| band(unit(&f[i..i + 4]) as f32, unit(&j[i..i + 4]) as f32, n);
        let u2 = |i: usize, n: u32| band(unit(&g[i..i + 4]) as f32, unit(&j[(i + 16)..(i + 20)]) as f32, n);
        let quarter = TAU as f32 * 0.25;
        let tint = |h: f32| (h.cos(), h.sin());
        let lamp = |azimuth: f32, elevation: f32, strength: f32, hue: f32| Lamp {
            dir: (azimuth.cos() * elevation.cos(), azimuth.sin() * elevation.cos(), elevation.sin()),
            strength,
            tint: tint(hue),
        };
        // Screen angles run clockwise from +x (y is down): straight left is half a turn, straight above is three quarters.
        // Bands: four azimuths across the quarter, three elevations, three strengths, twelve tint hues.
        let key_az = 2. * quarter + u(0, 4) * quarter;
        let key_el = quarter * (0.25 + u(4, 3) * 0.5);
        let key_s = 0.0625 + u(8, 3) * 0.0375;
        let key_hue = u(12, 12) * TAU as f32;
        // The fill: from the opposite side ± ⅙ of a turn, 2⁻³ to ½ of the way up, a quarter to a half the key's strength (none for a quarter of devices), its hue near the key's complement.
        let fill_az = key_az + 2. * quarter + (u(16, 3) - 0.5) * quarter * (4. / 3.);
        let fill_el = quarter * (0.125 + u(20, 3) * 0.375);
        let fill_s = if f[24] & 3 == 0 { 0. } else { key_s * (0.25 + u(25, 2) * 0.25) };
        let fill_hue = key_hue + 2. * quarter + (u2(0, 3) - 0.5) * quarter;
        // Shadows lean toward the key's complement or the fill's hue.
        let shadow_hue = if f[24] & 4 == 4 { key_hue + 2. * quarter } else { fill_hue };
        Lighting {
            key: lamp(key_az, key_el, key_s, key_hue),
            fill: lamp(fill_az, fill_el, fill_s, fill_hue),
            shadow: tint(shadow_hue),
            // Relief in four bands, 2⁰ to 2³ px.
            relief: (u2(4, 4) * 3.).exp2(),
        }
    }

    /// The one fixed lighting, for comparison with the per-device kind: a key lamp from the top left at 45° up, no tint, no fill, relief 2¹ px.
    fn fixed() -> Self {
        let e = core::f32::consts::FRAC_1_SQRT_2;
        let none = Lamp { dir: (0., 0., 1.), strength: 0., tint: (0., 0.) };
        Lighting { key: Lamp { dir: (-0.5, -0.5, e), strength: 0.08, tint: (0., 0.) }, fill: none, shadow: (0., 0.), relief: 2. }
    }
}

/// A banded draw: `n` bands across [0, 1), the band picked by `pick` and a jitter within it of a quarter of the band (by `jit`), so devices cluster into recognisable families instead of spreading evenly.
fn band(pick: f32, jit: f32, n: u32) -> f32 {
    ((pick * n as f32).floor() + 0.5 + (jit - 0.5) * 0.25) / n as f32
}

impl Theme {
    /// The theme a salt's bytes give.
    fn from_bytes(f: &[u8; 32]) -> Self {
        // Every continuous choice is banded (see `band`), the jitter from a second 32 bytes.
        let j = *blake3::Hasher::new().update(f).update(b"theme jitter").finalize().as_bytes();
        let u = |i: usize, n: u32| band(unit(&f[i..i + 4]) as f32, unit(&j[i..i + 4]) as f32, n);
        let tau = TAU as f32;
        // Ground tone: pale, light, mid or dusk.
        let ground_l = [0.9, 0.82, 0.64, 0.44][(f[28] & 3) as usize];
        // The set against it: darker on pale and light grounds, lighter on dusk, either way on mid; by 2⁻⁴ to 2⁻³ + 2⁻⁴ of lightness, low contrast.
        let contrast = 0.0625 + u(8, 4) * 0.125;
        let lighter = match f[28] & 3 {
            0 | 1 => false,
            3 => true,
            _ => f[29] & 1 == 1,
        };
        let body_l = if lighter { ground_l + contrast } else { ground_l - contrast };
        // The edge: a glow lighter than both, or an ink line darker than both (the lightest a glow gets is 0.9 + 2⁻⁴ ≈ 0.96, the darkest ink 0.44 − 2⁻⁴ ≈ 0.38).
        let (hi, lo) = if lighter { (body_l, ground_l) } else { (ground_l, body_l) };
        let rim_l = if f[29] & 2 == 2 { lo - 0.0625 } else { hi + 0.0625 };
        // The set's hue turn: none, ±⅙, ±¼, ±⅓ or ½ of a turn.
        let accent = [0., 1. / 6., -1. / 6., 0.25, -0.25, 1. / 3., -1. / 3., 0.5][(f[30] & 7) as usize] * tau;
        // The ripple, from a third hash: each wave's frequency one of four bands (½, 1, 2, 4 turns per doubling of distance, jittered) and its amplitude banded too; a fifth of the waves are silent, so some devices have a plain field and others a rich one.
        let rh = *blake3::Hasher::new().update(f).update(b"ripple").finalize().as_bytes();
        let rj = *blake3::Hasher::new().update(f).update(b"ripple jitter").finalize().as_bytes();
        let ru = |i: usize, n: u32| band(unit(&rh[i..i + 4]) as f32, unit(&rj[i..i + 4]) as f32, n);
        let ripple = {
            let mut fq = [0f32; 4];
            let mut am = [0f32; 4];
            for k in 0..4 {
                fq[k] = (ru(k * 4, 4) * 4. - 1.).exp2();
                let silent = rh[k + 28] % 5 == 0;
                // Lightness waves up to 2⁻⁵ each; colour waves up to 2⁻⁶ of chroma per unit lightness (the gamut cap in `soft` still holds them).
                let top = if k < 2 { 1. / (1 << 5) as f32 } else { 1. / (1 << 6) as f32 };
                am[k] = if silent { 0. } else { top * (0.25 + 0.75 * ru(k * 4 + 2, 3)) };
            }
            (fq, am)
        };
        Theme {
            // Twelve hue families.
            hue: u(0, 12) * tau,
            spread: 0.0625 + u(4, 4) * 0.5,
            accent,
            drift: (u(12, 4) - 0.5) * 1.25,
            ground_l,
            body_l,
            rim_l,
            ground_s: 0.015 + u(16, 4) * 0.0625,
            body_s: 0.03 + u(20, 4) * 0.09375,
            rim_s: 0.015 + u(24, 4) * 0.09375,
            lighting: Lighting::from_bytes(blake3::hash(f).as_bytes()),
            ripple_f: ripple.0,
            ripple_a: ripple.1,
            photopic: [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)].map(|(r, g, b)| vsf::colour::convert::vsf_rgb_to_photopic_f32(r, g, b)),
        }
    }
}

/// How far toward its hue a colour mixes per unit of saturation (`soft`): the themes' saturations, chosen as chroma per lightness (at most 2⁻³ + 2⁻⁵, twice that on the lacquer), become mixes of up to about a third and two thirds.
const MIX: f32 = (1 << 1) as f32;

/// The soft colour at lightness `l`, saturation `sat`, hue offset `dh` from the theme's base, plus a tint (an offset of the hue's vector, in units of saturation), in VSF RGB, gamma 2 for display (owner, 2026-11-01: colours are picked in VSF RGB's own triangle and brought to their brightness by photopic luminance through LMS; until then OKLab to linear sRGB, which the display read as VSF RGB, oversaturated and turned).
/// Lightness passes a shoulder: unchanged up to 0.85, then easing toward 0.95 as 0.85 + 0.1·tanh((l − 0.85)/0.1), so the brightest grounds, glows and lit faces never wash out to white. It is a gamma-2 value: the colour's photopic luminance is l².
/// The hue is a point in the triangle, each primary a raised cosine of it a third of a turn from the next (red at 0, green at a third, blue at two), never negative. Divided by its own photopic luminance (`Theme::photopic`) it stands at white's brightness, so white mixed toward it by m keeps the luminance exactly l² at every hue and mix.
/// The mix (MIX times the saturation's length) is held under the top of the gamut, no channel past white: with e = l²·(q_max − 1) how far the largest channel climbs per unit of mix and r = 1 − l² the room above white, m eases as m/√(1 + (m·e/r)²), C∞, nearly m well inside and never past r/e. q_max is the 8-norm of the three, a little above the largest, so the cap errs inside.
#[inline]
fn soft<L: Lane>(th: &Theme, l: L, sat: L, dh: L, tint: (L, L)) -> [L; 3] {
    let (knee, room) = (0.85f32, 0.1f32);
    let l = pick(l.gt(L::splat(knee)), || ((l - knee) / room).ftanh() * room + knee, l);
    let h = dh + th.hue;
    let (a, b) = (sat * h.fcos() + tint.0, sat * h.fsin() + tint.1);
    // WHY the floor: a grey (no saturation, no tint) has no hue; its mix is 0 anyway, and 2⁻²⁰ keeps 0/0 out of its pixel.
    let cm = (a * a + b * b).sqrt() + 1. / (1 << 20) as f32;
    let (u, v) = (a / cm, b / cm);
    // cos and sin of 0, a third and two thirds of a turn: the primaries' places on the hue circle.
    let half_sqrt3 = 0.866_025_4f32;
    let q = [(1f32, 0f32), (-0.5, half_sqrt3), (-0.5, -half_sqrt3)].map(|(c, s)| {
        let r = (u * c + v * s + 1.) * 0.5;
        r * r
    });
    let yq = q[0] * th.photopic[0] + q[1] * th.photopic[1] + q[2] * th.photopic[2];
    let qn = q.map(|c| c / yq);
    let y = l * l;
    let qmax = {
        let p8 = qn.map(|c| {
            let c2 = c * c;
            let c4 = c2 * c2;
            c4 * c4
        });
        (p8[0] + p8[1] + p8[2]).sqrt().sqrt().sqrt()
    };
    let m0 = cm * MIX;
    let ex = m0 * y * (qmax - 1.) / (L::splat(1.) - y);
    let m = m0 / (ex * ex + 1.).sqrt();
    qn.map(|c| (y * ((c - 1.) * m + 1.)).sqrt())
}

/// A smooth (C∞) split of a signed amount into its positive part, (x + √(x² + δ²))/2 with δ = 2⁻⁶: about x when well positive, about 0 when well negative, and no corner at 0.
#[inline]
fn positive_part<L: Lane>(x: L) -> L {
    let d = 1. / (1 << 6) as f32;
    (x + (x * x + d * d).sqrt()) * 0.5
}

/// The metals' colours in linear VSF RGB: each its reflectance at normal incidence, F0 = ((n−1)² + k²)/((n+1)² + k²) from its published optical constants (refractiveindex.info), under equal-energy light against VSF's cone fundamentals (Stockman & Sharpe 2000, 10°, 390-830 nm at 1 nm; each cone normalised so E is 1), then LMS to VSF RGB (owner, 2026-11-01: VSF RGB from the spectra, never sRGB). Gold, silver, copper: Johnson & Christy 1972. Bronze: commercial bronze, Cu90Zn10, Querry. Steel: austenitic stainless, Karlsson. Rose gold: no published n, k for gold-copper (still the old sRGB value: the owner decides). Brass: cartridge brass, Cu70Zn30, Querry. Titanium: bare, Johnson & Christy 1974 (the old value was blued, an oxide film).
const METALS: [[f32; 3]; 8] = [
    [0.8962, 0.7321, 0.4054],
    [0.9868, 0.9843, 0.9778],
    [0.7944, 0.6464, 0.5320],
    [0.8479, 0.7241, 0.4836],
    [0.6546, 0.6407, 0.6001],
    [0.97, 0.70, 0.60],
    [0.8399, 0.7818, 0.4433],
    [0.6005, 0.5813, 0.5459],
];

/// A studio around the picture, as a metal sees it: the brightness reflected along `rr` (a unit vector, screen x right, y down, z out), a bright sky above falling smoothly to a dim floor below, and a faint soft-box at the key lamp `l`.
#[inline]
fn studio<L: Lane>(rr: (L, L, L), l: (L, L, L), frame: (L, L)) -> L {
    // The sky is above on the glass: the reflection's height on the screen, brought back from the picture's frame (`shade`'s `frame`).
    let up = rr.1 * frame.0 - rr.0 * frame.1;
    let sky = L::splat(0.5) - (up * 3.).ftanh() * 0.5;
    let lamp = positive_part(rr.0 * l.0 + rr.1 * l.1 + rr.2 * l.2).powi(1 << 5);
    sky * 0.5 + 0.0625 + lamp * 0.375
}

/// A metal of colour `base` (linear) with unit normal `n`, lit by the studio: the view straight down the z axis reflected about n, tinted by the metal, in linear light.
#[inline]
fn metal<L: Lane>(base: [L; 3], n: (L, L, L), l: (L, L, L), frame: (L, L)) -> [L; 3] {
    let rr = (n.2 * 2. * n.0, n.2 * 2. * n.1, n.2 * 2. * n.2 - 1.);
    let e = studio(rr, l, frame);
    base.map(|b| b * e)
}

/// Linear light to display, through the exposure curve 1 − e^(−c) (C∞, every brightness lands below white, highlights roll off instead of clipping), then gamma 2.
#[inline]
fn expose<L: Lane>(lin: [L; 3]) -> [L; 3] {
    lin.map(|c| (L::splat(1.) - (-c).fexp()).sqrt())
}

/// A unit vector.
#[inline]
fn unit3<L: Lane>(v: (L, L, L)) -> (L, L, L) {
    let l = (v.0 * v.0 + v.1 * v.1 + v.2 * v.2).sqrt();
    (v.0 / l, v.1 / l, v.2 / l)
}

/// The look's tweaks, applied at render time: `offset` is a complex offset of the colouring coordinate (see `shade`); `light` is the direction the disc is lit from, (x right, y down, z toward the viewer), normalised by the renderer.
#[derive(Clone, Copy)]
pub struct Look {
    pub offset: (f32, f32),
    /// A multiplier on the device's relief depth (1 = as the salt chose it).
    pub relief: f32,
    /// One fixed light for every device (`Lighting::fixed`) instead of each device's own.
    pub fixed_light: bool,
    /// The rim vignette's radial power k: the disc is multiplied by √(1 − |p|^k) (2 for Photon's avatars; ferros's attest screen uses 12, √(1 − |p|¹²), flat almost to the rim and black in a narrow band there).
    pub vignette: i32,
    /// The attest features (see `Attest`): the ball's material, the engraving, and the mirror.
    pub material: Pick,
    pub engrave: Pick,
    pub mirror: Pick,
    /// How the picture is made (see `Attest::style`): 0 soft colours, 1 medal, 2 enamel, 3 lacquer.
    pub style: Pick,
    /// Wrap the picture as a round button: the ball a little smaller, over a soft drop shadow.
    pub button: bool,
    /// The flame as electricity (attest): arcs along the flame's contours, white-hot at their cores, haloed in the device's colour, added as light; 0 off (the avatars), 1 as designed, more or less to taste.
    pub electric: f32,
    /// How the button samples each pixel (see `Aa`); the plain disc always samples linearly.
    pub aa: Aa,
}

impl Default for Look {
    /// Photon's avatar: no offset, the device's own relief and lighting, √(1 − |p|²), no attest features.
    fn default() -> Self {
        Look { offset: (0., 0.), relief: 1., fixed_light: false, vignette: 2, material: Pick::Off, engrave: Pick::Off, mirror: Pick::Off, style: Pick::Off, button: false, electric: 0., aa: Aa::Linear }
    }
}

impl Look {
    /// Photon's avatar (the default).
    pub fn avatar() -> Self {
        Look::default()
    }

    /// ferros's attest mark: √(1 − |p|¹²), every attest feature as the device drew it, wrapped as a button.
    pub fn attest() -> Self {
        Look { vignette: 12, material: Pick::Device, engrave: Pick::Device, mirror: Pick::Device, style: Pick::Device, button: true, electric: 1., ..Look::default() }
    }

    /// The ball inside the fresh mark's components (`render_fresh`, a device no identity has attested on yet): the attest ball, but tapering into the device's colour by √(1 − |p|²) (owner, 2026-10-29): in a component it reads as a lit sphere glowing into the outline, not a button; the bound identity's mark keeps √(1 − |p|¹²).
    pub fn fresh() -> Self {
        Look { vignette: 2, ..Look::attest() }
    }
}

/// A lamp's direction in the plane: its horizontal part turned by the view's `rot` (plane = centre + rot·screen), its height unchanged.
#[inline]
fn in_plane<L: Lane>(d: (f32, f32, f32), rot: (L, L)) -> (L, L, L) {
    (rot.0 * d.0 - rot.1 * d.1, rot.1 * d.0 + rot.0 * d.1, L::splat(d.2))
}
/// One point of the plane as a visible colour in [0, 1]; `k` is plane units per pixel; `sphere` is the ball's unit normal under it (screen x right, y down, z out; (0, 0, 1) for a flat picture), and `hair` the engraving's line width in pixels.
/// One point of the plane as a visible colour in [0, 1]; `k` is plane units per pixel; `lp` is the light's direction in the plane.
/// One soft scheme, low contrast: the field is the theme's ground, the set's body its second tone, the edge a glow or an ink line; nothing goes near black or white, and nothing is saturated.
/// The colouring coordinate is complex, u = (the colouring method's value) + i·(the orbit's escape angle in turns), plus the look's offset: Re u swings the hue either side of the theme's base (by the theme's spread) and Im u breathes the lightness a little, so both halves of the offset move every method.
/// Lighting, from the slope itself: the picture is the surface H = −s·ln G (s = `look.relief` pixels, G the escape potential), a ridge along the set falling away into the field.
/// Its gradient points along u = z/(dz/dz₀) (the potential's own direction, outward) with magnitude s/d per pixel at d pixels from the set (d being the distance estimate, G/|∇G| up to a constant), so its unit normal is (sin α·u, cos α) with sin α = s/√(s² + d²), cos α = d/√(s² + d²), exact and finite even on the set (d = 0).
/// Each lamp's Lambert n·l, taken relative to a flat surface (which sees l_z), moves the lightness by strength·(n·l − l_z): faces turned to it rise, faces turned away fall, the flat field far out is untouched, and nothing is clipped. The faces a lamp lights take its tint, and the faces left in shade take the shadow tint, each split off smoothly (`positive_part`).
/// Written once for one sample or four (`Lane`): every choice that depends on the sample is a `pick` or `select`, so four lanes take the same path; the look's and the view's choices are the same for every lane and stay `if`s.
#[inline]
fn shade<L: Lane>(x: L, y: L, v: &View, k: L, look: &Look, sphere: (L, L, L), hair: L, frame: (L, L)) -> ([L; 3], L) {
    let (zero, one) = (L::splat(0.), L::splat(1.));
    // How the picture is made: soft colours (the avatars'), a medal, enamel or lacquer (see `Attest::style`); and whether it is engraved (enamel always is), which with the colouring method says what the orbit must keep.
    let style = look.style.of(v.attest.style);
    let engrave = look.engrave.of(v.attest.engrave);
    let engrave = if style == 2 && engrave == 0 { 1 } else { engrave };
    let o = orbit(x, y, v, Need { engrave: engrave != 0, trap: v.mode == 2 });
    let r = (o.x * o.x + o.y * o.y).sqrt();
    let escaped = o.n.lt(L::splat(MAX_ITER as f32));
    // Smooth iteration count, normalised to the escape: n + 1 − log₂(ln|z|² / ln bail).
    let nu = pick(escaped, || o.n + 1. - ((r * r).fln() / BAIL_SQ_F32.fln()).flog2(), L::splat(MAX_ITER as f32));
    let tau = TAU as f32;
    // The flame, as mandelbrot-exploder colours it: (conj(fc) − fq)·ln(smooth count)/2⁴, a complex number.
    let flame = { let g = nu.fln() * (1. / (1 << 4) as f32); ((o.fc.0 - o.fq.0) * g, (-o.fc.1 - o.fq.1) * g) };
    // The potential's gradient direction (u = z/(dz/dz₀)) in turns: continuous everywhere in the field. The angle of z itself is not usable at a fixed radius (it jumps at every level line, banding the field) nor at the far escape (it turns 2ⁿ times faster and aliases).
    let gangle = o.uy.fatan2(o.ux) / tau;
    // Every method carries the flame on top (the owner likes the look, 2026-10-29); the fourth is the flame alone.
    let (re, im) = match v.mode {
        0 => (nu * (1. / (1 << 4) as f32) + flame.0, gangle + flame.1),
        // The potential's gradient direction, turned by the smooth count: a continuous swirl around the set.
        1 => (gangle + nu * (1. / (1 << 5) as f32) + flame.0, gangle + flame.1),
        // How close the orbit came to the trap, on a log scale: rings and petals around each preimage of the trap.
        2 => (-(o.trap_sq.fln()) * (1. / (1 << 3) as f32) + flame.0, gangle + flame.1),
        // The flame itself: its real part along the colouring, its imaginary part breathing.
        _ => (flame.0, flame.1),
    };
    let (re, im) = (re + look.offset.0 + v.keyed.offset.0, im + look.offset.1 + v.keyed.offset.1);
    let swing = (re * tau).fsin();
    // Distance to the set: the real distance estimate, |z|·ln|z| / |dz/dz₀|, in plane units and in pixels (0 on it).
    let dist = pick(escaped, || r * r.fln() / o.dm * (-o.dm_exp).fexp2(), zero);
    let dist_px = dist / k;
    // Distance contours: the theme's ripple, four waves across log₂ of the distance from the set, the field's own topography, their phases nudged by the key.
    // Near the set a wave of f turns per doubling has f/(d·ln 2) contours per pixel at d pixels out and would alias into hatching, so it fades in as d²/(d² + (4f/ln 2)²): gone within a few pixels of the set, full once its contours are over 4 pixels apart.
    let crowd = 4. / core::f32::consts::LN_2;
    // The faster a wave, the more closely its contours crowd near the set, so each fades in by its own frequency: d²/(d² + (crowd·f)²).
    let ld = dist.flog2();
    let th0 = &v.theme;
    let wave = |k: usize| {
        let f = th0.ripple_f[k];
        let fade = dist_px * dist_px / (dist_px * dist_px + (crowd * f) * (crowd * f));
        ((ld * f + v.keyed.phase[k]) * tau).fsin() * th0.ripple_a[k] * fade
    };
    let (rl, ra, rb) = pick(escaped, || (wave(0) + wave(1), wave(2), wave(3)), (zero, zero, zero));
    // The soft flame (every look): along the flame's contours at 2² times its own scale, a gentle lightness wave (2⁻⁴ either way, from its imaginary part) and a hue wave (¼ rad either way, from its real part), so its tongues read in the open field in the theme's own tones; it fades in away from the set by its contours' crowding, as the ripple's waves do.
    let (flame_l, flame_h) = pick(escaped, || {
        let fade = dist_px * dist_px / (dist_px * dist_px + (1 << 4) as f32);
        ((flame.1 * (tau * 4.)).fsin() * (1. / (1 << 4) as f32) * fade, (flame.0 * (tau * 4.)).fsin() * 0.25 * fade)
    }, (zero, zero));
    let breathe = (im * tau).fcos() * (1. / (1 << 6) as f32) + rl + flame_l;
    // Body: within about a pixel of the set, falling smoothly (C∞) to nothing a few pixels out.
    let body = one / (dist_px * dist_px + 1.);
    // Rim: strongest about 2¹ pixels out, a smooth bump in log distance.
    let ll = (dist_px + 1. / (1 << 4) as f32).flog2() - 1.;
    let rim = (-(ll * ll)).fexp2();
    // Far: how far out in the field, 0 near the set to 1 far away (the disc's own rim, the plane's infinity, is fully far).
    let far = (-nu * 0.125).fexp2();
    let th = &v.theme;
    let fixed = Lighting::fixed();
    let lt = if look.fixed_light { &fixed } else { &th.lighting };
    // The surface's tilt from the slope (the parameter plane has no u, so it lights flat).
    let sr = lt.relief * look.relief * v.keyed.relief;
    // The key's turn of the lamps, applied with the view's own.
    let turn = (TAU as f32 * v.keyed.light_turn).fsin_cos();
    // The lamps are placed on the glass (top left); `frame` turns a direction on the glass into this picture's own (the identity for a picture drawn upright; a component's ball in the fresh mark stands as λ puts it, turned against the glass by arg λ′, and its lamps turn with that so they still shine from the top left of the screen).
    let tf = (frame.0 * turn.1 - frame.1 * turn.0, frame.1 * turn.1 + frame.0 * turn.0);
    let lrot = (tf.0 * v.rot.0 - tf.1 * v.rot.1, tf.1 * v.rot.0 + tf.0 * v.rot.1);
    let hyp = (dist_px * dist_px + sr * sr).sqrt();
    let (sin_a, cos_a) = (L::splat(sr) / hyp, dist_px / hyp);
    let julia = v.kind == Kind::Julia;
    let lit = |lamp: &Lamp| {
        let d = in_plane(lamp.dir, lrot);
        let n_dot_l = if julia { sin_a * (o.ux * d.0 + o.uy * d.1) + cos_a * d.2 } else { d.2 };
        (n_dot_l - d.2) * lamp.strength
    };
    let (key, fill) = (lit(&lt.key), lit(&lt.fill));
    let shading = key + fill;
    // Tints: each lamp's on the faces it lights, the shadow's on the faces in shade, each at most 2⁻⁶ of chroma per unit lightness (4 · 2⁻⁶ for the key) and saturating smoothly as w/(w + 2⁻⁵).
    let soft_w = |w: L| w / (w + 1. / (1 << 5) as f32);
    let (kw, fw, sw) = (soft_w(positive_part(key)), soft_w(positive_part(fill)), soft_w(positive_part(-shading)));
    let (k_t, f_t, s_t) = (0.02f32, 0.01f32, 0.01f32);
    let tint = (
        kw * lt.key.tint.0 * k_t + fw * lt.fill.tint.0 * f_t + sw * lt.shadow.0 * s_t + ra,
        kw * lt.key.tint.1 * k_t + fw * lt.fill.tint.1 * f_t + sw * lt.shadow.1 * s_t + rb,
    );
    // Nacre: the hue turns with the surface's facing across the key lamp (the normal's horizontal part crossed with it), up to ¼ rad either way, the way mother-of-pearl shifts colour with angle; only where the surface tilts.
    let kd = in_plane(lt.key.dir, lrot);
    let kh = (kd.0 * kd.0 + kd.1 * kd.1).sqrt();
    let nacre = if julia { sin_a * 0.25 * (o.ux * kd.1 - o.uy * kd.0) / kh } else { zero };
    let edge = rim * (one - body);
    // Lightness and saturation: the ground's, moving to the body's on the set and the edge's around it, settling back to the ground far out; the slope's shading on top, everywhere it tilts.
    let lightness = body * (th.body_l - th.ground_l) + th.ground_l + edge * (th.rim_l - th.ground_l) * (one - far) + shading + breathe;
    let sat = body * (th.body_s - th.ground_s) + th.ground_s + edge * (th.rim_s - th.ground_s) * (one - far);
    // The engraving (attest): hairlines `hair` pixels wide on the level lines of the potential and on the rays, both read where the orbit first passed 2⁸ (see `Orbit`), so each level's rays meet the next level's twice as many exactly on a level line. Enamel needs its wires, so a device with no engraving gets level lines there.
    // A line's distance in pixels is its coordinate's distance to the nearest whole number over the coordinate's change per pixel, with |sin(πx)|/π standing in for that distance (C∞, and the same near a line); each family fades in as its lines get more than 2³ hairs apart (`apart`), so they never crowd into hatching near the set.
    let pi = core::f32::consts::PI;
    let (m_lv, n_ray) = (v.attest.levels, v.attest.rays);
    // Lines per pixel of each family, read only where there is an engraving (the lines and the enamel's cells).
    let (lv_px, ray_px) = if engrave != 0 { (L::splat(m_lv) / (dist_px * core::f32::consts::LN_2), o.ln_turn.fexp() * n_ray * k / tau) } else { (zero, zero) };
    let apart = |per_px: L| {
        let s = one / per_px;
        let crowd = hair * 8.;
        s * s / (s * s + crowd * crowd)
    };
    let ink = |x: L, per_px: L| {
        let d = (x * pi).fsin() / (per_px * pi * hair);
        (-(d * d)).fexp2() * apart(per_px)
    };
    let line = pick(escaped, || {
        let levels = if engrave & 1 == 1 { ink(o.lv * m_lv, lv_px) } else { zero };
        let rays = if engrave & 2 == 2 { ink(o.ray * n_ray, ray_px) } else { zero };
        one - (one - levels) * (one - rays)
    }, zero);
    // The surface for the attest styles, in screen terms: the relief's horizontal tilt brought back from the plane (the conjugate of the view's turn), and the key lamp turned by the key.
    let (px, py) = if julia { (sin_a * o.ux, sin_a * o.uy) } else { (zero, zero) };
    let (rx, ry) = (px * v.rot.0 + py * v.rot.1, -px * v.rot.1 + py * v.rot.0);
    let l = { let d = lt.key.dir; (tf.0 * d.0 - tf.1 * d.1, tf.1 * d.0 + tf.0 * d.1, L::splat(d.2)) };
    let half = unit3((l.0, l.1, l.2 + 1.));
    let facing = |n: (L, L, L)| positive_part(n.0 * half.0 + n.1 * half.1 + n.2 * half.2);
    // How raised the set stands for the metal styles: 1 on it, falling smoothly (C∞) to nothing about 2 hairs out, a width in the picture's own terms, so a dense whorl still shows its field between the dust.
    let raised = { let d = dist_px / (hair * 2.); one / (d * d + 1.) };
    let rgb = match style {
        0 => {
            // A line moves the lightness 2⁻³ the way the theme's edge goes from its ground (ink darker, glow lighter) and takes the edge's saturation.
            let way = if th.rim_l > th.ground_l { 1. } else { -1. };
            let lightness = lightness + line * (way * 0.125);
            let sat = sat + (L::splat(th.rim_s) - sat) * line;
            // Hue: the ground's base, drifting toward the far field, swung by the colouring, turned by the nacre, and turned by the theme's accent on the set.
            let rgb = soft(th, lightness, sat, swing * th.spread + flame_h + far * th.drift + nacre + body * th.accent, tint);
            // The material (attest): a highlight of the key lamp on the ball, its normal the sphere's (`sphere`, screen x right, y down, z out) tilted by a quarter of the relief's slope, and for glass a Fresnel sheen toward the rim. Added as a screen blend, c + s·(1 − c), so it brightens without clipping.
            let material = look.material.of(v.attest.material);
            if material == 0 {
                rgb
            } else {
                let n = unit3((sphere.0 + rx * 0.25, sphere.1 + ry * 0.25, sphere.2));
                let nh = facing(n);
                let spec = match material {
                    1 => nh.powi(1 << 3) * 0.25,
                    2 => nh.powi(1 << 3) * 0.125 + nh.powi(1 << 6) * 0.75,
                    _ => nh.powi(1 << 8) * 0.875 + (one - n.2).powi(1 << 2) * 0.375,
                };
                rgb.map(|c| c + spec * (one - c))
            }
        }
        1 => {
            // A medal: the relief struck in metal on a faintly domed field (a quarter of the ball's curve), the set raised in `metal_a` and the field in `metal_b` (one metal or two), the engraving cut in as darker grooves.
            let n = unit3((sphere.0 * 0.25 + rx, sphere.1 * 0.25 + ry, one));
            let (a, b) = (METALS[v.attest.metal_a as usize], METALS[v.attest.metal_b as usize]);
            let base = [0, 1, 2].map(|i| raised * (a[i] - b[i]) + b[i]);
            expose(metal(base, n, l, frame).map(|c| c * (one - line * 0.5)))
        }
        2 => {
            // Enamel (cloisonné): each cell between the engraving's lines filled with one of four colours around the theme's hue (richer than the avatars' but held under the same gamut cap), the set's dust and the wires in `metal_a`, under a faint glaze.
            // A cell's colour comes from a hash of its level and ray indices; where the cells crowd near the set (as their lines fade) the colours fade to the first of the four, the theme's own hue, so they never speckle.
            let cl = (o.lv * m_lv).floor().to_i32();
            let cr = if engrave & 2 == 2 { (o.ray * n_ray).floor().to_i32() } else { L::U::splat(0) };
            // Which of the four, 0 to 3, as a whole float.
            let which = (jitter::<L>(cl, cr, L::U::splat(v.attest.cells)).0 * 4.).floor();
            let lift = (th.ground_l - 0.67) * 0.5;
            let pal = [(0.62, 0.), (0.52, tau / 3.), (0.72, -tau / 3.), (0.44, tau / 2.)].map(|(pl, dh)| soft::<f32>(th, pl + lift, 0.15, dh, (0., 0.)).map(|c| c * c * 1.25));
            let chosen = (1..4).fold(pal[0].map(L::splat), |c, j| select(which.ge(L::splat(j as f32)), pal[j].map(L::splat), c));
            let fade = pick(escaped, || apart(lv_px) * if engrave & 2 == 2 { apart(ray_px) } else { one }, zero);
            let cell = [0, 1, 2].map(|i| (chosen[i] - pal[0][i]) * fade + pal[0][i]);
            let n = unit3((sphere.0 * 0.5 + rx, sphere.1 * 0.5 + ry, one));
            let gold = metal(METALS[v.attest.metal_a as usize].map(L::splat), n, l, frame);
            let w = one - (one - raised) * (one - line);
            let lin = [0, 1, 2].map(|i| cell[i] + (gold[i] - cell[i]) * w);
            // The glaze: a faint sheen of the key lamp on the relief's own slope (a quarter of the ball's curve under it), so it catches the set's walls instead of sitting on the ball like glass.
            let spec = facing(unit3((sphere.0 * 0.25 + rx, sphere.1 * 0.25 + ry, one))).powi(1 << 5) * 0.125;
            expose(lin).map(|c| c + spec * (one - c))
        }
        _ => {
            // Lacquer: the avatars' own colouring, a step darker and twice as saturated (the gamut cap in `soft` still holds it), the engraving inked in, the set raised in `metal_a`, under the same glaze as enamel.
            let way = if th.rim_l > th.ground_l { 1. } else { -1. };
            let lacquer = soft(th, lightness * 0.75 + line * (way * 0.125), sat * 2., swing * th.spread + flame_h + far * th.drift + nacre + body * th.accent, tint).map(|c| c * c * 1.25);
            let n = unit3((sphere.0 * 0.5 + rx, sphere.1 * 0.5 + ry, one));
            let gold = metal(METALS[v.attest.metal_a as usize].map(L::splat), n, l, frame);
            let lin = [0, 1, 2].map(|i| lacquer[i] + (gold[i] - lacquer[i]) * raised);
            let spec = facing(unit3((sphere.0 * 0.25 + rx, sphere.1 * 0.25 + ry, one))).powi(1 << 5) * 0.125;
            expose(lin).map(|c| c + spec * (one - c))
        }
    };
    // The electric flame (attest): arcs where the flame's real or imaginary part, at the device's `arcs` times its own scale, crosses a whole number — the contours that curl off the set as tongues. Each arc is a core (2⁻⁴ of a contour wide) inside a halo (¼ of one wide, falling off as 1/(1 + x²)), and between them wisps: the same contours at 2² times the density, a thin core 2⁻⁵ wide in the arc's colour, a touch toward white, and no halo.
    // Chromatic: an arc along one part takes its colour from the other part, the hue swinging up to a third of a turn either side of the theme's as the arc runs, so one arc passes through neighbouring hues; its core is that colour run toward white, hot but not blank.
    // Added as light with a screen blend (on a ground dimmed by ⅜, a plasma globe's dark glass), so it brightens without clipping, and the cores past white (ARC_HDR). Like the ripple, it fades in away from the set, where its contours would crowd into noise, and the wisps, four times denser, fade in further out.
    let rgb = if look.electric > 0. {
        pick(escaped, || {
            let line = |x: L, core_w: f32| {
                let s = (x * pi).fsin();
                let (c, h) = (s / core_w, s * 4.);
                ((-(c * c)).fexp2(), one / (h * h + 1.))
            };
            let gain = v.attest.arcs;
            let (c0, h0) = line(flame.0 * gain, 1. / (1 << 4) as f32);
            let (c1, h1) = line(flame.1 * gain, 1. / (1 << 4) as f32);
            let (w0, _) = line(flame.0 * gain * 4., 1. / (1 << 5) as f32);
            let (w1, _) = line(flame.1 * gain * 4., 1. / (1 << 5) as f32);
            let hue = |other: L| soft(th, L::splat(0.7), L::splat(0.2), (other * tau * gain * 0.25).fsin() * (tau / 3.), (zero, zero));
            let (k0, k1) = (hue(flame.1), hue(flame.0));
            let d2 = dist_px * dist_px;
            let fade = d2 / (d2 + (1 << 4) as f32) * look.electric;
            let wisp_fade = d2 / (d2 + (1 << 6) as f32) * look.electric;
            [0, 1, 2].map(|i| {
                let arc = |k: [L; 3], c: L, h: L| (k[i] * (h * 0.625 + c * 0.5) + c * 0.375) * fade;
                let wisp = |k: [L; 3], w: L| (k[i] * 0.625 + 0.125) * w * wisp_fade;
                let e = one - (one - arc(k0, c0, h0)) * (one - arc(k1, c1, h1)) * (one - wisp(k0, w0)) * (one - wisp(k1, w1));
                let base = rgb[i] * (1. - 0.375 * look.electric);
                // Past white (owner, 2026-10-29: ferros's 16-bit pipeline holds to 4.0 in gamma 2): the cores burn on above the blend by up to ARC_HDR, white, which the display rolls off; an 8-bit fluor pixel clips them at white, as they always looked there.
                let core = (c0 + c1 - c0 * c1) * fade;
                base + e * (one - base) + core * ARC_HDR
            })
        }, rgb)
    } else {
        rgb
    };
    (rgb, dist_px)
}


/// How far past white an electric arc's core burns, in gamma-2 units above 1: 1 puts the hottest at 2.0, four times white light (ferros's surface holds to 4.0, sixteen times).
const ARC_HDR: f32 = 1.;

/// A visible colour in [0, 1] per channel at opacity α in [0, 1], as a fluor α + darkness pixel: darkness is premultiplied by α (an empty pixel is 0, opaque black is all ones).
#[inline]
fn pack(rgb: [f32; 3], alpha: f32) -> u32 {
    let a = (alpha * 255.) as u32;
    let d = |c: f32| ((1. - c) * alpha * 255.) as u32;
    (a << 24) | (d(rgb[0]) << 16) | (d(rgb[1]) << 8) | d(rgb[2])
}

/// A visible colour (display gamma 2, as every colour here is) at opacity α as fluor's 16-bit `G2t16` pixel (`α << 48 | R << 32 | G << 16 | B`, each field 16 bits): each channel's `g2t` code is VSF's tanh(√light) of its light, and a display gamma 2 value already is √light, so the code is tanh(c)·2¹⁶ (×2¹⁶ truncation); its darkness is (2¹⁶ − 1 − code)·α, premultiplied as `pack`'s, and α is α·(2¹⁶ − 1).
/// Unlike `pack`, which writes the gamma 2 value as the 8-bit code itself, this is the colour's own light in fluor's `g2t` buffer: diffuse white (c = 1) lands on code 49 911, and the arcs' cores above white (to 1 + ARC_HDR) keep their headroom instead of clipping.
/// PROOF the code fits 16 bits: tanh(c) < 1, and every colour here is at most 1 + ARC_HDR = 2, where tanh(2)·2¹⁶ = 63 188; a negative c (none is made) would cast to 0, white's darkness at most.
#[inline]
pub fn pack_g2t16(rgb: [f32; 3], alpha: f32) -> u64 {
    let one = ((1u32 << 16) - 1) as f32;
    let d = |c: f32| ((one - (libm::tanhf(c) * (1u32 << 16) as f32) as u32 as f32) * alpha) as u64;
    ((alpha * one) as u64) << 48 | d(rgb[0]) << 32 | d(rgb[1]) << 16 | d(rgb[2])
}

/// A visible colour (display gamma 2, as every colour here is) at coverage α as ferros's 16-bit surface pixel: light over black, each channel c·α in Q14 (white = 2¹⁴, the surface's own scale), red in the low 16 bits, then green and blue, and α (Q14) in the top 16. Rounded to the nearest step; the display dithers these to the panel, so a smooth glow keeps its 14 bits instead of the 8 a fluor pixel holds.
#[inline]
pub fn pack16(rgb: [f32; 3], alpha: f32) -> u64 {
    let q = (1u32 << 14) as f32;
    let ch = |c: f32| (c * alpha * q + 0.5) as u64;
    ch(rgb[0]) | ch(rgb[1]) << 16 | ch(rgb[2]) << 32 | ((alpha * q + 0.5) as u64) << 48
}

/// Render the mark into `buf` (`w × h`, α + darkness), rows across the cores, in f32.
pub fn render(buf: &mut [u32], w: usize, h: usize, p: &Params) {
    let k = scale(p.half, w, h);
    let v = p.view();
    rows!(buf, w).for_each(|(py, row)| {
        for px in 0..w {
            let (x, y) = plane(&v, px, py, w, h, k);
            row[px] = pack(shade(x, y, &v, k, &Look::default(), (0., 0., 1.), 1., (1., 0.)).0, 1.);
        }
    });
}

/// The most samples one pixel takes.
pub const MAX_SAMPLES: usize = 1 << 6;

/// A cheap integer hash (a 32-bit avalanche: xor-shift and multiply rounds, the constants are the mix's design) of a pixel and a sample index, as a point in the unit square.
#[inline]
fn jitter<L: Lane>(px: L::U, py: L::U, m: L::U) -> (L, L) {
    let k = |c: u32| L::U::splat(c);
    let mut h = px.wrapping_mul(k(0x9E37_79B1)) ^ py.wrapping_mul(k(0x85EB_CA77)) ^ m.wrapping_mul(k(0xC2B2_AE3D));
    h = h ^ (h >> 16);
    h = h.wrapping_mul(k(0x7FEB_352D));
    h = h ^ (h >> 15);
    h = h.wrapping_mul(k(0x846C_A68B));
    h = h ^ (h >> 16);
    let scale = 1. / (1u32 << 16) as f32;
    (L::from_u32(h & k(0xFFFF)) * scale, L::from_u32(h >> 16) * scale)
}

/// Render the mark spherized into a disc of radius `r` pixels centred at (`cx`, `cy`) in `buf` (rows of `w`, α + darkness); pixels outside the disc are left empty (α = 0), so it can go over any background.
/// A disc point p (in units of r) shows z = eye + R·rot·p/√(1 − |p|²): the plane wrapped onto a hemisphere seen from above, its infinity at the rim.
/// Everything is multiplied by √(1 − |p|^k), k the look's `vignette`, so the ball tapers to black at its rim, where the warp packs the field tightest.
/// The disc's edge is the ordinary anti-aliased circle (as Photon's avatars): full inside r − ½, empty outside r + ½, and between them (r + ½)² − d² over (r + ½)² − (r − ½)².
/// Sampling is adaptive and jittered: each sample sits at a hashed point inside its pixel (`jitter`, deterministic, so the same mark renders the same everywhere). Every pixel takes two; while the newest sample differs from the mean of the ones before it by more than m levels (8-bit, in the display's gamma, any channel) after m samples, the pixel takes another, up to `MAX_SAMPLES`. Samples are averaged in linear light.
pub fn render_disc(buf: &mut [u32], w: usize, cx: f32, cy: f32, r: f32, p: &Params, look: &Look) {
    render_disc_counted(buf, w, cx, cy, r, p, look);
}

/// As `render_disc`, returning how many pixels took each number of samples (index = samples taken; pixels outside the disc are not counted).
pub fn render_disc_counted(buf: &mut [u32], w: usize, cx: f32, cy: f32, r: f32, p: &Params, look: &Look) -> Vec<u64> {
    disc_into(buf, w, cx, cy, r, p, look, pack)
}

/// As `render_disc`, into ferros's 16-bit surface pixels (`pack16`, the pixels `render_fresh` writes): what ahau's attest screen blits.
pub fn render_disc_pack16(buf: &mut [u64], w: usize, cx: f32, cy: f32, r: f32, p: &Params, look: &Look) {
    disc_into(buf, w, cx, cy, r, p, look, pack16);
}

/// As `render_disc`, into fluor's 16-bit `G2t16` pixels (`pack_g2t16`): the same samples, the same edge, each pixel's colour kept at 16 bits of `g2t` instead of 8 bits of gamma 2.
pub fn render_disc_g2t16(buf: &mut [u64], w: usize, cx: f32, cy: f32, r: f32, p: &Params, look: &Look) {
    disc_into(buf, w, cx, cy, r, p, look, pack_g2t16);
}

/// The plain disc's geometry, worked out once a render: what `disc_into` samples on the CPU and the disc's GPU kernels (tapuwae::gpu) record, the one shading for both.
struct Disc<'a> {
    v: View,
    look: &'a Look,
    r: f32,
    rad: f32,
}

impl<'a> Disc<'a> {
    fn new(p: &Params, look: &'a Look, r: f32) -> Self {
        Disc { v: mirrored(p.view(), look), look, r, rad: p.radius as f32 }
    }

    /// The disc's colour (display gamma) at disc point q (in units of r, |q| < 1), one sample or four (`Lane`): spherized, shaded, tapered to black at the rim by the look's vignette.
    #[inline]
    fn colour<L: Lane>(&self, q: (L, L)) -> [L; 3] {
        let (v, one) = (&self.v, L::splat(1.));
        let (qx, qy) = q;
        let q2 = qx * qx + qy * qy;
        // The rounded root, as the button's ball takes it: the plane point starts a chaotic orbit, where an ulp moves the whole escape.
        let g = L::splat(self.rad) / (one - q2).sqrt_rounded();
        let (a, b) = (qx * g, qy * g);
        let (x, y) = (a * v.rot.0 + v.centre.0 - b * v.rot.1, a * v.rot.1 + v.centre.1 + b * v.rot.0);
        // Plane units per pixel: the map's area scale, √(radial · tangential stretch) = R/(1 − |p|²) per disc unit.
        let k = L::splat(self.rad) / ((one - q2) * self.r);
        // |p|^k as (|p|²)^(k/2): k is even in every use, so it stays a whole power.
        let taper = (one - q2.powi(self.look.vignette / 2)).sqrt_rounded();
        // The engraving's hairline: 2⁻⁷ of the disc's radius.
        shade(x, y, v, k, self.look, (qx, qy, (one - q2).sqrt_rounded()), L::splat(self.r * (1. / (1 << 7) as f32)), (one, L::splat(0.))).0.map(|c| c * taper)
    }

    /// One sample at (dx, dy) pixels from the centre, of any lane type (a GPU invocation is one sample: tapuwae::gpu): its colour and whether the disc covers it (1 inside the rim, 0 at and past it, where the taper has reached black).
    /// A sample at or past the rim is shaded at the centre and dropped by the select, as the CPU's lanes give such a sample another's point: the warp is infinite at the rim and has no value past it.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    fn sample<L: Lane>(&self, dx: L, dy: L) -> ([L; 3], L) {
        let (zero, one) = (L::splat(0.), L::splat(1.));
        let (qx, qy) = (dx / self.r, dy / self.r);
        let inside = (qx * qx + qy * qy).lt(one);
        let c = self.colour((L::select(inside, qx, zero), L::select(inside, qy, zero)));
        (c.map(|c| L::select(inside, c, zero)), L::select(inside, one, zero))
    }
}

/// The disc renderers, written once over the pixel they write: `pack` turns a pixel's colour and coverage into it (0 is empty in both).
#[allow(clippy::too_many_arguments)]
fn disc_into<T: Copy + Send + From<u8>>(buf: &mut [T], w: usize, cx: f32, cy: f32, r: f32, p: &Params, look: &Look, pack: fn([f32; 3], f32) -> T) -> Vec<u64> {
    if look.button {
        return render_button(buf, w, cx, cy, r, p, look, pack);
    }
    let disc = Disc::new(p, look, r);
    let (r_in, r_out) = ((r - 0.5).max(0.), r + 0.5);
    let (r_in2, r_out2) = (r_in * r_in, r_out * r_out);
    // Four samples at disc points q (in units of r, every |q| < 1), one in each lane: their colours (display gamma), already tapered.
    let sample4 = |qx: F4, qy: F4| -> [F4; 3] { disc.colour((qx, qy)) };
    let hists = rows!(buf, w)
        .map(|(py, row)| {
            let mut hist = vec![0u64; MAX_SAMPLES + 1];
            // Each lane works one pixel from its first sample to its last, then takes the next pixel of the row still waiting: a pixel's samples stay in order (each decides whether there is another), and four pixels' samples go through the shading together.
            let mut lanes = [Pending::IDLE; 4];
            let mut cursor = 0usize;
            loop {
                for lane in lanes.iter_mut().filter(|l| l.m == usize::MAX) {
                    // The next pixel inside the disc's outer edge; those outside are empty.
                    while cursor < w {
                        let px = cursor;
                        cursor += 1;
                        let (dx, dy) = (px as f32 + 0.5 - cx, py as f32 + 0.5 - cy);
                        let d2 = dx * dx + dy * dy;
                        if d2 >= r_out2 {
                            row[px] = T::from(0);
                            continue;
                        }
                        let cover = if d2 <= r_in2 { 1. } else { (r_out2 - d2) / (r_out2 - r_in2) };
                        *lane = Pending { px, m: 0, sum: [0.; 3], cover };
                        break;
                    }
                }
                let Some(lead) = lanes.iter().position(|l| l.m != usize::MAX) else {
                    break;
                };
                // Each lane's next sample, as a disc point; an idle lane repeats the lead's.
                let (mut qx, mut qy, mut inside) = ([0f32; 4], [0f32; 4], [false; 4]);
                for l in 0..4 {
                    let s = if lanes[l].m == usize::MAX { &lanes[lead] } else { &lanes[l] };
                    let (jx, jy) = jitter::<f32>(s.px as u32, py as u32, s.m as u32);
                    let (dx, dy) = (s.px as f32 + jx - cx, py as f32 + jy - cy);
                    (qx[l], qy[l]) = (dx / r, dy / r);
                    // At and past the rim the taper is 0: black.
                    inside[l] = qx[l] * qx[l] + qy[l] * qy[l] < 1.;
                }
                // A sample at or past the rim takes a sample inside's point (the same orbit, so the lanes run no longer) and is black; when none is inside, there is nothing to shade.
                let cols = match inside.iter().position(|&i| i) {
                    None => [[0f32; 3]; 4],
                    Some(i) => {
                        for l in 0..4 {
                            if !inside[l] {
                                (qx[l], qy[l]) = (qx[i], qy[i]);
                            }
                        }
                        let c = sample4(F4::new(qx), F4::new(qy)).map(F4::to_array);
                        [0, 1, 2, 3].map(|l| if inside[l] { [c[0][l], c[1][l], c[2][l]] } else { [0.; 3] })
                    }
                };
                for (lane, s) in lanes.iter_mut().zip(cols) {
                    if lane.m == usize::MAX {
                        continue;
                    }
                    let (sum, m) = (&mut lane.sum, &mut lane.m);
                    // The newest sample against the mean of the ones before it, in 8-bit display levels.
                    let spread = if *m == 0 {
                        f32::MAX
                    } else {
                        let mean = sum.map(|c| (c / *m as f32).sqrt());
                        (0..3).map(|i| (s[i] - mean[i]).abs() * 255.).fold(0., f32::max)
                    };
                    // Linear-light sum of the samples so far.
                    for i in 0..3 {
                        sum[i] += s[i] * s[i];
                    }
                    *m += 1;
                    // Two samples always; after that another while the last one moved by more than m − 1 levels (2 after the second, 3 after the third, …).
                    let threshold = *m as f32;
                    if *m >= MAX_SAMPLES || (*m >= 2 && spread <= threshold) {
                        hist[*m] += 1;
                        row[lane.px] = pack(sum.map(|c| (c / *m as f32).sqrt()), lane.cover);
                        *lane = Pending::IDLE;
                    }
                }
            }
            hist
        })
        ;
    add_rows!(hists, vec![0u64; MAX_SAMPLES + 1])
}

/// A pixel a lane of the plain disc is working: its column, the samples taken (`usize::MAX` for an idle lane), their linear-light sum, and its coverage by the disc's edge.
#[derive(Clone, Copy)]
struct Pending {
    px: usize,
    m: usize,
    sum: [f32; 3],
    cover: f32,
}

impl Pending {
    const IDLE: Pending = Pending { px: 0, m: usize::MAX, sum: [0.; 3], cover: 0. };
}

/// How far the button's glow reaches past the ball's edge, as a fraction of its radius: 1/12, as ferros's circles glow (payloads/display, `GLOW_FRACTION`, owner 2026-10-24); and its fade, 2^GLOW_OCTAVES_LOG2 octaves of squared distance from full light to none (four, as `GLOW_OCT_LOG2`).
const GLOW_FRACTION: f32 = 12.;
const GLOW_OCTAVES_LOG2: i32 = 2;

/// The button's ball, as a fraction of the disc's radius: small enough that its glow ends exactly at the disc's edge, BALL·(1 + 1/GLOW_FRACTION) = 1.
const BALL: f32 = GLOW_FRACTION / (GLOW_FRACTION + 1.);

/// The mark as a round button (attest), in a disc of radius `r` pixels centred at (`cx`, `cy`): the picture as a ball, spherized as `render_disc` does, its rim tapering (by the look's vignette) into the device's own colour instead of to black, and that colour glowing on past the edge as ferros's circles glow (`draw::glow_log`): full at the edge, down by the same step every octave of q = s² − BALL² (the squared distance past it), gone 1/GLOW_FRACTION of the radius out, which is the disc's edge. The glow's ends are soft (`positive_part`), not clipped, and it is held to nothing at the disc's edge by 1 − s¹⁶. No rim, no glass: what shine there is comes from the set's own slope (see `shade`).
/// The colour is the theme's hue at lightness 0.72, as saturated as the soft scheme allows.
/// The ball is opaque and the glow is light over the background (coverage = its brightness), so samples are averaged with their coverage (premultiplied, in linear light); pixels across the ball's edge take at least 2³ samples, since a sharp circle can fall between two jittered samples on one side.
#[allow(clippy::too_many_arguments)]
fn render_button<T: Copy + Send + From<u8>>(buf: &mut [T], w: usize, cx: f32, cy: f32, r: f32, p: &Params, look: &Look, pack: fn([f32; 3], f32) -> T) -> Vec<u64> {
    let bt = Button::new(p, look, r);
    // One sample at (dx, dy) pixels from the centre: its colour (display gamma) and its coverage.
    let sample = |dx: f32, dy: f32| -> ([f32; 3], f32) {
        match bt.at(dx, dy) {
            Spot::Plain(c, a) => (c, a),
            Spot::Ball(q) => (bt.ball::<f32>((q.0, q.1)), 1.),
        }
    };
    let e_out = r * BALL;
    // The fewest samples a pixel takes before it may stop (doubling passes).
    let floor = if let Aa::Doubling { min_log2, .. } = look.aa { 1usize << min_log2 } else { 0 };
    // The most samples a pixel can take under this look.
    let cap = match look.aa {
        Aa::Linear => MAX_SAMPLES,
        Aa::Doubling { max_log2, .. } => 1 << max_log2,
        Aa::Fixed(n) => n as usize,
        Aa::Stratified(k) => (k * k) as usize,
    };
    let hists = rows!(buf, w)
        .map(|(py, row)| {
            let mut hist = vec![0u64; cap + 1];
            for px in 0..w {
                let (dx, dy) = (px as f32 + 0.5 - cx, py as f32 + 0.5 - cy);
                let d = (dx * dx + dy * dy).sqrt();
                if d >= r + 1. {
                    row[px] = T::from(0);
                    continue;
                }
                // Across the ball's edge: at least 2³ samples.
                let least = if (d - e_out).abs() < 1. { 1 << 3 } else { 2 };
                // Linear-light sums, premultiplied by coverage, and the coverage's sum; for doubling passes, the same sums as they stood before the current pass, and where it ends.
                let mut sum = [0f32; 3];
                let mut cover = 0f32;
                let mut m = 0usize;
                let (mut before, mut before_cover, mut pass_end) = ([0f32; 3], 0f32, 1usize);
                loop {
                    let (jx, jy) = jitter::<f32>(px as u32, py as u32, m as u32);
                    // Stratified: the m-th sample in cell (m mod k, m div k) of the k × k grid.
                    let (jx, jy) = if let Aa::Stratified(k) = look.aa { let (kf, mu) = (k as f32, m as u32); (((mu % k) as f32 + jx) / kf, ((mu / k) as f32 + jy) / kf) } else { (jx, jy) };
                    let (s, a) = sample(px as f32 + jx - cx, py as f32 + jy - cy);
                    // Linear: the newest sample against the mean of the ones before it, premultiplied, in 8-bit display levels (coverage counted as a fourth channel).
                    let spread = if look.aa == Aa::Linear && m > 0 {
                        let ma = cover / m as f32;
                        let mean = sum.map(|c| (c / m as f32).sqrt());
                        let now = s.map(|c| c * a.sqrt());
                        (0..3).map(|i| (now[i] - mean[i]).abs() * 255.).fold((a - ma).abs() * 255., f32::max)
                    } else {
                        f32::MAX
                    };
                    for i in 0..3 {
                        sum[i] += s[i] * s[i] * a;
                    }
                    cover += a;
                    m += 1;
                    let done = match look.aa {
                        Aa::Linear => m >= cap || (m >= least && spread <= m as f32),
                        Aa::Fixed(_) | Aa::Stratified(_) => m >= cap,
                        Aa::Doubling { threshold, .. } => {
                            if m < pass_end {
                                false
                            } else {
                                // A pass has just ended: its mean against the mean of all before it (the first sample alone has nothing to compare).
                                let old = pass_end / 2;
                                let agree = old > 0 && {
                                    let (n_new, n_old) = ((m - old) as f32, old as f32);
                                    let level = |s: f32, n: f32| (s / n).sqrt() * 255.;
                                    let alpha = ((cover - before_cover) / n_new - before_cover / n_old).abs() * 255.;
                                    (0..3).map(|i| (level(sum[i] - before[i], n_new) - level(before[i], n_old)).abs()).fold(alpha, f32::max) <= threshold
                                };
                                before = sum;
                                before_cover = cover;
                                pass_end *= 2;
                                m >= cap || (m >= least.max(floor) && agree)
                            }
                        }
                    };
                    if done {
                        break;
                    }
                }
                hist[m] += 1;
                let rgb = if cover > 0. { sum.map(|c| (c / cover).sqrt()) } else { [0.; 3] };
                row[px] = pack(rgb, cover / m as f32);
            }
            hist
        })
        ;
    add_rows!(hists, vec![0u64; cap + 1])
}

/// The button's geometry and colours, worked out once a render: what `render_button` and `render_button_pack16` both sample.
struct Button<'a> {
    v: View,
    look: &'a Look,
    r: f32,
    r_pic: f32,
    rad: f32,
    aura: [f32; 3],
    b2: f32,
    // Where the glow ends (the disc's edge) in q, and how many octaves of q it fades over.
    q_end: f32,
    octaves: f32,
}

/// Where a button sample falls: somewhere needing no orbit (outside, the glow, the rim), as its colour (display gamma) and coverage; or on the ball, as its disc point.
enum Spot {
    Plain([f32; 3], f32),
    Ball((f32, f32)),
}

impl<'a> Button<'a> {
    fn new(p: &Params, look: &'a Look, r: f32) -> Self {
        let v = mirrored(p.view(), look);
        let aura = soft(&v.theme, 0.72, 0.15, 0., (0., 0.));
        let b2 = BALL * BALL;
        Button { v, look, r, r_pic: r * BALL, rad: p.radius as f32, aura, b2, q_end: 1. - b2, octaves: (1 << GLOW_OCTAVES_LOG2) as f32 }
    }

    /// The sample at (dx, dy) pixels from the centre.
    #[inline]
    fn at(&self, dx: f32, dy: f32) -> Spot {
        let (sx, sy) = (dx / self.r, dy / self.r);
        let s2 = sx * sx + sy * sy;
        if s2 >= 1. {
            return Spot::Plain([0.; 3], 0.);
        }
        // Where the sample falls against the ball, as one ratio (|p|² in the ball's units), so the glow and the ball split on the same number.
        // WHY: the edge itself must belong to neither side's singularity. Tested apart (s2 ≥ b2 for the glow, then (sx/BALL)² + (sy/BALL)² for the ball), a sample exactly on the edge took log₂(0) = −∞ in the glow (its soft clamp then gave ∞ − ∞) and one a rounding inside it took 1/√(1 − q2) with q2 rounded to 1; either NaN poisoned its pixel's whole sum (measured: about one pixel in 2¹⁰ on the rim at 2¹⁰ samples, 2026-10-29).
        let q2 = s2 / self.b2;
        if q2 > 1. {
            // q2 > 1 means s2 > b2 exactly, so the log is finite. u: 0 at q_end/2⁴ (full light holds inside it), 1 at q_end; the light 1 − u between, softly 1 before and 0 after.
            let u = 1. + (s2 - self.b2).flog2() / self.octaves - self.q_end.flog2() / self.octaves;
            let light = (positive_part(1. - u) - positive_part(-u)) * (1. - s2.powi(1 << 3));
            return Spot::Plain(self.aura, light);
        }
        // On the rim itself the warp is infinite and the taper is 0: only the device's colour shows.
        if q2 == 1. {
            return Spot::Plain(self.aura, 1.);
        }
        Spot::Ball((sx / BALL, sy / BALL))
    }

    /// `at` then `ball` for one sample of any lane type at once, every case worked out and the right one picked by selects where `at` branches (a GPU invocation is one sample: tapuwae::gpu). The same arithmetic in the same order as `at` and `ball`; `sample_is_at_then_ball` holds it to them on the CPU.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    fn sample<L: Lane>(&self, dx: L, dy: L) -> ([L; 3], L) {
        let (zero, one) = (L::splat(0.), L::splat(1.));
        let (sx, sy) = (dx / self.r, dy / self.r);
        let s2 = sx * sx + sy * sy;
        let q2 = s2 / self.b2;
        let u = one + (s2 - self.b2).flog2() / self.octaves - self.q_end.flog2() / self.octaves;
        let light = (positive_part(one - u) - positive_part(-u)) * (one - s2.powi(1 << 3));
        let ball = self.ball((sx / BALL, sy / BALL));
        let aura = self.aura.map(L::splat);
        let (out, glow) = (s2.ge(one), q2.gt(one));
        let rim = q2.ge(one) & !glow;
        let pick3 = |m: L::M, a: [L; 3], b: [L; 3]| [0, 1, 2].map(|i| L::select(m, a[i], b[i]));
        let c = pick3(out, [zero; 3], pick3(glow | rim, aura, ball));
        let a = L::select(out, zero, L::select(glow, light, one));
        (c, a)
    }

    /// The ball's colour (display gamma) at disc point q (|q| < 1), one sample or four (`Lane`): spherized, shaded, tapering into the device's colour at the rim by the look's vignette.
    #[inline]
    fn ball<L: Lane>(&self, q: (L, L)) -> [L; 3] {
        let (v, one) = (&self.v, L::splat(1.));
        let q2 = q.0 * q.0 + q.1 * q.1;
        // The rounded root, as `ball` (the fresh mark's) takes it: the plane point starts a chaotic orbit, where an ulp moves the whole escape.
        let g = L::splat(self.rad) / (one - q2).sqrt_rounded();
        let (a, b) = (q.0 * g, q.1 * g);
        let (x, y) = (a * v.rot.0 + v.centre.0 - b * v.rot.1, a * v.rot.1 + v.centre.1 + b * v.rot.0);
        let k = L::splat(self.rad) / ((one - q2) * self.r_pic);
        let taper = (one - q2.powi(self.look.vignette / 2)).sqrt();
        let c = shade(x, y, v, k, self.look, (q.0, q.1, (one - q2).sqrt()), L::splat(self.r_pic * (1. / (1 << 7) as f32)), (one, L::splat(0.))).0;
        [0, 1, 2].map(|i| (c[i] - self.aura[i]) * taper + self.aura[i])
    }
}

/// The button (`render_button`'s picture) into ferros's 16-bit surface pixels (`pack16`), fast enough to follow typing: the ball's samples go four to a lane call, as `render_fresh` shades its components, where `render_button` takes them one at a time; the glow's and the rim's need no orbit and go one by one.
/// `k` = 1 is the quick pass, one sample at each pixel's centre, the ball's pixels gathered four to a call; k > 1 is a k × k stratified grid a pixel (k up to 2³), each pixel's ball samples gathered four to a call, averaged in linear light with coverage as `render_button` averages them.
/// `buf` is the whole surface, `w` wide; only the disc's square is written, and of it only this call's share of the rows, `rows` = (first, step): every step-th row from the square's first + first, so `step` calls on as many cores, one for each first in 0..step, draw the whole disc between them, each row by one only (interleaved rather than in blocks: the ball's middle rows cost more than its edge's, and interleaving gives every core its share of both). `stop` is asked before every row: true leaves the pass where it is and returns false (a newer handle is waiting); a finished pass returns true.
#[allow(clippy::too_many_arguments)]
pub fn render_button_pack16(buf: &mut [u64], w: usize, cx: f32, cy: f32, r: f32, p: &Params, look: &Look, k: u32, rows: (usize, usize), stop: &dyn Fn() -> bool) -> bool {
    let bt = Button::new(p, look, r);
    let shade4 = |qs: &[(f32, f32)]| -> [[f32; 3]; 4] {
        // A short call fills its spare lanes with its first point (the same orbit, so it never runs longer) and drops their colours.
        let mut at4 = [qs[0]; 4];
        at4[..qs.len()].copy_from_slice(qs);
        let c = bt.ball((F4::new(at4.map(|q| q.0)), F4::new(at4.map(|q| q.1)))).map(F4::to_array);
        [0, 1, 2, 3].map(|n| [c[0][n], c[1][n], c[2][n]])
    };
    let (x0, x1) = ((cx - r - 1.) as usize, (cx + r + 2.) as usize);
    let (y0, y1) = ((cy - r - 1.) as usize, (cy + r + 2.) as usize);
    let (kf, kk2) = (k as f32, (k * k) as usize);
    // The quick pass's ball pixels waiting for a lane call: (pixel, disc point).
    let mut pend = [(0usize, (0f32, 0f32)); 4];
    let mut np = 0;
    let flush = |pend: &[(usize, (f32, f32))], buf: &mut [u64]| {
        if pend.is_empty() {
            return;
        }
        let mut qs = [pend[0].1; 4];
        for (j, &(_, q)) in pend.iter().enumerate() {
            qs[j] = q;
        }
        let cols = shade4(&qs[..pend.len()]);
        for (j, &(i, _)) in pend.iter().enumerate() {
            buf[i] = pack16(cols[j], 1.);
        }
    };
    for py in (y0 + rows.0..y1).step_by(rows.1) {
        if stop() {
            return false;
        }
        for px in x0..x1 {
            let i = py * w + px;
            let (dx, dy) = (px as f32 + 0.5 - cx, py as f32 + 0.5 - cy);
            if dx * dx + dy * dy >= (r + 1.) * (r + 1.) {
                buf[i] = 0;
                continue;
            }
            if k == 1 {
                match bt.at(dx, dy) {
                    Spot::Plain(c, a) => buf[i] = pack16(c, a),
                    Spot::Ball(q) => {
                        pend[np] = (i, q);
                        np += 1;
                        if np == 4 {
                            flush(&pend, buf);
                            np = 0;
                        }
                    }
                }
                continue;
            }
            // The m-th sample in cell (m mod k, m div k) of the k × k grid, jittered within it as `render_button`'s stratified samples are; in sample order so they add up as they always did.
            let mut cols = [([0f32; 3], 0f32); 1 << 6];
            let mut balls = [(0usize, (0f32, 0f32)); 1 << 6];
            let mut nb = 0;
            for m in 0..kk2 {
                let (jx, jy) = jitter::<f32>(px as u32, py as u32, m as u32);
                let mu = m as u32;
                let (sx, sy) = (((mu % k) as f32 + jx) / kf, ((mu / k) as f32 + jy) / kf);
                match bt.at(px as f32 + sx - cx, py as f32 + sy - cy) {
                    Spot::Plain(c, a) => cols[m] = (c, a),
                    Spot::Ball(q) => {
                        balls[nb] = (m, q);
                        nb += 1;
                    }
                }
            }
            for chunk in balls[..nb].chunks(4) {
                let mut qs = [chunk[0].1; 4];
                for (j, &(_, q)) in chunk.iter().enumerate() {
                    qs[j] = q;
                }
                let c = shade4(&qs[..chunk.len()]);
                for (j, &(m, _)) in chunk.iter().enumerate() {
                    cols[m] = (c[j], 1.);
                }
            }
            let mut sum = [0f32; 3];
            let mut cover = 0f32;
            for &(s, a) in &cols[..kk2] {
                for i in 0..3 {
                    sum[i] += s[i] * s[i] * a;
                }
                cover += a;
            }
            let rgb = if cover > 0. { sum.map(|c| (c / cover).sqrt()) } else { [0.; 3] };
            buf[i] = pack16(rgb, cover / kk2 as f32);
        }
    }
    flush(&pend[..np], buf);
    true
}

/// The view as the look shows it: mirrored (attest) is the conjugate picture, J(c̄) about the eye's conjugate turned the other way, which is the plain one flipped top to bottom with its whorl turning the other way; the lamps stay where they are.
fn mirrored(mut v: View, look: &Look) -> View {
    if look.mirror.of(v.attest.mirror as u8) == 1 {
        v.c.1 = -v.c.1;
        v.centre.1 = -v.centre.1;
        v.rot.1 = -v.rot.1;
    }
    v
}

/// One sample of the fresh mark's map, what its point is in the parameter plane (never the text), in 16-bit words, so a new handle redraws without iterating the set: a component's point as [x, y, ρ, θ] with the ball's disc point (x, y) in Q15 (|p| < 1, 2⁻¹⁵ resolution), ρ = log₂ of the component's radius in pixels, Q8 (0.27% steps), and θ = arg λ′, the component's turn against the glass, as a 16-bit binary angle (a full turn is 2¹⁶, so it wraps as an angle does); the set's glow outside as [light Q15, 0, OUTSIDE, 0]; the device's colour (a rim, or no cycle found) as [0, 0, RIM, 0].
pub type FreshCell = [i16; 4];
const OUTSIDE: i16 = i16::MIN;
const RIM: i16 = i16::MIN + 1;
/// A fine cell not worked out yet: the full pass sets them, the first fine pass to reach one works it out.
const UNSET: i16 = i16::MIN + 2;
/// Where the fresh mark's glow is cut, as log₂ of the smoothed escape count: 27/8, whose contour lies 1/GLOW_FRACTION of the disc's radius from the set (measured over a 900 px disc, 2026-10-29: the contour's distance from the set is 0.98 of that at the median, 0.54 to 1.34 from the tenth to the ninetieth percentile; at 3.25 the median is 1.55, at 3.5 it is 0.60).
const FRESH_GLOW_FLOOR_LOG2: f32 = 27. / 8.;
/// How much smaller than the old fit the fresh mark's set is drawn, so the cutoff's contour stays inside the disc: 1 + 2⁻⁵ (the contour reached 1.026 of the radius at the old fit, 2026-10-29; now about 0.995).
const FRESH_SHRINK: f32 = 1. + 1. / (1 << 5) as f32;

/// The fresh mark (attest, a device no identity has attested on yet): the Mandelbrot set itself, antenna up, filling a disc of radius `r` pixels centred at (`cx`, `cy`), in the device's colour, with the device's attest ball inside every hyperbolic component; everything from `salt` (the device's own, from its ira), and the ball also from `text`, the textbox, as the attest ball follows it (each character nudging it, `Params::new`).
/// Outside is black, with a glow from the binary log of the smoothed escape count (owner, 2026-10-29, in place of the distance estimate): ν = n + 1 − log₂(ln|z|² / ln B²), as the avatars smooth theirs, and its light rises linearly in log₂ ν from the cutoff FRESH_GLOW_FLOOR_LOG2 to full at the search's own end (2⁹ + 2⁶ steps), black below the cutoff (a straight clip for now; a curve down to black may come). The cutoff's contour lies about 1/GLOW_FRACTION of `r` out from the set, as ferros's circles glow, and the set is drawn a little smaller to keep it inside the disc. It never depends on the text.
/// Inside, a component is a disc to its multiplier λ (the attracting cycle's (fᵖ)′, a conformal map of the component onto the unit disc, 0 at its centre and of size 1 on its rim): the main cardioid and the period-2 disc have it in closed form (1 − √(1 − 4c) and 4(c + 1)); every other point iterates 2⁹ steps to settle, then finds its cycle (the first return within 2⁻²⁰) and multiplies 2z around it.
/// The disc is the attest ball's disc, point for point: the same view and `shade`, in `look` (the device passes `Look::fresh()`: the attest ball's style, material, engraving, mirror and electric flame, tapering into the device's colour at the rim by √(1 − |p|²) rather than the button's twelfth power); that colour is the set's line outside, so every component blends into the outline. The ball's scale in pixels is the component's: its radius is 1/|dλ/dpixel| (in closed form for the cardioid and the period-2 disc, |λ′| = 2/|√(1 − 4c)| and 4; elsewhere λ again half a pixel along and the difference), and its lines are 2⁻⁷ of that, as the ball's are of its own.
/// Where no cycle is found within 2⁶ steps (right at a rim, converging slowly, or a period past 2⁶) the device's colour stands, as the ball's rim does.
/// `inside` is a bitmask of the pixels (one bit per pixel of `buf`, 64 a word, row after row) whose centre falls in a component, and two maps of them, independent: `coarse`, one cell a pixel (its centre), worked out by the full pass; `fine`, k² cells a pixel, set to UNSET by the full pass and worked out by the first fine pass to reach each (so a fine pass stopped part way keeps what it did). With `full` every pixel renders, the mask and the coarse map are written and the fine map reset; without, only the masked pixels render, from the maps, so a new `text` costs the balls' shading alone and leaves the outline as it was. A map too short holds the first pixels' cells; the rest are worked out again each time.
/// Sampling: one sample at a pixel's centre outside the components; a `k` × `k` stratified grid per pixel that touches one, averaged in linear light with coverage (the glow is light over the background, coverage its brightness), the grid's cells kept in the map.
/// The pixels are ferros's 16-bit surface pixels (`pack16`): the mark goes to a 16-bit pipeline, so it keeps 14 bits a channel through to the display's dither (owner, 2026-10-29), not a fluor pixel's 8.
/// Two passes for latency (owner, 2026-10-29): a coarse one (`fine_pass` false) draws each component pixel from its centre cell, a sixteenth of a 4 × 4 fine pass's work, boot included, four pixels to a lane call, to be on the glass at once; a fine one draws all k² cells to clear it up a moment later. `stop` is asked before every row: true leaves the pass where it is and returns false (a newer handle is waiting); a finished pass returns true.
pub fn render_fresh(buf: &mut [u64], w: usize, cx: f32, cy: f32, r: f32, salt: &[u8; 32], text: &str, look: &Look, k: u32, inside: &mut [u64], coarse: &mut [FreshCell], fine: &mut [FreshCell], full: bool, fine_pass: bool, stop: &dyn Fn() -> bool) -> bool {
    let th = Theme::from_bytes(&draw(salt, 1, 0, &[]));
    let aura = soft(&th, 0.72, 0.15, 0., (0., 0.));
    let params = Params::new(salt, text);
    let v = mirrored(params.view(), look);
    let rad = params.radius as f32;
    // The set from Re −2 to 0.4713 and Im ±1.1225, centred on Re −0.764: half its length plus the glow's reach fills the disc, a smidge smaller (FRESH_SHRINK) so the glow's cutoff fits inside.
    let centre = -0.764f32;
    let scale = 1.2357 * (1. + 1. / GLOW_FRACTION) * FRESH_SHRINK / r;
    let q15 = (1u32 << 15) as f32;
    let settle = 1u32 << 9;
    // The glow at log₂ ν = `g` (the light, coverage over black): linear in g from the cutoff to the search's end, the last escape there is (ν ≤ 2⁹ + 2⁶), so full light is reached only beside the set; black below the cutoff.
    // ν > 1 always (no point escapes before its second step: |c| < 2³¹ here), so g > 0 and no log is of 0.
    let top = ((settle + (1 << 6)) as f32).flog2();
    let glow = |g: f32| -> f32 { positive_part(g - FRESH_GLOW_FLOOR_LOG2) / (top - FRESH_GLOW_FLOOR_LOG2) };
    // A component's cell from λ and its radius in pixels: λ as the ball's disc point (Im λ, Re λ), so in the main cardioid, where λ ≈ 2c near its centre, the ball stands as the screen does (right is +Im, down is +Re).
    // WHY the bound on |p|, as a length: λ within a rounding of a rim can come out at or past 1, outside the ball, where its √(1 − |p|²) is NaN (a white speck, about 20 to a 600 px mark when each coordinate was held on its own, 2026-10-29, since the diagonals still passed 1); scaled back to |p| = 1 − 2⁻¹⁵ it is the rim's colour either way, |p|² stays below 1, and neither i16 can reach ±2¹⁵.
    // `ang` (turns) is arg λ′, λ′ = dλ/dc: how far the component's ball stands turned on the glass. Screen to c swaps the axes, c to λ is holomorphic and λ to the disc point swaps them back, each swap i·conj, so screen to disc point is multiplication by conj(λ′)·scale: the picture keeps that turn (owner, 2026-10-29: the set inside a component stands as λ puts it) and only the lamps are turned to match (`ball`), so they shine from the top left of the screen in every component. The cardioid and the period-2 disc have it in closed form (λ′ = 2/√(1 − 4c), and 4); every other component takes it from the step it measures its size by.
    let comp = |lam: (f32, f32), r_pic: f32, ang: f32| -> FreshCell {
        let top = 1. - 1. / q15;
        let l2 = lam.0 * lam.0 + lam.1 * lam.1;
        let s = if l2 > top * top { top / l2.sqrt() } else { 1. };
        let (qx, qy) = (lam.1 * s * q15, lam.0 * s * q15);
        // WHY the floor on ρ: at the cardioid's cusp (c = ¼ exactly) the radius is 0 and log₂ 0 = −∞, which as an i16 would read as OUTSIDE; one above UNSET (the last code) is a radius of 2⁻¹²⁸, all rim.
        // The angle in 16-bit turns, wrapped (an i32 cut to its low 16 bits).
        [qx as i16, qy as i16, (r_pic.flog2() * (1 << 8) as f32).max(UNSET as f32 + 1.) as i16, (ang * (1u32 << 16) as f32) as i32 as i16]
    };
    // A point of the parameter plane: escaped (log₂ of its smoothed escape count), inside a component found (λ), or neither within the search.
    enum Pt {
        Out(f32),
        In((f32, f32)),
        Slow,
    }
    let probe = |c: (f32, f32)| -> Pt {
        let mut z = (0f32, 0f32);
        let (mut zs, mut lam) = ((0f32, 0f32), (1f32, 0f32));
        for n in 0..settle + (1 << 6) {
            let r2 = z.0 * z.0 + z.1 * z.1;
            if r2 > BAIL_SQ_F32 {
                return Pt::Out((n as f32 + 1. - (r2.fln() / BAIL_SQ_F32.fln()).flog2()).flog2());
            }
            if n == settle {
                zs = z;
            }
            if n >= settle {
                lam = (2. * (lam.0 * z.0 - lam.1 * z.1), 2. * (lam.0 * z.1 + lam.1 * z.0));
            }
            z = (z.0 * z.0 - z.1 * z.1 + c.0, 2. * z.0 * z.1 + c.1);
            if n >= settle {
                let (ex, ey) = (z.0 - zs.0, z.1 - zs.1);
                if ex * ex + ey * ey < 1. / (1u32 << 20) as f32 {
                    return Pt::In(lam);
                }
            }
        }
        Pt::Slow
    };
    // What a sample at (dx, dy) pixels from the centre is, as a cell. Up the screen is toward Re −2 (the antenna), right is +Im.
    let cell = |dx: f32, dy: f32| -> FreshCell {
        let c = (centre + dy * scale, dx * scale);
        // The main cardioid and the period-2 disc, in closed form.
        let (xq, y2) = (c.0 - 0.25, c.1 * c.1);
        let q = xq * xq + y2;
        if q * (q + xq) < 0.25 * y2 {
            // λ = 1 − √(1 − 4c): the principal square root of (1 − 4c), by halves; |λ′| = 2/|√(1 − 4c)|.
            let (ax, ay) = (1. - 4. * c.0, -4. * c.1);
            let m = (ax * ax + ay * ay).sqrt();
            let (sx, sy) = (((m + ax) * 0.5).sqrt(), ((m - ax) * 0.5).sqrt());
            let sy = if ay < 0. { -sy } else { sy };
            return comp((1. - sx, -sy), m.sqrt() / (2. * scale), -sy.fatan2(sx) * (1. / TAU as f32));
        }
        if (c.0 + 1.) * (c.0 + 1.) + y2 < 1. / 16. {
            return comp((4. * (c.0 + 1.), 4. * c.1), 1. / (4. * scale), 0.);
        }
        match probe(c) {
            Pt::Out(g) => [(glow(g) * (q15 - 1.)) as i16, 0, OUTSIDE, 0],
            Pt::In(lam) => match probe((c.0 + scale * 0.5, c.1)) {
                // λ half a pixel along +Re c: |dλ/dpixel| = 2·|λ₂ − λ|, and λ₂ − λ points along λ′ (the step in c is real).
                Pt::In(l2) => {
                    let (ex, ey) = (l2.0 - lam.0, l2.1 - lam.1);
                    let e = (ex * ex + ey * ey).sqrt();
                    comp(lam, 1. / (2. * e), ey.fatan2(ex) * (1. / TAU as f32))
                }
                _ => [0, 0, RIM, 0],
            },
            Pt::Slow => [0, 0, RIM, 0],
        }
    };
    // The colour (display gamma) and coverage of a cell that is not a component's: the glow outside, or the device's colour on a rim. A component's is the ball (`ball`), four samples at a time.
    let plain = |cl: FreshCell| -> ([f32; 3], f32) {
        if cl[2] == OUTSIDE { (aura, cl[0] as f32 / q15) } else { (aura, 1.) }
    };
    let (x0, x1) = ((cx - r - 1.) as usize, (cx + r + 2.) as usize);
    let (y0, y1) = ((cy - r - 1.) as usize, (cy + r + 2.) as usize);
    let kf = k as f32;
    let kk2 = (k * k) as usize;
    // Up to four components' cells shaded in one lane call; a short call fills its spare lanes with its first cell (the same orbit, so it never runs longer) and drops their colours.
    let shade4 = |cs: &[FreshCell]| -> [[f32; 3]; 4] {
        let mut at4 = [cs[0]; 4];
        at4[..cs.len()].copy_from_slice(cs);
        let lane = |j: usize| F4::new(at4.map(|c| c[j] as f32));
        let c = ball((lane(0) * (1. / q15), lane(1) * (1. / q15)), lane(2), lane(3) * (1. / (1u32 << 16) as f32), &v, rad, look, aura).map(F4::to_array);
        [0, 1, 2, 3].map(|n| [c[0][n], c[1][n], c[2][n]])
    };
    // A coarse pass's component pixels waiting for a lane call: (pixel, cell).
    let mut pend = [(0usize, [0i16; 4]); 4];
    let mut np = 0;
    let flush = |pend: &[(usize, FreshCell)], buf: &mut [u64]| {
        if pend.is_empty() {
            return;
        }
        let mut cs = [pend[0].1; 4];
        for (j, &(_, c)) in pend.iter().enumerate() {
            cs[j] = c;
        }
        let cols = shade4(&cs[..pend.len()]);
        for (j, &(i, _)) in pend.iter().enumerate() {
            buf[i] = pack16(cols[j], 1.);
        }
    };
    // The next entries of the two maps, across the masked pixels in order: one coarse cell a pixel, k² fine cells a pixel.
    let (mut at_c, mut at_f) = (0usize, 0usize);
    for py in y0..y1 {
        if stop() {
            return false;
        }
        for px in x0..x1 {
            let i = py * w + px;
            // The pixel's centre cell: worked out by the full pass (which keeps it, and sets the pixel's fine cells to be worked out by the first fine pass that reaches them), read back by every other.
            // Only the components are anti-aliased (owner, 2026-10-29): the glow outside comes from the smoothed escape count, smooth in pixels already, so a pixel whose centre falls outside takes that one sample and keeps no map entries. A component's rim and the line outside it are the same colour, so where a pixel's centre misses a rim it covers, nothing shows.
            let centre_cell = if full {
                let cc = cell(px as f32 + 0.5 - cx, py as f32 + 0.5 - cy);
                if cc[2] == OUTSIDE {
                    inside[i >> 6] &= !(1u64 << (i & 63));
                    let (s, a) = plain(cc);
                    buf[i] = pack16(s, a);
                    continue;
                }
                inside[i >> 6] |= 1u64 << (i & 63);
                if at_c < coarse.len() {
                    coarse[at_c] = cc;
                }
                for m in 0..kk2 {
                    if at_f + m < fine.len() {
                        fine[at_f + m] = [0, 0, UNSET, 0];
                    }
                }
                cc
            } else {
                if inside[i >> 6] >> (i & 63) & 1 == 0 {
                    continue;
                }
                if at_c < coarse.len() { coarse[at_c] } else { cell(px as f32 + 0.5 - cx, py as f32 + 0.5 - cy) }
            };
            let f0 = at_f;
            at_c += 1;
            at_f += kk2;
            // A coarse pass: the centre cell alone, components gathered four pixels to a lane call.
            if !fine_pass {
                if centre_cell[2] == OUTSIDE || centre_cell[2] == RIM {
                    let (s, a) = plain(centre_cell);
                    buf[i] = pack16(s, a);
                } else {
                    pend[np] = (i, centre_cell);
                    np += 1;
                    if np == 4 {
                        flush(&pend, buf);
                        np = 0;
                    }
                }
                continue;
            }
            // A fine pass: the k × k cells, each worked out the first time a fine pass reaches it and kept (a pass stopped part way keeps what it did).
            // k up to 2³: 2⁶ samples a pixel.
            let mut cells = [[0i16; 4]; 1 << 6];
            for m in 0..kk2 {
                let fresh = || {
                    let (jx, jy) = jitter::<f32>(px as u32, py as u32, m as u32);
                    let (sx, sy) = (((m as u32 % k) as f32 + jx) / kf, ((m as u32 / k) as f32 + jy) / kf);
                    cell(px as f32 + sx - cx, py as f32 + sy - cy)
                };
                cells[m] = if f0 + m < fine.len() {
                    if fine[f0 + m][2] == UNSET {
                        fine[f0 + m] = fresh();
                    }
                    fine[f0 + m]
                } else {
                    fresh()
                };
            }
            // Every cell, in sample order so they add up in the order they always did; the plain ones one by one, the components' gathered and shaded four at a time.
            let mut cols = [([0f32; 3], 0f32); 1 << 6];
            let mut comps = [0usize; 1 << 6];
            let mut n_comps = 0;
            for m in 0..kk2 {
                if cells[m][2] == OUTSIDE || cells[m][2] == RIM {
                    cols[m] = plain(cells[m]);
                } else {
                    comps[n_comps] = m;
                    n_comps += 1;
                }
            }
            for chunk in comps[..n_comps].chunks(4) {
                let mut cs = [cells[chunk[0]]; 4];
                for (j, &m) in chunk.iter().enumerate() {
                    cs[j] = cells[m];
                }
                let c = shade4(&cs[..chunk.len()]);
                for (j, &m) in chunk.iter().enumerate() {
                    cols[m] = (c[j], 1.);
                }
            }
            let mut sum = [0f32; 3];
            let mut cover = 0f32;
            for m in 0..kk2 {
                let (s, a) = cols[m];
                for i in 0..3 {
                    sum[i] += s[i] * s[i] * a;
                }
                cover += a;
            }
            let rgb = if cover > 0. { sum.map(|c| (c / cover).sqrt()) } else { [0.; 3] };
            buf[i] = pack16(rgb, cover / kk2 as f32);
        }
    }
    flush(&pend[..np], buf);
    true
}

/// The fresh mark's ball in a component (`render_fresh`): the attest ball's colour (display gamma) at disc point p, at the component's scale (`rho`, log₂ of its radius in pixels, Q8), its lamps turned by the component's `ang` so they shine from the top left of the glass, tapering into `aura` at the rim by the look's vignette; one sample or four (`Lane`).
#[inline]
fn ball<L: Lane>(p: (L, L), rho: L, ang: L, v: &View, rad: f32, look: &Look, aura: [f32; 3]) -> [L; 3] {
    let one = L::splat(1.);
    let r_pic = (rho * (1. / (1 << 8) as f32)).fexp2();
    let q2 = p.0 * p.0 + p.1 * p.1;
    // WHY the rounded root, named: the sample's plane point starts an orbit that, near the set, magnifies an ulp of it into a different escape (measured: one sample in 2¹² moved by up to 42 levels with a root an ulp off here, 2026-10-29); every other root's ulp only moves a colour by as much. On the CPU every root is the rounded one since 2026-11-17; the GPU's plain `sqrt` is its unit's.
    let g = L::splat(rad) / (one - q2).sqrt_rounded();
    let (a, b) = (p.0 * g, p.1 * g);
    let (x, y) = (a * v.rot.0 + v.centre.0 - b * v.rot.1, a * v.rot.1 + v.centre.1 + b * v.rot.0);
    let kk = L::splat(rad) / (r_pic * (one - q2));
    let taper = (one - q2.powi(look.vignette / 2)).sqrt();
    // The glass to the picture: the component turns the picture by arg λ′ (`ang`, turns) on the glass, so a direction on the glass is e^(−i·arg λ′) of one in the picture; the lamps, placed on the glass, come in through it.
    let frame = (fm::sin_turns(ang + 0.25), -fm::sin_turns(ang));
    let c = shade(x, y, v, kk, look, (p.0, p.1, (one - q2).sqrt()), r_pic * (1. / (1 << 7) as f32), frame).0;
    [0, 1, 2].map(|i| (c[i] - aura[i]) * taper + aura[i])
}

/// Where this picture came from in the Mandelbrot set: the Julia set's c.
pub fn locus(p: &Params) -> (f64, f64) {
    p.c
}

/// The whole-set locator: the Mandelbrot set from Re −2.25 to 0.75 and Im −1.3 to 2.1 (high enough to show where the descent starts), fitted to the pane on both axes.
pub fn render_whole(buf: &mut [u32], w: usize, h: usize, p: &Params) {
    let (ext_w, ext_h) = (3., 3.4);
    // The larger of the two scales is the one at which both extents fit the pane; this picks a fit, it does not clamp anything.
    let k = (ext_w / w as f64).max(ext_h / h as f64);
    render_locator(buf, w, h, p, (-0.75, 0.4), k);
}

/// The near locator: a 2⁵× zoom around the picture's c, 2⁻⁴ across the pane's span.
pub fn render_near(buf: &mut [u32], w: usize, h: usize, p: &Params) {
    let span = 2. * (w * h) as f64 / (w + h) as f64;
    render_locator(buf, w, h, p, locus(p), (1. / (1 << 5) as f64) / (span * 0.5));
}

/// A locator pane at `k` plane units per pixel about `centre`, imaginary axis up, in this device's colouring: every point the descent checked as a pixel in its own random colour, and a crosshair on c.
fn render_locator(buf: &mut [u32], w: usize, h: usize, p: &Params, centre: (f64, f64), k: f64) {
    let span = 2. * (w * h) as f64 / (w + h) as f64;
    let q = Params { kind: Kind::Plane, c: (0., 0.), centre, half: k * span * 0.5, rot: (1., 0.), ..*p };
    render(buf, w, h, &q);
    // Rows run downward and the imaginary axis runs up: flip.
    let (top, bottom) = buf.split_at_mut(w * (h / 2));
    for row in 0..h / 2 {
        let b = (h - h / 2 - 1 - row) * w;
        top[row * w..(row + 1) * w].swap_with_slice(&mut bottom[b..b + w]);
    }
    let at = locus(p);
    let to_px = |c: (f64, f64)| ((c.0 - centre.0) / k + w as f64 * 0.5 - 0.5, h as f64 * 0.5 - 0.5 - (c.1 - centre.1) / k);
    // WHY/PROOF: the points come from the plane and can lie off this pane or on its edge; a write outside it would land in the neighbouring pane's rows or past the buffer.
    let mut put = |x: f64, y: f64, colour: u32| {
        if x >= 0. && y >= 0. && (x as usize) < w && (y as usize) < h {
            buf[y as usize * w + x as usize] = colour;
        }
    };
    let (_, _, trail) = descend(at.0);
    for (i, &pt) in trail.iter().enumerate() {
        let hsh = blake3::hash(&(i as u32).to_le_bytes());
        let b = hsh.as_bytes();
        let (x, y) = to_px(pt);
        put(x, y, pack([b[0] | (1 << 6), b[1] | (1 << 6), b[2] | (1 << 6)].map(|c| c as f32 / 255.), 1.));
    }
    let (mx, my) = to_px(at);
    let white = pack([1.; 3], 1.);
    // Crosshair arms from 2² to 2⁴ pixels out, leaving the point itself clear.
    for i in (1 << 2)..(1 << 4) {
        let f = i as f64;
        put(mx + f, my, white);
        put(mx - f, my, white);
        put(mx, my + f, white);
        put(mx, my - f, white);
    }
}

#[cfg(test)]
mod tests {
    /// Where keys land on the real line, a tenth of the span a bucket: the placement's distribution as it stands (2026-11-01: a framing test threw away every pick on the needle). `cargo test --release -- --ignored --nocapture where_keys_land`
    #[test]
    #[ignore]
    fn where_keys_land() {
        let mut kept = [0u32; 10];
        for k in 0u32..1 << 8 {
            let salt = *blake3::hash(&k.to_le_bytes()).as_bytes();
            let p = Params::new(&salt, "");
            kept[(((p.c.0 + 2.) / (X_RIGHT + 2.)) * 10.) as usize] += 1;
        }
        for (b, k) in kept.iter().enumerate() {
            println!("{b}  from {:+.3}  {k}", -2. + (X_RIGHT + 2.) * b as f64 / 10.);
        }
    }

    use super::*;

    /// Every stand-in device draws a picture with structure, and a change in the text changes it.
    #[test]
    fn pictures_have_structure_and_follow_the_text() {
        let (w, h) = (1 << 7, 1 << 8);
        for device in 0u32..(1 << 3) {
            let salt = *blake3::hash(&device.to_le_bytes()).as_bytes();
            let mut a = vec![0u32; w * h];
            let mut b = vec![0u32; w * h];
            render(&mut a, w, h, &Params::new(&salt, "ab"));
            render(&mut b, w, h, &Params::new(&salt, "abc"));
            let mut seen: Vec<u32> = a.clone();
            seen.sort_unstable();
            seen.dedup();
            assert!(seen.len() > 1 << 6, "device {device}: only {} distinct pixels", seen.len());
            assert!(a != b, "device {device}: the text did not change the picture");
        }
    }

    /// Every colour the shading can ask for stays inside VSF RGB's gamut at every hue, no channel below 0 or above white (a hair of rounding allowed), and at exactly the photopic luminance its lightness asks for (l² after the shoulder), for lightness from 0.05 to past white at the most saturation and tint any layer gets, and beyond.
    #[test]
    fn soft_colours_stay_in_gamut() {
        let mut th = Theme::from_bytes(&[0; 32]);
        for i in 0..(1 << 8) {
            th.hue = i as f32 / (1 << 8) as f32 * TAU as f32;
            for l in [0.05f32, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1., 1.2] {
                for sat in [0f32, 0.07, 0.124, 0.2] {
                    let rgb = soft(&th, l, sat, 0., (0.04 * th.hue.cos(), 0.04 * th.hue.sin()));
                    assert!(rgb.iter().all(|x| x.is_finite() && *x >= 0. && *x <= 1. + 1. / (1 << 10) as f32), "hue {i}, L {l}, sat {sat}: {rgb:?}");
                    let ls = if l > 0.85 { ((l - 0.85) / 0.1).tanh() * 0.1 + 0.85 } else { l };
                    let y = vsf::colour::convert::vsf_rgb_to_photopic_f32(rgb[0] * rgb[0], rgb[1] * rgb[1], rgb[2] * rgb[2]);
                    assert!((y - ls * ls).abs() < 1. / (1 << 12) as f32, "hue {i}, L {l}, sat {sat}: luminance {y}, wanted {}", ls * ls);
                }
            }
        }
    }

    /// Photon's avatars never move: eight stand-in devices' 2⁶-pixel avatars hash to what they drew once the render took its own maths (fm, 2026-10-29: a step of one 8-bit level on a few pixels; the same on every platform from here), pinned again 2026-11-01 for even placement with no framing test, and again the same day for colour picked in VSF RGB and metals from their spectra (any change to the avatar path, including a new draw from the salt that shifts an old one, fails here).

    /// The attest button as ahau draws it (one sample and the 4 x 4 fine pass), hashed: the orbit's loop through `Lane::iterate` must leave it bit for bit (2026-11-05). Pinned again 2026-11-17 for the lanes' correctly rounded root (one Q14 step on 0.54% of the pixels; the lanes on core::arch alone left it bit for bit).
    #[test]
    fn attest_mark_holds_still() {
        let mut h = blake3::Hasher::new();
        for device in 0u32..(1 << 2) {
            let salt = *blake3::hash(&device.to_le_bytes()).as_bytes();
            let p = Params::new_placed(&salt, "handle", true);
            let r = 40usize;
            let side = 2 * r + 4;
            for k in [1u32, 4] {
                let mut buf = vec![0u64; side * side];
                render_button_pack16(&mut buf, side, side as f32 * 0.5, side as f32 * 0.5, r as f32, &p, &Look::attest(), k, (0, 1), &|| false);
                for w in &buf {
                    h.update(&w.to_le_bytes());
                }
            }
        }
        assert_eq!(h.finalize().to_hex().as_str(), "60c7d29d9de6eb532fce65480737c31dda154afa7e8f549aed336a3b6f13dc7d");
    }

    /// The GPU's per-sample form (`Button::sample`, selects) gives what `at` then `ball` give (branches), bit for bit, on the CPU's one lane: across the disc, its glow, its rim and outside.
    #[test]
    fn sample_is_at_then_ball() {
        let salt = *blake3::hash(b"sample").as_bytes();
        let p = Params::new_placed(&salt, "handle", true);
        let look = Look::attest();
        let r = 40f32;
        let bt = Button::new(&p, &look, r);
        let mut checked = 0;
        for iy in -44i32..44 {
            for ix in -44i32..44 {
                let (dx, dy) = (ix as f32 + 0.5, iy as f32 + 0.5);
                let (c, a) = match bt.at(dx, dy) {
                    Spot::Plain(c, a) => (c, a),
                    Spot::Ball(q) => (bt.ball(q), 1.),
                };
                let (sc, sa) = bt.sample(dx, dy);
                assert_eq!(a.to_bits(), sa.to_bits(), "coverage at ({dx}, {dy})");
                for i in 0..3 {
                    assert_eq!(c[i].to_bits(), sc[i].to_bits(), "channel {i} at ({dx}, {dy})");
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 88 * 88);
    }
    #[test]
    fn avatars_hold_still() {
        let mut h = blake3::Hasher::new();
        for device in 0u32..(1 << 3) {
            let salt = *blake3::hash(&device.to_le_bytes()).as_bytes();
            let d = 1usize << 6;
            let mut px = vec![0u32; d * d];
            let r = d as f32 * 0.5;
            render_disc(&mut px, d, r, r, r, &Params::new(&salt, ""), &Look::avatar());
            for p in &px {
                h.update(&p.to_le_bytes());
            }
        }
        assert_eq!(h.finalize().to_hex().as_str(), "099f3b7fa0b6bf03a52beeb66a6499b08f726c6590e4168219baee9d040a1894");
    }

    /// A spiral's eye really is periodic: f^p carries it back onto itself.
    #[test]
    fn a_spiral_eye_is_periodic() {
        let c = (-0.8, 0.2);
        let bits = *blake3::hash(b"eye").as_bytes();
        for p in 1..=PERIODS {
            let (eye, _, _) = cycle_point(c, &bits, p).expect("Newton closes a cycle from the repeated address");
            let mut z = eye;
            for _ in 0..p {
                let zz = cmul(z, z);
                z = (zz.0 + c.0, zz.1 + c.1);
            }
            assert!((z.0 - eye.0).abs() + (z.1 - eye.1).abs() < 1. / (1 << 16) as f64, "period {p}: f^p(eye) − eye = {:?}", (z.0 - eye.0, z.1 - eye.1));
        }
    }


    /// `pack_g2t16` is fluor's 16-bit pixel of the colour's own light: empty is 0, opaque black all ones, diffuse white (gamma 2 value 1) VSF's 16-bit white code tanh(1)·2¹⁶ = 49 911, and the arcs above white keep codes above it; darkness never passes α.
    #[test]
    fn pack_g2t16_is_fluors_16_bit_light() {
        let ch = |p: u64| [(p >> 32) & 0xFFFF, (p >> 16) & 0xFFFF, p & 0xFFFF];
        assert_eq!(pack_g2t16([0.5; 3], 0.), 0);
        assert_eq!(pack_g2t16([0.; 3], 1.), u64::MAX);
        assert_eq!(ch(pack_g2t16([1.; 3], 1.)), [65535 - 49911; 3]);
        assert!(ch(pack_g2t16([1. + ARC_HDR; 3], 1.))[0] < 65535 - 49911);
        for a in [0.25f32, 0.5, 0.75] {
            let p = pack_g2t16([0.3, 0.6, 0.9], a);
            assert!(ch(p).iter().all(|&d| d <= p >> 48));
        }
    }

    /// The 16-bit disc is the 8-bit one's picture: the same coverage at every pixel to within an 8-bit step (a sliver too thin for an 8-bit α can still show at 16), darkness within α.
    #[test]
    fn the_16_bit_disc_covers_the_8_bit_ones_pixels() {
        let salt = *blake3::hash(b"depth").as_bytes();
        let (d, p) = (1usize << 5, Params::new(&salt, ""));
        let r = d as f32 * 0.5;
        for look in [Look::avatar(), Look::attest()] {
            let (mut p8, mut p16) = (vec![0u32; d * d], vec![0u64; d * d]);
            render_disc(&mut p8, d, r, r, r, &p, &look);
            render_disc_g2t16(&mut p16, d, r, r, r, &p, &look);
            for (a, b) in p8.iter().zip(&p16) {
                assert!([32, 16, 0].iter().all(|&s| (b >> s) & 0xFFFF <= b >> 48));
                assert!(((a >> 24) as i64 - (b >> 56) as i64).abs() <= 1, "α {a:08x} against {b:016x}");
            }
        }
    }


}

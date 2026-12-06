//! Audit of the imaging engine (aerial.rs) for Tentzhen's maskless stepper:
//! DMD mirrors 0.54 µm apart on the wafer, 10x objective, NA 0.25, 400 nm,
//! near-incoherent illumination, threshold resist.
//!
//! Each test is named for the claim it checks. Tests print what they
//! measured (`cargo test --test audit_engine -- --nocapture`). A failing
//! test is a finding; its message carries the numbers.
//!
//! References here are independent of the engine's SOCS path:
//! - incoherent imaging: OTF (2/π)(acos x − x√(1−x²)) times the mask's own
//!   Fourier coefficients, computed here from the geometry;
//! - partially coherent imaging of a 1:1 grating under a uniform disk
//!   source: TCC(m, m') = area(D_σ(0) ∩ D_1(−m g) ∩ D_1(−m' g)) computed by
//!   quadrature here (g = λ/(p·NA));
//! - coherent two- and three-beam images with the exact defocus phase;
//! - a direct Abbe sum over the engine's own source points and pupil, with
//!   the pupil evaluated at every grid frequency.

use std::f64::consts::PI;

use highuvlith_core::aerial::{
    sample_source, AerialImageEngine, DefocusModel, ImagingSettings,
};
use highuvlith_core::mask::{Mask, MaskFeature, MaskType};
use highuvlith_core::math::fft2d::Fft2D;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::{IlluminationShape, LithographySource, VuvSource};
use highuvlith_core::types::{Complex64, GridConfig};
use ndarray::Array2;

// ---------------------------------------------------------------------------
// Stepper parameters
// ---------------------------------------------------------------------------

const WL: f64 = 400.0;
const NA: f64 = 0.25;
const MIRROR: f64 = 540.0;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// A source given directly by its pupil fill (σ units).
struct Fill {
    wl: f64,
    f: Box<dyn Fn(f64, f64) -> f64 + Send + Sync>,
}

impl LithographySource for Fill {
    fn wavelength_nm(&self) -> f64 {
        self.wl
    }
    fn bandwidth_pm(&self) -> f64 {
        0.0
    }
    fn intensity_at(&self, x: f64, y: f64) -> f64 {
        (self.f)(x, y)
    }
    fn spectral_weights(&self) -> Vec<(f64, f64)> {
        vec![(self.wl, 1.0)]
    }
}

fn disk(sigma: f64) -> Fill {
    Fill {
        wl: WL,
        f: Box::new(move |x: f64, y: f64| if x.hypot(y) <= sigma { 1.0 } else { 0.0 }),
    }
}

fn disk_at(cx: f64, cy: f64, r: f64) -> Fill {
    Fill {
        wl: WL,
        f: Box::new(move |x: f64, y: f64| {
            if (x - cx).hypot(y - cy) <= r {
                1.0
            } else {
                0.0
            }
        }),
    }
}

fn optics_no_flare(na: f64) -> ProjectionOptics {
    let mut o = ProjectionOptics::new(na).unwrap();
    o.flare_fraction = 0.0;
    o
}

fn all_kernels() -> ImagingSettings {
    ImagingSettings {
        max_kernels: 100_000,
        kernel_energy_fraction: 1.0,
        ..Default::default()
    }
}

fn engine(src: &Fill, grid: GridConfig, settings: ImagingSettings) -> AerialImageEngine {
    AerialImageEngine::with_settings(src, &optics_no_flare(NA), grid, settings).unwrap()
}

fn contrast(v: &[f64]) -> f64 {
    let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
    (max - min) / (max + min)
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// x of pixel column j (pixel centres, field centred on 0).
fn x_at(grid: &GridConfig, j: usize) -> f64 {
    -grid.field_size_nm() / 2.0 + (j as f64 + 0.5) * grid.pixel_nm
}

/// Incoherent MTF of a circular pupil at x = f / (2NA/λ).
fn mtf(x: f64) -> f64 {
    if x >= 1.0 {
        0.0
    } else {
        (2.0 / PI) * (x.acos() - x * (1.0 - x * x).sqrt())
    }
}

/// Fourier coefficient c_m of the bright-field 1:1 grating of `Mask::line_space(p/2, p)`
/// (opaque line of width p/2 centred at x = 0).
fn c_ls(m: i64) -> f64 {
    if m == 0 {
        0.5
    } else {
        -(PI * m as f64 / 2.0).sin() / (PI * m as f64)
    }
}

/// Closed-form incoherent image of the 1:1 grating at x (relative intensity).
fn incoherent_ls(pitch: f64, x: f64) -> f64 {
    let mut i = 0.5;
    let mut m = 1i64;
    loop {
        let f = m as f64 / pitch;
        let xi = f * WL / (2.0 * NA);
        if xi >= 1.0 {
            break;
        }
        i += 2.0 * c_ls(m) * mtf(xi) * (2.0 * PI * m as f64 * x / pitch).cos();
        m += 1;
    }
    i
}

/// Contrast of the closed-form incoherent grating image over a dense x grid.
fn incoherent_ls_contrast(pitch: f64) -> f64 {
    let v: Vec<f64> = (0..20000)
        .map(|k| incoherent_ls(pitch, pitch * k as f64 / 20000.0))
        .collect();
    contrast(&v)
}

/// Half-chord of a disk of radius r at offset u from its centre.
fn half_chord(r: f64, u: f64) -> f64 {
    let t = r * r - u * u;
    if t > 0.0 {
        t.sqrt()
    } else {
        0.0
    }
}

/// Area of D_σ(0) ∩ D_1(−a) ∩ D_1(−b) (all centres on the x axis), by
/// Simpson quadrature in θ with x = lo + (hi − lo)(1 − cos θ)/2.
fn triple_overlap(sigma: f64, a: f64, b: f64) -> f64 {
    let lo = (-sigma).max(-1.0 - a).max(-1.0 - b);
    let hi = sigma.min(1.0 - a).min(1.0 - b);
    if hi <= lo {
        return 0.0;
    }
    let n = 20_000usize;
    let h = PI / n as f64;
    let g = |th: f64| {
        let x = lo + (hi - lo) * (1.0 - th.cos()) / 2.0;
        let dx = (hi - lo) * th.sin() / 2.0;
        let y = half_chord(sigma, x)
            .min(half_chord(1.0, x + a))
            .min(half_chord(1.0, x + b));
        2.0 * y * dx
    };
    let mut s = g(0.0) + g(PI);
    for k in 1..n {
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        s += w * g(k as f64 * h);
    }
    s * h / 3.0
}

/// Fourier coefficient of a bright-field grating with opaque lines of
/// width `duty·p` centred at x = 0.
fn c_duty(m: i64, duty: f64) -> f64 {
    if m == 0 {
        1.0 - duty
    } else {
        -(PI * m as f64 * duty).sin() / (PI * m as f64)
    }
}

/// Partially coherent image (relative intensity) of a bright-field grating
/// (opaque lines of width duty·p centred at 0) under a uniform disk source
/// of radius σ, scalar, in focus, aberration-free, at the given x.
fn disk_grating_image(wl: f64, na: f64, pitch: f64, duty: f64, sigma: f64, xs: &[f64]) -> Vec<f64> {
    let g = wl / (pitch * na);
    let mmax = ((1.0 + sigma) / g).floor() as i64 + 1;
    let a00 = triple_overlap(sigma, 0.0, 0.0);
    let mut terms: Vec<(i64, f64)> = Vec::new(); // (m − m', coefficient)
    for m in -mmax..=mmax {
        for mp in -mmax..=mmax {
            let (cm, cmp) = (c_duty(m, duty), c_duty(mp, duty));
            if cm == 0.0 || cmp == 0.0 {
                continue;
            }
            let t = triple_overlap(sigma, m as f64 * g, mp as f64 * g);
            if t > 0.0 {
                terms.push((m - mp, cm * cmp * t / a00));
            }
        }
    }
    xs.iter()
        .map(|&x| {
            terms
                .iter()
                .map(|&(d, c)| c * (2.0 * PI * d as f64 * x / pitch).cos())
                .sum()
        })
        .collect()
}

/// Stepper case of [`disk_grating_image`]: 1:1 lines, 400 nm, NA 0.25.
fn disk_ls_image(pitch: f64, sigma: f64, xs: &[f64]) -> Vec<f64> {
    disk_grating_image(WL, NA, pitch, 0.5, sigma, xs)
}

fn signed(k: usize, n: usize) -> f64 {
    if k < n / 2 {
        k as f64
    } else {
        k as f64 - n as f64
    }
}

/// Direct Abbe sum over the engine's source points, pupil at every grid
/// frequency, divided by the Abbe clear field Σ w |P(s)|².
fn abbe_rel(engine: &AerialImageEngine, spectrum: &Array2<Complex64>, z: f64) -> Array2<f64> {
    let optics = engine.optics();
    let grid = engine.grid();
    let n = grid.size;
    let df = grid.freq_step();
    let fc = optics.cutoff_frequency(engine.wavelength_nm());
    let fft = Fft2D::new();
    let mut total = Array2::<f64>::zeros((n, n));
    let mut clear = 0.0;
    for p in engine.source_points() {
        clear += p.weight * optics.pupil_function(p.sx, p.sy, z, engine.wavelength_nm()).norm_sqr();
        let mut field = Array2::<Complex64>::zeros((n, n));
        for i in 0..n {
            let fy = signed(i, n) * df / fc + p.sy;
            for j in 0..n {
                let fx = signed(j, n) * df / fc + p.sx;
                let s = spectrum[[i, j]];
                if s.norm_sqr() == 0.0 {
                    continue;
                }
                field[[i, j]] = optics.pupil_function(fx, fy, z, engine.wavelength_nm()) * s;
            }
        }
        fft.inverse(&mut field);
        total.zip_mut_with(&field, |t, e| *t += p.weight * e.norm_sqr());
    }
    total.mapv(|v| v / clear)
}

/// Grating grid: field = `periods` pitches, `px_per_period` pixels each.
fn ls_grid(pitch: f64, periods: usize, px_per_period: usize) -> GridConfig {
    GridConfig {
        size: periods * px_per_period,
        pixel_nm: pitch / px_per_period as f64,
    }
}

// ---------------------------------------------------------------------------
// 1. Closed forms given in the brief, recomputed
// ---------------------------------------------------------------------------

/// Brief: incoherent contrast of 1:1 lines at 400 nm, NA 0.25 is about
/// 0.194 / 0.687 / 0.812 / 0.845 at pitch 1.08 / 2.16 / 3.24 / 4.32 µm.
#[test]
fn closed_form_incoherent_grating_contrasts_match_brief() {
    let brief = [0.194, 0.687, 0.812, 0.845];
    for (k, b) in brief.iter().enumerate() {
        let p = 2.0 * MIRROR * (k + 1) as f64;
        let c = incoherent_ls_contrast(p);
        eprintln!("pitch {p} nm: incoherent closed-form contrast {c:.5} (brief {b})");
        assert!((c - b).abs() < 1e-3, "pitch {p}: {c} vs {b}");
    }
}

/// The triple-overlap reference reduces to the incoherent closed form for
/// the grating's first harmonic when σ ≥ 1 (checks the reference itself).
#[test]
fn reference_triple_overlap_is_self_consistent() {
    // A(0,0) = π min(σ,1)².
    for s in [0.5, 1.0, 1.9] {
        let a = triple_overlap(s, 0.0, 0.0);
        let e = PI * s.min(1.0) * s.min(1.0);
        assert!((a - e).abs() < 1e-7, "σ {s}: {a} vs {e}");
    }
    // Lens overlap area / π = MTF.
    for x in [0.1, 0.37, 0.74, 0.95] {
        let a = triple_overlap(10.0, 0.0, 2.0 * x) / PI;
        assert!((a - mtf(x)).abs() < 1e-7, "x {x}: {a} vs {}", mtf(x));
    }
}

// ---------------------------------------------------------------------------
// 2. Coherent closed forms at the stepper's NA and wavelength
// ---------------------------------------------------------------------------

/// Three-beam on-axis coherent image of a 2.16 µm 1:1 grating, through
/// focus, with the exact defocus phase; z = λ/(2NA²) = 3.2 µm included.
#[test]
fn coherent_three_beam_matches_closed_form_through_focus_at_stepper() {
    let p = 4.0 * MIRROR;
    let grid = ls_grid(p, 2, 64);
    let src = disk(0.3);
    let e = engine(
        &src,
        grid.clone(),
        ImagingSettings {
            source_points_per_axis: Some(1),
            ..Default::default()
        },
    );
    let pts = e.source_points();
    assert_eq!(pts.len(), 1);
    assert_eq!((pts[0].sx, pts[0].sy), (0.0, 0.0));
    let mask = Mask::line_space(p / 2.0, p).unwrap();
    let dof = WL / (2.0 * NA * NA);
    assert!((dof - 3200.0).abs() < 1e-9);
    let mut worst: f64 = 0.0;
    for z in [0.0, 1600.0, -1600.0, dof, -dof, 7000.0] {
        let s1 = WL / p; // sin θ of the first order
        let phi = 2.0 * PI / WL * z * (1.0 - (1.0 - s1 * s1).sqrt());
        let img = e.compute(&mask, z).data;
        for j in 0..grid.size {
            let x = x_at(&grid, j);
            let ef = Complex64::new(c_ls(0), 0.0)
                + Complex64::from_polar(2.0 * c_ls(1) * (2.0 * PI * x / p).cos(), phi);
            worst = worst.max((img[[3, j]] - ef.norm_sqr()).abs());
        }
    }
    eprintln!("three-beam coherent: max |engine − closed form| = {worst:.2e}");
    assert!(worst < 1e-12, "{worst}");
}

/// Two-beam coherent images from one off-axis source point: symmetric
/// (s = −g/2, focus-invariant) and asymmetric (s = −0.5, fringe shifts
/// laterally with focus by the exact phase difference).
#[test]
fn coherent_two_beam_matches_closed_form_at_stepper() {
    let p = 2.0 * MIRROR; // 1.08 µm: g = 1.4815 in σ units
    let g = WL / (p * NA);
    let grid = ls_grid(p, 2, 64);
    let mask = Mask::line_space(p / 2.0, p).unwrap();
    let mut worst: f64 = 0.0;
    for s0 in [-g / 2.0, -0.5] {
        let src = disk_at(s0, 0.0, 0.02);
        let e = engine(
            &src,
            grid.clone(),
            ImagingSettings {
                source_points_per_axis: Some(1),
                ..Default::default()
            },
        );
        let sx = e.source_points()[0].sx;
        let sy = e.source_points()[0].sy;
        eprintln!("two-beam: requested s = {s0:.6}, engine point ({sx:.6}, {sy:.2e})");
        // Orders 0 and +1 pass: |sx| ≤ 1, |g + sx| ≤ 1; −1 and ±3 do not.
        assert!((g + sx).abs() <= 1.0 && (sx - g).abs() > 1.0);
        for z in [0.0, 1600.0, 3200.0, -5000.0] {
            let phase = |rho: f64| 2.0 * PI / WL * z * (1.0 - (1.0 - (NA * rho).powi(2)).sqrt());
            let r0 = sx.hypot(sy);
            let r1 = (g + sx).hypot(sy);
            let img = e.compute(&mask, z).data;
            for j in 0..grid.size {
                let x = x_at(&grid, j);
                let ef = Complex64::from_polar(c_ls(0), phase(r0))
                    + Complex64::from_polar(c_ls(1), phase(r1) + 2.0 * PI * x / p);
                worst = worst.max((img[[0, j]] - ef.norm_sqr()).abs());
            }
        }
        let c0 = contrast(e.compute(&mask, 0.0).data.row(0).as_slice().unwrap());
        eprintln!("  in-focus contrast {c0:.5} (two-beam closed form 0.90600)");
    }
    eprintln!("two-beam coherent: max |engine − closed form| = {worst:.2e}");
    assert!(worst < 1e-12, "{worst}");
}

/// Rayleigh: the image of a point (flat spectrum) is the Airy pattern,
/// first zero at 0.61 λ/NA = 976 nm, for any source.
#[test]
fn point_image_is_airy_with_rayleigh_zero_at_stepper() {
    let grid = GridConfig {
        size: 256,
        pixel_nm: 61.0, // 976 nm = 16 pixels; field 15.6 µm
    };
    let src = disk(1.0);
    let e = engine(&src, grid.clone(), all_kernels());
    let spectrum = Array2::from_elem((256, 256), Complex64::new(1.0, 0.0));
    let img = e.compute_from_spectrum(&spectrum, 0.0).data;
    let d = e.kernel_diagnostics(0.0, WL).unwrap();
    eprintln!(
        "point image engine: {} kernels, captured {:.6}, {:?}, {} freqs x {} cols",
        d.num_kernels, d.captured_energy_fraction, d.method, d.num_frequencies, d.num_columns
    );
    // Delta at pixel 0: radial profile along row 0.
    let peak = img[[0, 0]];
    let j1 = |v: f64| -> f64 {
        // J1(v) = (1/π) ∫_0^π cos(τ − v sin τ) dτ (Simpson, 2000 panels)
        let n = 2000;
        let h = PI / n as f64;
        let f = |t: f64| (t - v * t.sin()).cos();
        let mut s = f(0.0) + f(PI);
        for k in 1..n {
            s += if k % 2 == 1 { 4.0 } else { 2.0 } * f(k as f64 * h);
        }
        s * h / 3.0 / PI
    };
    let airy = |r: f64| {
        let v = 2.0 * PI * NA * r / WL;
        if v == 0.0 {
            1.0
        } else {
            (2.0 * j1(v) / v).powi(2)
        }
    };
    let mut worst: f64 = 0.0;
    for j in 0..40 {
        let r = j as f64 * grid.pixel_nm;
        worst = worst.max((img[[0, j]] / peak - airy(r)).abs());
    }
    let at_zero = img[[0, 16]] / peak;
    eprintln!(
        "point image: I(976 nm)/I(0) = {at_zero:.2e}; max |engine/peak − Airy| over 0..2.4 µm = {worst:.2e}"
    );
    assert!(at_zero < 1e-3, "{at_zero}");
    assert!(worst < 2e-3, "{worst}");
}

// ---------------------------------------------------------------------------
// 3. Partially coherent imaging against the triple-overlap closed form
// ---------------------------------------------------------------------------

/// Row 0 of an engine image of `Mask::line_space(p/2, p)` and the closed
/// form at the same pixel centres: (max |Δ|, engine contrast, closed contrast).
fn grating_vs_closed_form(e: &AerialImageEngine, p: f64, sigma: f64, z: f64) -> (f64, f64, f64) {
    let grid = e.grid().clone();
    let mask = Mask::line_space(p / 2.0, p).unwrap();
    let img = e.compute(&mask, z).data;
    let row: Vec<f64> = img.row(0).to_vec();
    let xs: Vec<f64> = (0..grid.size).map(|j| x_at(&grid, j)).collect();
    let cf = disk_ls_image(p, sigma, &xs);
    let err = row
        .iter()
        .zip(&cf)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    (err, contrast(&row), contrast(&cf))
}

/// Default (adaptive) source sampling, all kernels kept: the engine's image
/// of 1:1 lines equals the exact disk-source image to the sampling error.
/// σ = 1.9 is the largest disk the probe box (|σ| ≤ 2) holds.
#[test]
fn partially_coherent_grating_matches_triple_overlap_closed_form() {
    let mut worst: f64 = 0.0;
    let mut worst_c: f64 = 0.0;
    for sigma in [0.5, 1.0, 1.9] {
        for k in 1..=4 {
            let p = 2.0 * MIRROR * k as f64;
            let e = engine(&disk(sigma), ls_grid(p, 2, 64), all_kernels());
            let (err, ce, cc) = grating_vs_closed_form(&e, p, sigma, 0.0);
            let d = e.kernel_diagnostics(0.0, WL).unwrap();
            eprintln!(
                "σ {sigma} pitch {p}: max |I − exact| {err:.2e}; contrast engine {ce:.5} exact {cc:.5}; \
                 {} pts, {} kernels, captured {:.6}, {:?}",
                e.source_points().len(),
                d.num_kernels,
                d.captured_energy_fraction,
                d.method
            );
            worst = worst.max(err);
            worst_c = worst_c.max((ce - cc).abs());
        }
    }
    eprintln!("worst pointwise |I − exact| {worst:.2e}; worst |Δ contrast| {worst_c:.4}");
    // The module doc's accuracy figure (KrF σ sweep): ≤ 0.0031 in contrast.
    assert!(worst_c <= 0.0031, "worst contrast error {worst_c}");
}

/// The brief: "the large-σ limit must approach the incoherent result". The
/// largest σ the engine samples (probe box |σ| ≤ 2) against the incoherent
/// closed form, at the four stepper pitches; and how large σ must be for
/// the exact disk-source contrast to come within 0.01 of incoherent.
#[test]
fn largest_engine_sigma_vs_incoherent_closed_form() {
    let mut worst: f64 = 0.0;
    for k in 1..=4 {
        let p = 2.0 * MIRROR * k as f64;
        let inc = incoherent_ls_contrast(p);
        let e = engine(&disk(1.97), ls_grid(p, 2, 64), all_kernels());
        let (_, ce, cc) = grating_vs_closed_form(&e, p, 1.97, 0.0);
        let xs: Vec<f64> = (0..4000).map(|j| p * j as f64 / 4000.0).collect();
        let mut by_sigma = String::new();
        for s in [1.0, 2.0, 3.0, 5.0, 10.0] {
            by_sigma += &format!(" σ{s}:{:.4}", contrast(&disk_ls_image(p, s, &xs)));
        }
        eprintln!(
            "pitch {p}: incoherent {inc:.5}; engine σ 1.97 {ce:.5} (exact σ 1.97 at pixels {cc:.5}); exact disk{by_sigma}"
        );
        worst = worst.max((ce - inc).abs());
    }
    assert!(worst < 0.01, "engine at σ 1.97 differs from incoherent by up to {worst}");
}

/// A disk larger than the probe box: is it honoured, or clipped?
#[test]
fn source_larger_than_probe_box_is_honoured() {
    let mut worst: f64 = 0.0;
    for sigma in [1.9, 2.5, 3.0] {
        let src = disk(sigma);
        let pts = sample_source(&src, None, 0.01).unwrap();
        let rmax = pts.iter().map(|p| p.sx.hypot(p.sy)).fold(0.0, f64::max);
        let xmax = pts.iter().map(|p| p.sx.abs()).fold(0.0, f64::max);
        let inside: f64 = pts.iter().filter(|p| p.sx.hypot(p.sy) <= 1.0).map(|p| p.weight).sum();
        let e = engine(&src, ls_grid(2160.0, 1, 32), all_kernels());
        eprintln!(
            "disk σ {sigma}: {} points, max |s| {rmax:.4}, max |sx| {xmax:.4}; weight inside pupil {inside:.5} \
             (disk: 1/σ² = {:.5}); engine clear_field_intensity {:.5}",
            pts.len(),
            1.0 / (sigma * sigma),
            e.clear_field_intensity(0.0)
        );
        assert!(rmax <= sigma + 1e-9, "σ {sigma}: points out to |s| = {rmax}");
        worst = worst.max((inside - 1.0 / (sigma * sigma)).abs());
    }
    assert!(worst < 0.01, "clear field (weight inside the pupil) off the disk's 1/σ² by up to {worst}");
}

// ---------------------------------------------------------------------------
// 4. Truncation as run (default settings)
// ---------------------------------------------------------------------------

/// Module doc: "a clear mask images to exactly 1 before flare for any
/// pupil". Default settings (48 kernels), stepper NA/λ, three fields.
#[test]
fn clear_field_images_to_one_with_default_settings_at_stepper() {
    let clear = Mask {
        mask_type: MaskType::Binary,
        dark_field: false,
        features: vec![],
    };
    let mut worst: f64 = 0.0;
    for sigma in [0.5, 1.0, 1.9] {
        for n in [16usize, 64, 128] {
            let grid = GridConfig {
                size: n,
                pixel_nm: 135.0,
            };
            let e = engine(&disk(sigma), grid, ImagingSettings::default());
            let d = e.kernel_diagnostics(0.0, WL).unwrap();
            let img = e.compute(&clear, 0.0).data;
            let lo = img.iter().cloned().fold(f64::INFINITY, f64::min);
            let hi = img.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            eprintln!(
                "σ {sigma}, field {:.2} µm: {} kernels, captured {:.4}, {:?} ({} freqs x {} cols): clear image {lo:.6}..{hi:.6}",
                n as f64 * 0.135,
                d.num_kernels,
                d.captured_energy_fraction,
                d.method,
                d.num_frequencies,
                d.num_columns
            );
            worst = worst.max((lo - 1.0).abs()).max((hi - 1.0).abs());
        }
    }
    assert!(worst < 1e-9, "clear field off by up to {worst}");
}

/// Checklist: a tolerance (`kernel_energy_fraction`) silently overridden by
/// the `max_kernels` cap. Ask for 99 % of the TCC trace at the stepper.
#[test]
fn kernel_energy_fraction_is_honoured_under_default_max_kernels() {
    let grid = GridConfig {
        size: 64,
        pixel_nm: 135.0,
    };
    let settings = ImagingSettings {
        kernel_energy_fraction: 0.99,
        ..Default::default()
    };
    let mut worst: f64 = 1.0;
    for sigma in [0.5, 1.0, 1.9] {
        let e = AerialImageEngine::with_settings(&disk(sigma), &optics_no_flare(NA), grid.clone(), settings.clone())
            .expect("no error is raised");
        let c = e.captured_energy_fraction();
        eprintln!(
            "σ {sigma}: asked 0.99 of the trace, got {c:.4} with {} kernels (max_kernels {})",
            e.num_kernels(),
            settings.max_kernels
        );
        worst = worst.min(c);
    }
    assert!(worst >= 0.99, "captured {worst} < requested 0.99, no error");
}

/// A 2D DMD-like test pattern: clear mirror-pixel rectangles on a dark
/// field, deliberately without mirror symmetry; `mirror` flips x.
fn dmd_pattern(mirror: bool) -> Mask {
    let s = if mirror { -1.0 } else { 1.0 };
    let r = |x: f64, y: f64, w: f64, h: f64| MaskFeature::Rect { x: s * x, y, w, h };
    Mask {
        mask_type: MaskType::Binary,
        dark_field: true,
        features: vec![
            r(-1350.0, 270.0, 540.0, 2700.0),
            r(-270.0, -540.0, 1620.0, 540.0),
            r(810.0, 810.0, 540.0, 540.0),
            r(1620.0, -1080.0, 1080.0, 1080.0),
        ],
    }
}

/// Capability matrix: "matches a direct Abbe sum to ≤ 1e-8". All kernels and
/// default settings, stepper NA/λ, 8.64 µm field, in focus and at 1.6 µm.
#[test]
fn socs_matches_abbe_at_stepper_all_kernels_and_defaults() {
    let grid = GridConfig {
        size: 64,
        pixel_nm: 135.0,
    };
    let mask = dmd_pattern(false);
    let fft = Fft2D::new();
    let spectrum = mask.spectrum(&grid, &fft);
    let mut worst_all: f64 = 0.0;
    for sigma in [1.0, 1.9] {
        let all = engine(&disk(sigma), grid.clone(), all_kernels());
        let def = engine(&disk(sigma), grid.clone(), ImagingSettings::default());
        for z in [0.0, 1600.0] {
            let abbe = abbe_rel(&all, &spectrum, z);
            let peak = abbe.iter().cloned().fold(0.0, f64::max);
            let ea = max_abs_diff(&all.compute(&mask, z).data, &abbe) / peak;
            let ed = max_abs_diff(&def.compute(&mask, z).data, &abbe) / peak;
            let da = all.kernel_diagnostics(z, WL).unwrap();
            let dd = def.kernel_diagnostics(z, WL).unwrap();
            eprintln!(
                "σ {sigma} z {z}: all kernels ({} , {:?}) rel err {ea:.2e}; defaults ({} kernels, captured {:.4}, {:?}) rel err {ed:.2e}",
                da.num_kernels, da.method, dd.num_kernels, dd.captured_energy_fraction, dd.method
            );
            worst_all = worst_all.max(ea);
        }
    }
    // Gram path (more mask frequencies than source columns): relative image
    // against the Abbe sum divided by its own clear field.
    let small = engine(
        &disk(0.3),
        grid.clone(),
        ImagingSettings {
            source_points_per_axis: Some(5),
            ..all_kernels()
        },
    );
    let dg = small.kernel_diagnostics(0.0, WL).unwrap();
    for z in [0.0, 1600.0] {
        let abbe = abbe_rel(&small, &spectrum, z);
        let peak = abbe.iter().cloned().fold(0.0, f64::max);
        let eg = max_abs_diff(&small.compute(&mask, z).data, &abbe) / peak;
        eprintln!(
            "σ 0.3 Some(5) z {z}: {:?} ({} freqs x {} cols) rel err {eg:.2e}",
            dg.method, dg.num_frequencies, dg.num_columns
        );
        worst_all = worst_all.max(eg);
    }
    assert!(worst_all <= 1e-8, "{worst_all}");
}

/// Mirror the mask in x: the image must mirror (the source is symmetric).
/// Default settings at the stepper, in focus and defocused.
#[test]
fn mirrored_mask_gives_mirrored_image_at_stepper_defaults() {
    let mut worst: f64 = 0.0;
    for (n, sigma, all) in [
        (64usize, 0.5, false),
        (128, 0.5, false),
        (64, 1.0, false),
        (64, 1.9, false),
        (128, 1.0, false),
        (64, 1.9, true),
    ] {
        let grid = GridConfig {
            size: n,
            pixel_nm: 135.0,
        };
        let settings = if all { all_kernels() } else { ImagingSettings::default() };
        let e = engine(&disk(sigma), grid, settings);
        for z in [0.0, 1600.0] {
            let a = e.compute(&dmd_pattern(false), z).data;
            let b = e.compute(&dmd_pattern(true), z).data;
            let peak = a.iter().cloned().fold(0.0, f64::max);
            let mut d: f64 = 0.0;
            for i in 0..n {
                for j in 0..n {
                    d = d.max((a[[i, j]] - b[[i, n - 1 - j]]).abs());
                }
            }
            let dg = e.kernel_diagnostics(z, WL).unwrap();
            eprintln!(
                "n {n} σ {sigma} z {z}: max |I(x) − I_mirror(−x)|/peak {:.2e} ({} kernels, captured {:.4}, {:?})",
                d / peak,
                dg.num_kernels,
                dg.captured_energy_fraction,
                dg.method
            );
            worst = worst.max(d / peak);
        }
    }
    assert!(worst < 1e-9, "{worst}");
}

// ---------------------------------------------------------------------------
// 5. Convergence in grid and source sampling
// ---------------------------------------------------------------------------

/// A commensurate grating images the same for any number of periods in the
/// field and any pixel (the analytic spectrum; support inside Nyquist).
#[test]
fn grating_image_independent_of_periods_and_pixel() {
    let p = 4.0 * MIRROR;
    let sigma = 1.0;
    let mut errs = Vec::new();
    for (periods, ppp) in [(1usize, 16usize), (1, 64), (2, 32), (4, 16), (4, 32)] {
        let e = engine(&disk(sigma), ls_grid(p, periods, ppp), all_kernels());
        let (err, ce, cc) = grating_vs_closed_form(&e, p, sigma, 0.0);
        eprintln!("{periods} periods x {ppp} px: max |I − exact| {err:.2e}, contrast {ce:.5} vs {cc:.5}");
        errs.push(err);
    }
    let spread = errs.iter().cloned().fold(0.0, f64::max) - errs.iter().cloned().fold(1.0, f64::min);
    eprintln!("spread of errors across grids: {spread:.2e}");
    assert!(spread < 1e-4, "{spread}");
}

/// Source sampling convergence: `Some(n)` grids and the adaptive default
/// against the exact disk-source image.
#[test]
fn source_sampling_converges_to_exact_disk_image() {
    for (p, sigma) in [(1080.0, 1.0), (2160.0, 1.0), (1080.0, 1.9), (2160.0, 1.9)] {
        let mut line = format!("pitch {p} σ {sigma}:");
        let mut adaptive = 0.0;
        for n in [Some(5usize), Some(9), Some(17), Some(33), Some(65), None] {
            let e = engine(
                &disk(sigma),
                ls_grid(p, 2, 32),
                ImagingSettings {
                    source_points_per_axis: n,
                    ..all_kernels()
                },
            );
            let (err, _, _) = grating_vs_closed_form(&e, p, sigma, 0.0);
            line += &format!(" {:?}({} pts) {err:.1e};", n, e.source_points().len());
            if n.is_none() {
                adaptive = err;
            }
        }
        eprintln!("{line} adaptive {adaptive:.1e}");
    }
}

// ---------------------------------------------------------------------------
// 6. Flare
// ---------------------------------------------------------------------------

/// Five bright 1-mirror lines on a dark field, imaged in two simulation
/// windows (8.64 and 17.28 µm) through the 2 % flare that
/// `ProjectionOptics::new` sets by default. The flare term added at a point
/// is I_flare − (1 − φ)·I_no_flare; physically it is set by the light in
/// the whole exposure field, not by the simulation window.
#[test]
fn flare_does_not_depend_on_simulation_window() {
    let w = MIRROR;
    let mask = Mask {
        mask_type: MaskType::Binary,
        dark_field: true,
        features: (0..5)
            .map(|i| MaskFeature::Rect {
                x: 67.5 + (i as f64 - 2.0) * 2.0 * w,
                y: 0.0,
                w,
                h: 1.0e6,
            })
            .collect(),
    };
    let phi = ProjectionOptics::new(NA).unwrap().flare_fraction;
    let mut terms = Vec::new();
    for n in [64usize, 128] {
        let grid = GridConfig {
            size: n,
            pixel_nm: 135.0,
        };
        let mut no = ProjectionOptics::new(NA).unwrap();
        no.flare_fraction = 0.0;
        let with = ProjectionOptics::new(NA).unwrap();
        let e0 = AerialImageEngine::with_settings(&disk(1.0), &no, grid.clone(), all_kernels()).unwrap();
        let e1 = AerialImageEngine::with_settings(&disk(1.0), &with, grid, all_kernels()).unwrap();
        let a = e0.compute(&mask, 0.0).data;
        let b = e1.compute(&mask, 0.0).data;
        let mean = a.iter().sum::<f64>() / a.len() as f64;
        // flare term at the dark point 3.24 µm from the centre line
        let (i, j) = (n / 2, n / 2 + 24);
        let term = b[[i, j]] - (1.0 - phi) * a[[i, j]];
        eprintln!(
            "window {:.2} µm: default flare φ = {phi}; flare term {term:.5} = φ·⟨I⟩_window ({:.5}); line peak {:.5} → {:.5}",
            n as f64 * 0.135,
            phi * mean,
            a[[i, n / 2]],
            b[[i, n / 2]]
        );
        terms.push(term);
    }
    let d = (terms[0] - terms[1]).abs();
    eprintln!("flare term changes by {d:.2e} when only the simulation window changes");
    assert!(d < 1e-4, "{d}");
}

// ---------------------------------------------------------------------------
// 7. Doc claims about the legacy defocus model
// ---------------------------------------------------------------------------

/// `DefocusModel::KernelPhase` doc: "Exact only for coherent on-axis
/// illumination". Coherent on-axis three-beam image at the stepper.
#[test]
fn kernel_phase_is_exact_for_coherent_on_axis() {
    let p = 4.0 * MIRROR;
    let grid = ls_grid(p, 2, 64);
    let e = engine(
        &disk(0.3),
        grid.clone(),
        ImagingSettings {
            source_points_per_axis: Some(1),
            defocus_model: DefocusModel::KernelPhase,
            ..Default::default()
        },
    );
    let mask = Mask::line_space(p / 2.0, p).unwrap();
    let mut worst: f64 = 0.0;
    for z in [1600.0, 3200.0, 20000.0] {
        let mut wz: f64 = 0.0;
        let s1 = WL / p;
        let phi = 2.0 * PI / WL * z * (1.0 - (1.0 - s1 * s1).sqrt());
        let img = e.compute(&mask, z).data;
        for j in 0..grid.size {
            let x = x_at(&grid, j);
            let ef = Complex64::new(c_ls(0), 0.0)
                + Complex64::from_polar(2.0 * c_ls(1) * (2.0 * PI * x / p).cos(), phi);
            wz = wz.max((img[[0, j]] - ef.norm_sqr()).abs());
        }
        eprintln!("KernelPhase, coherent on axis, z = {z}: max |I − exact| {wz:.2e}");
        worst = worst.max(wz);
    }
    assert!(worst < 1e-9, "{worst}");
}

// ---------------------------------------------------------------------------
// 8. Cross-check with Toronto Hacker Fab's numbers (five equal lines)
// ---------------------------------------------------------------------------

/// Incoherent image of a set of clear intervals [a, b] (lines along y) on a
/// periodic field of length l, at x: Σ_m c(m) OTF(m/l) e^{2πimx/l}.
fn incoherent_intervals(intervals: &[(f64, f64)], l: f64, x: f64) -> f64 {
    let mut i = intervals.iter().map(|(a, b)| b - a).sum::<f64>() / l;
    let mut m = 1i64;
    loop {
        let f = m as f64 / l;
        let xi = f * WL / (2.0 * NA);
        if xi >= 1.0 {
            break;
        }
        let mut c = Complex64::new(0.0, 0.0);
        for &(a, b) in intervals {
            let k = -2.0 * PI * m as f64 / l;
            // ∫_a^b e^{ikx} dx / l
            c += (Complex64::from_polar(1.0, k * b) - Complex64::from_polar(1.0, k * a))
                / Complex64::new(0.0, k * l);
        }
        i += 2.0 * (c * Complex64::from_polar(1.0, 2.0 * PI * m as f64 * x / l)).re * mtf(xi);
        m += 1;
    }
    i
}

/// Row 0 of an Abbe image for a mask whose spectrum lives on row ky = 0 only
/// (lines spanning the field), over the engine's source points.
fn abbe_rel_1d(engine: &AerialImageEngine, spectrum: &Array2<Complex64>) -> Vec<f64> {
    let optics = engine.optics();
    let grid = engine.grid();
    let n = grid.size;
    let df = grid.freq_step();
    let fc = optics.cutoff_frequency(WL);
    let row: Vec<(f64, Complex64)> = (0..n)
        .filter(|&j| spectrum[[0, j]].norm_sqr() > 0.0)
        .map(|j| (signed(j, n), spectrum[[0, j]] / (n * n) as f64))
        .collect();
    let mut out = vec![0.0; n];
    let mut clear = 0.0;
    for p in engine.source_points() {
        clear += p.weight * optics.pupil_function(p.sx, p.sy, 0.0, WL).norm_sqr();
        let amps: Vec<(f64, Complex64)> = row
            .iter()
            .map(|&(k, m)| (k, optics.pupil_function(k * df / fc + p.sx, p.sy, 0.0, WL) * m))
            .filter(|(_, a)| a.norm_sqr() > 0.0)
            .collect();
        for (j, o) in out.iter_mut().enumerate() {
            let e: Complex64 = amps
                .iter()
                .map(|&(k, a)| a * Complex64::from_polar(1.0, 2.0 * PI * k * j as f64 / n as f64))
                .sum();
            *o += p.weight * e.norm_sqr();
        }
    }
    out.iter().map(|v| v / clear).collect()
}

/// Hacker Fab (perfect lens, 400 nm, NA 0.25, incoherent, five equal lines):
/// 20 / 70 / 83 / 86 % for lines 1 / 2 / 3 / 4 mirrors wide.
#[test]
fn hacker_fab_five_line_contrasts_cross_check() {
    let hf = [0.20, 0.70, 0.83, 0.86];
    let mut worst_engine: f64 = 0.0;
    for k in 1..=4usize {
        let w = MIRROR * k as f64;
        let px = 135.0;
        let n = ((9.0 * w + 6480.0) / px).round() as usize;
        let grid = GridConfig { size: n, pixel_nm: px };
        let l = grid.field_size_nm();
        // Line centres on pixel centres: x = px/2 + (i − 2)·2w.
        let centres: Vec<f64> = (0..5).map(|i| px / 2.0 + (i as f64 - 2.0) * 2.0 * w).collect();
        let intervals: Vec<(f64, f64)> = centres.iter().map(|c| (c - w / 2.0, c + w / 2.0)).collect();
        let mask = Mask {
            mask_type: MaskType::Binary,
            dark_field: true,
            features: centres
                .iter()
                .map(|&c| MaskFeature::Rect { x: c, y: 0.0, w, h: l })
                .collect(),
        };
        let jc = n / 2; // pixel centre at x = px/2
        let js = jc + (w / px).round() as usize; // centre of the space to the right
        let michelson = |a: f64, b: f64| (a - b) / (a + b);
        let inc_c = michelson(
            incoherent_intervals(&intervals, l, x_at(&grid, jc)),
            incoherent_intervals(&intervals, l, x_at(&grid, js)),
        );
        // Global definition: max and min over the five-line region, dense x.
        let span = 4.0 * w + w / 2.0;
        let dense: Vec<f64> = (0..=4000)
            .map(|t| incoherent_intervals(&intervals, l, px / 2.0 - span + 2.0 * span * t as f64 / 4000.0))
            .collect();
        let inc_global = contrast(&dense);
        // Engine as a user would run it (defaults) at the largest σ, and the
        // Abbe sum over the same source points.
        let e = engine(&disk(1.9), grid.clone(), ImagingSettings::default());
        let d = e.kernel_diagnostics(0.0, WL).unwrap();
        let img = e.compute(&mask, 0.0).data;
        let eng_c = michelson(img[[0, jc]], img[[0, js]]);
        let spectrum = mask.spectrum(&grid, &Fft2D::new());
        let abbe = abbe_rel_1d(&e, &spectrum);
        let abbe_c = michelson(abbe[jc], abbe[js]);
        let row_err = img.row(0).iter().zip(&abbe).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        eprintln!(
            "{k}-mirror lines: Hacker Fab {:.2}; incoherent closed form {inc_c:.4} (centre line vs next space), {inc_global:.4} (max/min over the pattern); Abbe σ 1.9 {abbe_c:.4}; \
             engine defaults σ 1.9 {eng_c:.4} ({} kernels, captured {:.4}, {:?}, {} freqs x {} cols; max |engine − Abbe| {row_err:.3e})",
            hf[k - 1],
            d.num_kernels,
            d.captured_energy_fraction,
            d.method,
            d.num_frequencies,
            d.num_columns
        );
        worst_engine = worst_engine.max((eng_c - abbe_c).abs());
    }
    assert!(worst_engine < 0.01, "engine defaults vs Abbe contrast differ by {worst_engine}");
}

// ---------------------------------------------------------------------------
// 9. Doc numbers, reproduced
// ---------------------------------------------------------------------------

/// `tests/imaging_source_sampling.rs` KrF REF table (from a script not in the
/// repository), recomputed: KrF 248.3 nm, NA 0.8, 1:1 lines on 180 nm, disk
/// σ 0.60–0.85, 2 % flare (ProjectionOptics::new default), contrast over the
/// pixel centres of a 128 px, two-period field.
#[test]
fn krf_reference_table_reproduces() {
    const REF: [f64; 26] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00080, 0.00350, 0.00714,
        0.01140, 0.01610, 0.02114, 0.02644, 0.03192, 0.03754, 0.04326, 0.04901, 0.05485, 0.06070,
    ];
    let (wl, na, p) = (248.3, 0.8, 180.0);
    let grid = ls_grid(p, 2, 64);
    let xs: Vec<f64> = (0..128).map(|j| x_at(&grid, j)).collect();
    let mut worst: f64 = 0.0;
    for (k, r) in REF.iter().enumerate() {
        let s = 0.60 + 0.01 * k as f64;
        let img = disk_grating_image(wl, na, p, 0.5, s, &xs);
        let mean = img.iter().sum::<f64>() / img.len() as f64;
        let flared: Vec<f64> = img.iter().map(|v| 0.98 * v + 0.02 * mean).collect();
        let c = contrast(&flared);
        worst = worst.max((c - r).abs());
        eprintln!("σ {s:.2}: exact {c:.5} REF {r:.5}");
    }
    eprintln!("KrF REF vs exact: max |Δ| {worst:.5}");
    assert!(worst < 5e-4, "{worst}");
}

/// The same for DISK_REF: 13.5 nm, NA 0.33, disk σ 0.05, no flare, pitch
/// 36–42 nm.
#[test]
fn euv_disk_reference_table_reproduces() {
    const DISK_REF: [f64; 25] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00452, 0.08625, 0.20506,
        0.33667, 0.46995, 0.59883, 0.72004, 0.83206, 0.91057, 0.92620, 0.93832, 0.94785, 0.95540,
    ];
    let mut worst: f64 = 0.0;
    for (k, r) in DISK_REF.iter().enumerate() {
        let p = 36.0 + 0.25 * k as f64;
        let grid = ls_grid(p, 2, 64);
        let xs: Vec<f64> = (0..128).map(|j| x_at(&grid, j)).collect();
        let c = contrast(&disk_grating_image(13.5, 0.33, p, 0.5, 0.05, &xs));
        worst = worst.max((c - r).abs());
        eprintln!("pitch {p}: exact {c:.5} REF {r:.5}");
    }
    eprintln!("EUV disk REF vs exact: max |Δ| {worst:.5}");
    assert!(worst < 5e-4, "{worst}");
}

/// Capability matrix: λ 100 nm, NA 0.5, σ 0.7, pitch 160 nm "images at
/// contrast 0.483"; module doc / README: F2 65/180 σ 0.7 NA 0.75 "0.454" /
/// "0.4545" vs Abbe 0.456; σ 0.1 "contrast 0.000".
#[test]
fn doc_contrast_numbers_reproduce() {
    // (a) 160 nm pitch, 1:1, no flare, 64 x 10 nm grid, 32 kernels.
    let src = Fill {
        wl: 100.0,
        f: Box::new(|x: f64, y: f64| if x.hypot(y) <= 0.7 { 1.0 } else { 0.0 }),
    };
    let grid = GridConfig { size: 64, pixel_nm: 10.0 };
    let e = AerialImageEngine::new(&src, &optics_no_flare(0.5), grid.clone(), 32).unwrap();
    let mask = Mask::line_space(80.0, 160.0).unwrap();
    let c = contrast(e.compute(&mask, 0.0).data.as_slice().unwrap());
    let ea = AerialImageEngine::with_settings(&src, &optics_no_flare(0.5), grid.clone(), all_kernels()).unwrap();
    let ca = contrast(ea.compute(&mask, 0.0).data.as_slice().unwrap());
    let xs: Vec<f64> = (0..64).map(|j| x_at(&grid, j)).collect();
    let exact = contrast(&disk_grating_image(100.0, 0.5, 160.0, 0.5, 0.7, &xs));
    eprintln!(
        "(a) 160 nm pitch: engine 32 kernels {c:.4} (captured {:.4}), all kernels {ca:.4}, exact disk {exact:.4}, doc 0.483",
        e.captured_energy_fraction()
    );
    // (b) F2 65/180, σ 0.7, NA 0.75, 2 % flare, Python defaults (256 px, 1 nm → 0.703 nm, 20 kernels).
    let f2 = VuvSource::f2_laser(0.7).unwrap();
    let optics = ProjectionOptics::new(0.75).unwrap();
    let grid = GridConfig::commensurate(180.0, None, 256, 1.0).unwrap();
    let e = AerialImageEngine::new(&f2, &optics, grid.clone(), 20).unwrap();
    let mask = Mask::line_space(65.0, 180.0).unwrap();
    let c2 = contrast(e.compute(&mask, 0.0).data.as_slice().unwrap());
    let xs: Vec<f64> = (0..grid.size).map(|j| x_at(&grid, j)).collect();
    let img = disk_grating_image(157.63, 0.75, 180.0, 65.0 / 180.0, 0.7, &xs);
    let mean = img.iter().sum::<f64>() / img.len() as f64;
    let flared: Vec<f64> = img.iter().map(|v| 0.98 * v + 0.02 * mean).collect();
    let exact2 = contrast(&flared);
    let e_all = AerialImageEngine::with_settings(&f2, &optics, grid.clone(), all_kernels()).unwrap();
    let c2_all = contrast(e_all.compute(&mask, 0.0).data.as_slice().unwrap());
    eprintln!(
        "(b) F2 65/180: engine 20 kernels {c2:.4} ({} kernels, captured {:.4}), all kernels {c2_all:.4}, exact disk {exact2:.4}; docs 0.454 / 0.4545 / Abbe 0.456",
        e.num_kernels(),
        e.captured_energy_fraction()
    );
    // (c) σ 0.1 contrast 0.000.
    let e01 = AerialImageEngine::new(&VuvSource::f2_laser(0.1).unwrap(), &optics, grid, 20).unwrap();
    let c3 = contrast(e01.compute(&mask, 0.0).data.as_slice().unwrap());
    eprintln!("(c) σ 0.1: engine {c3:.4}, doc 0.000");
    assert!((c - 0.483).abs() < 5e-4 && (c2 - 0.454).abs() < 5e-4 && c3 < 5e-4);
}

/// Capability matrix: a symmetric dipole's two-beam image "0.89 → 0.15 at
/// 100 nm defocus" with the legacy model, "the dipole stays at 0.89" exact.
#[test]
fn doc_dipole_numbers_reproduce() {
    let c = 100.0 / (2.0 * 150.0 * 0.5);
    let src = Fill {
        wl: 100.0,
        f: Box::new(move |x: f64, y: f64| {
            if (x - c).hypot(y) <= 0.05 || (x + c).hypot(y) <= 0.05 {
                1.0
            } else {
                0.0
            }
        }),
    };
    let grid = GridConfig { size: 64, pixel_nm: 9.375 };
    let optics = optics_no_flare(0.5);
    let mask = Mask::line_space(75.0, 150.0).unwrap();
    let exact = AerialImageEngine::new(&src, &optics, grid.clone(), 32).unwrap();
    let legacy = AerialImageEngine::with_settings(
        &src,
        &optics,
        grid,
        ImagingSettings {
            max_kernels: 32,
            defocus_model: DefocusModel::KernelPhase,
            ..Default::default()
        },
    )
    .unwrap();
    let ct = |e: &AerialImageEngine, z: f64| contrast(e.compute(&mask, z).data.as_slice().unwrap());
    let (e0, e100, l100) = (ct(&exact, 0.0), ct(&exact, 100.0), ct(&legacy, 100.0));
    eprintln!("dipole: exact {e0:.4} → {e100:.4} at 100 nm; legacy → {l100:.4}; doc 0.89 / 0.89 / 0.15");
    assert!((e0 - 0.89).abs() < 0.005 && (e100 - 0.89).abs() < 0.005 && (l100 - 0.15).abs() < 0.005);
}

/// Module doc of `sample_source`: "Typical sizes: σ = 0.7 disk ≈ 1180
/// points, σ = 1 ≈ 2250, annulus 0.5–0.9 ≈ 1310, two-pole dipole (0.7/0.15)
/// ≈ 260, small disks ≈ 290, Gaussian σ_g ≤ 0.05 ≈ 760".
#[test]
fn doc_source_point_counts_reproduce() {
    let count = |shape: IlluminationShape| {
        let src = VuvSource {
            illumination: shape,
            ..VuvSource::f2_laser(0.5).unwrap()
        };
        sample_source(&src, None, 0.01).unwrap().len()
    };
    let cases: Vec<(&str, IlluminationShape, usize)> = vec![
        ("disk 0.7", IlluminationShape::Conventional { sigma: 0.7 }, 1180),
        ("disk 1.0", IlluminationShape::Conventional { sigma: 1.0 }, 2250),
        (
            "annulus 0.5-0.9",
            IlluminationShape::Annular { sigma_inner: 0.5, sigma_outer: 0.9 },
            1310,
        ),
        (
            "dipole 0.7/0.15",
            IlluminationShape::Dipole { sigma_center: 0.7, sigma_radius: 0.15, orientation_deg: 0.0 },
            260,
        ),
        ("disk 0.05", IlluminationShape::Conventional { sigma: 0.05 }, 290),
        ("disk 0.1", IlluminationShape::Conventional { sigma: 0.1 }, 290),
        ("gauss 0.05", IlluminationShape::CoherentGaussian { sigma: 0.05 }, 760),
        ("gauss 0.02", IlluminationShape::CoherentGaussian { sigma: 0.02 }, 760),
    ];
    let mut worst: f64 = 0.0;
    for (name, shape, doc) in cases {
        let c = count(shape);
        let rel = (c as f64 / doc as f64 - 1.0).abs();
        eprintln!("{name}: {c} points (doc ≈ {doc}), {:.1} %", 100.0 * rel);
        worst = worst.max(rel);
    }
    assert!(worst < 0.1, "{worst}");
}

// ---------------------------------------------------------------------------
// 10. Kernel count needed at the stepper, and the pixel-map entry point
// ---------------------------------------------------------------------------

/// How many kernels the stepper's most incoherent setting needs: image
/// error against the Abbe sum and clear-field value as max_kernels grows.
#[test]
fn kernel_count_convergence_at_stepper() {
    let grid = GridConfig {
        size: 64,
        pixel_nm: 135.0,
    };
    let mask = dmd_pattern(false);
    let spectrum = mask.spectrum(&grid, &Fft2D::new());
    let clear = Mask {
        mask_type: MaskType::Binary,
        dark_field: false,
        features: vec![],
    };
    let reference = engine(&disk(1.9), grid.clone(), all_kernels());
    let abbe = abbe_rel(&reference, &spectrum, 0.0);
    let peak = abbe.iter().cloned().fold(0.0, f64::max);
    for k in [16usize, 20, 30, 48, 100, 200, 400, 100_000] {
        let e = engine(
            &disk(1.9),
            grid.clone(),
            ImagingSettings {
                max_kernels: k,
                ..Default::default()
            },
        );
        let d = e.kernel_diagnostics(0.0, WL).unwrap();
        let err = max_abs_diff(&e.compute(&mask, 0.0).data, &abbe) / peak;
        let cf = e.compute(&clear, 0.0).data[[0, 0]];
        eprintln!(
            "max_kernels {k}: {} kernels, captured {:.4}, {:?}; max |I − Abbe|/peak {err:.2e}; clear field {cf:.5}",
            d.num_kernels, d.captured_energy_fraction, d.method
        );
    }
}

/// `compute_from_transmittance` treats the map as samples of a band-limited
/// field (plain FFT, no pixel transfer function). A DMD frame rasterized at
/// 4 or 8 pixels per mirror, against the exact geometry via `compute`.
#[test]
fn pixel_map_entry_point_matches_geometry_at_stepper() {
    let mut worst: f64 = 0.0;
    for ppm in [4usize, 8] {
        let px = MIRROR / ppm as f64;
        let n = 16 * ppm; // 8.64 µm field
        let grid = GridConfig { size: n, pixel_nm: px };
        let mask = dmd_pattern(false);
        let e = engine(&disk(1.0), grid.clone(), all_kernels());
        let a = e.compute(&mask, 0.0).data;
        let b = e.compute_from_transmittance(&mask.rasterize(&grid), 0.0).data;
        let peak = a.iter().cloned().fold(0.0, f64::max);
        let d = max_abs_diff(&a, &b) / peak;
        eprintln!("{ppm} px per mirror: max |I_geometry − I_pixelmap|/peak {d:.3e}");
        worst = worst.max(d);
    }
    assert!(worst < 1e-3, "{worst}");
}

/// docs/pipeline.md "SOCS eigendecomposition": on a 1.28 µm field (λ 100 nm,
/// NA 0.5, σ 0.7, ≈ 370 support frequencies) 16 / 48 / 128 kernels capture
/// 94 / 97 / 98.9 % of the trace with maximum image errors of 5e-3 / 2e-3 /
/// 1.2e-3 (the mask is not named; a 2D pattern scaled from the stepper's).
#[test]
fn doc_truncation_numbers_reproduce() {
    let src = Fill {
        wl: 100.0,
        f: Box::new(|x: f64, y: f64| if x.hypot(y) <= 0.7 { 1.0 } else { 0.0 }),
    };
    let grid = GridConfig { size: 128, pixel_nm: 10.0 };
    let optics = optics_no_flare(0.5);
    let mut mask = dmd_pattern(false);
    for f in &mut mask.features {
        if let MaskFeature::Rect { x, y, w, h } = f {
            *x *= 0.125;
            *y *= 0.125;
            *w *= 0.125;
            *h *= 0.125;
        }
    }
    let full = AerialImageEngine::with_settings(&src, &optics, grid.clone(), all_kernels()).unwrap();
    let reference = full.compute(&mask, 0.0).data;
    let d = full.kernel_diagnostics(0.0, 100.0).unwrap();
    eprintln!("support frequencies {} (doc ≈ 370)", d.num_frequencies);
    let doc = [(16usize, 0.94, 5e-3), (48, 0.97, 2e-3), (128, 0.989, 1.2e-3)];
    let mut worst: f64 = 0.0;
    for (k, cap_doc, err_doc) in doc {
        let e = AerialImageEngine::new(&src, &optics, grid.clone(), k).unwrap();
        let err = max_abs_diff(&e.compute(&mask, 0.0).data, &reference);
        let cap = e.captured_energy_fraction();
        eprintln!("{k} kernels: captured {cap:.4} (doc {cap_doc}); max image error {err:.2e} (doc {err_doc:.1e}, mask unknown)");
        worst = worst.max((cap - cap_doc).abs());
    }
    assert!(worst < 0.006, "{worst}");
}

/// docs/pipeline.md "Defocus": dipole 0.89 → 0.88 at 300 nm; conventional
/// σ 0.7 0.37 → 0.15 (p 150 nm, λ 100 nm, NA 0.5); and the best-focus figure:
/// 90/180 nm, F2, NA 0.75, conventional σ 0.7 contrast 0.59, no flare.
#[test]
fn doc_defocus_numbers_reproduce() {
    let c = 100.0 / (2.0 * 150.0 * 0.5);
    let dip = Fill {
        wl: 100.0,
        f: Box::new(move |x: f64, y: f64| {
            if (x - c).hypot(y) <= 0.05 || (x + c).hypot(y) <= 0.05 {
                1.0
            } else {
                0.0
            }
        }),
    };
    let conv = Fill {
        wl: 100.0,
        f: Box::new(|x: f64, y: f64| if x.hypot(y) <= 0.7 { 1.0 } else { 0.0 }),
    };
    let grid = GridConfig { size: 64, pixel_nm: 9.375 };
    let optics = optics_no_flare(0.5);
    let mask = Mask::line_space(75.0, 150.0).unwrap();
    let ct = |e: &AerialImageEngine, z: f64| contrast(e.compute(&mask, z).data.as_slice().unwrap());
    let ed = AerialImageEngine::new(&dip, &optics, grid.clone(), 32).unwrap();
    let ec = AerialImageEngine::new(&conv, &optics, grid, 32).unwrap();
    let (d0, d300, c0, c300) = (ct(&ed, 0.0), ct(&ed, 300.0), ct(&ec, 0.0), ct(&ec, 300.0));
    eprintln!("dipole {d0:.4} → {d300:.4} (doc 0.89 → 0.88); conventional {c0:.4} → {c300:.4} (doc 0.37 → 0.15)");
    let f2 = VuvSource::f2_laser(0.7).unwrap();
    let mut o = ProjectionOptics::new(0.75).unwrap();
    o.flare_fraction = 0.0;
    let grid = GridConfig::commensurate(180.0, None, 256, 1.0).unwrap();
    let e = AerialImageEngine::new(&f2, &o, grid, 48).unwrap();
    let c90 = contrast(e.compute(&Mask::line_space(90.0, 180.0).unwrap(), 0.0).data.as_slice().unwrap());
    eprintln!("90/180 F2 σ 0.7 no flare: {c90:.4} (doc 0.59)");
    assert!(
        (d0 - 0.89).abs() < 0.005
            && (d300 - 0.88).abs() < 0.005
            && (c0 - 0.37).abs() < 0.005
            && (c300 - 0.15).abs() < 0.005
            && (c90 - 0.59).abs() < 0.005
    );
}

// ---------------------------------------------------------------------------
// 9. Source extent and the Nyquist flag (added after the first mutation run)
// ---------------------------------------------------------------------------

/// The sampled source is the fill: a uniform disk of radius σ has
/// ⟨s²⟩ = σ²/2 and reaches |s| = σ. Checked for σ ≤ 1.9, inside the probe box.
#[test]
fn sampled_disk_has_closed_form_second_moment_at_stepper() {
    let grid = GridConfig { size: 64, pixel_nm: 135.0 };
    let mut worst: f64 = 0.0;
    for sigma in [0.5, 1.0, 1.5, 1.9] {
        let e = engine(&disk(sigma), grid.clone(), ImagingSettings::default());
        let pts = e.source_points();
        let w: f64 = pts.iter().map(|p| p.weight).sum();
        let m2: f64 = pts.iter().map(|p| p.weight * (p.sx * p.sx + p.sy * p.sy)).sum::<f64>() / w;
        let rmax = pts.iter().map(|p| p.sx.hypot(p.sy)).fold(0.0, f64::max);
        let rel = (m2 / (sigma * sigma / 2.0) - 1.0).abs();
        eprintln!("σ {sigma}: {} points, ⟨s²⟩ {m2:.5} (closed form {:.5}, rel {rel:.1e}), max |s| {rmax:.4}", pts.len(), sigma * sigma / 2.0);
        worst = worst.max(rel).max((sigma - rmax) / sigma);
    }
    assert!(worst < 2e-2, "{worst}");
}

/// aerial.rs:90–92: pointwise intensities are exact only for
/// pixel ≤ λ / (2·NA·(1 + σ_max)), and `KernelDiagnostics` flags it.
/// At the stepper with σ 1 that limit is 400 nm (σ_max of the sampled
/// points is just below 1, so 380 nm is inside and 420 nm outside).
#[test]
fn nyquist_flag_matches_documented_pixel_limit_at_stepper() {
    let mut got = Vec::new();
    for px in [380.0, 420.0] {
        let e = engine(&disk(1.0), GridConfig { size: 64, pixel_nm: px }, ImagingSettings::default());
        let smax = e.source_points().iter().map(|p| p.sx.hypot(p.sy)).fold(0.0, f64::max);
        let limit = WL / (2.0 * NA * (1.0 + smax));
        let flag = e.kernel_diagnostics(0.0, WL).unwrap().support_exceeds_nyquist;
        eprintln!("pixel {px} nm: limit {limit:.2} nm, flag {flag}");
        got.push((px > limit, flag));
    }
    assert!(got.iter().all(|(want, flag)| want == flag), "{got:?}");
}

/// KernelDiagnostics::normalized (aerial.rs:272–275) and the capability
/// matrix's image-normalization row: a configuration whose clear field is
/// below 1 % of the pupil's peak |P|² (1 for this clear pupil) stays absolute.
/// A small disk centred just outside the pupil edge passes a sliver.
#[test]
fn dark_field_below_one_percent_stays_absolute_at_stepper() {
    let mut got = Vec::new();
    for (cx, r) in [(1.13, 0.15), (1.135, 0.15), (1.14, 0.15), (1.145, 0.15), (1.3, 0.15), (0.0, 0.5)] {
        let e = engine(&disk_at(cx, 0.0, r), GridConfig { size: 16, pixel_nm: 135.0 }, ImagingSettings::default());
        let d = e.kernel_diagnostics(0.0, WL).unwrap();
        eprintln!(
            "disk at {cx} r {r}: clear field {:.3e}, normalized {}, {:?}",
            d.clear_field_intensity, d.normalized, d.method
        );
        got.push((d.clear_field_intensity, d.normalized));
    }
    assert!(
        got.iter().all(|&(c, n)| n == (c > 0.0 && c >= 1e-2)),
        "{got:?}"
    );
    assert!(got.iter().any(|&(c, _)| c > 0.0 && c < 1e-2), "no case in (0, 1 %): {got:?}");
}

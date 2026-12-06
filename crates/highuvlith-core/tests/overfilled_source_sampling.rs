//! The Hopkins engine's source sampling for fills wider than the pupil, and
//! what a truncated kernel set loses, against references computed here.
//!
//! Before the source probe grew with the fill, any fill beyond |σ| ≈ 2.03
//! was sampled clipped to a square, silently: σ = 3 and σ = 8 gave the same
//! points. These tests were first written for the fork's imaging-path audit
//! of 2026-12-06, where they failed at fork main 32aaf58.

use std::f64::consts::PI;

use highuvlith_core::aerial::{sample_source, AerialImageEngine, ImagingSettings};
use highuvlith_core::incoherent::IncoherentImager;
use highuvlith_core::mask::{LineOrientation, Mask, MaskFeature, MaskType};
use highuvlith_core::optics::schwarzschild::SchwarzschildObjective;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::{
    validate_sigma, IlluminationShape, LithographySource, SpectralShape, VuvSource, MAX_DISK_SIGMA,
};
use highuvlith_core::types::{Complex64, GridConfig};

const NA: f64 = 0.25;
const MIRROR_NM: f64 = 540.0;

fn led(sigma: f64, wavelength_nm: f64) -> VuvSource {
    VuvSource {
        wavelength_nm,
        bandwidth_pm: 15_000.0,
        spectral_samples: 1,
        spectral_shape: SpectralShape::Gaussian,
        pulse_energy_mj: 0.0,
        rep_rate_hz: 0.0,
        illumination: IlluminationShape::Conventional { sigma },
    }
}

fn optics() -> ProjectionOptics {
    let mut o = ProjectionOptics::new(NA).unwrap();
    o.flare_fraction = 0.0;
    o.axial_chromatic_nm_per_pm = 0.0;
    o
}

/// A source given by its pupil fill alone.
struct Fill(Box<dyn Fn(f64, f64) -> f64 + Send + Sync>);

impl LithographySource for Fill {
    fn wavelength_nm(&self) -> f64 {
        400.0
    }
    fn bandwidth_pm(&self) -> f64 {
        0.0
    }
    fn intensity_at(&self, x: f64, y: f64) -> f64 {
        (self.0)(x, y)
    }
    fn spectral_weights(&self) -> Vec<(f64, f64)> {
        vec![(400.0, 1.0)]
    }
}

fn sinc(u: f64) -> f64 {
    if u == 0.0 {
        1.0
    } else {
        u.sin() / u
    }
}

fn contrast(v: &[f64]) -> f64 {
    let mx = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
    (mx - mn) / (mx + mn)
}

/// Fourier coefficient of a clear line `w` wide centred at `x0` on pitch `p`.
fn grating_coeff(q: i64, w: f64, p: f64, x0: f64) -> Complex64 {
    Complex64::from_polar(
        w / p * sinc(PI * q as f64 * w / p),
        -2.0 * PI * q as f64 * x0 / p,
    )
}

/// Gauss–Legendre nodes/weights on [−1, 1] (Newton on the Legendre
/// recurrence), written out here so the reference shares no code with the
/// crate.
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, z);
                for k in 2..=n {
                    let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
                let step = p1 / dp;
                z -= step;
                if step.abs() < 1e-15 {
                    break;
                }
            }
            (z, 2.0 / ((1.0 - z * z) * dp * dp))
        })
        .collect()
}

/// Area of the intersection of disks centred on the x axis, `(centre, radius)`:
/// `∫ 2·min_i √(r_i² − (x − c_i)²) dx`, split where two boundaries cross so
/// each piece has one smooth boundary, and mapped by `x = m + h·sin t` so
/// the square-root ends are smooth too.
fn axis_disks_overlap(disks: &[(f64, f64)]) -> f64 {
    let lo = disks
        .iter()
        .map(|&(c, r)| c - r)
        .fold(f64::NEG_INFINITY, f64::max);
    let hi = disks
        .iter()
        .map(|&(c, r)| c + r)
        .fold(f64::INFINITY, f64::min);
    if hi <= lo {
        return 0.0;
    }
    let mut cuts = vec![lo, hi];
    for (i, &(ci, ri)) in disks.iter().enumerate() {
        for &(cj, rj) in &disks[i + 1..] {
            if ci != cj {
                let x = (ri * ri - rj * rj + cj * cj - ci * ci) / (2.0 * (cj - ci));
                if x > lo && x < hi {
                    cuts.push(x);
                }
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    let height = |x: f64| {
        disks
            .iter()
            .map(|&(c, r)| (r * r - (x - c) * (x - c)).max(0.0).sqrt())
            .fold(f64::INFINITY, f64::min)
    };
    let gl = gauss_legendre(64);
    cuts.windows(2)
        .map(|w| {
            let (m, h) = (0.5 * (w[0] + w[1]), 0.5 * (w[1] - w[0]));
            gl.iter()
                .map(|&(z, wt)| {
                    let t = 0.5 * PI * z;
                    wt * 0.5 * PI * 2.0 * height(m + h * t.sin()) * h * t.cos()
                })
                .sum::<f64>()
        })
        .sum()
}

/// Exact Hopkins image of that grating under a uniform disk of radius
/// `sigma ≥ 1` (σ units), clear circular pupil, in focus, relative to the
/// clear field: `Σ_{a,b} c_a c_b* T(a,b) e^{2πi(a−b)x/p}` with
/// `T(a,b) = area(disk σ ∩ pupil at −a·g ∩ pupil at −b·g) / π`,
/// `g = λ/(p·NA)` the order spacing in σ units (the clear field is
/// `area(disk σ ∩ pupil) = π` for σ ≥ 1).
fn hopkins_disk_image(xs: &[f64], w: f64, p: f64, x0: f64, lambda: f64, sigma: f64) -> Vec<f64> {
    let g = lambda / (p * NA);
    let amax = ((sigma + 1.0) / g).floor() as i64;
    let mut terms: Vec<(i64, Complex64)> = Vec::new();
    for a in -amax..=amax {
        for b in -amax..=amax {
            if ((a - b) as f64 * g).abs() >= 2.0 {
                continue;
            }
            let t =
                axis_disks_overlap(&[(0.0, sigma), (-(a as f64) * g, 1.0), (-(b as f64) * g, 1.0)])
                    / PI;
            if t > 0.0 {
                terms.push((
                    a - b,
                    grating_coeff(a, w, p, x0) * grating_coeff(b, w, p, x0).conj() * t,
                ));
            }
        }
    }
    xs.iter()
        .map(|&x| {
            terms
                .iter()
                .map(|&(m, v)| (v * Complex64::from_polar(1.0, 2.0 * PI * m as f64 * x / p)).re)
                .sum()
        })
        .collect()
}

/// The reference's own check: a pair of unit pupils inside the disk overlaps
/// by the lens area, `2·acos(d/2) − d·√(1 − d²/4)`.
#[test]
fn reference_overlap_is_the_lens_area_inside_a_large_disk() {
    for d in [0.0, 0.3, 0.74, 1.48, 1.99] {
        let got = axis_disks_overlap(&[(0.0, 50.0), (0.2, 1.0), (0.2 - d, 1.0)]);
        let want = 2.0 * (0.5 * d).acos() - d * (1.0 - 0.25 * d * d).sqrt();
        assert!((got - want).abs() < 1e-12, "d {d}: {got} vs {want}");
    }
    let disk = axis_disks_overlap(&[(0.0, 3.0)]);
    assert!((disk - 9.0 * PI).abs() < 1e-12);
}

/// The sampled fill of a disk of any σ is that disk: weighted ⟨sx²⟩ = σ²/4,
/// no point beyond σ, and the weight inside the pupil `1/σ²`.
#[test]
fn a_disk_of_any_sigma_is_sampled_as_the_disk() {
    for sigma in [1.0, 1.5, 2.0, 2.5, 3.0, 8.0] {
        let pts = sample_source(&led(sigma, 400.0), None, 0.01).unwrap();
        let sxx: f64 = pts.iter().map(|p| p.weight * p.sx * p.sx).sum();
        let rmax = pts.iter().map(|p| p.sx.hypot(p.sy)).fold(0.0, f64::max);
        let inside: f64 = pts
            .iter()
            .filter(|p| p.sx.hypot(p.sy) <= 1.0)
            .map(|p| p.weight)
            .sum();
        let disk = sigma * sigma / 4.0;
        println!(
            "σ {sigma}: {} points, ⟨sx²⟩/(σ²/4) {:.5}, max radius {rmax:.4}, weight inside the pupil {inside:.5} (1/σ² {:.5})",
            pts.len(),
            sxx / disk,
            1.0 / (sigma * sigma)
        );
        assert!((sxx / disk - 1.0).abs() < 0.01);
        assert!(rmax <= sigma + 1e-9);
        // Cells of side h ≤ 0.04 that cover the disk number at least πσ²/h²,
        // and each carries at least one point.
        assert!(
            pts.len() as f64 >= PI * sigma * sigma / (0.04 * 0.04),
            "lattice coarser than 0.04"
        );
        assert!((inside * sigma * sigma - 1.0).abs() < 0.01);
    }
}

/// The source constructors' bound is the probe's: a disk just below
/// `MAX_DISK_SIGMA` is found and sampled whole, and a disk at it, built as a
/// struct literal past the constructors' check, is refused by the probe.
#[test]
fn the_widest_disk_the_constructors_accept_is_sampled_whole() {
    let below = MAX_DISK_SIGMA - 0.01;
    assert!(validate_sigma(below).is_ok());
    assert!(validate_sigma(MAX_DISK_SIGMA).is_err());
    let pts = sample_source(&led(below, 400.0), Some(257), 0.01).unwrap();
    let sxx: f64 = pts.iter().map(|p| p.weight * p.sx * p.sx).sum();
    let rmax = pts.iter().map(|p| p.sx.hypot(p.sy)).fold(0.0, f64::max);
    println!(
        "σ {below}: {} points, ⟨sx²⟩/(σ²/4) {:.5}, max radius {rmax:.4}",
        pts.len(),
        sxx / (below * below / 4.0)
    );
    assert!(rmax <= below + 1e-9 && rmax > below - 1.0);
    assert!((sxx / (below * below / 4.0) - 1.0).abs() < 0.01);
    let err = sample_source(&led(MAX_DISK_SIGMA, 400.0), Some(257), 0.01).unwrap_err();
    assert!(err.to_string().contains("reaches |sigma| = 64"), "{err}");
}

/// Fills the first square does not hold: a ring lit only outside |σ| = 2
/// (3 to 4), bars reaching past it along one axis only, and a pole at
/// σ = 40 are found and sampled; one reaching past 64 and one lit nowhere
/// are errors. A small pole the first square sees on its edge is kept when
/// the square grows. What the probe cannot see: a part apart from what a
/// square shows.
#[test]
fn fills_beyond_the_first_probe_square() {
    let ring = Fill(Box::new(|x: f64, y: f64| {
        let r = x.hypot(y);
        if (3.0..=4.0).contains(&r) {
            1.0
        } else {
            0.0
        }
    }));
    let pts = sample_source(&ring, None, 0.01).unwrap();
    let total: f64 = pts.iter().map(|p| p.weight).sum();
    let (rmin, rmax) = pts.iter().fold((f64::MAX, 0.0f64), |(lo, hi), p| {
        let r = p.sx.hypot(p.sy);
        (lo.min(r), hi.max(r))
    });
    println!("ring 3–4: {} points, radii {rmin:.4}..{rmax:.4}", pts.len());
    assert!((total - 1.0).abs() < 1e-12 && rmin >= 3.0 - 1e-9 && rmax <= 4.0 + 1e-9);

    let huge = Fill(Box::new(
        |x: f64, y: f64| if x.hypot(y) <= 100.0 { 1.0 } else { 0.0 },
    ));
    assert!(sample_source(&huge, None, 0.01).is_err());
    let dark = Fill(Box::new(|_, _| 0.0));
    assert!(sample_source(&dark, None, 0.01).is_err());

    // What the probe cannot see: a part of the fill apart from what the
    // first square shows, beyond it and not crossing its outermost line.
    let disk_and_ring = Fill(Box::new(|x: f64, y: f64| {
        let r = x.hypot(y);
        if r <= 0.5 || (3.0..=3.2).contains(&r) {
            1.0
        } else {
            0.0
        }
    }));
    let pts = sample_source(&disk_and_ring, None, 0.01).unwrap();
    let rmax = pts.iter().map(|p| p.sx.hypot(p.sy)).fold(0.0, f64::max);
    println!(
        "disk 0.5 + ring 3–3.2: {} points, largest radius {rmax:.4}",
        pts.len()
    );
    assert!(rmax <= 0.5 + 1e-9, "the ring was found");

    // Bars lit past the first square along one axis only.
    for along_y in [true, false] {
        let bar = Fill(Box::new(move |x: f64, y: f64| {
            let (a, b) = if along_y { (x, y) } else { (y, x) };
            if a.abs() <= 0.5 && b.abs() <= 3.0 {
                1.0
            } else {
                0.0
            }
        }));
        let pts = sample_source(&bar, None, 0.01).unwrap();
        let reach = pts
            .iter()
            .map(|p| if along_y { p.sy.abs() } else { p.sx.abs() })
            .fold(0.0, f64::max);
        println!(
            "bar 1 × 6 (along y: {along_y}): {} points, reach {reach:.4}",
            pts.len()
        );
        assert!(reach > 2.95 && reach <= 3.0 + 1e-9);
    }

    // A pole of radius 1 at σ = 40, found by the largest square.
    let far = Fill(Box::new(
        |x: f64, y: f64| {
            if (x - 40.0).hypot(y) <= 1.0 {
                1.0
            } else {
                0.0
            }
        },
    ));
    let pts = sample_source(&far, None, 0.01).unwrap();
    let total: f64 = pts.iter().map(|p| p.weight).sum();
    let off = pts
        .iter()
        .map(|p| (p.sx - 40.0).hypot(p.sy))
        .fold(0.0, f64::max);
    println!(
        "pole at σ 40: {} points, farthest from its centre {off:.4}",
        pts.len()
    );
    assert!((total - 1.0).abs() < 1e-12 && off <= 1.0 + 1e-9);

    // A pole of radius 0.012 centred on (2, 11/32), a point of the first
    // square's outermost line, 1000 times as bright as a unit disk: the
    // square grows, and the pole keeps its share of the light.
    let pole = |x: f64, y: f64| (x - 2.0).hypot(y - 11.0 / 32.0) <= 0.012;
    let disk_and_pole = Fill(Box::new(move |x: f64, y: f64| {
        if pole(x, y) {
            1000.0
        } else if x.hypot(y) <= 1.0 {
            1.0
        } else {
            0.0
        }
    }));
    let pts = sample_source(&disk_and_pole, None, 0.01).unwrap();
    let share: f64 = pts
        .iter()
        .filter(|p| p.sx.hypot(p.sy) > 1.5)
        .map(|p| p.weight)
        .sum();
    let exact = 1000.0 * 0.012f64.powi(2) / (1000.0 * 0.012f64.powi(2) + 1.0);
    println!("disk 1 + pole at (2, 11/32): pole's share {share:.4} (exact {exact:.4})");
    assert!((share / exact - 1.0).abs() < 0.05);
    // The same pole, and its mirror image, alone.
    let poles = Fill(Box::new(
        move |x: f64, y: f64| {
            if pole(x, y) || pole(-x, -y) {
                1.0
            } else {
                0.0
            }
        },
    ));
    let pts = sample_source(&poles, None, 0.01).unwrap();
    let off = pts
        .iter()
        .map(|p| (p.sx.abs() - 2.0).hypot(p.sy.abs() - 11.0 / 32.0))
        .fold(0.0, f64::max);
    println!(
        "two poles at ±(2, 11/32): {} points, farthest from a centre {off:.4}",
        pts.len()
    );
    assert!(!pts.is_empty() && off <= 0.012 + 1e-9);
}

/// Dark field is the zero order blocked for essentially the whole source:
/// an on-axis source through a centrally obscured pupil (clear field 0) is
/// dark field, and a uniform disk wider than the pupil is not, however
/// small its clear field: at σ = 11 it is 1/121 of the source, below 1 %.
#[test]
fn dark_field_is_the_zero_order_blocked_not_a_wide_fill() {
    let obscured = SchwarzschildObjective {
        numerical_aperture: NA,
        obscuration_ratio: 0.3,
        reduction_ratio: 10.0,
        mirror_reflectivity: 1.0,
        flare: 0.0,
        paraxial_defocus: false,
        multilayer: None,
    };
    let grid = GridConfig::new(16, 135.0).unwrap();
    let engine = AerialImageEngine::with_settings(
        &led(0.1, 400.0),
        &obscured,
        grid,
        ImagingSettings::default(),
    )
    .unwrap();
    let d = engine.kernel_diagnostics(0.0, 400.0).unwrap();
    println!(
        "σ 0.1, obscured pupil: clear field {:.2e}, normalized {}",
        d.clear_field_intensity, d.normalized
    );
    assert!(!d.normalized);

    let clear = Mask {
        mask_type: MaskType::Binary,
        features: vec![],
        dark_field: false,
    };
    let engine = AerialImageEngine::with_settings(
        &led(11.0, 400.0),
        &optics(),
        GridConfig::new(4, 270.0).unwrap(),
        ImagingSettings::default(),
    )
    .unwrap();
    let d = engine.kernel_diagnostics(0.0, 400.0).unwrap();
    let img = engine.compute(&clear, 0.0).data;
    let spread = img
        .iter()
        .map(|v| (v - d.captured_clear_field).abs())
        .fold(0.0, f64::max);
    println!(
        "σ 11 disk: clear field {:.5} (1/121 = {:.5}), normalized {}, clear image within {spread:.1e} of the captured clear field {:.6}",
        d.clear_field_intensity,
        1.0 / 121.0,
        d.normalized,
        d.captured_clear_field
    );
    assert!(d.clear_field_intensity < 0.01);
    assert!(d.normalized);
    assert!(spread < 1e-12);
}

/// A fill wholly outside the pupil has a clear field of zero; its kernel
/// set reports a captured clear field of 1, and a clear mask images to 0
/// (the image is not divided by a zero clear field).
#[test]
fn a_fill_outside_the_pupil_captures_a_clear_field_of_one() {
    let ring = Fill(Box::new(|x: f64, y: f64| {
        let r = x.hypot(y);
        if (1.2..=1.5).contains(&r) {
            1.0
        } else {
            0.0
        }
    }));
    let engine = AerialImageEngine::with_settings(
        &ring,
        &optics(),
        GridConfig::new(16, 135.0).unwrap(),
        ImagingSettings::default(),
    )
    .unwrap();
    let d = engine.kernel_diagnostics(0.0, 400.0).unwrap();
    let clear = Mask {
        mask_type: MaskType::Binary,
        features: vec![],
        dark_field: false,
    };
    let img = engine.compute(&clear, 0.0).data;
    assert_eq!(d.clear_field_intensity, 0.0);
    assert!(!d.normalized);
    assert_eq!(d.captured_clear_field, 1.0);
    assert!(img.iter().all(|&v| v == 0.0));
}

/// Engine (every kernel kept) under a uniform disk of radius σ, against the
/// exact Hopkins image of the disk (`hopkins_disk_image`), for the DMD 1- and
/// 2-mirror line gratings at 400 nm, σ 1 to 8 (to 4 for the 2-mirror
/// grating, whose one-period field holds 4× the frequencies). The contrast
/// tolerance, 0.005, is above the largest difference measured here; with a
/// 512 × 512 midpoint source grid instead of the default sampling, the
/// 1-mirror case at σ = 2 falls below 1e-3. Each grating is imaged on one
/// period, the smallest field, to keep the σ = 8 kernel build affordable.
#[test]
fn engine_matches_the_exact_disk_image_beyond_sigma_two() {
    let lambda = 400.0;
    for k in [1usize, 2] {
        let (w, p) = (k as f64 * MIRROR_NM, 2.0 * k as f64 * MIRROR_NM);
        let (grid, x0, xs, mask) = one_period(w, p);
        let sigmas: &[f64] = if k == 1 {
            &[1.0, 2.0, 2.5, 3.0, 4.0, 8.0]
        } else {
            &[1.0, 2.0, 2.5, 3.0, 4.0]
        };
        for &sigma in sigmas {
            let settings = ImagingSettings {
                max_kernels: 100_000,
                ..ImagingSettings::default()
            };
            let engine = AerialImageEngine::with_settings(
                &led(sigma, lambda),
                &optics(),
                grid.clone(),
                settings,
            )
            .unwrap();
            let diag = engine.kernel_diagnostics(0.0, lambda).unwrap();
            let row = engine.compute(&mask, 0.0).data.row(0).to_vec();
            let reference = hopkins_disk_image(&xs, w, p, x0, lambda, sigma);
            let (ce, cr) = (contrast(&row), contrast(&reference));
            println!(
                "{k}-mirror lines: σ {sigma}: engine {ce:.4} ({} points), exact {cr:.4}, difference {:+.4}",
                engine.source_points().len(),
                ce - cr
            );
            assert!((ce - cr).abs() < 0.005);
            assert!((diag.captured_clear_field - 1.0).abs() < 1e-9);
        }
    }
    // The same 1-mirror case at σ = 2 with a 512 × 512 midpoint source grid.
    let (w, p) = (MIRROR_NM, 2.0 * MIRROR_NM);
    let (grid, x0, xs, mask) = one_period(w, p);
    let settings = ImagingSettings {
        max_kernels: 100_000,
        source_points_per_axis: Some(512),
        ..ImagingSettings::default()
    };
    let engine =
        AerialImageEngine::with_settings(&led(2.0, lambda), &optics(), grid, settings).unwrap();
    let row = engine.compute(&mask, 0.0).data.row(0).to_vec();
    let reference = hopkins_disk_image(&xs, w, p, x0, lambda, 2.0);
    let fine = contrast(&row) - contrast(&reference);
    println!(
        "1-mirror lines, σ 2, 512 × 512 source grid ({} points): difference {fine:+.5}",
        engine.source_points().len()
    );
    assert!(fine.abs() < 1e-3);
}

/// One period of the 1:1 grating on 32 pixels, a line centred on a pixel
/// centre: (grid, line centre, pixel centres, mask).
fn one_period(w: f64, p: f64) -> (GridConfig, f64, Vec<f64>, Mask) {
    let grid = GridConfig::new(32, p / 32.0).unwrap();
    let x0 = grid.pixel_nm / 2.0;
    let xs = (0..32)
        .map(|j| -p / 2.0 + (j as f64 + 0.5) * grid.pixel_nm)
        .collect();
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::LineSpace {
            cd: w,
            pitch: p,
            orientation: LineOrientation::Vertical,
            offset: x0,
        }],
        dark_field: true,
    };
    (grid, x0, xs, mask)
}

/// The incoherent imager is the σ → ∞ limit of the Hopkins image of a
/// uniform disk: the exact disk image tends to it (gap below 1e-3 at
/// σ = 512, every pixel), at 400 and 410 nm; and at σ = 8 it is not yet
/// there (gap above 0.01 for 1-mirror lines at 400 nm).
#[test]
fn incoherent_imager_is_the_large_sigma_limit() {
    for lambda in [400.0, 410.0] {
        for k in [1usize, 2] {
            let (w, p) = (k as f64 * MIRROR_NM, 2.0 * k as f64 * MIRROR_NM);
            let (grid, x0, xs, mask) = one_period(w, p);
            let limit = IncoherentImager::new(&led(1.0, lambda), &optics(), grid)
                .unwrap()
                .compute(&mask, 0.0)
                .unwrap()
                .data
                .row(0)
                .to_vec();
            let mut gaps = Vec::new();
            for sigma in [2.0, 8.0, 32.0, 128.0, 512.0] {
                let reference = hopkins_disk_image(&xs, w, p, x0, lambda, sigma);
                let gap = reference
                    .iter()
                    .zip(&limit)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                println!(
                    "λ {lambda}, {k}-mirror lines: σ {sigma}: contrast {:.5} (limit {:.5}), max |I − limit| {gap:.2e}",
                    contrast(&reference),
                    contrast(&limit)
                );
                gaps.push(gap);
            }
            assert!(gaps[4] < 1e-3, "gap at σ = 512: {:.2e}", gaps[4]);
            if k == 1 && lambda == 400.0 {
                assert!(gaps[1] > 0.01, "gap at σ = 8: {:.2e}", gaps[1]);
            }
        }
    }
}

/// `captured_clear_field` is what the retained kernels image a clear mask
/// to: equal to the engine's own clear-mask image, about 0.93 for a σ = 1.9
/// disk with the default 48 kernels on an 8.64 µm field (the case its
/// documentation quotes, where the kernels keep about 0.91 of the trace),
/// and 1 with every kernel (on a 2.16 µm field, to
/// keep the full decomposition affordable).
#[test]
fn captured_clear_field_is_the_clear_mask_image() {
    let clear = Mask {
        mask_type: MaskType::Binary,
        features: vec![],
        dark_field: false,
    };
    let wide = GridConfig::new(64, 135.0).unwrap();
    let small = GridConfig::new(16, 135.0).unwrap();
    for (sigma, grid, settings) in [
        (1.9, &wide, ImagingSettings::default()),
        (0.5, &wide, ImagingSettings::default()),
        (
            1.9,
            &small,
            ImagingSettings {
                max_kernels: 100_000,
                ..ImagingSettings::default()
            },
        ),
    ] {
        let engine = AerialImageEngine::with_settings(
            &led(sigma, 400.0),
            &optics(),
            grid.clone(),
            settings.clone(),
        )
        .unwrap();
        let d = engine.kernel_diagnostics(0.0, 400.0).unwrap();
        let img = engine.compute(&clear, 0.0).data;
        let spread = img
            .iter()
            .map(|v| (v - d.captured_clear_field).abs())
            .fold(0.0, f64::max);
        println!(
            "σ {sigma}, max_kernels {}: {} kernels, captured clear field {:.6}, clear image within {spread:.1e} of it",
            settings.max_kernels, d.num_kernels, d.captured_clear_field
        );
        assert!(spread < 1e-12);
        if settings.max_kernels > 1000 {
            assert!((d.captured_clear_field - 1.0).abs() < 1e-9);
        }
        if sigma == 1.9 && settings.max_kernels == 48 && grid.size == 64 {
            assert!((d.captured_clear_field - 0.93).abs() < 0.005);
            assert!((d.captured_energy_fraction - 0.91).abs() < 0.005);
        }
    }
}

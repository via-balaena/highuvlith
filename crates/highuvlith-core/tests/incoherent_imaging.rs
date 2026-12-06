//! The incoherent-limit imager (`incoherent::IncoherentImager`) against
//! references computed here, never from the code under test: closed forms
//! (the incoherent MTF of a circular pupil, Fourier series of line
//! gratings), a one-dimensional reduction of the defocused OTF, a polar
//! quadrature of the pupil autocorrelation, overlap areas of disks for an
//! obscured pupil. One test, of how the OTF is laid out on the grid, takes
//! `H` at each order from the imager's own single-frequency quadrature,
//! which the polar quadrature holds. The Hopkins engine's approach to this
//! limit as σ grows is in `tests/overfilled_source_sampling.rs`.
//!
//! The stepper numbers are those Tentzhen's fab page compares: NA 0.25 and
//! mirrors 0.54 µm apart at the wafer (Toronto Hacker Fab's design), at
//! 400 nm (Toronto's LED) and 410 nm (Hacker Fab's stepper).

use std::f64::consts::PI;

use highuvlith_core::incoherent::IncoherentImager;
use highuvlith_core::mask::{LineOrientation, Mask, MaskFeature, MaskType};
use highuvlith_core::optics::schwarzschild::SchwarzschildObjective;
use highuvlith_core::optics::{Apodization, OpticalSystem, ProjectionOptics};
use highuvlith_core::source::{IlluminationShape, LithographySource, SpectralShape, VuvSource};
use highuvlith_core::types::{Complex64, GridConfig};
use ndarray::Array2;

const NA: f64 = 0.25;
const MIRROR_NM: f64 = 540.0;

/// A narrow-band source at `wavelength_nm` (its fill is not used by the
/// imager; the engine tests set `sigma`).
fn led(wavelength_nm: f64, sigma: f64) -> VuvSource {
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

/// NA 0.25, no flare, no chromatic aberration.
fn optics() -> ProjectionOptics {
    let mut o = ProjectionOptics::new(NA).unwrap();
    o.flare_fraction = 0.0;
    o.axial_chromatic_nm_per_pm = 0.0;
    o
}

fn imager(wavelength_nm: f64, o: &ProjectionOptics, grid: &GridConfig) -> IncoherentImager {
    IncoherentImager::new(&led(wavelength_nm, 1.0), o, grid.clone()).unwrap()
}

/// Incoherent MTF of a clear circular pupil at `nu = f / (2 NA / λ)`.
fn mtf(nu: f64) -> f64 {
    if nu >= 1.0 {
        0.0
    } else {
        2.0 / PI * (nu.acos() - nu * (1.0 - nu * nu).sqrt())
    }
}

fn sinc(u: f64) -> f64 {
    if u == 0.0 {
        1.0
    } else {
        u.sin() / u
    }
}

/// Pixel-centre positions `-L/2 + (j + 1/2) p`.
fn pixel_centres(g: &GridConfig) -> Vec<f64> {
    let l = g.field_size_nm();
    (0..g.size)
        .map(|j| -l / 2.0 + (j as f64 + 0.5) * g.pixel_nm)
        .collect()
}

/// Dark-field grating of clear lines `w` wide on pitch `p`, one centred at `x0`.
fn grating(w: f64, p: f64, x0: f64) -> Mask {
    Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::LineSpace {
            cd: w,
            pitch: p,
            orientation: LineOrientation::Vertical,
            offset: x0,
        }],
        dark_field: true,
    }
}

/// Incoherent image of that grating in focus (unaberrated pupil):
/// `Σ_q c_q·MTF(|q|/(p·2NA/λ))·e^{2πiq(x − x0)/p}`, `c_q = (w/p)·sinc(πqw/p)`.
fn grating_closed_form(xs: &[f64], w: f64, p: f64, x0: f64, lambda: f64) -> Vec<f64> {
    let band = 2.0 * NA / lambda;
    let qmax = (band * p).ceil() as i64 + 1;
    xs.iter()
        .map(|&x| {
            (-qmax..=qmax)
                .map(|q| {
                    let c = w / p * sinc(PI * q as f64 * w / p);
                    c * mtf((q as f64).abs() / (p * band))
                        * (2.0 * PI * q as f64 * (x - x0) / p).cos()
                })
                .sum()
        })
        .collect()
}

fn contrast(v: &[f64]) -> f64 {
    let mx = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
    (mx - mn) / (mx + mn)
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Simpson's rule on `[a, b]` with `n` (even) intervals.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for k in 1..n {
        s += f(a + k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    s * h / 3.0
}

/// Gauss–Legendre nodes/weights on [a, b], written out here (Newton on the
/// Legendre recurrence) so the reference does not share the module's.
fn gauss(n: usize, a: f64, b: f64) -> Vec<(f64, f64)> {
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
            let w = 2.0 / ((1.0 - z * z) * dp * dp);
            (0.5 * (b - a) * z + 0.5 * (a + b), 0.5 * (b - a) * w)
        })
        .collect()
}

/// Pupil autocorrelation `∫ P(ρ + δ) P*(ρ) d²ρ / ∫ |P|²` in polar
/// coordinates about the lens's centre `m = −δ/2`, for `|δ| < 2`. The lens
/// (`|ρ| ≤ 1` and `|ρ + δ| ≤ 1`) is convex and holds `m`, so each ray from
/// `m` leaves it at `r(α) = −|b| + √(b² + 1 − |δ|²/4)`, `b = (δ/2)·â`: at the
/// shifted circle where `b > 0`, at the unit circle where `b < 0`. The
/// angles are split where `b = 0`, at `arg δ ± π/2`.
fn lens_polar_otf(o: &dyn OpticalSystem, dx: f64, dy: f64, z: f64, lambda: f64) -> Complex64 {
    let integral = |sx: f64, sy: f64| -> Complex64 {
        let d = sx.hypot(sy);
        assert!(d < 2.0);
        let a0 = sy.atan2(sx);
        let (mx, my) = (-0.5 * sx, -0.5 * sy);
        let mut acc = Complex64::new(0.0, 0.0);
        for lo in [a0 - 0.5 * PI, a0 + 0.5 * PI] {
            for (alpha, wa) in gauss(96, lo, lo + PI) {
                let (ca, sa) = (alpha.cos(), alpha.sin());
                let b = 0.5 * (sx * ca + sy * sa);
                let rmax = -b.abs() + (b * b + 1.0 - 0.25 * d * d).sqrt();
                for (r, wr) in gauss(96, 0.0, rmax) {
                    let (x, y) = (mx + r * ca, my + r * sa);
                    let v = o.pupil_function(x + sx, y + sy, z, lambda)
                        * o.pupil_function(x, y, z, lambda).conj();
                    acc += wa * wr * r * v;
                }
            }
        }
        acc
    };
    integral(dx, dy) / integral(0.0, 0.0).re
}

// ===================================================================== OTF

/// In focus, unaberrated: H = (2/π)(acos ν − ν√(1 − ν²)) at every frequency
/// and direction; H = 0 from 2NA/λ on.
#[test]
fn otf_of_a_clear_pupil_is_the_closed_form() {
    let grid = GridConfig::new(64, 33.75).unwrap();
    let o = optics();
    let im = imager(400.0, &o, &grid);
    let band = 2.0 * NA / 400.0;
    let mut worst: f64 = 0.0;
    for nu in [0.0, 0.05, 0.1937, 0.37, 0.5, 0.741, 0.9, 0.999] {
        for angle in [0.0f64, 0.3, 1.1, 2.5, 4.0] {
            let f = nu * band;
            let (h, order, change) = im
                .transfer_function(f * angle.cos(), f * angle.sin(), 0.0, 400.0)
                .unwrap();
            worst = worst.max((h - mtf(nu)).norm());
            assert!(
                order >= 32 && change <= 1e-10,
                "order {order}, change {change}"
            );
        }
    }
    println!("max |H − MTF| over ν and direction: {worst:.2e}");
    assert!(worst < 1e-12);
    for nu in [1.0, 1.2] {
        let (h, _, _) = im.transfer_function(nu * band, 0.0, 0.0, 400.0).unwrap();
        assert_eq!(h, Complex64::new(0.0, 0.0));
    }
}

/// Paraxial defocus `Φ = kρ²`, `k = π z NA²/λ`: the autocorrelation reduces
/// to `(4/π) ∫₀^{acos(d/2)} sin²φ · cos(2kd(cos φ − d/2)) dφ` with
/// `d = 2ν` (the exponent `k(|ρ+δ|² − |ρ|²)` is linear across the lens).
#[test]
fn defocused_otf_matches_the_one_dimensional_reduction() {
    let grid = GridConfig::new(64, 33.75).unwrap();
    let mut o = optics();
    o.paraxial_defocus = true;
    let im = imager(400.0, &o, &grid);
    let band = 2.0 * NA / 400.0;
    let mut worst: f64 = 0.0;
    let mut highest = 0;
    for z in [1000.0, 3200.0, 6000.0, 10_000.0, 20_000.0, 100_000.0] {
        let k = PI * z * NA * NA / 400.0;
        for nu in [0.1f64, 0.37, 0.741, 0.9] {
            let d = 2.0 * nu;
            let phi1 = (0.5 * d).acos();
            let reference = 4.0 / PI
                * simpson(
                    |phi| phi.sin().powi(2) * (2.0 * k * d * (phi.cos() - 0.5 * d)).cos(),
                    0.0,
                    phi1,
                    20_000,
                );
            let (h, order, change) = im.transfer_function(nu * band, 0.0, z, 400.0).unwrap();
            println!("z {z} nm, ν {nu}: H {:.12} ({order}, change {change:.1e}), reference {reference:.12}", h.re);
            // Below the largest order, the doubling stopped because two
            // orders agreed to 1e-10.
            assert!(
                order == 256 || change <= 1e-10,
                "order {order}, change {change:.1e}"
            );
            worst = worst.max((h - reference).norm());
            highest = highest.max(order);
        }
    }
    assert!(worst < 1e-9, "max |H − reference| {worst:.2e}");
    // 100 µm of defocus (about 49 rad at the rim) needs the order doubled
    // past 32, so the doubling itself is exercised.
    assert!(highest >= 64, "highest order used {highest}");
}

/// Exact defocus, and an aberrated, apodized pupil (complex H), against the
/// polar quadrature about the lens's centre, out to ν = 0.97 (97 % of the
/// band); and H(−z) = H(z) for a pupil with defocus only.
#[test]
fn otf_matches_polar_quadrature_with_defocus_and_aberrations() {
    let grid = GridConfig::new(64, 33.75).unwrap();
    let band = 2.0 * NA / 400.0;
    let mut aberrated = optics();
    aberrated.zernike_coefficients = vec![(5, 0.05), (7, 0.08), (9, -0.04)];
    aberrated.apodization = Apodization::Gaussian { alpha: 0.3 };
    let mut worst: f64 = 0.0;
    for (clear, o) in [(true, optics()), (false, aberrated)] {
        let im = imager(400.0, &o, &grid);
        for z in [0.0, 3200.0, 6000.0, 10_000.0] {
            for (nu, angle) in [
                (0.185, 0.0),
                (0.37, 0.7),
                (0.45, 2.0),
                (0.6, 1.2),
                (0.741, 3.5),
                (0.9, 5.0),
                (0.97, 0.3),
            ] {
                let (dx, dy) = (2.0 * nu * f64::cos(angle), 2.0 * nu * f64::sin(angle));
                let reference = lens_polar_otf(&o, dx, dy, z, 400.0);
                if clear && z == 0.0 {
                    // The reference's own check: the clear pupil's MTF.
                    assert!((reference - mtf(nu)).norm() < 1e-12, "ν {nu}: {reference}");
                }
                let (h, order, change) = im
                    .transfer_function(nu * band * angle.cos(), nu * band * angle.sin(), z, 400.0)
                    .unwrap();
                assert!(
                    order == 256 || change <= 1e-10,
                    "order {order}, change {change:.1e}"
                );
                worst = worst.max((h - reference).norm());
            }
        }
    }
    println!("max |H − polar reference|: {worst:.2e}");
    assert!(worst < 1e-12);

    let im = imager(400.0, &optics(), &grid);
    for z in [3200.0, 10_000.0] {
        for nu in [0.37, 0.741] {
            let (plus, _, _) = im.transfer_function(nu * band, 0.0, z, 400.0).unwrap();
            let (minus, _, _) = im.transfer_function(nu * band, 0.0, -z, 400.0).unwrap();
            assert!((plus - minus).norm() < 1e-13 && plus.im.abs() < 1e-13);
        }
    }
}

// ================================================================== images

/// A clear mask images to 1 at every pixel: in and out of focus, with
/// aberrations and apodization, at 400 and 410 nm.
#[test]
fn clear_mask_images_to_one() {
    let grid = GridConfig::new(64, 67.5).unwrap();
    let clear = Mask {
        mask_type: MaskType::Binary,
        features: vec![],
        dark_field: false,
    };
    let mut aberrated = optics();
    aberrated.zernike_coefficients = vec![(7, 0.1)];
    aberrated.apodization = Apodization::Gaussian { alpha: 0.5 };
    for o in [optics(), aberrated] {
        for lambda in [400.0, 410.0] {
            let im = imager(lambda, &o, &grid);
            for z in [0.0, 6000.0] {
                let img = im.compute(&clear, z).unwrap().data;
                let worst = img.iter().map(|v| (v - 1.0).abs()).fold(0.0, f64::max);
                assert!(
                    worst < 1e-12,
                    "λ {lambda}, z {z}: clear image off 1 by {worst:.2e}"
                );
            }
        }
    }
}

/// The DMD's 1:1 line gratings, 1 to 4 mirrors wide, at 400 and 410 nm:
/// the whole image row equals the closed-form Fourier sum at every pixel.
/// The contrast printed is (max − min)/(max + min) over the pixels, which
/// include the line and space centres; for 4-mirror lines the brightest point is not the
/// line centre (the 3rd and 5th orders pass), so the centre-to-centre
/// contrast is printed too.
#[test]
fn dmd_line_gratings_match_the_closed_form() {
    // (mirrors per line, pixels): every pitch divides the field, and the
    // line and space centres fall on pixel centres.
    let cases = [
        (1usize, GridConfig::new(512, 33.75).unwrap()),
        (2, GridConfig::new(512, 33.75).unwrap()),
        (3, GridConfig::new(256, 50.625).unwrap()),
        (4, GridConfig::new(512, 33.75).unwrap()),
    ];
    for lambda in [400.0, 410.0] {
        for (k, grid) in &cases {
            let w = *k as f64 * MIRROR_NM;
            let p = 2.0 * w;
            let x0 = grid.pixel_nm / 2.0;
            let im = imager(lambda, &optics(), grid);
            let img = im.compute(&grating(w, p, x0), 0.0).unwrap().data;
            let row: Vec<f64> = img.row(0).to_vec();
            let reference = grating_closed_form(&pixel_centres(grid), w, p, x0, lambda);
            let peak = grating_closed_form(&[x0], w, p, x0, lambda)[0];
            let trough = grating_closed_form(&[x0 + p / 2.0], w, p, x0, lambda)[0];
            let closed = (peak - trough) / (peak + trough);
            let err = max_diff(&row, &reference);
            let rows_equal = img
                .rows()
                .into_iter()
                .all(|r| max_diff(r.as_slice().unwrap(), &row) == 0.0);
            println!(
                "λ {lambda}: {k}-mirror lines (pitch {p}): contrast {:.5} (closed form at the same pixels {:.5}; centre to centre {closed:.5}), max |I − closed form| {err:.2e}",
                contrast(&row),
                contrast(&reference)
            );
            assert!(err < 1e-12, "image off the closed form by {err:.2e}");
            assert!((contrast(&row) - contrast(&reference)).abs() < 1e-12);
            assert!(rows_equal, "lines along y must image the same in every row");
        }
    }
}

/// Area where disks of radii `r1` and `r2`, centres `d` apart, overlap.
fn disk_overlap(r1: f64, r2: f64, d: f64) -> f64 {
    if d >= r1 + r2 {
        return 0.0;
    }
    if d <= (r1 - r2).abs() {
        return PI * r1.min(r2).powi(2);
    }
    let a1 = ((d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1))
        .clamp(-1.0, 1.0)
        .acos();
    let a2 = ((d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2))
        .clamp(-1.0, 1.0)
        .acos();
    let k = ((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)).max(0.0);
    r1 * r1 * a1 + r2 * r2 * a2 - 0.5 * k.sqrt()
}

/// A pupil with a central obscuration (Schwarzschild objective, uniform
/// annulus ε < ρ ≤ 1, in focus) against the annulus's OTF from overlap
/// areas of disks. The obscuration's edges lie inside the lens, which the
/// quadrature does not split at: the order reaches 256 at every frequency
/// tested without two orders agreeing to 1e-10, `H` is within 1e-3 of the
/// closed form, and the reported change is below the true error at exactly
/// one of the 18 frequencies (what the module documentation says).
#[test]
fn obscured_pupil_otf_is_within_1e_3_without_converging() {
    let grid = GridConfig::new(64, 67.5).unwrap();
    let mut worst_overall: f64 = 0.0;
    let mut change_below_error = 0;
    for eps in [0.25, 0.3] {
        let o = SchwarzschildObjective {
            numerical_aperture: NA,
            obscuration_ratio: eps,
            reduction_ratio: 10.0,
            mirror_reflectivity: 1.0,
            flare: 0.0,
            paraxial_defocus: false,
            multilayer: None,
        };
        let im = IncoherentImager::new(&led(400.0, 1.0), &o, grid.clone()).unwrap();
        let band = 2.0 * NA / 400.0;
        let annulus = PI * (1.0 - eps * eps);
        for nu in [0.01, 0.1, 0.2, 0.3, 0.37, 0.45, 0.6, 0.75, 0.9] {
            let d = 2.0 * nu;
            let reference = (disk_overlap(1.0, 1.0, d) - 2.0 * disk_overlap(1.0, eps, d)
                + disk_overlap(eps, eps, d))
                / annulus;
            let (h, order, change) = im.transfer_function(nu * band, 0.0, 0.0, 400.0).unwrap();
            let err = (h - reference).norm();
            println!(
                "ε {eps}, ν {nu}: H {:.10} vs {reference:.10}, error {err:.1e} (order {order}, change {change:.1e})",
                h.re
            );
            worst_overall = worst_overall.max(err);
            assert_eq!(order, 256, "ε {eps}, ν {nu}: stopped at order {order}");
            assert!(change > 1e-10);
            if change < err {
                change_below_error += 1;
            }
        }
    }
    println!("worst {worst_overall:.2e}; change below the error at {change_below_error} of 18");
    assert!(worst_overall < 1e-3);
    assert_eq!(change_below_error, 1);
}

/// An aberrated pupil (coma, astigmatism, trefoil: H complex and not
/// symmetric) images gratings along x and along y as
/// `Σ_q c_q·H(q/p)·e^{2πiq(x − x0)/p}`, with each order's H from the
/// single-frequency quadrature (itself held to the polar reference above):
/// this checks the imager's table of H on the grid, its mirrored half and
/// its axes.
#[test]
fn aberrated_grating_images_use_h_at_each_order() {
    let grid = GridConfig::new(256, 33.75).unwrap();
    let mut o = optics();
    o.zernike_coefficients = vec![(5, 0.04), (6, -0.03), (7, 0.08), (8, 0.05), (10, 0.03)];
    let im = imager(400.0, &o, &grid);
    let (w, p) = (2.0 * MIRROR_NM, 4.0 * MIRROR_NM);
    let x0 = 3.0 * grid.pixel_nm / 2.0;
    let xs = pixel_centres(&grid);
    let band = 2.0 * NA / 400.0;
    let qmax = (band * p).ceil() as i64;
    for (orientation, along_x) in [
        (LineOrientation::Vertical, true),
        (LineOrientation::Horizontal, false),
    ] {
        let mask = Mask {
            mask_type: MaskType::Binary,
            features: vec![MaskFeature::LineSpace {
                cd: w,
                pitch: p,
                orientation,
                offset: x0,
            }],
            dark_field: true,
        };
        let img = im.compute(&mask, 2000.0).unwrap().data;
        let h: Vec<(i64, Complex64)> = (-qmax..=qmax)
            .map(|q| {
                let f = q as f64 / p;
                let (fx, fy) = if along_x { (f, 0.0) } else { (0.0, f) };
                (q, im.transfer_function(fx, fy, 2000.0, 400.0).unwrap().0)
            })
            .collect();
        let reference: Vec<f64> = xs
            .iter()
            .map(|&x| {
                h.iter()
                    .map(|&(q, hq)| {
                        let c = w / p * sinc(PI * q as f64 * w / p);
                        (c * hq * Complex64::from_polar(1.0, 2.0 * PI * q as f64 * (x - x0) / p)).re
                    })
                    .sum()
            })
            .collect();
        let profile: Vec<f64> = if along_x {
            img.row(0).to_vec()
        } else {
            img.column(0).to_vec()
        };
        let err = max_diff(&profile, &reference);
        let asym = (0..20)
            .map(|j| (reference[128 + j] - reference[128 - j]).abs())
            .fold(0.0, f64::max);
        println!("aberrated, lines {orientation:?}: max |I − Σ c H| {err:.2e} (image asymmetry {asym:.3})");
        assert!(err < 1e-12);
        assert!(
            asym > 1e-3,
            "the aberrations must make the image asymmetric for this to test anything"
        );
    }
}

/// An aberrated pupil images a 2-D lattice of rectangles as
/// `Σ_{m,n} c_mn·H(m/p_x, n/p_y)·e^{2πi(m(x − x₀)/p_x + n(y − y₀)/p_y)}`
/// at every pixel, with each order's H from the single-frequency
/// quadrature: this checks the table's mirrored half off the axes, where
/// both frequency components are non-zero.
#[test]
fn aberrated_rect_array_images_use_h_at_each_order() {
    let grid = GridConfig::new(128, 33.75).unwrap();
    let mut o = optics();
    o.zernike_coefficients = vec![(5, 0.04), (6, -0.03), (7, 0.08), (8, 0.05), (10, 0.03)];
    let im = imager(400.0, &o, &grid);
    let (w, h, px, py) = (900.0, 500.0, 2160.0, 1440.0);
    let (x0, y0) = (3.0 * grid.pixel_nm, -5.0 * grid.pixel_nm);
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::RectArray {
            w,
            h,
            pitch_x: px,
            pitch_y: py,
            offset_x: x0,
            offset_y: y0,
        }],
        dark_field: true,
    };
    let z = 2000.0;
    let img = im.compute(&mask, z).unwrap().data;
    let band = 2.0 * NA / 400.0;
    let (mmax, nmax) = ((band * px).ceil() as i64, (band * py).ceil() as i64);
    let mut orders: Vec<(i64, i64, Complex64)> = Vec::new();
    for m in -mmax..=mmax {
        for n in -nmax..=nmax {
            let (fx, fy) = (m as f64 / px, n as f64 / py);
            let hmn = im.transfer_function(fx, fy, z, 400.0).unwrap().0;
            let c = w / px * sinc(PI * m as f64 * w / px) * h / py * sinc(PI * n as f64 * h / py);
            orders.push((m, n, c * hmn));
        }
    }
    let diagonal = orders
        .iter()
        .filter(|&&(m, n, v)| m != 0 && n != 0 && v.im.abs() > 1e-3)
        .count();
    let xs = pixel_centres(&grid);
    let mut worst: f64 = 0.0;
    for (i, &y) in xs.iter().enumerate() {
        for (j, &x) in xs.iter().enumerate() {
            let reference: f64 = orders
                .iter()
                .map(|&(m, n, v)| {
                    let phase = 2.0 * PI * (m as f64 * (x - x0) / px + n as f64 * (y - y0) / py);
                    (v * Complex64::from_polar(1.0, phase)).re
                })
                .sum();
            worst = worst.max((img[[i, j]] - reference).abs());
        }
    }
    println!(
        "rect array, aberrated: max |I − Σ c H| {worst:.2e} ({diagonal} complex off-axis orders)"
    );
    assert!(diagonal >= 4, "the test needs complex H off the axes");
    assert!(worst < 1e-12);
}

/// Defocus: images at ±z are the same (pupil with defocus only), and the
/// line grating's contrast falls off focus.
#[test]
fn through_focus_is_symmetric_and_contrast_falls() {
    let grid = GridConfig::new(512, 33.75).unwrap();
    let im = imager(400.0, &optics(), &grid);
    let mask = grating(2.0 * MIRROR_NM, 4.0 * MIRROR_NM, grid.pixel_nm / 2.0);
    let zs = [-6000.0, -3200.0, 0.0, 3200.0, 6000.0];
    let images = im.compute_through_focus(&mask, &zs).unwrap();
    let c: Vec<f64> = images
        .iter()
        .map(|g| contrast(g.data.row(0).as_slice().unwrap()))
        .collect();
    println!("2-mirror lines, contrast at z = {zs:?}: {c:?}");
    for (a, b) in [(0usize, 4usize), (1, 3)] {
        let d = images[a]
            .data
            .iter()
            .zip(images[b].data.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(d < 1e-12, "images at ±z differ by {d:.2e}");
    }
    assert!(c[2] > c[3] && c[3] > c[4]);
}

// ======================================================= intensity maps

/// Mirror bitmap on a pixel grid: 16 × 16 pixels per 540 nm mirror.
fn bitmap(seed: u64, mirrors: usize) -> Vec<Vec<bool>> {
    let mut s = seed;
    (0..mirrors)
        .map(|_| {
            (0..mirrors)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (s >> 33) % 2 == 1
                })
                .collect()
        })
        .collect()
}

fn bitmap_map(bits: &[Vec<bool>], px: usize) -> Array2<f64> {
    let n = bits.len() * px;
    Array2::from_shape_fn(
        (n, n),
        |(i, j)| if bits[i / px][j / px] { 1.0 } else { 0.0 },
    )
}

fn bitmap_mask(bits: &[Vec<bool>], grid: &GridConfig) -> Mask {
    let half = grid.field_size_nm() / 2.0;
    let mut features = Vec::new();
    for (r, row) in bits.iter().enumerate() {
        for (c, &on) in row.iter().enumerate() {
            if on {
                features.push(MaskFeature::Rect {
                    x: -half + (c as f64 + 0.5) * MIRROR_NM,
                    y: -half + (r as f64 + 0.5) * MIRROR_NM,
                    w: MIRROR_NM,
                    h: MIRROR_NM,
                });
            }
        }
    }
    Mask {
        mask_type: MaskType::Binary,
        features,
        dark_field: true,
    }
}

/// A DMD frame given as a pixel intensity map images exactly as the same
/// frame drawn as mirror rectangles (the pixel transfer makes the map's
/// spectrum the rectangles' exact one).
#[test]
fn intensity_map_equals_the_mirror_rectangles() {
    let grid = GridConfig::new(128, MIRROR_NM / 16.0).unwrap();
    let bits = bitmap(7, 8);
    let im = imager(400.0, &optics(), &grid);
    let from_map = im
        .compute_from_intensity(&bitmap_map(&bits, 16), 0.0)
        .unwrap()
        .data;
    let from_mask = im.compute(&bitmap_mask(&bits, &grid), 0.0).unwrap().data;
    let d = from_map
        .iter()
        .zip(from_mask.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("map vs rectangles: max difference {d:.2e}");
    assert!(d < 1e-12);
}

/// Incoherent imaging is linear in intensity: the image of the average of
/// binary frames (a PWM gray level) is the average of their images.
#[test]
fn time_averaged_frames_image_as_their_average() {
    let grid = GridConfig::new(128, MIRROR_NM / 16.0).unwrap();
    let im = imager(400.0, &optics(), &grid);
    let frames: Vec<Array2<f64>> = (0..4).map(|s| bitmap_map(&bitmap(s + 11, 8), 16)).collect();
    let mean_map = frames
        .iter()
        .fold(Array2::<f64>::zeros((128, 128)), |a, f| a + f)
        / 4.0;
    let of_mean = im.compute_from_intensity(&mean_map, 3200.0).unwrap().data;
    let mean_of = frames
        .iter()
        .map(|f| im.compute_from_intensity(f, 3200.0).unwrap().data)
        .fold(Array2::<f64>::zeros((128, 128)), |a, i| a + i)
        / 4.0;
    let d = of_mean
        .iter()
        .zip(mean_of.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(d < 1e-13, "linearity off by {d:.2e}");
}

/// What the imager refuses.
#[test]
fn refuses_what_it_cannot_image() {
    let grid = GridConfig::new(64, 67.5).unwrap();
    let im = imager(400.0, &optics(), &grid);
    let att = Mask {
        mask_type: MaskType::AttenuatedPSM {
            transmission: 0.06,
            phase_deg: 180.0,
        },
        features: vec![MaskFeature::Rect {
            x: 0.0,
            y: 0.0,
            w: 500.0,
            h: 500.0,
        }],
        dark_field: false,
    };
    assert!(im.compute(&att, 0.0).is_err());
    let gray = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::GrayRect {
            x: 0.0,
            y: 0.0,
            w: 500.0,
            h: 500.0,
            transmittance: 0.5,
        }],
        dark_field: true,
    };
    assert!(im.compute(&gray, 0.0).is_err());
    let bad_rect = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::Rect {
            x: 0.0,
            y: 0.0,
            w: f64::NAN,
            h: 500.0,
        }],
        dark_field: true,
    };
    assert!(
        im.compute(&bad_rect, 0.0).is_err(),
        "an invalid feature is an error, not dropped"
    );
    let mut map = Array2::<f64>::zeros((64, 64));
    map[[3, 3]] = -0.1;
    assert!(im.compute_from_intensity(&map, 0.0).is_err());
    map[[3, 3]] = f64::NAN;
    assert!(im.compute_from_intensity(&map, 0.0).is_err());
    assert!(im
        .compute_from_intensity(&Array2::zeros((32, 32)), 0.0)
        .is_err());
    assert!(IncoherentImager::new(
        &led(400.0, 1.0),
        &optics(),
        GridConfig {
            size: 48,
            pixel_nm: 50.0
        }
    )
    .is_err());
}

/// An optic whose pupil is non-zero beyond its cutoff is refused: the
/// quadrature covers |ρ| ≤ 1 only.
#[test]
fn refuses_a_pupil_beyond_its_cutoff() {
    #[derive(Clone)]
    struct Wide;
    impl OpticalSystem for Wide {
        fn pupil_function(&self, x: f64, y: f64, _: f64, _: f64) -> Complex64 {
            if x.hypot(y) <= 1.2 {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            }
        }
        fn na(&self) -> f64 {
            NA
        }
        fn reduction(&self) -> f64 {
            10.0
        }
        fn flare_fraction(&self) -> f64 {
            0.0
        }
        fn clone_box(&self) -> Box<dyn OpticalSystem> {
            Box::new(self.clone())
        }
    }
    let grid = GridConfig::new(64, 67.5).unwrap();
    assert!(IncoherentImager::new(&led(400.0, 1.0), &Wide, grid).is_err());
}

/// The Nyquist flag: the OTF band `2NA/λ` fits the grid only for pixels
/// of at most `λ/(4NA)` = 400 nm here.
#[test]
fn nyquist_flag() {
    for (pixel, flagged) in [(399.0, false), (400.0, false), (401.0, true)] {
        let grid = GridConfig::new(64, pixel).unwrap();
        let im = imager(400.0, &optics(), &grid);
        let d = im.otf_diagnostics(0.0, 400.0).unwrap();
        assert_eq!(d.support_exceeds_nyquist, flagged, "pixel {pixel}");
        assert!((d.pupil_transmission - 1.0).abs() < 1e-13);
        // Each grid frequency with |g| < 2·NA/λ once, the Nyquist row and
        // column (index −n/2, where +n/2 and −n/2 fall on one bin) left out.
        let reach = 2.0 * NA / 400.0 * 64.0 * pixel;
        let signed = |k: i64| if k < 32 { k } else { k - 64 };
        let count = (0..64i64)
            .flat_map(|i| (0..64i64).map(move |j| (signed(i), signed(j))))
            .filter(|&(ky, kx)| kx != -32 && ky != -32 && (kx as f64).hypot(ky as f64) < reach)
            .count();
        assert_eq!(d.num_frequencies, count, "pixel {pixel}");
    }
}

/// The spectrum: `Σ_i w_i I_i` at each sample's wavelength and chromatic
/// focus, against images from separate single-wavelength imagers; with and
/// without chromatic aberration (without it, every wavelength shares one
/// focus plane, so their OTFs must still be told apart).
#[test]
fn multiwavelength_is_the_weighted_sum_of_single_wavelength_images() {
    let grid = GridConfig::new(256, 33.75).unwrap();
    let mask = grating(MIRROR_NM, 2.0 * MIRROR_NM, grid.pixel_nm / 2.0);
    for chromatic in [0.2, 0.0] {
        let mut o = optics();
        o.axial_chromatic_nm_per_pm = chromatic; // 0.2: 0.2 µm of focus per nm
        let source = VuvSource {
            spectral_samples: 7,
            ..led(405.0, 1.0)
        };
        let im = IncoherentImager::new(&source, &o, grid.clone()).unwrap();
        let total = im.compute_multiwavelength(&mask, 1000.0).unwrap().data;
        let samples = im.spectral_samples().to_vec();
        assert_eq!(samples.len(), 7);
        assert!((samples.iter().map(|s| s.1).sum::<f64>() - 1.0).abs() < 1e-14);
        let mut reference = Array2::<f64>::zeros((256, 256));
        for (wl, w) in samples {
            let z = 1000.0 + chromatic * (wl - 405.0) * 1000.0;
            let single = imager(wl, &o, &grid).compute(&mask, z).unwrap().data;
            reference.scaled_add(w, &single);
        }
        let d = total
            .iter()
            .zip(reference.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            d < 1e-13,
            "chromatic {chromatic}: spectrum vs single-wavelength sum: {d:.2e}"
        );
    }
}

/// Spectral weights: (wavelength in nm, weight).
type Weights = Vec<(f64, f64)>;

/// A source with the spectral weights given.
struct Lines(Weights);

impl LithographySource for Lines {
    fn wavelength_nm(&self) -> f64 {
        405.0
    }
    fn bandwidth_pm(&self) -> f64 {
        0.0
    }
    fn intensity_at(&self, _: f64, _: f64) -> f64 {
        1.0
    }
    fn spectral_weights(&self) -> Weights {
        self.0.clone()
    }
}

/// The imager's spectrum is the source's weights with the non-finite and
/// non-positive ones left out, normalized to sum 1; with none left, the
/// centre wavelength alone. A clear mask then images to 1 through the
/// whole spectrum.
#[test]
fn spectral_samples_are_the_source_weights_normalized() {
    let grid = GridConfig::new(64, 67.5).unwrap();
    let cases: [(Weights, Weights); 4] = [
        (
            vec![
                (400.0, 3.0),
                (410.0, 1.0),
                (420.0, 0.0),
                (430.0, f64::NAN),
                (f64::NAN, 1.0),
            ],
            vec![(400.0, 0.75), (410.0, 0.25)],
        ),
        (vec![], vec![(405.0, 1.0)]),
        (vec![(400.0, 0.0), (410.0, -1.0)], vec![(405.0, 1.0)]),
        (vec![(400.0, 2.0), (410.0, -1.0)], vec![(400.0, 1.0)]),
    ];
    let clear = Mask {
        mask_type: MaskType::Binary,
        features: vec![],
        dark_field: false,
    };
    for (given, expected) in cases {
        let im = IncoherentImager::new(&Lines(given.clone()), &optics(), grid.clone()).unwrap();
        assert_eq!(im.spectral_samples(), expected.as_slice(), "{given:?}");
        let img = im.compute_multiwavelength(&clear, 0.0).unwrap().data;
        let worst = img.iter().map(|v| (v - 1.0).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-12, "{given:?}: clear image off 1 by {worst:.2e}");
    }
}

/// A clear pupil of NA 0.25 whose amplitude depends on the wavelength,
/// `1 − (λ − 400 nm)/20 nm`: its transmission at 410 nm is 1/4 of that at
/// 400 nm.
#[derive(Clone)]
struct Tinted;

impl Tinted {
    fn amplitude(lambda: f64) -> f64 {
        1.0 - (lambda - 400.0) / 20.0
    }
}

impl OpticalSystem for Tinted {
    fn pupil_function(&self, x: f64, y: f64, _: f64, lambda: f64) -> Complex64 {
        if x.hypot(y) <= 1.0 {
            Complex64::new(Self::amplitude(lambda), 0.0)
        } else {
            Complex64::new(0.0, 0.0)
        }
    }
    fn na(&self) -> f64 {
        NA
    }
    fn reduction(&self) -> f64 {
        10.0
    }
    fn flare_fraction(&self) -> f64 {
        0.0
    }
    fn clone_box(&self) -> Box<dyn OpticalSystem> {
        Box::new(self.clone())
    }
}

/// Two lines, 400 and 410 nm, in equal parts, under a uniform disk of
/// radius `sigma` (the engine's fill; the imager uses only the lines).
struct TwoLines {
    sigma: f64,
}

impl LithographySource for TwoLines {
    fn wavelength_nm(&self) -> f64 {
        405.0
    }
    fn bandwidth_pm(&self) -> f64 {
        10_000.0
    }
    fn intensity_at(&self, x: f64, y: f64) -> f64 {
        if x.hypot(y) <= self.sigma {
            1.0
        } else {
            0.0
        }
    }
    fn spectral_weights(&self) -> Weights {
        vec![(400.0, 0.5), (410.0, 0.5)]
    }
}

/// Through a pupil whose transmission T depends on the wavelength, the
/// spectrum weighs each line by w·T, as the engine's does: the engine's
/// clear field under a fill that covers the pupil is in the ratio of T
/// (the 4:1 set by the optic), and the imager's spectrum is
/// `Σ w T I / Σ w T` of single-line images, which is not `Σ w I` here.
#[test]
fn spectrum_weighs_each_line_by_the_pupil_transmission() {
    let source = TwoLines { sigma: 1.5 };
    let t = |lambda: f64| Tinted::amplitude(lambda).powi(2);

    let engine = highuvlith_core::aerial::AerialImageEngine::with_settings(
        &source,
        &Tinted,
        GridConfig::new(16, 135.0).unwrap(),
        highuvlith_core::aerial::ImagingSettings::default(),
    )
    .unwrap();
    let clear = |lambda: f64| {
        engine
            .kernel_diagnostics(0.0, lambda)
            .unwrap()
            .clear_field_intensity
    };
    let engine_ratio = clear(410.0) / clear(400.0);
    println!("engine clear field 410/400: {engine_ratio:.15}");
    assert!((engine_ratio - t(410.0) / t(400.0)).abs() < 1e-12);

    let grid = GridConfig::new(256, 33.75).unwrap();
    let mask = grating(MIRROR_NM, 2.0 * MIRROR_NM, grid.pixel_nm / 2.0);
    let im = IncoherentImager::new(&source, &Tinted, grid.clone()).unwrap();
    for lambda in [400.0, 410.0] {
        let d = im.otf_diagnostics(0.0, lambda).unwrap();
        assert!((d.pupil_transmission - t(lambda)).abs() < 1e-13);
    }
    let total = im.compute_multiwavelength(&mask, 0.0).unwrap().data;
    let single = |lambda: f64| {
        IncoherentImager::new(&led(lambda, 1.0), &Tinted, grid.clone())
            .unwrap()
            .compute(&mask, 0.0)
            .unwrap()
            .data
    };
    let (i400, i410) = (single(400.0), single(410.0));
    let (w400, w410) = (0.5 * t(400.0), 0.5 * t(410.0));
    let reference = (&i400 * w400 + &i410 * w410) / (w400 + w410);
    let unweighted = (&i400 + &i410) / 2.0;
    let max_diff = |a: &Array2<f64>, b: &Array2<f64>| {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    };
    let (d, apart) = (
        max_diff(&total, &reference),
        max_diff(&reference, &unweighted),
    );
    println!("spectrum vs Σ w T I / Σ w T: {d:.2e}; Σ w T I / Σ w T vs Σ w I: {apart:.2e}");
    assert!(d < 1e-13);
    assert!(
        apart > 1e-3,
        "the two weightings must differ for this to test anything"
    );
}

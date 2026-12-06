//! Audit of the projection optics (optics/mod.rs, optics/vector.rs,
//! math/zernike.rs) at fork commit 32aaf58, for Tentzhen's maskless stepper:
//! DMD at 10x reduction, NA 0.25, 400 or 410 nm, near-incoherent light, dry,
//! threshold resist of index about 1.7.
//!
//! Naming: `claim_*` tests check a claim of the code or docs and pass when the
//! claim holds; `defect_*` tests assert the behaviour the docs or the closed
//! form call for and FAIL at 32aaf58 (each failure is a finding);
//! `measure_*` tests print numbers (run with --nocapture) and assert only
//! sanity bounds.
//!
//! Every reference value here is computed from a closed form written out in
//! the test, not from the code under test, except where a test says it uses
//! the crate's pupil to feed an independent integral.

use std::f64::consts::PI;

use highuvlith_core::aerial::{AerialImageEngine, ImagingModel, ImagingSettings};
use highuvlith_core::mask::{Mask, MaskFeature, MaskType};
use highuvlith_core::math::zernike::{fringe_to_nm, pupil_phase, zernike};
use highuvlith_core::optics::vector::{
    columns_per_source_point, field_columns, radiometric_factor, FilmInterface,
    FresnelCoefficients, IlluminationPolarization, VectorSettings,
};
use highuvlith_core::optics::{
    defocus_phase, defocus_phase_in_medium, Apodization, OpticalSystem, ProjectionOptics,
};
use highuvlith_core::source::LithographySource;
use highuvlith_core::types::{Complex64, GridConfig};
use ndarray::Array2;

const NA: f64 = 0.25;
const LAMBDAS: [f64; 2] = [400.0, 410.0];
const N_RESIST: f64 = 1.7;
const REDUCTION: f64 = 10.0;

fn stepper_optics() -> ProjectionOptics {
    let mut o = ProjectionOptics::new(NA).unwrap();
    o.reduction = REDUCTION;
    o.flare_fraction = 0.0;
    o.axial_chromatic_nm_per_pm = 0.0;
    o
}

// ---------------------------------------------------------------------------
// Pupil: cutoff, edge, apodization
// ---------------------------------------------------------------------------

#[test]
fn claim_pupil_includes_rim_and_excludes_just_beyond() {
    let o = stepper_optics();
    for lam in LAMBDAS {
        assert_eq!(o.pupil_function(1.0, 0.0, 0.0, lam).norm(), 1.0);
        assert_eq!(o.pupil_function(0.0, -1.0, 0.0, lam).norm(), 1.0);
        let beyond = f64::from_bits(1.0f64.to_bits() + 1); // next f64 above 1
        assert_eq!(o.pupil_function(beyond, 0.0, 0.0, lam).norm(), 0.0);
        // Cutoff NA/lambda in 1/nm.
        assert_eq!(o.cutoff_frequency(lam), NA / lam);
        assert_eq!(OpticalSystem::cutoff_frequency(&o, lam), NA / lam);
    }
}

#[test]
fn measure_edge_order_rounding_on_stepper_grids() {
    // An order exactly at NA/lambda is kept or dropped by rounding of
    // k*df/cutoff against the hard test rho2 > 1. Print what a few natural
    // stepper grids give (pixel = DMD pitch 540 nm / k).
    for lam in LAMBDAS {
        let cutoff = NA / lam;
        for &(size, pixel) in &[(64usize, 50.0f64), (128, 25.0), (64, 67.5), (32, 100.0)] {
            let df = 1.0 / (size as f64 * pixel);
            let k_edge = (cutoff / df).round();
            let fxn = k_edge * df / cutoff;
            println!(
                "lambda {lam}: grid {size} x {pixel} nm, order k={k_edge}: f/fc = {fxn:.17} -> {}",
                if fxn * fxn > 1.0 { "dropped" } else { "kept" }
            );
        }
    }
}

#[test]
fn claim_apodization_closed_forms_are_amplitudes() {
    let rho: f64 = 0.6;
    let mut o = stepper_optics();
    o.apodization = Apodization::Quadratic { alpha: 0.3 };
    let q = o.pupil_function(rho, 0.0, 0.0, 400.0).norm();
    assert!((q - (1.0 - 0.3 * rho * rho)).abs() < 1e-15, "quadratic {q}");
    o.apodization = Apodization::Gaussian { alpha: 0.7 };
    let g = o.pupil_function(0.0, rho, 0.0, 400.0).norm();
    assert!((g - (-0.7 * rho * rho).exp()).abs() < 1e-15, "gaussian {g}");
    // The magnitude of the pupil IS T(rho): T is an amplitude transmission.
    // optics/euv.rs calls its `transmission` an INTENSITY transmission and
    // takes its square root; mod.rs does not.
}

#[test]
fn defect_apodization_rejects_gain() {
    // A passive pupil cannot transmit more than 1 in amplitude.
    let mut o = stepper_optics();
    o.apodization = Apodization::Quadratic { alpha: -0.5 };
    let q = o.pupil_function(1.0, 0.0, 0.0, 400.0).norm();
    o.apodization = Apodization::Gaussian { alpha: -1.0 };
    let g = o.pupil_function(1.0, 0.0, 0.0, 400.0).norm();
    println!("quadratic alpha -0.5 at rim: {q}; gaussian alpha -1 at rim: {g}");
    assert!(q <= 1.0 && g <= 1.0, "pupil gain: quadratic {q}, gaussian {g}");
}

// ---------------------------------------------------------------------------
// Defocus: exact vs closed form, paraxial, medium
// ---------------------------------------------------------------------------

/// Closed form written directly: 2*pi*z*(n - sqrt(n^2 - (NA*rho)^2))/lambda.
fn exact_closed_form(z: f64, na_rho: f64, n: f64, lam: f64) -> f64 {
    2.0 * PI * z * (n - (n * n - na_rho * na_rho).sqrt()) / lam
}

#[test]
fn claim_defocus_exact_matches_closed_form_at_stepper() {
    for lam in LAMBDAS {
        for n in [1.0, N_RESIST] {
            for rho in [0.1, 0.5, 0.9, 1.0] {
                for z in [3200.0, 6000.0, -6000.0, 50.0] {
                    let got = defocus_phase_in_medium(z, NA * rho, n, lam, false);
                    let want = exact_closed_form(z, NA * rho, n, lam);
                    assert!(
                        (got - want).abs() <= 1e-11 * want.abs().max(1e-3),
                        "lam {lam} n {n} rho {rho} z {z}: {got} vs {want}"
                    );
                    let par = defocus_phase_in_medium(z, NA * rho, n, lam, true);
                    let par_want = PI * z * (NA * rho).powi(2) / (n * lam);
                    assert!((par - par_want).abs() <= 1e-12 * par_want.abs());
                }
            }
        }
    }
}

#[test]
fn measure_paraxial_error_at_stepper_rim() {
    for lam in LAMBDAS {
        for n in [1.0, N_RESIST] {
            let ex = defocus_phase_in_medium(6000.0, NA, n, lam, false);
            let px = defocus_phase_in_medium(6000.0, NA, n, lam, true);
            println!(
                "lambda {lam}, n {n}: rim phase at z = 6 um exact {ex:.5} rad, paraxial {px:.5} rad, \
                 paraxial/exact - 1 = {:.4e}",
                px / ex - 1.0
            );
        }
    }
    // Closed form of the ratio at the rim: exact/paraxial = 2/(1 + cos theta).
    let cos_air = (1.0 - NA * NA).sqrt();
    let r = defocus_phase(6000.0, NA, 400.0, false) / defocus_phase(6000.0, NA, 400.0, true);
    assert!((r - 2.0 / (1.0 + cos_air)).abs() < 1e-12);
}

#[test]
fn claim_pupil_defocus_is_evaluated_at_na_times_rho() {
    let o = stepper_optics();
    for &(fx, fy) in &[(0.7, 0.0), (0.3, -0.4), (0.0, 0.95)] {
        let rho = f64::hypot(fx, fy);
        let p = o.pupil_function(fx, fy, 6000.0, 410.0);
        let want = exact_closed_form(6000.0, NA * rho, 1.0, 410.0);
        // arg wraps into (-pi, pi]; compare on the unit circle.
        let d = (p / Complex64::from_polar(1.0, want)).arg();
        assert!(d.abs() < 1e-10, "({fx},{fy}): off by {d}");
    }
}

#[test]
fn measure_in_resist_depth_to_air_defocus_ratio() {
    // A focal shift d inside the resist (index n) gives the pupil the phase of
    // an air defocus z(rho) = d*(n - sqrt(n^2 - s^2))/(1 - sqrt(1 - s^2)),
    // s = NA*rho; paraxially z = d/n. The pupil code can only use the
    // immersion medium (1 here), so this mapping is the user's to make.
    for rho in [0.0001, 0.5, 1.0] {
        let s = NA * rho;
        let ratio = (N_RESIST - (N_RESIST * N_RESIST - s * s).sqrt()) / (1.0 - (1.0 - s * s).sqrt());
        println!("rho {rho}: in-resist depth -> air defocus ratio {ratio:.5} (1/n = {:.5})", 1.0 / N_RESIST);
    }
}

// ---------------------------------------------------------------------------
// Rayleigh resolution and depth of focus
// ---------------------------------------------------------------------------

#[test]
fn claim_rayleigh_resolution_closed_form_at_stepper() {
    let o = stepper_optics();
    let dynref: &dyn OpticalSystem = &o;
    for lam in LAMBDAS {
        let want = 0.61 * lam / NA;
        assert!((o.rayleigh_resolution(lam) - want).abs() < 1e-9);
        assert!((dynref.rayleigh_resolution(lam) - want).abs() < 1e-9);
    }
    assert!((o.rayleigh_resolution(400.0) - 976.0).abs() < 1e-9);
    assert!((o.rayleigh_resolution(410.0) - 1000.4).abs() < 1e-9);
}

#[test]
fn claim_rayleigh_dof_closed_form_at_stepper() {
    let o = stepper_optics();
    assert!((o.rayleigh_dof(400.0) - 3200.0).abs() < 1e-9);
    assert!((o.rayleigh_dof(410.0) - 3280.0).abs() < 1e-9);
    // It is the quarter-wave (phase pi/2) point of the PARAXIAL rim phase.
    for lam in LAMBDAS {
        let z = o.rayleigh_dof(lam);
        let par = defocus_phase(z, NA, lam, true);
        assert!((par - PI / 2.0).abs() < 1e-12);
        let ex = defocus_phase(z, NA, lam, false);
        println!("lambda {lam}: DOF {z} nm; exact rim phase there {ex:.5} rad vs pi/2 = {:.5}", PI / 2.0);
    }
}

// ---------------------------------------------------------------------------
// Defaults that are not the stepper's
// ---------------------------------------------------------------------------

#[test]
fn measure_projection_optics_new_defaults() {
    let o = ProjectionOptics::new(NA).unwrap();
    println!(
        "ProjectionOptics::new(0.25): reduction {}, flare {}, axial chromatic {} nm/pm",
        o.reduction, o.flare_fraction, o.axial_chromatic_nm_per_pm
    );
    // A 10 nm FWHM LED band reaches +-5 nm = +-5000 pm from its centre.
    println!("chromatic_defocus(5000 pm) = {} nm", o.chromatic_defocus(5000.0));
    assert_eq!(o.reduction, 4.0);
}

// ---------------------------------------------------------------------------
// Incoherent cross-check: OTF from the crate's pupil vs closed form, and the
// Toronto Hacker Fab numbers (2-mirror 70 %, 1-mirror 20 %, 6 um halves the
// contrast of 1.08 um lines)
// ---------------------------------------------------------------------------

/// Incoherent OTF at pupil shift `nu` (units of NA/lambda) along x, as the
/// normalized autocorrelation of the crate's pupil, by midpoint quadrature.
fn otf_from_pupil(o: &ProjectionOptics, nu: f64, z: f64, lam: f64, m: usize) -> f64 {
    let h = 1.0 / m as f64;
    let (mut num, mut den) = (Complex64::new(0.0, 0.0), 0.0);
    for i in 0..2 * m {
        let y = -1.0 + (i as f64 + 0.5) * h;
        for j in 0..2 * m {
            let x = -1.0 + (j as f64 + 0.5) * h;
            if x * x + y * y > 1.0 {
                continue;
            }
            let a = o.pupil_function(x, y, z, lam);
            den += a.norm_sqr();
            if (x - nu).powi(2) + y * y <= 1.0 {
                num += a * o.pupil_function(x - nu, y, z, lam).conj();
            }
        }
    }
    num.re / den
}

/// Diffraction-limited incoherent OTF of a circular pupil; `u` = shift / 2.
fn otf_closed_form(u: f64) -> f64 {
    if u >= 1.0 {
        0.0
    } else {
        2.0 / PI * (u.acos() - u * (1.0 - u * u).sqrt())
    }
}

/// Contrast of the incoherent image of 1:1 lines/spaces of pitch `p`:
/// only the first harmonic passes when 3/p > 2NA/lambda.
fn incoherent_ls_contrast(o: &ProjectionOptics, p: f64, z: f64, lam: f64) -> f64 {
    let nu = lam / (p * NA);
    assert!(3.0 * nu > 2.0, "third harmonic would pass");
    4.0 / PI * otf_from_pupil(o, nu, z, lam, 300).abs()
}

#[test]
fn claim_incoherent_otf_from_pupil_matches_closed_form() {
    let o = stepper_optics();
    for &nu in &[0.2, 0.7407, 1.4815] {
        let num = otf_from_pupil(&o, nu, 0.0, 400.0, 300);
        let cf = otf_closed_form(nu / 2.0);
        assert!((num - cf).abs() < 2e-3, "nu {nu}: {num} vs {cf}");
    }
}

#[test]
fn measure_hacker_fab_incoherent_contrast_through_focus() {
    let o = stepper_optics();
    for lam in LAMBDAS {
        for &(label, pitch) in &[("2-mirror 1.08 um lines", 2160.0), ("1-mirror 0.54 um lines", 1080.0)] {
            let c0 = incoherent_ls_contrast(&o, pitch, 0.0, lam);
            let mut row = format!("lambda {lam} {label}: z=0 {c0:.4}");
            for z in [3200.0, 6000.0] {
                let c = incoherent_ls_contrast(&o, pitch, z, lam);
                row += &format!(", z={z} {c:.4} (x{:.3})", c / c0);
            }
            println!("{row}");
        }
    }
    let c0 = incoherent_ls_contrast(&o, 2160.0, 0.0, 400.0);
    assert!((c0 - 0.6877).abs() < 3e-3);
}

// ---------------------------------------------------------------------------
// Zernike: convention, orthogonality, range
// ---------------------------------------------------------------------------

/// Fringe Z1..Z37 as printed in the ZEMAX User's Manual (July 8, 2011),
/// Chapter 7, "Zernike Fringe Coefficients", table ZERNIKE FRINGE
/// POLYNOMIALS (pp. 197-198); angle counter-clockwise from +x.
fn zemax_fringe(j: usize, r: f64, t: f64) -> f64 {
    let cs = |k: f64| (k * t).cos();
    let sn = |k: f64| (k * t).sin();
    let r2 = r * r;
    match j {
        1 => 1.0,
        2 => r * t.cos(),
        3 => r * t.sin(),
        4 => 2.0 * r2 - 1.0,
        5 => r2 * (2.0 * t).cos(),
        6 => r2 * (2.0 * t).sin(),
        7 => (3.0 * r2 - 2.0) * r * t.cos(),
        8 => (3.0 * r2 - 2.0) * r * t.sin(),
        9 => 6.0 * r2 * r2 - 6.0 * r2 + 1.0,
        10 => r.powi(3) * (3.0 * t).cos(),
        11 => r.powi(3) * (3.0 * t).sin(),
        12 => (4.0 * r2 - 3.0) * r2 * (2.0 * t).cos(),
        13 => (4.0 * r2 - 3.0) * r2 * (2.0 * t).sin(),
        14 => (10.0 * r.powi(4) - 12.0 * r2 + 3.0) * r * t.cos(),
        15 => (10.0 * r.powi(4) - 12.0 * r2 + 3.0) * r * t.sin(),
        16 => 20.0 * r.powi(6) - 30.0 * r.powi(4) + 12.0 * r2 - 1.0,
        17 => r.powi(4) * (4.0 * t).cos(),
        18 => r.powi(4) * (4.0 * t).sin(),
        19 => (5.0 * r2 - 4.0) * r.powi(3) * (3.0 * t).cos(),
        20 => (5.0 * r2 - 4.0) * r.powi(3) * (3.0 * t).sin(),
        21 => (15.0 * r.powi(4) - 20.0 * r2 + 6.0) * r2 * (2.0 * t).cos(),
        22 => (15.0 * r.powi(4) - 20.0 * r2 + 6.0) * r2 * (2.0 * t).sin(),
        23 => (35.0 * r.powi(6) - 60.0 * r.powi(4) + 30.0 * r2 - 4.0) * r * t.cos(),
        24 => (35.0 * r.powi(6) - 60.0 * r.powi(4) + 30.0 * r2 - 4.0) * r * t.sin(),
        25 => 70.0 * r.powi(8) - 140.0 * r.powi(6) + 90.0 * r.powi(4) - 20.0 * r2 + 1.0,
        26 => r.powi(5) * cs(5.0),
        27 => r.powi(5) * sn(5.0),
        28 => (6.0 * r2 - 5.0) * r.powi(4) * cs(4.0),
        29 => (6.0 * r2 - 5.0) * r.powi(4) * sn(4.0),
        30 => (21.0 * r.powi(4) - 30.0 * r2 + 10.0) * r.powi(3) * cs(3.0),
        31 => (21.0 * r.powi(4) - 30.0 * r2 + 10.0) * r.powi(3) * sn(3.0),
        32 => (56.0 * r.powi(6) - 105.0 * r.powi(4) + 60.0 * r2 - 10.0) * r2 * cs(2.0),
        33 => (56.0 * r.powi(6) - 105.0 * r.powi(4) + 60.0 * r2 - 10.0) * r2 * sn(2.0),
        34 => {
            (126.0 * r.powi(8) - 280.0 * r.powi(6) + 210.0 * r.powi(4) - 60.0 * r2 + 5.0)
                * r
                * cs(1.0)
        }
        35 => {
            (126.0 * r.powi(8) - 280.0 * r.powi(6) + 210.0 * r.powi(4) - 60.0 * r2 + 5.0)
                * r
                * sn(1.0)
        }
        36 => {
            252.0 * r.powi(10) - 630.0 * r.powi(8) + 560.0 * r.powi(6) - 210.0 * r.powi(4)
                + 30.0 * r2
                - 1.0
        }
        37 => {
            924.0 * r.powi(12) - 2772.0 * r.powi(10) + 3150.0 * r.powi(8) - 1680.0 * r.powi(6)
                + 420.0 * r.powi(4)
                - 42.0 * r2
                + 1.0
        }
        _ => unreachable!(),
    }
}

#[test]
fn claim_fringe_z1_to_z37_match_zemax_table() {
    for j in 1..=37 {
        for &r in &[0.0, 0.3, 0.55, 0.81, 1.0] {
            for &t in &[0.0, 0.37, 1.2, 2.9, -2.1] {
                let got = zernike(j, r, t);
                let want = zemax_fringe(j, r, t);
                assert!((got - want).abs() < 1e-10, "Z{j}({r},{t}) = {got}, Zemax {want}");
            }
        }
    }
}

/// Gauss-Legendre nodes/weights on [0, 1].
fn gauss_legendre_01(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        out.push((0.5 * (x + 1.0), 0.5 * w));
    }
    out
}

/// Gram matrix entry over the unit disk, exact for these polynomials.
fn disk_inner(j: usize, k: usize) -> f64 {
    let gl = gauss_legendre_01(24);
    let nt = 128;
    let mut sum = 0.0;
    for &(r, w) in &gl {
        for it in 0..nt {
            let t = (it as f64 + 0.5) * 2.0 * PI / nt as f64;
            sum += w * r * zernike(j, r, t) * zernike(k, r, t) * 2.0 * PI / nt as f64;
        }
    }
    sum
}

#[test]
fn claim_fringe_z1_to_z37_orthogonal_with_closed_form_norms() {
    for j in 1..=37 {
        let (n, m) = fringe_to_nm(j);
        let norm = if m == 0 { PI / (n as f64 + 1.0) } else { PI / (2.0 * (n as f64 + 1.0)) };
        assert!((disk_inner(j, j) - norm).abs() < 1e-11, "Z{j} norm");
        for k in 1..j {
            assert!(disk_inner(j, k).abs() < 1e-11, "<Z{j},Z{k}> = {}", disk_inner(j, k));
        }
    }
}

#[test]
fn defect_fringe_extension_38_to_48_is_orthogonal_to_z1_z37() {
    // capability-matrix: "indices 38-48 are a project-specific extension".
    // An extension of an orthogonal basis must stay orthogonal and distinct.
    let mut dup = Vec::new();
    for j in 38..=48 {
        for k in 1..j {
            let g = disk_inner(j, k);
            if g.abs() > 1e-9 {
                dup.push(format!("<Z{j},Z{k}>={g:.4} ({:?} vs {:?})", fringe_to_nm(j), fringe_to_nm(k)));
            }
        }
    }
    assert!(dup.is_empty(), "non-orthogonal extension terms: {dup:?}");
}

#[test]
fn defect_zernike_beyond_table_is_not_silently_dropped() {
    // An index the table does not hold should be an error or the true term;
    // here a coefficient of 0.5 waves on Z49 (Wyant 2003 / Wikipedia formula:
    // 12th-order spherical) or on Z0 changes nothing.
    let mut silent = Vec::new();
    for j in [0usize, 49, 50, 81, 100, 121] {
        let peak = (0..=20)
            .map(|i| pupil_phase(&[(j, 0.5)], i as f64 / 20.0, 0.3).abs())
            .fold(0.0, f64::max);
        if peak == 0.0 {
            silent.push(j);
        }
    }
    println!("indices whose 0.5-wave coefficient is silently zero: {silent:?}");
    assert!(silent.is_empty(), "silently ignored Zernike indices: {silent:?}");
}

#[test]
fn defect_zernike_large_index_does_not_panic() {
    // Fallback n = floor(sqrt(j)); factorial() is u64 and overflows at 21!.
    let r = std::panic::catch_unwind(|| zernike(484, 0.5, 0.0));
    println!("zernike(484, 0.5, 0) -> {r:?}");
    assert!(r.is_ok(), "zernike(484, ...) panicked");
}

#[test]
fn claim_pupil_phase_is_two_pi_times_waves_and_azimuth_from_x() {
    let mut o = stepper_optics();
    o.zernike_coefficients = vec![(2, 0.05)]; // x tilt
    let at_x = o.pupil_function(0.5, 0.0, 0.0, 400.0).arg();
    let at_y = o.pupil_function(0.0, 0.5, 0.0, 400.0).arg();
    assert!((at_x - 2.0 * PI * 0.05 * 0.5).abs() < 1e-14 && at_y.abs() < 1e-14);
    o.zernike_coefficients = vec![(3, 0.05)]; // y tilt
    let at_y = o.pupil_function(0.0, 0.5, 0.0, 400.0).arg();
    assert!((at_y - 2.0 * PI * 0.05 * 0.5).abs() < 1e-14);
    o.zernike_coefficients = vec![(4, 0.1)];
    let rim = o.pupil_function(0.0, 1.0, 0.0, 400.0).arg();
    assert!((rim - 2.0 * PI * 0.1).abs() < 1e-14);
}

#[test]
fn claim_z4_and_paraxial_defocus_have_the_same_sign_and_scale() {
    // Paraxial defocus z equals Fringe Z4 of c waves (plus piston) when
    // pi*z*NA^2/lambda = 2*pi*2c, i.e. z = 4*c*lambda/NA^2.
    let lam = 400.0;
    let c = 0.05;
    let z = 4.0 * c * lam / (NA * NA);
    let mut defocused = stepper_optics();
    defocused.paraxial_defocus = true;
    let mut aberrated = stepper_optics();
    aberrated.zernike_coefficients = vec![(4, c)];
    let piston = -2.0 * PI * c;
    for i in 0..=10 {
        let rho = i as f64 / 10.0;
        let a = defocused.pupil_function(rho, 0.0, z, lam);
        let b = aberrated.pupil_function(rho, 0.0, 0.0, lam);
        let d = (a / (b * Complex64::from_polar(1.0, -piston))).arg();
        assert!(d.abs() < 1e-12, "rho {rho}: {d}");
    }
}

// ---------------------------------------------------------------------------
// Vector pupil: radiometric factor, Fresnel, two-beam closed forms at NA 0.25
// ---------------------------------------------------------------------------

#[test]
fn claim_radiometric_factor_closed_form_at_stepper() {
    let want = |r: f64| ((1.0 - (NA / r).powi(2)) / (1.0 - NA * NA)).powf(0.25);
    for r in [4.0, REDUCTION] {
        let a = radiometric_factor(NA, 1.0, r);
        assert!((a - want(r)).abs() < 1e-14);
        println!("radiometric factor at the rim, NA 0.25, R {r}: {a:.6} (intensity {:.6})", a * a);
    }
}

/// Born & Wolf angle forms (real angles, lossless).
fn born_wolf(n1: f64, n2: f64, s1: f64) -> (f64, f64, f64, f64) {
    let t1 = s1.asin();
    let t2 = (n1 * s1 / n2).asin();
    if s1 == 0.0 {
        let rs = (n1 - n2) / (n1 + n2);
        let t = 2.0 * n1 / (n1 + n2);
        return (rs, -rs, t, t);
    }
    let rs = -(t1 - t2).sin() / (t1 + t2).sin();
    let rp = (t1 - t2).tan() / (t1 + t2).tan();
    let ts = 2.0 * t2.sin() * t1.cos() / (t1 + t2).sin();
    let tp = 2.0 * t2.sin() * t1.cos() / ((t1 + t2).sin() * (t1 - t2).cos());
    (rs, rp, ts, tp)
}

#[test]
fn claim_fresnel_matches_born_wolf_angle_forms() {
    for &(n1, n2) in &[(1.0, N_RESIST), (1.0, 1.5), (1.44, 1.7)] {
        for &s1 in &[0.0, 0.05, 0.15, 0.25, 0.6, 0.9] {
            let f = FresnelCoefficients::new(n1, Complex64::new(n2, 0.0), s1);
            let (rs, rp, ts, tp) = born_wolf(n1, n2, s1);
            for (name, got, want) in [("rs", f.r_s, rs), ("rp", f.r_p, rp), ("ts", f.t_s, ts), ("tp", f.t_p, tp)] {
                assert!(
                    (got - Complex64::new(want, 0.0)).norm() < 1e-13,
                    "{name} n1 {n1} n2 {n2} s {s1}: {got} vs {want}"
                );
            }
        }
        let sb = (n2 / n1).atan().sin();
        assert!(FresnelCoefficients::new(n1, Complex64::new(n2, 0.0), sb).r_p.norm() < 1e-14);
    }
    let edge = FresnelCoefficients::new(1.0, Complex64::new(N_RESIST, 0.0), NA);
    println!(
        "into n 1.7 at the NA 0.25 rim: |t_s| {:.6}, |t_p| {:.6}, T_s {:.6}, T_p {:.6}; Brewster sin {:.4}",
        edge.t_s.norm(),
        edge.t_p.norm(),
        edge.transmittance_s(),
        edge.transmittance_p(),
        N_RESIST.atan().sin()
    );
}

#[test]
fn claim_fresnel_signed_zero_k_gives_same_result() {
    for &(n, s) in &[(0.95, 0.99), (1.7, 0.25), (1.7, 0.0)] {
        let a = FresnelCoefficients::new(1.0, Complex64::new(n, 0.0), s);
        let b = FresnelCoefficients::new(1.0, Complex64::new(n, -0.0), s);
        assert!((a.t_s - b.t_s).norm() < 1e-15 && (a.t_p - b.t_p).norm() < 1e-15, "n {n} s {s}");
        assert!((a.r_s - b.r_s).norm() < 1e-15 && (a.r_p - b.r_p).norm() < 1e-15, "n {n} s {s}");
    }
    // FilmInterface with k = -0.0 passes validation.
    let vs = VectorSettings { film: Some(FilmInterface { n: 1.7, k: -0.0 }), ..Default::default() };
    assert!(vs.validate(NA).is_ok());
}

fn two_beam_contrast(settings: &VectorSettings, p0: f64) -> f64 {
    let ncol = columns_per_source_point(settings);
    let mut e1 = vec![Complex64::new(0.0, 0.0); ncol];
    let mut e2 = e1.clone();
    let one = Complex64::new(1.0, 0.0);
    field_columns(one, p0, 0.0, 0.0, 0.0, NA, settings, &mut e1);
    field_columns(one, -p0, 0.0, 0.0, 0.0, NA, settings, &mut e2);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for m in 0..1024 {
        let ph = PI * m as f64 / 1024.0;
        let (a, b) = (Complex64::from_polar(1.0, ph), Complex64::from_polar(1.0, -ph));
        let i: f64 = e1.iter().zip(&e2).map(|(u, v)| (u * a + v * b).norm_sqr()).sum();
        lo = lo.min(i);
        hi = hi.max(i);
    }
    (hi - lo) / (hi + lo)
}

#[test]
fn claim_two_beam_vector_contrast_at_stepper_rim() {
    use IlluminationPolarization as P;
    let s = |polarization, film| VectorSettings { polarization, film, reduction: REDUCTION, ..Default::default() };
    let st = NA; // sin theta of the rim order in air
    let tm_air = 1.0 - 2.0 * st * st;
    assert!((two_beam_contrast(&s(P::X, None), 1.0) - tm_air).abs() < 1e-9);
    assert!((two_beam_contrast(&s(P::Y, None), 1.0) - 1.0).abs() < 1e-9);
    let s2 = NA / N_RESIST;
    let tm_film = 1.0 - 2.0 * s2 * s2;
    let film = Some(FilmInterface { n: N_RESIST, k: 0.0 });
    assert!((two_beam_contrast(&s(P::X, film), 1.0) - tm_film).abs() < 1e-9);
    let unpol = two_beam_contrast(&s(P::Unpolarized, None), 1.0);
    let unpol_film = two_beam_contrast(&s(P::Unpolarized, film), 1.0);
    println!(
        "two-beam rim orders at NA 0.25: TM air {tm_air:.4}, unpolarized air {unpol:.4}; \
         in n 1.7 film TM {tm_film:.4}, unpolarized {unpol_film:.4}"
    );
}

// ---------------------------------------------------------------------------
// Engine runs at the stepper: scalar vs vector, sigma 1, through focus
// ---------------------------------------------------------------------------

struct Disk {
    lam: f64,
    sigma: f64,
}

impl LithographySource for Disk {
    fn wavelength_nm(&self) -> f64 {
        self.lam
    }
    fn bandwidth_pm(&self) -> f64 {
        0.0
    }
    fn intensity_at(&self, x: f64, y: f64) -> f64 {
        if x.hypot(y) <= self.sigma {
            1.0
        } else {
            0.0
        }
    }
    fn spectral_weights(&self) -> Vec<(f64, f64)> {
        vec![(self.lam, 1.0)]
    }
}

/// Opaque lines of width pitch/2 on a clear field holding two pitches.
fn ls_mask(pitch: f64) -> Mask {
    let field = 2.0 * pitch;
    Mask {
        mask_type: MaskType::Binary,
        dark_field: false,
        features: (0..2)
            .map(|k| MaskFeature::Rect {
                x: -field / 2.0 + (k as f64 + 0.5) * pitch,
                y: 0.0,
                w: pitch / 2.0,
                h: field,
            })
            .collect(),
    }
}

fn engine(lam: f64, sigma: f64, pitch: f64, model: ImagingModel) -> AerialImageEngine {
    let grid = GridConfig::new(64, pitch / 32.0).unwrap();
    let settings = ImagingSettings {
        max_kernels: 100_000,
        kernel_energy_fraction: 1.0,
        imaging_model: model,
        ..Default::default()
    };
    AerialImageEngine::with_settings(&Disk { lam, sigma }, &stepper_optics(), grid, settings).unwrap()
}

fn contrast(img: &Array2<f64>) -> f64 {
    let max = img.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = img.iter().cloned().fold(f64::INFINITY, f64::min);
    (max - min) / (max + min)
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn measure_vector_vs_scalar_at_stepper() {
    use IlluminationPolarization as P;
    for lam in LAMBDAS {
        for &pitch in &[2160.0, 1080.0] {
            for &sigma in &[1.0, 0.5] {
                let mask = ls_mask(pitch);
                let scalar = engine(lam, sigma, pitch, ImagingModel::Scalar);
                let models = [
                    ("unpolarized", VectorSettings { polarization: P::Unpolarized, ..Default::default() }),
                    ("TM (x)", VectorSettings { polarization: P::X, ..Default::default() }),
                    (
                        "unpol + film 1.7",
                        VectorSettings { film: Some(FilmInterface { n: N_RESIST, k: 0.0 }), ..Default::default() },
                    ),
                ];
                for z in [0.0, 6000.0] {
                    let is = scalar.compute(&mask, z).data;
                    let mut row = format!(
                        "lambda {lam} pitch {pitch} sigma {sigma} z {z}: scalar C {:.4}",
                        contrast(&is)
                    );
                    for (name, vs) in &models {
                        let e = engine(lam, sigma, pitch, ImagingModel::Vector(vs.clone()));
                        let iv = e.compute(&mask, z).data;
                        row += &format!(
                            "; {name} C {:.4} max|dI| {:.2e}",
                            contrast(&iv),
                            max_abs_diff(&iv, &is)
                        );
                    }
                    println!("{row}");
                }
            }
        }
    }
}

#[test]
fn measure_engine_sigma_one_vs_incoherent_through_focus() {
    let o = stepper_optics();
    for lam in LAMBDAS {
        for &pitch in &[2160.0, 1080.0] {
            let e = engine(lam, 1.0, pitch, ImagingModel::Scalar);
            let mask = ls_mask(pitch);
            let mut row = format!("lambda {lam} pitch {pitch}:");
            for z in [0.0, 3200.0, 6000.0] {
                let ce = contrast(&e.compute(&mask, z).data);
                let ci = incoherent_ls_contrast(&o, pitch, z, lam);
                row += &format!(" z={z}: engine(sigma 1) {ce:.4} vs incoherent {ci:.4};");
            }
            println!("{row}");
        }
    }
}

#[test]
fn claim_field_columns_applies_settings_reduction_and_obliquity() {
    // Rim order, X polarization, no film: |E| = radiometric factor with the
    // settings' reduction (10 for the stepper, not the default 4).
    let vs = VectorSettings {
        polarization: IlluminationPolarization::X,
        reduction: REDUCTION,
        ..Default::default()
    };
    let mut out = vec![Complex64::new(0.0, 0.0); columns_per_source_point(&vs)];
    field_columns(Complex64::new(1.0, 0.0), 0.0, 1.0, 0.0, 0.0, NA, &vs, &mut out);
    let norm: f64 = out.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let want = ((1.0 - (NA / REDUCTION).powi(2)) / (1.0 - NA * NA)).powf(0.25);
    assert!((norm - want).abs() < 1e-14, "{norm} vs {want}");
    // Order along y with X polarization is pure TE: field stays along x.
    assert!((out[0].re - want).abs() < 1e-14 && out[1].norm() < 1e-15 && out[2].norm() < 1e-15);
}

#[test]
fn claim_doc_numbers_of_vector_and_defocus() {
    // vector.rs: paraxial object-side TM ambiguity 1 - sqrt(1 - (NA/R)^2) = 2.6 %
    // at NA 0.9, R 4; R 4 -> 5 changes the rim amplitude by 0.5 % at NA 0.9.
    let amb = 1.0 - (1.0 - (0.9f64 / 4.0).powi(2)).sqrt();
    assert!((amb - 0.026).abs() < 0.0005, "{amb}");
    let a4 = radiometric_factor(0.9, 1.0, 4.0);
    let a5 = radiometric_factor(0.9, 1.0, 5.0);
    assert!(((a5 / a4 - 1.0) - 0.005).abs() < 0.0005, "{}", a5 / a4 - 1.0);
    // docs/optics.md: paraxial 0.25 % low at the rim for NA 0.1, 20 % at NA 0.8.
    for (na, want) in [(0.1, 0.0025), (0.8, 0.20)] {
        let short = 1.0 - defocus_phase(100.0, na, 193.368, true) / defocus_phase(100.0, na, 193.368, false);
        assert!((short - want).abs() < 0.03 * want, "NA {na}: {short}");
    }
    // 1.83 -> 1.03 rad at NA*rho 0.9, z 100 nm, 193.368 nm, air vs water 1.437.
    let dry = defocus_phase_in_medium(100.0, 0.9, 1.0, 193.368, false);
    let wet = defocus_phase_in_medium(100.0, 0.9, 1.437, 193.368, false);
    assert!((dry - 1.83).abs() < 0.005 && (wet - 1.03).abs() < 0.005, "{dry} {wet}");
    // At the stepper the object-side ambiguity is:
    println!("stepper TM object-side ambiguity: {:.2e}", 1.0 - (1.0 - (NA / REDUCTION).powi(2)).sqrt());
}

/// Independent 1-D Abbe sum for 1:1 L/S under a disk source of radius sigma:
/// source grid midpoint rule over the disk, orders m*nu with |c_m| from the
/// Fourier series of a 50 % duty square wave, pupil written out here.
fn abbe_ls_contrast(pitch: f64, lam: f64, sigma: f64, z: f64, ns: usize) -> f64 {
    let nu = lam / (pitch * NA);
    let c = |m: i32| -> f64 {
        if m == 0 {
            0.5
        } else {
            (PI * m as f64 / 2.0).sin() / (PI * m as f64)
        }
    };
    let pupil = |px: f64, py: f64| -> Complex64 {
        let r2 = px * px + py * py;
        if r2 > 1.0 {
            Complex64::new(0.0, 0.0)
        } else {
            Complex64::from_polar(1.0, exact_closed_form(z, NA * r2.sqrt(), 1.0, lam))
        }
    };
    let nx = 256;
    let mut img = vec![0.0; nx];
    let h = 2.0 * sigma / ns as f64;
    for i in 0..ns {
        let sy = -sigma + (i as f64 + 0.5) * h;
        for j in 0..ns {
            let sx = -sigma + (j as f64 + 0.5) * h;
            if sx * sx + sy * sy > sigma * sigma {
                continue;
            }
            let amps: Vec<(i32, Complex64)> = (-3..=3).map(|m| (m, c(m) * pupil(sx + m as f64 * nu, sy))).collect();
            for (k, v) in img.iter_mut().enumerate() {
                let x = k as f64 / nx as f64;
                let e: Complex64 = amps.iter().map(|(m, a)| a * Complex64::from_polar(1.0, 2.0 * PI * *m as f64 * x)).sum();
                *v += e.norm_sqr();
            }
        }
    }
    let max = img.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = img.iter().cloned().fold(f64::INFINITY, f64::min);
    (max - min) / (max + min)
}

#[test]
fn measure_independent_abbe_sigma_one_vs_engine() {
    for &(pitch, z) in &[(2160.0, 0.0), (2160.0, 6000.0), (1080.0, 0.0), (1080.0, 6000.0)] {
        let ce = contrast(&engine(400.0, 1.0, pitch, ImagingModel::Scalar).compute(&ls_mask(pitch), z).data);
        let ca = abbe_ls_contrast(pitch, 400.0, 1.0, z, 161);
        println!("pitch {pitch} z {z}: engine sigma 1 {ce:.4}, independent Abbe sigma 1 {ca:.4}");
    }
}

//! Audit tests for `metrics.rs` and `process.rs` at fork main 32aaf58
//! (Tentzhen audit, 2026-12-05). Engine-free: every image here is built
//! analytically, so a failure points at the metrics, not the imaging engine.
//!
//! Naming: `sound_*` asserts a claim that holds (these can kill mutants);
//! `defect_*` asserts the defective behaviour as measured at 32aaf58, so it
//! passes today and fails once the defect is fixed; `measured_*` records a
//! number without judging it. Run with `-- --nocapture` to see the numbers.

use std::f64::consts::PI;

use highuvlith_core::metrics::{self, FeatureTone};
use highuvlith_core::process::{ProcessWindow, ThresholdResist};
use ndarray::Array2;

// ---------------------------------------------------------------- helpers

/// Engine-style pixel centres of an `n`-pixel field of pixel `h`, centred on 0.
fn engine_x(n: usize, h: f64) -> Vec<f64> {
    let half = n as f64 * h / 2.0;
    (0..n).map(|j| -half + (j as f64 + 0.5) * h).collect()
}

/// Incoherent OTF of an aberration-free circular pupil, `nu = f / (2 NA / λ)`.
fn otf_incoherent(nu: f64) -> f64 {
    let nu = nu.abs();
    if nu >= 1.0 {
        0.0
    } else {
        (2.0 / PI) * (nu.acos() - nu * (1.0 - nu * nu).sqrt())
    }
}

/// Incoherent in-focus image of an infinite grating of bright lines of width
/// `w` on pitch `p`, one line centred on x = 0, clear field = 1.
fn incoherent_bright_lines(x: &[f64], w: f64, p: f64, lambda: f64, na: f64) -> Vec<f64> {
    let fc = 2.0 * na / lambda;
    x.iter()
        .map(|&x| {
            let mut i = w / p;
            for n in 1..1000 {
                let m = otf_incoherent(n as f64 / p / fc);
                if m == 0.0 {
                    break;
                }
                let nf = n as f64;
                i += 2.0 * (PI * nf * w / p).sin() / (PI * nf) * m * (2.0 * PI * nf * x / p).cos();
            }
            i
        })
        .collect()
}

/// Amplitude of the cosine of the incoherent equal-line/space image. For
/// equal lines and spaces the even orders vanish and the third order is cut
/// off at both pitches used here (3/p > 2NA/λ at 400 nm, NA 0.25), so the
/// image is a + b·cos(2πx/p) with a = 0.5 and b = this value.
fn first_order_amplitude(p: f64, lambda: f64, na: f64) -> f64 {
    (2.0 / PI) * otf_incoherent(lambda / (p * 2.0 * na))
}

fn rows(profile: &[f64], ny: usize) -> Array2<f64> {
    Array2::from_shape_fn((ny, profile.len()), |(_, j)| profile[j])
}

fn gauss(x: f64, c: f64, s: f64) -> f64 {
    (-(x - c) * (x - c) / (2.0 * s * s)).exp()
}

fn assert_close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got}, want {want} (tol {tol}, diff {})",
        got - want
    );
}

// ------------------------------------------------- contrast (Michelson)

/// Task closed form: incoherent imaging of equal lines and spaces at 400 nm,
/// NA 0.25 has Michelson contrast 0.194 at 1.08 µm pitch, 0.687 at 2.16 µm.
/// The grid x_j = j·h samples both extremes (x = 0 and x = p/2), so the
/// sampled max/min are the true ones.
#[test]
fn sound_image_contrast_is_michelson_on_stepper_incoherent_gratings() {
    for &(p, want) in &[(1080.0, 0.194), (2160.0, 0.687)] {
        let n = 64;
        let h = p / n as f64;
        let x: Vec<f64> = (0..n).map(|j| j as f64 * h).collect();
        let prof = incoherent_bright_lines(&x, p / 2.0, p, 400.0, 0.25);
        let c = metrics::image_contrast(&rows(&prof, 4));
        let b = first_order_amplitude(p, 400.0, 0.25);
        eprintln!("pitch {p}: image_contrast {c:.6}, closed form 2b = {:.6}", 2.0 * b);
        assert_close(c, 2.0 * b, 1e-12, "contrast = b/a with a = 0.5");
        assert_close(c, want, 1e-3, "task's closed form");
        // mtf_from_image is the same formula on one row.
        assert_close(metrics::mtf_from_image(&rows(&prof, 4)), c, 1e-15, "mtf_from_image");
    }
    // The 400-vs-410 nm unknown, at the same two pitches.
    for &p in &[1080.0, 2160.0] {
        eprintln!(
            "pitch {p}: contrast 400 nm {:.4}, 410 nm {:.4}",
            2.0 * first_order_amplitude(p, 400.0, 0.25),
            2.0 * first_order_amplitude(p, 410.0, 0.25)
        );
    }
}

/// On the engine grid (pixel centres at ±h/2 around 0, an even number per
/// period) no sample sits on an extreme of a cosine centred on 0, so the
/// sampled Michelson contrast is low by exactly cos(π/N).
#[test]
fn measured_image_contrast_of_engine_grid_cosine_is_low_by_cos_pi_over_n() {
    let (a, b, p) = (0.5, 0.2, 1080.0);
    for &n in &[8usize, 16, 32, 64] {
        let x = engine_x(n, p / n as f64);
        let prof: Vec<f64> = x.iter().map(|&x| a + b * (2.0 * PI * x / p).cos()).collect();
        let c = metrics::image_contrast(&rows(&prof, 2));
        let want = (b / a) * (PI / n as f64).cos();
        eprintln!(
            "N {n}: contrast {c:.6} vs true {:.6} ({:+.3} %)",
            b / a,
            100.0 * (c / (b / a) - 1.0)
        );
        assert_close(c, want, 1e-12, "sampled contrast");
    }
}

// --------------------------------------- CD, ILS, NILS on stepper images

/// Bright (on-mirror) lines, equal lines and spaces, 400 nm, NA 0.25,
/// pixel 67.5 nm (a 0.54 µm mirror / 8). Closed forms for
/// I = a + b·cos(2πx/p): CD_bright(t) = (p/π)·arccos((t − a)/b),
/// |dI/dx| at the edge = b·(2π/p)·sin(π·CD/p), ILS = |dI/dx|/t,
/// NILS = CD·ILS.
#[test]
fn sound_bright_cd_ils_nils_closed_form_on_stepper_images() {
    let h = 540.0 / 8.0;
    for &p in &[1080.0_f64, 2160.0] {
        let n = (p / h).round() as usize;
        let x = engine_x(n, h);
        let prof = incoherent_bright_lines(&x, p / 2.0, p, 400.0, 0.25);
        let (a, b) = (0.5, first_order_amplitude(p, 400.0, 0.25));
        for &t in &[0.45_f64, 0.5, 0.55] {
            let cd_exact = (p / PI) * ((t - a) / b).acos();
            let slope = b * (2.0 * PI / p) * (PI * cd_exact / p).sin();
            let ils_exact = slope / t;
            let nils_exact = cd_exact * ils_exact;
            let cd = metrics::measure_cd_periodic(&prof, &x, t, FeatureTone::Bright).unwrap();
            let ils = metrics::image_log_slope(&prof, &x, t, FeatureTone::Bright).unwrap();
            let nils = metrics::nils_periodic(&prof, &x, t, FeatureTone::Bright, None).unwrap();
            let cd_dark = metrics::measure_cd_periodic(&prof, &x, t, FeatureTone::Dark).unwrap();
            eprintln!(
                "p {p} t {t}: CD {cd:.3} (exact {cd_exact:.3}), NILS {nils:.4} (exact {nils_exact:.4})"
            );
            assert_close(cd, cd_exact, 0.05, "bright CD");
            assert_close(cd + cd_dark, p, 1e-9, "tones tile the period");
            assert!((ils / ils_exact - 1.0).abs() < 2e-3, "ILS {ils} vs {ils_exact}");
            assert!((nils / nils_exact - 1.0).abs() < 2e-3, "NILS {nils} vs {nils_exact}");
        }
    }
}

/// MEEF of the stepper's gratings in incoherent imaging at t = 0.5, line
/// width w on pitch p: I = w/p + Σ_n (2/(πn))·sin(πnw/p)·M_n·cos(2πnx/p).
/// At w = p/2 the edge is at x = p/4, ∂I/∂w there = (1 + 2·M2)/p (the
/// second order vanishes at w = p/2 but its w-derivative does not) and
/// |∂I/∂x| = 4·M1/p, so dCD/dw = (1 + 2·M2)/(2·M1). At 400 nm, NA 0.25 the
/// second order passes at p = 2160 (2/p < 2NA/λ) but not at p = 1080.
#[test]
fn sound_meef_central_matches_incoherent_closed_form() {
    for &p in &[1080.0, 2160.0] {
        let n = 64;
        let x = engine_x(n, p / n as f64);
        let m1 = otf_incoherent(400.0 / (p * 0.5));
        let m2 = otf_incoherent(2.0 * 400.0 / (p * 0.5));
        let want = (1.0 + 2.0 * m2) / (2.0 * m1);
        let m = metrics::meef_central(p / 2.0, 2.0, |w| {
            let prof = incoherent_bright_lines(&x, w, p, 400.0, 0.25);
            metrics::measure_cd_periodic(&prof, &x, 0.5, FeatureTone::Bright)
        })
        .unwrap();
        eprintln!("p {p}: MEEF {m:.4}, closed form {want:.4}");
        assert!((m / want - 1.0).abs() < 2e-3, "MEEF {m} vs {want}");
    }
}

/// Exposure latitude of the stepper's gratings at best focus for a ±10 % CD
/// spec around p/2 (one focus sample, bright tone, t = 0.5 at the nominal
/// dose). Closed form: EL = 200·(t_max − t_min)/(t_max + t_min) with
/// t = a + b·cos(π·CD/p) at CD = 0.9·p/2 and 1.1·p/2.
#[test]
fn sound_exposure_latitude_closed_form_on_stepper_gratings() {
    for &p in &[1080.0, 2160.0] {
        let n = 64;
        let x = engine_x(n, p / n as f64);
        let prof = incoherent_bright_lines(&x, p / 2.0, p, 400.0, 0.25);
        let (a, b) = (0.5, first_order_amplitude(p, 400.0, 0.25));
        let t_max = a + b * (PI * 0.45).cos();
        let t_min = a + b * (PI * 0.55).cos();
        let el_exact = 200.0 * (t_max - t_min) / (t_max + t_min);
        let pw = ProcessWindow::from_profiles(
            x,
            &[0.0],
            vec![prof],
            &[100.0],
            ThresholdResist::new(50.0).unwrap(),
            FeatureTone::Bright,
            p / 2.0,
            10.0,
        )
        .unwrap();
        let el = pw.exposure_latitude();
        eprintln!("p {p}: EL {el:.4} % (closed form {el_exact:.4} %)");
        assert!((el / el_exact - 1.0).abs() < 1e-3, "EL {el} vs {el_exact}");
        assert_close(pw.dose_to_size().unwrap(), 100.0, 1e-6, "dose-to-size = E_th/0.5");
    }
}

// ------------------------------------------------ the crossing finder

/// Periodic trapezoid on a unit grid: 0 on the dark plateau, a linear ramp
/// of `r` segments, a bright plateau of 1. Returns (x, profile, exact
/// bright CD at t under linear interpolation).
fn trapezoid(r: usize) -> (Vec<f64>, Vec<f64>, impl Fn(f64) -> f64) {
    let n = 64usize;
    let x = engine_x(n, 1.0);
    // Ramp up from sample i0 (value 0) to i0 + r (value 1); plateau to
    // i1; ramp down over r segments.
    let i0 = 10usize;
    let i1 = 40usize;
    let prof: Vec<f64> = (0..n)
        .map(|j| {
            if j <= i0 {
                0.0
            } else if j < i0 + r {
                (j - i0) as f64 / r as f64
            } else if j <= i1 {
                1.0
            } else if j < i1 + r {
                1.0 - (j - i1) as f64 / r as f64
            } else {
                0.0
            }
        })
        .collect();
    let rf = r as f64;
    let exact = move |t: f64| {
        // Left edge at i0 + t·r, right edge at i1 + (1 − t)·r.
        (i1 as f64 + (1.0 - t) * rf) - (i0 as f64 + t * rf)
    };
    (x, prof, exact)
}

/// Is the crossing exact on a piecewise-linear edge? Only in ramp segments
/// whose two nodes both have their ±2 neighbours on the same line
/// (segments 2 ..= r − 3 of an r-segment ramp); the five-point node slopes
/// next to a kink differ from the secant and the cubic bends.
#[test]
fn measured_crossing_on_piecewise_linear_edge_exact_only_two_samples_from_kinks() {
    for r in 1..=8usize {
        let (x, prof, exact) = trapezoid(r);
        let mut worst_all = 0.0_f64;
        let mut worst_inner = 0.0_f64;
        for k in 1..200 {
            let t = k as f64 / 200.0;
            let seg = (t * r as f64).floor() as usize; // segment index on the ramp
            let cd = metrics::measure_cd_periodic(&prof, &x, t, FeatureTone::Bright).unwrap();
            let err = (cd - exact(t)).abs();
            worst_all = worst_all.max(err);
            let frac = t * r as f64 - seg as f64;
            if r >= 5 && seg >= 2 && seg + 3 <= r && frac > 1e-9 {
                worst_inner = worst_inner.max(err);
            }
        }
        eprintln!(
            "ramp {r} px: worst CD error {worst_all:.4} px; inner segments {worst_inner:.2e} px"
        );
        assert!(worst_inner < 1e-9, "inner segments must be exact");
        assert!(worst_all > 1e-3, "segments next to a kink are not exact");
    }
}

/// metrics.rs:49-50 says "on hard steps the limiter keeps the interpolant
/// monotone and the crossing lands at the segment midpoint". Measured: it
/// lands at the midpoint only when t is midway between the step's levels.
#[test]
fn defect_doc_hard_step_crossing_is_midpoint_only_for_midway_threshold() {
    let (x, prof, _) = trapezoid(1);
    // Bright plateau from sample 11 to 40; the left step is the segment
    // [x[10], x[11]].
    let seg0 = x[10];
    let mut positions = Vec::new();
    for &t in &[0.1, 0.3, 0.5, 0.7, 0.9] {
        let f = metrics::periodic_features(&prof, &x, t, FeatureTone::Bright);
        assert_eq!(f.len(), 1);
        let s = f[0].left_nm - seg0; // fraction of the 1-px segment
        eprintln!("t {t}: left edge at {s:.4} of the step segment");
        positions.push(s);
    }
    assert_close(positions[2], 0.5, 1e-9, "t = 0.5");
    assert!((positions[1] - 0.5).abs() > 0.1, "t = 0.3 is not at the midpoint");
    assert!((positions[1] - 0.3).abs() > 0.02, "nor at the linear-interpolation point");
}

/// Doc table (docs/metrics-and-process-window.md, metrics.rs comment):
/// worst errors over 16 sub-pixel phases on a = 0.5, b = 0.4, p = 180,
/// t = 0.27: CD 1.3e-3 / 7.1e-5 / 3.4e-6 / 2.2e-7 nm and NILS 3.7e-4 /
/// 1.5e-5 / 6.0e-6 / 6.9e-7 at 20 / 40 / 80 / 160 samples per period.
#[test]
fn measured_doc_crossing_error_table() {
    let (a, b, p, t) = (0.5_f64, 0.4_f64, 180.0_f64, 0.27_f64);
    let cd_exact = (p / PI) * ((a - t) / b).acos();
    let slope = b * (2.0 * PI / p) * (PI * cd_exact / p).sin();
    let nils_exact = cd_exact * slope / t;
    let doc = [
        (20usize, 1.3e-3, 3.7e-4),
        (40, 7.1e-5, 1.5e-5),
        (80, 3.4e-6, 6.0e-6),
        (160, 2.2e-7, 6.9e-7),
    ];
    for &(n, doc_cd, doc_nils) in &doc {
        let h = p / n as f64;
        let x = engine_x(n, h);
        let (mut wc, mut wn) = (0.0_f64, 0.0_f64);
        for q in 0..16 {
            let shift = h * q as f64 / 16.0;
            let prof: Vec<f64> =
                x.iter().map(|&x| a - b * (2.0 * PI * (x - shift) / p).cos()).collect();
            let cd = metrics::measure_cd_periodic(&prof, &x, t, FeatureTone::Dark).unwrap();
            let nl = metrics::nils_periodic(&prof, &x, t, FeatureTone::Dark, None).unwrap();
            wc = wc.max((cd - cd_exact).abs());
            wn = wn.max((nl - nils_exact).abs());
        }
        eprintln!(
            "N {n}: worst CD error {wc:.2e} nm (doc {doc_cd:.1e}), NILS {wn:.2e} (doc {doc_nils:.1e})"
        );
        assert!(wc <= doc_cd * 1.1, "CD error above the doc's number");
        assert!(wn <= doc_nils * 1.1, "NILS error above the doc's number");
    }
}

// ---------------------------------- features that do not print, or leave

/// A central bright feature too weak to print beside a strong one elsewhere
/// in the field: `measure_cd_periodic` returns the other feature's width,
/// with nothing in the return value saying which feature was measured.
#[test]
fn defect_cd_periodic_reports_off_centre_feature_when_centre_does_not_print() {
    let x = engine_x(400, 10.0); // field [-2000, 2000)
    let prof: Vec<f64> = x
        .iter()
        .map(|&x| 0.1 + 0.35 * gauss(x, 0.0, 60.0) + 0.8 * gauss(x, 1000.0, 150.0))
        .collect();
    let side = 2.0 * 150.0 * (2.0 * 2.0_f64.ln()).sqrt(); // 0.1 + 0.8 g >= 0.5
    let cd = metrics::measure_cd_periodic(&prof, &x, 0.5, FeatureTone::Bright);
    eprintln!("centre peak 0.45 < t = 0.5; measure_cd_periodic = {cd:?}, side feature {side:.2}");
    assert_close(cd.unwrap(), side, 0.5, "the side feature's width");
    let nils = metrics::nils_periodic(&prof, &x, 0.5, FeatureTone::Bright, None);
    assert!(nils.is_some(), "NILS is reported too, for the side feature");
}

/// The process window tracks, at each focus, "the tone feature nearest the
/// field centre at the nominal-dose threshold". Where the central feature
/// stops printing at the nominal dose, that column of the FEM silently
/// switches to another feature instead of NaN.
#[test]
fn defect_process_window_column_switches_feature_where_centre_does_not_print() {
    let x = engine_x(400, 10.0);
    let make = |amp_c: f64| -> Vec<f64> {
        x.iter()
            .map(|&x| 0.1 + amp_c * gauss(x, 0.0, 60.0) + 0.8 * gauss(x, 1000.0, 150.0))
            .collect()
    };
    let focuses = [0.0, 1000.0];
    let profiles = vec![make(0.8), make(0.35)];
    let pw = ProcessWindow::from_profiles(
        x.clone(),
        &focuses,
        profiles,
        &[100.0],
        ThresholdResist::new(50.0).unwrap(), // t = 0.5 at 100 mJ/cm²
        FeatureTone::Bright,
        140.0,
        10.0,
    )
    .unwrap();
    let central = 2.0 * 60.0 * (2.0 * 2.0_f64.ln()).sqrt();
    let side = 2.0 * 150.0 * (2.0 * 2.0_f64.ln()).sqrt();
    eprintln!(
        "FEM row: focus 0 -> {:.2} (central {central:.2}); focus 1000 -> {:.2} (side {side:.2}; central does not print)",
        pw.cd_matrix[[0, 0]],
        pw.cd_matrix[[0, 1]]
    );
    assert_close(pw.cd_matrix[[0, 0]], central, 0.5, "central feature in focus");
    assert_close(pw.cd_matrix[[0, 1]], side, 0.5, "defocused column measures the side feature");
}

/// Legacy open-profile `measure_cd`: the feature at the profile centre runs
/// off the left end of the window; the only crossing pair belongs to the
/// space to its right, and its width is returned as the CD.
#[test]
fn defect_legacy_measure_cd_returns_neighbour_when_centre_feature_leaves_window() {
    let x: Vec<f64> = (0..201).map(|i| -100.0 + i as f64).collect();
    let prof: Vec<f64> = x
        .iter()
        .map(|&x| if (40.0..70.0).contains(&x) { 1.0 } else { 0.0 })
        .collect();
    let cd = metrics::measure_cd(&prof, &x, 0.5);
    eprintln!("centre (x = 0) is in a dark run that leaves the window; measure_cd = {cd:?}");
    assert_close(cd.unwrap(), 30.0, 1.0, "the neighbouring space's width");
    // Same through measure_cd_2d (used by opc.rs model_based_opc and cd_at_z).
    let img = rows(&prof[..200], 4);
    let cd2 = metrics::measure_cd_2d(&img, -100.0, 100.0, 0.5);
    eprintln!("measure_cd_2d = {cd2:?}");
    assert!(cd2.is_some());
}

/// A NaN sample next to a crossing removes that crossing; the feature it
/// bounded is dropped without an error, and nothing flags it.
#[test]
fn defect_nan_sample_drops_a_feature_silently() {
    let (a, b, p) = (0.5, 0.4, 90.0);
    let x = engine_x(128, 180.0 / 128.0); // two periods in the field
    let mut prof: Vec<f64> = x.iter().map(|&x| a - b * (2.0 * PI * x / p).cos()).collect();
    let before = metrics::periodic_features(&prof, &x, 0.3, FeatureTone::Dark).len();
    // Poison the sample just left of the falling crossing of the line at x = 0
    // (crossing at x = -15).
    let j = x.iter().position(|&v| v > -15.0).unwrap() - 1;
    prof[j] = f64::NAN;
    let after = metrics::periodic_features(&prof, &x, 0.3, FeatureTone::Dark);
    eprintln!("features before {before}, after one NaN {}", after.len());
    assert_eq!(before, 2);
    assert!(after.len() < before);
}

// ------------------------------------------------------ DOF, EL, edges

// The process.rs test window: I(x; z) = a − b(z)·cos(2πx/p),
// b(z) = b0·exp(−((z − z0)/s)²), E_th = 9, target 60 nm ± 10 %.
const A: f64 = 0.5;
const B0: f64 = 0.45;
const Z0: f64 = 40.0;
const S: f64 = 150.0;
const P: f64 = 180.0;
const E_TH: f64 = 9.0;

fn b_of(z: f64) -> f64 {
    B0 * (-((z - Z0) / S).powi(2)).exp()
}

fn synthetic_window(focuses: &[f64], doses: &[f64]) -> ProcessWindow {
    let x = engine_x(128, P / 128.0);
    let profiles: Vec<Vec<f64>> = focuses
        .iter()
        .map(|&z| x.iter().map(|&x| A - b_of(z) * (2.0 * PI * x / P).cos()).collect())
        .collect();
    ProcessWindow::from_profiles(
        x,
        focuses,
        profiles,
        doses,
        ThresholdResist::new(E_TH).unwrap(),
        FeatureTone::Dark,
        60.0,
        10.0,
    )
    .unwrap()
}

fn doses_15_45() -> Vec<f64> {
    (0..31).map(|k| 15.0 + k as f64).collect()
}

/// DOF at the dose-to-size (closed form 120.656 nm, from z0 − 60.33 to
/// z0 + 60.33) with a focus scan that stops at z = 60: the reported DOF is
/// cut at the scan edge and nothing in the result says so.
#[test]
fn defect_dof_clipped_at_focus_scan_edge_without_flag() {
    let focuses: Vec<f64> = (0..17).map(|k| -100.0 + 10.0 * k as f64).collect(); // -100..60
    let pw = synthetic_window(&focuses, &doses_15_45());
    let full = synthetic_window(&(0..41).map(|k| -160.0 + 10.0 * k as f64).collect::<Vec<_>>(), &doses_15_45());
    let dof = pw.depth_of_focus();
    let dof_full = full.depth_of_focus();
    let r5 = pw.dof_at_el(5.0).map(|r| r.dof_nm());
    let r5_full = full.dof_at_el(5.0).map(|r| r.dof_nm());
    eprintln!(
        "scan -100..60: DOF {dof:.2} nm, DOF@5%EL {r5:?}; scan -160..240: DOF {dof_full:.2}, DOF@5%EL {r5_full:?}"
    );
    assert!((dof_full - 120.6557951451).abs() < 1.0);
    // Interval from the lower spec crossing (≈ -20.3) to the last focus (60).
    assert_close(dof, 60.0 - (Z0 - 60.3278975726), 1.0, "DOF cut at the scan edge");
    assert!(r5.unwrap() < r5_full.unwrap() - 30.0);
}

/// The iso-focal dose of the test window is E_th/a = 18 mJ/cm². With a dose
/// sweep of 20..45 it lies outside the sweep; the method returns a dose at
/// the sweep edge and does not say it is clipped.
#[test]
fn defect_iso_focal_dose_clipped_to_dose_sweep_without_flag() {
    let focuses: Vec<f64> = (0..41).map(|k| Z0 - 200.0 + 10.0 * k as f64).collect();
    let doses: Vec<f64> = (0..26).map(|k| 20.0 + k as f64).collect();
    let pw = synthetic_window(&focuses, &doses);
    let iso = pw.iso_focal_dose();
    eprintln!("true iso-focal dose 18; sweep 20..45 gives {iso:?}");
    assert_close(iso.unwrap(), 20.0, 0.05, "sweep edge returned");
}

/// One focus sample: DOF is reported as 0.0 — the same value as "nothing
/// prints" — while EL and dose-to-size are finite.
#[test]
fn defect_dof_zero_both_for_one_focus_sample_and_for_no_window() {
    let pw = synthetic_window(&[Z0], &doses_15_45());
    let dof = pw.depth_of_focus();
    let el = pw.exposure_latitude();
    let r = pw.dof_at_el(5.0);
    eprintln!(
        "one focus: best focus {}, DOF {dof}, EL {el:.3} %, DOF@5%EL {:?}",
        pw.best_focus(),
        r.map(|r| (r.dof_nm(), r.exposure_latitude_pct()))
    );
    assert_eq!(dof, 0.0);
    assert!(el > 20.0);
    // No window at all also gives 0.0.
    let x = engine_x(32, P / 32.0);
    let flat = ProcessWindow::from_profiles(
        x,
        &[Z0],
        vec![vec![0.4; 32]],
        &[30.0],
        ThresholdResist::new(E_TH).unwrap(),
        FeatureTone::Dark,
        60.0,
        10.0,
    )
    .unwrap();
    assert_eq!(flat.depth_of_focus(), 0.0);
    assert_eq!(flat.exposure_latitude(), 0.0);
}

/// ProcessRectangle's doc: "every (dose, focus) in it prints within
/// tolerance". Checked on a dense grid inside the DOF@5 %EL rectangle with
/// (a) the window's own `cd_at` and (b) the exact model, at 10 nm and
/// 50 nm focus steps. Reports the worst CD excursion outside the spec.
#[test]
fn measured_dof_at_el_rectangle_inside_spec() {
    let (lo, hi) = (54.0, 66.0);
    for &step in &[10.0, 50.0] {
        let nz = (400.0 / step) as usize + 1;
        let focuses: Vec<f64> = (0..nz).map(|k| Z0 - 200.0 + step * k as f64).collect();
        let pw = synthetic_window(&focuses, &doses_15_45());
        let r = pw.dof_at_el(5.0).unwrap();
        let (mut worst_own, mut worst_true) = (0.0_f64, 0.0_f64);
        for i in 0..=40 {
            let z = r.focus_min_nm + (r.focus_max_nm - r.focus_min_nm) * i as f64 / 40.0;
            for k in 0..=20 {
                let d = r.dose_min_mj_cm2 + (r.dose_max_mj_cm2 - r.dose_min_mj_cm2) * k as f64 / 20.0;
                if let Some(c) = pw.cd_at(d, z) {
                    worst_own = worst_own.max(lo - c).max(c - hi);
                }
                let t = E_TH / d;
                let c_true = (P / PI) * ((A - t) / b_of(z)).acos();
                worst_true = worst_true.max(lo - c_true).max(c_true - hi);
            }
        }
        eprintln!(
            "focus step {step}: rectangle DOF {:.2} nm EL {:.3} %; worst out-of-spec by own cd_at {:.4} nm, by exact model {:.4} nm",
            r.dof_nm(),
            r.exposure_latitude_pct(),
            worst_own,
            worst_true
        );
    }
}

/// Mack's glossary (lithoguru.com/scientist/glossary/N.html, read
/// 2026-12-05): NILS is the log-slope "measured at the desired photoresist
/// edge position, normalized by multiplying by the nominal resist feature
/// width". For a cosine line of nominal width p/2 that is π·b/a. The code's
/// NILS takes the slope at the printed edge and divides by the threshold;
/// off size it differs from the glossary value with either width.
#[test]
fn defect_nils_off_size_differs_from_glossary_definition() {
    let (a, b, p) = (0.5_f64, 0.4_f64, 180.0_f64);
    let x = engine_x(90, 2.0);
    let prof: Vec<f64> = x.iter().map(|&x| a - b * (2.0 * PI * x / p).cos()).collect();
    let glossary = PI * b / a;
    for &t in &[0.3, 0.4, 0.5] {
        let n_meas = metrics::nils_periodic(&prof, &x, t, FeatureTone::Dark, None).unwrap();
        let n_nom = metrics::nils_periodic(&prof, &x, t, FeatureTone::Dark, Some(p / 2.0)).unwrap();
        eprintln!(
            "t {t}: NILS (measured CD) {n_meas:.4}, (nominal width) {n_nom:.4}, glossary {glossary:.4}"
        );
        if t == 0.5 {
            // On size (t = a puts the edge at the nominal p/4): all agree.
            assert!((n_meas / glossary - 1.0).abs() < 2e-3);
            assert!((n_nom / glossary - 1.0).abs() < 2e-3);
        } else {
            assert!((n_nom / glossary - 1.0).abs() > 0.1);
        }
    }
}

// ------------------------------------------ added after the mutant run

/// `ProcessWindow::compute` / `compute_threshold_model` always cut the
/// image along x (`centre_profile`, process.rs:485-488). For horizontal
/// lines (pattern repeating along y) that cut is uniform: nothing prints at
/// any dose or focus and the window is reported empty, without an error.
/// The same mask drawn vertical gives a finite window. (The CLI `sweep`
/// transposes horizontal lines itself; the Python and GUI process windows
/// call `compute`.)
#[test]
fn defect_compute_cuts_along_x_so_horizontal_lines_print_nothing() {
    use highuvlith_core::aerial::AerialImageEngine;
    use highuvlith_core::mask::{LineOrientation, Mask};
    use highuvlith_core::optics::ProjectionOptics;
    use highuvlith_core::source::VuvSource;
    use highuvlith_core::types::GridConfig;

    let source = VuvSource::f2_laser(0.5).unwrap();
    let optics = ProjectionOptics::new(0.75).unwrap();
    let grid = GridConfig {
        size: 64,
        pixel_nm: 300.0 / 64.0,
    };
    let engine = AerialImageEngine::new(&source, &optics, grid, 10).unwrap();
    let doses = [25.0, 30.0, 35.0];
    let focuses = [-100.0, 0.0, 100.0];
    let run = |o: LineOrientation| {
        let mask = Mask::line_space_with(150.0, 300.0, o, 0.0).unwrap();
        ProcessWindow::compute(&engine, &mask, &doses, &focuses, 0.3, 150.0, 10.0).unwrap()
    };
    let v = run(LineOrientation::Vertical);
    let h = run(LineOrientation::Horizontal);
    let finite = |pw: &ProcessWindow| pw.cd_matrix.iter().filter(|c| c.is_finite()).count();
    eprintln!(
        "vertical: {} finite CDs, DOF {:.1}, EL {:.2}; horizontal: {} finite CDs, DOF {:.1}, EL {:.2}",
        finite(&v),
        v.depth_of_focus(),
        v.exposure_latitude(),
        finite(&h),
        h.depth_of_focus(),
        h.exposure_latitude()
    );
    assert_eq!(finite(&v), 9);
    assert_eq!(finite(&h), 0);
    assert_eq!(h.depth_of_focus(), 0.0);
    assert_eq!(h.exposure_latitude(), 0.0);
}

/// Two DOF rules on the same window: `depth_of_focus()` interpolates the CD
/// linearly in focus and stops at a sample whose neighbour does not print
/// (no interpolation into a NaN); `dof_at_el` interpolates the per-focus
/// dose limits linearly in focus. Five focus samples, b = 0.2 / 0.40 /
/// 0.45 / 0.40 / 0.2: at the dose-to-size the line does not print at ±200,
/// so DOF at size stops at ±100 exactly; the dose limits at ±200 exist (at
/// lower doses), so the rectangles reach past ±100. Inside the DOF@5 %EL
/// rectangle the window's own `cd_at` is then far out of spec.
#[test]
fn measured_depth_of_focus_and_dof_at_el_disagree_next_to_unprinted_sample() {
    let x = engine_x(128, P / 128.0);
    let focuses = [-200.0, -100.0, 0.0, 100.0, 200.0];
    let bs = [0.2, 0.40, 0.45, 0.40, 0.2];
    let profiles: Vec<Vec<f64>> = bs
        .iter()
        .map(|&b| x.iter().map(|&x| A - b * (2.0 * PI * x / P).cos()).collect())
        .collect();
    let pw = ProcessWindow::from_profiles(
        x,
        &focuses,
        profiles,
        &doses_15_45(),
        ThresholdResist::new(E_TH).unwrap(),
        FeatureTone::Dark,
        60.0,
        10.0,
    )
    .unwrap();
    let dof = pw.depth_of_focus();
    let d2s = pw.dose_to_size().unwrap();
    let r0 = pw.dof_at_el(0.01).unwrap();
    let r5 = pw.dof_at_el(5.0).unwrap();
    // CD by the window's own interpolation at the rectangle's focus ends.
    let mut worst = 0.0_f64;
    for k in 0..=10 {
        let d = r5.dose_min_mj_cm2 + (r5.dose_max_mj_cm2 - r5.dose_min_mj_cm2) * k as f64 / 10.0;
        for &z in &[r5.focus_min_nm, r5.focus_max_nm] {
            if let Some(c) = pw.cd_at(d, z) {
                worst = worst.max(54.0 - c).max(c - 66.0);
            }
        }
    }
    eprintln!(
        "dose-to-size {d2s:.3}; DOF at size {dof:.2} nm; DOF@0.01%EL {:.2} nm (dose {:.3}..{:.3}); DOF@5%EL {:.2} nm (focus {:.1}..{:.1}, dose {:.3}..{:.3}); worst out-of-spec by cd_at at its focus ends {worst:.2} nm",
        r0.dof_nm(),
        r0.dose_min_mj_cm2,
        r0.dose_max_mj_cm2,
        r5.dof_nm(),
        r5.focus_min_nm,
        r5.focus_max_nm,
        r5.dose_min_mj_cm2,
        r5.dose_max_mj_cm2
    );
    assert_close(dof, 200.0, 1e-9, "DOF at size stops at the printing samples");
    assert!(r5.dof_nm() > dof + 50.0);
    assert!(worst > 5.0);
}

/// resist.rs 2D path (`peb_diffuse`, used by the Python resist profile):
/// the blur clamps at the field edges (`jj.clamp(0, nx - 1)`), though the
/// engine's image is periodic. On a one-period cosine latent image the
/// exact periodic blur scales the cosine by exp(−2π²σ²/p²); report the
/// error at the field centre and at the edge columns.
#[test]
fn measured_peb_diffuse_edges_vs_periodic_blur() {
    use highuvlith_core::resist::{peb_diffuse, LatentImage};
    let (n, h, sigma) = (64usize, 10.0, 30.0);
    let p = n as f64 * h;
    let x = engine_x(n, h);
    let m0: Vec<f64> = x.iter().map(|&x| 0.5 + 0.3 * (2.0 * PI * x / p).cos()).collect();
    let mut latent = LatentImage { pac: rows(&m0, 8) };
    peb_diffuse(&mut latent, sigma, h);
    let damp = (-2.0 * PI * PI * sigma * sigma / (p * p)).exp();
    let exact: Vec<f64> = x.iter().map(|&x| 0.5 + 0.3 * damp * (2.0 * PI * x / p).cos()).collect();
    let err: Vec<f64> = (0..n).map(|j| latent.pac[[4, j]] - exact[j]).collect();
    let centre = err[n / 2 - 2..n / 2 + 2].iter().fold(0.0_f64, |m, e| m.max(e.abs()));
    let edge = err[..3].iter().chain(err[n - 3..].iter()).fold(0.0_f64, |m, e| m.max(e.abs()));
    eprintln!("peb_diffuse vs periodic blur: max |error| centre {centre:.2e}, edge columns {edge:.2e} (cosine amplitude 0.3)");
    assert!(edge > 10.0 * centre);
}

/// Crossings inside or next to the periodic wrap segment (between the last
/// sample and the first sample + period) are as accurate as anywhere else:
/// a dark line of the a = 0.5, b = 0.4, p = 180 fixture (CD 60 nm at
/// t = 0.3) is slid so that its right edge passes through x = 90 (the field
/// edge) in quarter-pixel steps.
#[test]
fn sound_crossing_accuracy_through_the_wrap_segment() {
    let (a, b, p, t) = (0.5_f64, 0.4_f64, 180.0_f64, 0.3_f64);
    let x = engine_x(90, 2.0);
    let cd_exact = (p / PI) * ((a - t) / b).acos();
    let nils_exact = cd_exact * b * (2.0 * PI / p) * (PI * cd_exact / p).sin() / t;
    let mut worst = (0.0_f64, 0.0_f64);
    for q in 0..=24 {
        let c = 57.0 + 0.25 * q as f64; // right edge from 87 to 93 (wraps past 90)
        let prof: Vec<f64> = x.iter().map(|&x| a - b * (2.0 * PI * (x - c) / p).cos()).collect();
        let cd = metrics::measure_cd_periodic(&prof, &x, t, FeatureTone::Dark).unwrap();
        let nl = metrics::nils_periodic(&prof, &x, t, FeatureTone::Dark, None).unwrap();
        worst.0 = worst.0.max((cd - cd_exact).abs());
        worst.1 = worst.1.max((nl / nils_exact - 1.0).abs());
    }
    eprintln!("through the wrap: worst CD error {:.2e} nm, worst NILS rel. error {:.2e}", worst.0, worst.1);
    assert!(worst.0 < 2e-3);
    assert!(worst.1 < 5e-4);
}

/// The Fritsch–Carlson limiter (metrics.rs:206-211) is what keeps the cubic
/// monotone on a shallow segment between steep neighbours. Symmetric data
/// 0, 0, 0.49, 0.51, 1, 1 (and mirrored): at t = 0.5 each edge must be at
/// the middle of its 0.49 → 0.51 segment and both edges at the same slope.
#[test]
fn sound_limiter_keeps_crossing_inside_shallow_segment() {
    let n = 64usize;
    let x = engine_x(n, 1.0);
    let mut prof = vec![0.0; n];
    for (j, v) in prof.iter_mut().enumerate() {
        *v = match j {
            0..=19 => 0.0,
            20 => 0.49,
            21 => 0.51,
            22..=41 => 1.0,
            42 => 0.51,
            43 => 0.49,
            _ => 0.0,
        };
    }
    let f = metrics::periodic_features(&prof, &x, 0.5, FeatureTone::Bright);
    assert_eq!(f.len(), 1);
    let left_mid = 0.5 * (x[20] + x[21]);
    let right_mid = 0.5 * (x[42] + x[43]);
    eprintln!(
        "steep ledge: left {:.4} (mid {left_mid}), right {:.4} (mid {right_mid}), slopes {:.4} / {:.4}",
        f[0].left_nm, f[0].right_nm, f[0].left_slope, f[0].right_slope
    );
    assert_close(f[0].left_nm, left_mid, 1e-9, "left edge");
    assert_close(f[0].right_nm, right_mid, 1e-9, "right edge");
    // Every threshold inside the ledge lands inside its segment, in order.
    let mut last = f64::NEG_INFINITY;
    for k in 1..20 {
        let t = 0.49 + 0.02 * k as f64 / 20.0;
        let l = metrics::periodic_features(&prof, &x, t, FeatureTone::Bright)[0].left_nm;
        assert!(l > x[20] && l < x[21] && l > last, "t {t}: left edge {l}");
        last = l;
    }
}

/// CD error of the 1-mirror bright line (incoherent, 400 nm, NA 0.25,
/// pitch 1080 nm) on the stepper-like grid (pixel 67.5 nm, 16 per period)
/// as the threshold approaches the line's peak — where "prints, but only
/// just" lives. Exact: CD = (p/π)·arccos((t − a)/b). Thresholds above the
/// largest sample cannot be measured (sample-based detection): the true
/// peak a + b is between two samples on this grid.
#[test]
fn measured_cd_error_near_printing_onset_on_stepper_grid() {
    let p = 1080.0_f64;
    let h = 67.5;
    let x = engine_x(16, h);
    let prof = incoherent_bright_lines(&x, p / 2.0, p, 400.0, 0.25);
    let (a, b) = (0.5, first_order_amplitude(p, 400.0, 0.25));
    let i_max_sampled = prof.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    eprintln!("true peak {:.5}, largest sample {:.5}", a + b, i_max_sampled);
    for &frac in &[0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.995] {
        let t = a + frac * (i_max_sampled - a);
        let exact = (p / PI) * ((t - a) / b).acos();
        let cd = metrics::measure_cd_periodic(&prof, &x, t, FeatureTone::Bright);
        eprintln!(
            "t {t:.5}: CD {:?} exact {exact:.3} error {:?}",
            cd.map(|c| (c * 1000.0).round() / 1000.0),
            cd.map(|c| ((c - exact) * 1000.0).round() / 1000.0)
        );
    }
    let t_gap = 0.5 * (i_max_sampled + a + b);
    let exact_gap = (p / PI) * ((t_gap - a) / b).acos();
    let cd_gap = metrics::measure_cd_periodic(&prof, &x, t_gap, FeatureTone::Bright);
    eprintln!("t {t_gap:.5} (between largest sample and true peak): CD {cd_gap:?}, exact {exact_gap:.3}");
    assert!(cd_gap.is_none());
}

/// Asymmetric line: I(x) = a − b·cos(kx) + c·sin(2kx). Its two edges have
/// different slopes; ILS is documented as the mean of |dI/dx| over the two
/// edges divided by t (metrics.rs:434-449), legacy `nils` as CD · |dI/dx|
/// at the crossing nearest the profile centre / t (metrics.rs:596-617).
/// Edges are found on the analytic function by bisection.
#[test]
fn sound_ils_and_legacy_nils_on_asymmetric_edges() {
    let (a, b, c, p, t) = (0.5_f64, 0.4_f64, 0.08_f64, 180.0_f64, 0.3_f64);
    let k = 2.0 * PI / p;
    let f = |x: f64| a - b * (k * x).cos() + c * (2.0 * k * x).sin();
    let df = |x: f64| b * k * (k * x).sin() + 2.0 * c * k * (2.0 * k * x).cos();
    let root = |mut lo: f64, mut hi: f64| {
        let flo = f(lo) - t;
        for _ in 0..200 {
            let m = 0.5 * (lo + hi);
            if (f(m) - t).signum() == flo.signum() { lo = m } else { hi = m }
        }
        0.5 * (lo + hi)
    };
    let xl = root(-60.0, 0.0); // falling edge left of the minimum near 0
    let xr = root(0.0, 60.0);
    let (sl, sr) = (df(xl), df(xr));
    assert!(sl < 0.0 && sr > 0.0 && (sl.abs() - sr.abs()).abs() > 1e-3);
    let ils_exact = 0.5 * (sl.abs() + sr.abs()) / t;
    let x = engine_x(256, p / 256.0);
    let prof: Vec<f64> = x.iter().map(|&x| f(x)).collect();
    let cd = metrics::measure_cd_periodic(&prof, &x, t, FeatureTone::Dark).unwrap();
    let ils = metrics::image_log_slope(&prof, &x, t, FeatureTone::Dark).unwrap();
    eprintln!("edges {xl:.4} / {xr:.4}, slopes {sl:.5} / {sr:.5}; CD {cd:.4}; ILS {ils:.6} vs {ils_exact:.6}");
    assert_close(cd, xr - xl, 1e-4, "CD");
    assert!((ils / ils_exact - 1.0).abs() < 1e-5, "ILS {ils} vs {ils_exact}");
    // Legacy open-profile nils: slope at the crossing nearest x = 0.
    let near = if xl.abs() < xr.abs() { sl } else { sr };
    let nl = metrics::nils(&prof, &x, t).unwrap();
    let nl_exact = (xr - xl) * near.abs() / t;
    eprintln!("legacy nils {nl:.6} vs {nl_exact:.6}");
    assert!((nl / nl_exact - 1.0).abs() < 1e-5);
}

/// `mtf_from_image` uses the centre row (metrics.rs:666-671): on an image
/// whose rows differ, it equals the modulation of row ny/2.
#[test]
fn sound_mtf_from_image_reads_centre_row() {
    let img = Array2::from_shape_fn((8, 32), |(i, j)| {
        let m = 0.1 * (i as f64 + 1.0);
        0.5 + m * (2.0 * PI * j as f64 / 32.0).cos()
    });
    let want = 0.1 * 5.0 / 0.5; // row 4: modulation 0.5 / mean 0.5
    assert_close(metrics::mtf_from_image(&img), want, 1e-12, "centre row modulation");
}

/// Wrap-aware choice of the feature nearest the field centre: a narrow
/// feature just left of centre (x = −10) and a wide one at +300 (field
/// [−500, 500)). The nearest is the narrow one.
#[test]
fn sound_nearest_centre_feature_is_wrap_aware_on_both_sides() {
    let x = engine_x(500, 2.0);
    let prof: Vec<f64> = x
        .iter()
        .map(|&x| 0.1 + 0.8 * gauss(x, -10.0, 20.0) + 0.8 * gauss(x, 300.0, 60.0))
        .collect();
    let narrow = 2.0 * 20.0 * (2.0 * 2.0_f64.ln()).sqrt();
    let cd = metrics::measure_cd_periodic(&prof, &x, 0.5, FeatureTone::Bright).unwrap();
    assert_close(cd, narrow, 0.05, "narrow feature nearest centre");
}

/// `pixel_centres` puts sample j at x_min + (j + ½)Δx (metrics.rs:543-550),
/// matching the engine's grid; feature positions from `periodic_features`
/// then sit where the pattern put them (a bright line centred on x = 0).
#[test]
fn sound_pixel_centres_and_feature_positions() {
    assert_eq!(metrics::pixel_centres(4, -2.0, 2.0), vec![-1.5, -0.5, 0.5, 1.5]);
    let p = 1080.0;
    let x = metrics::pixel_centres(16, -p / 2.0, p / 2.0);
    let prof = incoherent_bright_lines(&x, p / 2.0, p, 400.0, 0.25);
    let f = metrics::periodic_features(&prof, &x, 0.5, FeatureTone::Bright);
    assert_eq!(f.len(), 1);
    assert_close(f[0].centre_nm, 0.0, 1e-6, "line centre");
    assert_close(f[0].left_nm, -270.0, 1e-6, "left edge");
}

/// FeatureEdges::left_nm is documented to lie inside the field
/// [x_first − Δx/2, x_first − Δx/2 + period) (metrics.rs:103). Slide a
/// bright space's left edge through the field edge in tenth-pixel steps.
#[test]
fn sound_feature_left_edge_folded_into_documented_field() {
    let (a, b, p, t) = (0.5_f64, 0.4_f64, 180.0_f64, 0.3_f64);
    let h = 2.0;
    let x = engine_x(90, h);
    let x_lo = x[0] - 0.5 * h;
    for q in 0..=40 {
        // Dark line right edge (= bright space left edge) from 88 to 92.
        let c = 58.0 + 0.1 * q as f64;
        let prof: Vec<f64> = x.iter().map(|&x| a - b * (2.0 * PI * (x - c) / p).cos()).collect();
        for f in metrics::periodic_features(&prof, &x, t, FeatureTone::Bright) {
            assert!(
                f.left_nm >= x_lo && f.left_nm < x_lo + p,
                "c {c}: left {} outside [{x_lo}, {})",
                f.left_nm,
                x_lo + p
            );
            assert!(f.centre_nm >= x_lo && f.centre_nm < x_lo + p);
        }
    }
}

/// Best focus on a focus grid that does not have a sample at the true best
/// focus (z0 = 40; samples at 35 and 45): the Bossung vertex fit must still
/// land near 40.
#[test]
fn sound_best_focus_on_offset_focus_grid() {
    let focuses: Vec<f64> = (0..41).map(|k| -155.0 + 10.0 * k as f64).collect();
    let pw = synthetic_window(&focuses, &doses_15_45());
    let bf = pw.best_focus();
    eprintln!("offset grid: best focus {bf:.4} (true {Z0})");
    assert_close(bf, Z0, 0.3, "best focus");
}

/// Bright-tone DOF closed form: the same image read as a bright space,
/// target 120 nm ± 10 % (dark CD in [48, 72]); at the dose-to-size
/// t* = a − b0·cos(π/3) = 0.275 the space exits the spec through its upper
/// limit where b(z) = (a − t*)/cos(48°), so
/// DOF = 2·s·sqrt(ln(b0·cos 48° / (a − t*))) = 161.93 nm.
#[test]
fn sound_bright_tone_dof_closed_form_exits_through_upper_limit() {
    let focuses: Vec<f64> = (0..41).map(|k| Z0 - 200.0 + 10.0 * k as f64).collect();
    let x = engine_x(128, P / 128.0);
    let profiles: Vec<Vec<f64>> = focuses
        .iter()
        .map(|&z| x.iter().map(|&x| A - b_of(z) * (2.0 * PI * x / P).cos()).collect())
        .collect();
    let pw = ProcessWindow::from_profiles(
        x,
        &focuses,
        profiles,
        &doses_15_45(),
        ThresholdResist::new(E_TH).unwrap(),
        FeatureTone::Bright,
        120.0,
        10.0,
    )
    .unwrap();
    let t_star = A - B0 * (PI / 3.0).cos();
    let want = 2.0 * S * (B0 * (48.0_f64.to_radians()).cos() / (A - t_star)).ln().sqrt();
    let dof = pw.depth_of_focus();
    eprintln!("bright DOF {dof:.4} vs closed form {want:.4}; d2s {:?}", pw.dose_to_size());
    assert_close(pw.dose_to_size().unwrap(), E_TH / t_star, 1e-3, "dose-to-size");
    assert!((dof / want - 1.0).abs() < 5e-3, "DOF {dof} vs {want}");
}

/// Between focus samples, `cd_at`, `dose_limits_at` and `dose_to_size_at`
/// are documented as linear in focus (process.rs:677-680, 879-880,
/// 897-898). Checked at a quarter of the way between two samples.
#[test]
fn sound_between_samples_values_are_linear_in_focus() {
    let focuses: Vec<f64> = (0..41).map(|k| Z0 - 200.0 + 10.0 * k as f64).collect();
    let pw = synthetic_window(&focuses, &doses_15_45());
    let (z0, z1) = (Z0 + 30.0, Z0 + 40.0);
    let z = z0 + 2.5;
    let c = pw.cd_at(30.0, z).unwrap();
    let (c0, c1) = (pw.cd_at(30.0, z0).unwrap(), pw.cd_at(30.0, z1).unwrap());
    assert_close(c, c0 + 0.25 * (c1 - c0), 1e-9, "cd_at");
    let (a, b) = pw.dose_limits_at(z).unwrap();
    let (a0, b0) = pw.dose_limits_at(z0).unwrap();
    let (a1, b1) = pw.dose_limits_at(z1).unwrap();
    assert_close(a, a0 + 0.25 * (a1 - a0), 1e-9, "dose_limits_at lower");
    assert_close(b, b0 + 0.25 * (b1 - b0), 1e-9, "dose_limits_at upper");
    let d = pw.dose_to_size_at(z).unwrap();
    let (d0, d1) = (pw.dose_to_size_at(z0).unwrap(), pw.dose_to_size_at(z1).unwrap());
    assert_close(d, d0 + 0.25 * (d1 - d0), 1e-9, "dose_to_size_at");
}

/// Tabulated FEM (`from_cd_matrix`): CD linear in dose between rows
/// (process.rs:23-25), the longest in-spec dose run kept
/// (process.rs:344-345), and the dose-to-size crossing nearest the nominal
/// dose (process.rs:870).
#[test]
fn sound_tabulated_matrix_rules() {
    let doses = [10.0, 20.0, 30.0, 40.0, 50.0];
    let focuses = [-50.0, 0.0, 50.0];
    // CD per dose (same at every focus), linear between rows: in spec
    // [54, 66] from d = 17 to 23 (a 6 mJ/cm² run) and from 40 to 50 (a
    // 10 mJ/cm² run); the target 60 is printed at d = 20 (10 from the
    // nominal 30) and at d = 45 (15 from it).
    let col = [80.0, 60.0, 80.0, 66.0, 54.0];
    let m = Array2::from_shape_fn((5, 3), |(i, _)| col[i]);
    let pw = ProcessWindow::from_cd_matrix(&doses, &focuses, m, 60.0, 10.0).unwrap();
    assert_close(pw.cd_at(25.0, 0.0).unwrap(), 70.0, 1e-9, "linear in dose");
    let (lo, hi) = pw.dose_limits[1].unwrap();
    eprintln!("tabulated dose limits {lo} .. {hi}; d2s {:?}", pw.dose_to_size());
    assert_close(lo, 40.0, 1e-9, "long run starts at 40");
    assert_close(hi, 50.0, 1e-9, "long run ends at 50");
    assert_close(pw.dose_to_size().unwrap(), 20.0, 1e-9, "nearest the nominal dose");
}

/// `depth_of_focus` takes the in-spec focus run that contains best focus,
/// not the longest one (process.rs:910-913). Tabulated, dose-independent
/// Bossung: a parabola around z = 0 (in spec for |z| < 66.7) and a longer
/// flat in-spec run at z ≤ −200.
#[test]
fn sound_depth_of_focus_uses_run_containing_best_focus() {
    let focuses: Vec<f64> = (0..17).map(|k| -400.0 + 50.0 * k as f64).collect();
    let cd = |z: f64| -> f64 {
        if z <= -200.0 {
            61.0
        } else if z >= 200.0 {
            90.0
        } else {
            60.0 + 12.0 * (z / 100.0).powi(2)
        }
    };
    let doses = [25.0, 30.0, 35.0];
    let m = Array2::from_shape_fn((3, 17), |(_, j)| cd(focuses[j]));
    let pw = ProcessWindow::from_cd_matrix(&doses, &focuses, m, 60.0, 10.0).unwrap();
    let bf = pw.best_focus();
    let dof = pw.depth_of_focus();
    // Run around 0: crossings of 66 between ±50 (63) and ±100 (72).
    let half = 50.0 + 50.0 * (66.0 - 63.0) / (72.0 - 63.0);
    eprintln!("best focus {bf}; DOF {dof:.3} (run around 0: {:.3})", 2.0 * half);
    assert_close(bf, 0.0, 1.0, "best focus at the parabola vertex");
    assert_close(dof, 2.0 * half, 1e-6, "run containing best focus");
}

//! A depth of focus cut short by the focus scan says so (Tentzhen audit of
//! fork main 32aaf58, finding D2).
//!
//! Before: where the CD was still in spec at the first or last focus
//! sample, `depth_of_focus` and the process-window rectangles ended there
//! and reported the length up to that end as the depth of focus (the
//! scan's whole width where both ends were in spec), with nothing to tell
//! a scan's end from a spec crossing. The CLI's default scan is ±200 nm; a
//! stepper of NA 0.25 at 400 nm has a Rayleigh depth of focus
//! λ/(2NA²) = 3.2 µm.
//! Now [`ProcessWindow::depth_of_focus_interval`] and
//! [`ProcessWindow::reaches_scan_edge`] say when an end is the scan's.
//!
//! Engine-free: the window is the process module's own test window,
//! I(x; z) = a − b(z)·cos(2πx/p) with b(z) = b0·exp(−((z − z0)/s)²), whose
//! depth of focus at the dose-to-size has a closed form.

use std::f64::consts::PI;

use highuvlith_core::metrics::FeatureTone;
use highuvlith_core::process::{ProcessWindow, ThresholdResist};
use ndarray::Array2;

const A: f64 = 0.5;
const B0: f64 = 0.45;
const Z0: f64 = 40.0;
const S: f64 = 150.0;
const P: f64 = 180.0;
const E_TH: f64 = 9.0;
/// DOF at the dose-to-size for target 60 nm ± 10 %: z0 ± 60.328 nm
/// (process.rs, `test_synthetic_best_focus_dose_to_size_dof_el`).
const DOF_CLOSED_FORM: f64 = 120.655_795_145_1;

fn engine_x(n: usize, h: f64) -> Vec<f64> {
    let half = n as f64 * h / 2.0;
    (0..n).map(|j| -half + (j as f64 + 0.5) * h).collect()
}

fn window(focuses: &[f64]) -> ProcessWindow {
    let x = engine_x(128, P / 128.0);
    let b = |z: f64| B0 * (-((z - Z0) / S).powi(2)).exp();
    let profiles = focuses
        .iter()
        .map(|&z| {
            x.iter()
                .map(|&x| A - b(z) * (2.0 * PI * x / P).cos())
                .collect()
        })
        .collect();
    let doses: Vec<f64> = (0..31).map(|k| 15.0 + k as f64).collect();
    ProcessWindow::from_profiles(
        x,
        focuses,
        profiles,
        &doses,
        ThresholdResist::new(E_TH).unwrap(),
        FeatureTone::Dark,
        60.0,
        10.0,
    )
    .unwrap()
}

fn scan(lo: f64, step: f64, n: usize) -> Vec<f64> {
    (0..n).map(|k| lo + step * k as f64).collect()
}

#[test]
fn a_depth_of_focus_inside_the_scan_reaches_neither_end() {
    let pw = window(&scan(-160.0, 10.0, 41)); // −160 … 240 nm
    let i = pw.depth_of_focus_interval().unwrap();
    assert!((i.dof_nm() - DOF_CLOSED_FORM).abs() < 1.0, "{i:?}");
    assert!(!i.at_scan_start && !i.at_scan_end && !i.reaches_scan_edge());
    assert_eq!(pw.depth_of_focus(), i.dof_nm());
    let r = pw.dof_at_el(5.0).unwrap();
    assert!(!pw.reaches_scan_edge(&r), "{r:?}");
}

#[test]
fn a_depth_of_focus_cut_by_the_scan_s_end_says_so() {
    let full = window(&scan(-160.0, 10.0, 41)).dof_at_el(5.0).unwrap();
    // The scan stops at 60 nm, inside the in-spec interval (to 100.3 nm).
    let pw = window(&scan(-100.0, 10.0, 17)); // −100 … 60 nm
    let i = pw.depth_of_focus_interval().unwrap();
    assert!(
        i.at_scan_end && !i.at_scan_start && i.reaches_scan_edge(),
        "{i:?}"
    );
    assert_eq!(i.focus_max_nm, 60.0);
    // The lower end is still the spec crossing, z0 − 60.33 nm.
    assert!(
        (i.focus_min_nm - (Z0 - DOF_CLOSED_FORM / 2.0)).abs() < 1.0,
        "{i:?}"
    );
    assert!(i.dof_nm() < DOF_CLOSED_FORM - 30.0);
    // The DOF@5 %EL rectangle is cut too, and says so. On this scan the
    // whole in-spec run has EL ≥ 5 %, so the rectangle is that run.
    let r = pw.dof_at_el(5.0).unwrap();
    assert_eq!(r.focus_max_nm, 60.0, "{r:?}");
    assert!(pw.reaches_scan_edge(&r), "{r:?}");
    assert!(r.dof_nm() < full.dof_nm() - 30.0);
    assert_eq!(pw.focus_scan_nm(), (-100.0, 60.0));
    // From −160 the run is too long for 5 % EL, and the longest rectangle
    // is found by bisection, which stops short of the scan's end, here by
    // less than a billionth of the scan's width: still the scan's end.
    let long = window(&scan(-160.0, 10.0, 23)); // −160 … 60 nm
    let r = long.dof_at_el(5.0).unwrap();
    assert!(
        r.focus_max_nm < 60.0 && r.focus_max_nm > 60.0 - 1e-9 * 220.0,
        "{r:?}"
    );
    assert!(long.reaches_scan_edge(&r), "{r:?}");
    assert!(r.dof_nm() < full.dof_nm() - 30.0);
}

#[test]
fn a_scan_inside_the_in_spec_interval_reaches_both_ends() {
    let pw = window(&scan(0.0, 10.0, 9)); // 0 … 80 nm, all in spec
    let i = pw.depth_of_focus_interval().unwrap();
    assert!(i.at_scan_start && i.at_scan_end, "{i:?}");
    assert_eq!((i.focus_min_nm, i.focus_max_nm), (0.0, 80.0));
    // One focus sample: a DOF of 0 that is the scan's, not "nothing prints".
    let one = window(&[Z0]);
    let i1 = one.depth_of_focus_interval().unwrap();
    assert_eq!(one.depth_of_focus(), 0.0);
    assert!(i1.at_scan_start && i1.at_scan_end);
}

#[test]
fn no_in_spec_focus_has_no_interval() {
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
    assert_eq!(flat.depth_of_focus_interval(), None);
    assert_eq!(flat.depth_of_focus(), 0.0);
}

#[test]
fn an_interval_ending_where_the_feature_stops_printing_is_not_the_scan_s() {
    // Tabulated: in spec (60 nm) at −20 … 20, not printing (NaN) at ±40,
    // printing at ±60 again but out of spec. The interval ends at ±20,
    // samples inside the scan.
    let focuses = [-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0];
    let doses = [10.0, 20.0];
    let row = [80.0, f64::NAN, 60.0, 60.0, 60.0, f64::NAN, 80.0];
    let cd = Array2::from_shape_fn((2, 7), |(_, j)| row[j]);
    let pw = ProcessWindow::from_cd_matrix(&doses, &focuses, cd, 60.0, 10.0).unwrap();
    let i = pw.depth_of_focus_interval().unwrap();
    assert_eq!((i.focus_min_nm, i.focus_max_nm), (-20.0, 20.0));
    assert!(!i.reaches_scan_edge(), "{i:?}");
}

#[test]
fn a_depth_of_focus_cut_by_the_scan_s_start_says_so() {
    // The mirror of the end case about z0: the scan starts at 20 nm, inside
    // the in-spec interval (from −20.3 nm), and goes past its upper end.
    let pw = window(&scan(20.0, 10.0, 19)); // 20 … 200 nm
    let i = pw.depth_of_focus_interval().unwrap();
    assert!(
        i.at_scan_start && !i.at_scan_end && i.reaches_scan_edge(),
        "{i:?}"
    );
    assert_eq!(i.focus_min_nm, 20.0);
    assert!(
        (i.focus_max_nm - (Z0 + DOF_CLOSED_FORM / 2.0)).abs() < 1.0,
        "{i:?}"
    );
    // The DOF@5 %EL rectangle starts at the scan's start, and says so.
    let r = pw.dof_at_el(5.0).unwrap();
    assert!((r.focus_min_nm - 20.0).abs() <= 1e-9 * 180.0, "{r:?}");
    assert!(r.focus_max_nm < 200.0 - 50.0, "{r:?}");
    assert!(pw.reaches_scan_edge(&r), "{r:?}");
}

#[test]
fn a_rectangle_ending_a_sample_short_of_the_scan_s_end_is_not_cut() {
    // On 1 nm focus steps, a scan stopping at the first sample past the
    // DOF@5 %EL rectangle's upper end: the rectangle is the same, ends less
    // than a sample (under 1 % of the scan's width) short of the scan, and
    // is not cut. "Reaches" is to within a millionth of the scan's width.
    let full = window(&scan(-160.0, 1.0, 401)); // −160 … 240 nm
    let r = full.dof_at_el(5.0).unwrap();
    let end = r.focus_max_nm.floor() + 1.0;
    let n = (end + 160.0).round() as usize + 1;
    let cut = window(&scan(-160.0, 1.0, n));
    assert_eq!(cut.focus_scan_nm(), (-160.0, end));
    let rc = cut.dof_at_el(5.0).unwrap();
    assert!(
        (rc.focus_max_nm - r.focus_max_nm).abs() < 1e-6,
        "{rc:?} vs {r:?}"
    );
    let short = end - rc.focus_max_nm;
    let width = end + 160.0;
    assert!(
        short > 1e-6 * width && short < 1.0 && 1.0 < 1e-2 * width,
        "{short} of {width}"
    );
    assert!(!cut.reaches_scan_edge(&rc), "{rc:?}");
}

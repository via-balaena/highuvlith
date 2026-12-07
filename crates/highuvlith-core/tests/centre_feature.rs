//! The feature a metric measures is the one at the field centre, and no
//! other (Tentzhen audit of fork main 32aaf58, findings D3 and D4).
//!
//! Before: `measure_cd_periodic`, `nils_periodic` and `image_log_slope`
//! took the printed feature nearest the field centre, so a centre feature
//! too weak to print was silently replaced by a neighbour; and the process
//! window picked that feature again at every focus, so a column of its
//! focus-exposure matrix could measure a different feature from the next.
//! Now the feature is the one holding the bottom of the field centre's
//! intensity basin ([`metrics::centre_feature`]), `None` (a NaN in the
//! matrix) where it does not print, and the process window holds one
//! reference point for every focus.
//!
//! Engine-free: every profile is built analytically.

use std::f64::consts::PI;

use highuvlith_core::metrics::{self, FeatureTone};
use highuvlith_core::process::{ProcessWindow, ThresholdResist};

/// Engine-style pixel centres of an `n`-pixel field of pixel `h`, centred
/// on 0 (an even `n` puts no sample on 0).
fn engine_x(n: usize, h: f64) -> Vec<f64> {
    let half = n as f64 * h / 2.0;
    (0..n).map(|j| -half + (j as f64 + 0.5) * h).collect()
}

fn gauss(x: f64, c: f64, s: f64) -> f64 {
    (-(x - c) * (x - c) / (2.0 * s * s)).exp()
}

/// Full width of `base + amp·gauss(·, s)` at threshold `t` (bright).
fn gauss_width(base: f64, amp: f64, s: f64, t: f64) -> f64 {
    2.0 * s * (2.0 * (amp / (t - base)).ln()).sqrt()
}

/// A weak bright feature at the centre (peak 0.1 + `amp`) and a strong one
/// at +1000 nm (peak 0.9), on a 4 µm field of 10 nm pixels.
fn weak_centre_strong_side(x: &[f64], amp: f64) -> Vec<f64> {
    x.iter()
        .map(|&x| 0.1 + amp * gauss(x, 0.0, 60.0) + 0.8 * gauss(x, 1000.0, 150.0))
        .collect()
}

#[test]
fn a_centre_feature_that_does_not_print_is_not_replaced_by_a_neighbour() {
    let x = engine_x(400, 10.0);
    let prof = weak_centre_strong_side(&x, 0.35);
    let t = 0.5;
    // The side feature prints, and is listed among the field's features.
    let side = gauss_width(0.1, 0.8, 150.0, t);
    let all = metrics::periodic_features(&prof, &x, t, FeatureTone::Bright);
    assert_eq!(all.len(), 1);
    assert!((all[0].width_nm - side).abs() < 0.5, "{}", all[0].width_nm);
    // The centre feature (peak 0.45) does not, and nothing is measured in
    // its place (at 32aaf58 each of these returned the side feature's).
    assert_eq!(
        metrics::centre_feature(&prof, &x, t, FeatureTone::Bright),
        None
    );
    assert_eq!(
        metrics::measure_cd_periodic(&prof, &x, t, FeatureTone::Bright),
        None
    );
    assert_eq!(
        metrics::nils_periodic(&prof, &x, t, FeatureTone::Bright, None),
        None
    );
    assert_eq!(
        metrics::image_log_slope(&prof, &x, t, FeatureTone::Bright),
        None
    );
    // Below its peak it prints, and it is the one measured.
    let t_low = 0.3;
    let f = metrics::centre_feature(&prof, &x, t_low, FeatureTone::Bright).unwrap();
    let centre_w = gauss_width(0.1, 0.35, 60.0, t_low);
    assert!(
        (f.width_nm - centre_w).abs() < 0.1,
        "{} vs {centre_w}",
        f.width_nm
    );
    assert!(f.centre_nm.abs() < 0.1, "{}", f.centre_nm);
}

#[test]
fn a_process_window_column_where_the_centre_feature_does_not_print_is_nan() {
    let x = engine_x(400, 10.0);
    // In focus the centre feature peaks at 0.9; at +1000 nm it peaks at
    // 0.45 and does not print at the threshold 0.5 of dose 100.
    let run = |focuses: [f64; 2], amps: [f64; 2], doses: &[f64]| {
        ProcessWindow::from_profiles(
            x.clone(),
            &focuses,
            vec![
                weak_centre_strong_side(&x, amps[0]),
                weak_centre_strong_side(&x, amps[1]),
            ],
            doses,
            ThresholdResist::new(50.0).unwrap(), // t = 0.5 at 100, 0.25 at 200
            FeatureTone::Bright,
            140.0,
            10.0,
        )
        .unwrap()
    };
    let centre_in_focus = gauss_width(0.1, 0.8, 60.0, 0.5);
    let centre_at_low_t = gauss_width(0.1, 0.35, 60.0, 0.25);
    let side = gauss_width(0.1, 0.8, 150.0, 0.5);
    // The audit's case: dose 100 alone. The old rule chose the feature at
    // the threshold of the median dose, 0.5, where the centre feature at
    // +1000 nm does not print, and so took the side feature: at 88b5a45
    // this cell held its width, 353.22 nm (closed form below). The
    // reference comes from the focus nearest 0, whichever order the
    // focuses are listed in.
    assert!((side - 353.22).abs() < 0.01, "{side}");
    for (pw, j0, j1) in [
        (run([0.0, 1000.0], [0.8, 0.35], &[100.0]), 0, 1),
        (run([1000.0, 0.0], [0.35, 0.8], &[100.0]), 1, 0),
    ] {
        assert!((pw.cd_matrix[[0, j0]] - centre_in_focus).abs() < 0.5);
        assert!(pw.cd_matrix[[0, j1]].is_nan(), "{}", pw.cd_matrix[[0, j1]]);
        assert_eq!(pw.cd_at(100.0, 1000.0), None);
    }
    // With dose 200 too (the old rule's median threshold 0.333 already
    // chose the centre feature, NaN at dose 100 in both): at the higher
    // dose the same, centre, feature prints there.
    for (pw, j0, j1) in [
        (run([0.0, 1000.0], [0.8, 0.35], &[100.0, 200.0]), 0, 1),
        (run([1000.0, 0.0], [0.35, 0.8], &[100.0, 200.0]), 1, 0),
    ] {
        assert!((pw.cd_matrix[[0, j0]] - centre_in_focus).abs() < 0.5);
        assert!(pw.cd_matrix[[0, j1]].is_nan(), "{}", pw.cd_matrix[[0, j1]]);
        let c = pw.cd_matrix[[1, j1]];
        assert!(
            (c - centre_at_low_t).abs() < 0.5,
            "{c} vs {centre_at_low_t}"
        );
        assert!((pw.cd_at(200.0, 1000.0).unwrap() - c).abs() < 1e-9);
    }
}

#[test]
fn a_profile_with_no_finite_sample_is_refused_by_name() {
    let x = engine_x(64, 5.0);
    let good: Vec<f64> = x
        .iter()
        .map(|&x| 0.5 - 0.4 * (2.0 * PI * x / 320.0).cos())
        .collect();
    let run = |second: Vec<f64>| {
        ProcessWindow::from_profiles(
            x.clone(),
            &[0.0, 100.0],
            vec![good.clone(), second],
            &[100.0],
            ThresholdResist::new(30.0).unwrap(),
            FeatureTone::Dark,
            100.0,
            10.0,
        )
    };
    let err = run(vec![f64::NAN; 64]).unwrap_err().to_string();
    assert!(
        err.contains("profiles") && err.contains("finite sample"),
        "{err}"
    );
    // One finite sample is enough to pass this check.
    let mut one = vec![f64::NAN; 64];
    one[10] = 0.5;
    assert!(run(one).is_ok());
}

#[test]
fn a_dip_in_the_space_at_the_centre_holds_the_walk() {
    // Dark lines at ±300 nm print at 0.5; the bright space between them
    // holds a shallow dip at the centre (to 0.9) that does not. The walk
    // goes down into the dip, a basin whose bottom does not print: None,
    // not a line beside it. Without the dip the slope is level and the
    // left line is taken.
    let x = engine_x(200, 10.0);
    let profile = |dip: f64| -> Vec<f64> {
        x.iter()
            .map(|&x| {
                1.0 - (0.8 * gauss(x, -300.0, 60.0)
                    + 0.8 * gauss(x, 300.0, 60.0)
                    + dip * gauss(x, 0.0, 40.0))
            })
            .collect()
    };
    let lines = metrics::periodic_features(&profile(0.1), &x, 0.5, FeatureTone::Dark);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(
        metrics::centre_feature(&profile(0.1), &x, 0.5, FeatureTone::Dark),
        None
    );
    let level = metrics::centre_feature(&profile(0.0), &x, 0.5, FeatureTone::Dark).unwrap();
    assert!((level.centre_nm + 300.0).abs() < 0.5, "{level:?}");
}

#[test]
fn a_line_that_moves_sideways_through_focus_off_the_reference_reads_nan() {
    // A dark line of the closed-form width (120 nm) at the centre in focus,
    // and the same line 80 nm to the right at 1000 nm, past half its width
    // and a pixel: the reference point from focus 0 is no longer in it, so
    // that column is NaN (the rule of `from_profiles`), not the moved
    // line's width.
    let (a, b, p, t) = (0.5_f64, 0.4_f64, 360.0_f64, 0.3_f64);
    let x = engine_x(128, p / 128.0);
    let line = |shift: f64| -> Vec<f64> {
        x.iter()
            .map(|&x| a - b * (2.0 * PI * (x - shift) / p).cos())
            .collect()
    };
    let width = (p / PI) * ((a - t) / b).acos();
    assert!((width - 120.0).abs() < 1e-9 && 80.0 > width / 2.0 + p / 128.0);
    let pw = ProcessWindow::from_profiles(
        x.clone(),
        &[0.0, 1000.0],
        vec![line(0.0), line(80.0)],
        &[100.0],
        ThresholdResist::new(30.0).unwrap(),
        FeatureTone::Dark,
        width,
        10.0,
    )
    .unwrap();
    assert!((pw.cd_matrix[[0, 0]] - width).abs() < 0.05);
    assert!(pw.cd_matrix[[0, 1]].is_nan(), "{}", pw.cd_matrix[[0, 1]]);
    // The moved line itself prints at its full width.
    let moved = metrics::periodic_features(&line(80.0), &x, t, FeatureTone::Dark);
    assert!((moved[0].width_nm - width).abs() < 0.05, "{moved:?}");
}

#[test]
fn the_walk_to_the_centre_feature_crosses_a_shelf_of_equal_samples() {
    // Samples at −75 … 75 nm: a shelf at 0.5 holds the centre (indices 5–10)
    // and drops to a dark pair at indices 11–12.
    let x = engine_x(16, 10.0);
    let mut prof = vec![1.0; 16];
    for v in &mut prof[5..=10] {
        *v = 0.5;
    }
    prof[11] = 0.0;
    prof[12] = 0.0;
    let f = metrics::centre_feature(&prof, &x, 0.3, FeatureTone::Dark).unwrap();
    // The dark pair's feature, which does not hold the centre itself.
    assert!(f.left_nm > x[10] && f.right_nm < x[13], "{f:?}");
    assert!(f.centre_nm > 30.0, "{f:?}");
}

#[test]
fn where_the_centre_lies_in_the_other_tone_the_walk_follows_the_slope() {
    // Dark tone; the centre is in a bright space between equal lines at
    // ±300 nm, so the slope at the centre is level: the left line is taken.
    let x = engine_x(200, 10.0);
    // The two dips are summed before they are taken from 1, so the
    // profile is exactly symmetric when the depths are equal.
    let lines = |depth_right: f64| -> Vec<f64> {
        x.iter()
            .map(|&x| 1.0 - (0.8 * gauss(x, -300.0, 60.0) + depth_right * gauss(x, 300.0, 60.0)))
            .collect()
    };
    let even = metrics::centre_feature(&lines(0.8), &x, 0.5, FeatureTone::Dark).unwrap();
    assert!((even.centre_nm + 300.0).abs() < 0.5, "{even:?}");
    // A deeper right line tilts the centre towards it.
    let tilted = metrics::centre_feature(&lines(0.9), &x, 0.5, FeatureTone::Dark).unwrap();
    assert!((tilted.centre_nm - 300.0).abs() < 0.5, "{tilted:?}");
    // The bright tone on the same profile is the space over the centre.
    let space = metrics::centre_feature(&lines(0.8), &x, 0.5, FeatureTone::Bright).unwrap();
    assert!(space.centre_nm.abs() < 0.5, "{space:?}");
}

#[test]
fn a_grating_s_centre_line_is_measured_wherever_its_edges_fall() {
    // a − b·cos(2π(x − c)/p): the dark line at c holds the centre for
    // |c| < CD/2; its width is the closed form at every shift.
    let (a, b, p, t) = (0.5_f64, 0.4_f64, 180.0_f64, 0.3_f64);
    let exact = (p / PI) * ((a - t) / b).acos();
    let x = engine_x(64, p / 64.0);
    for q in -10..=10 {
        let c = 2.0 * q as f64;
        let prof: Vec<f64> = x
            .iter()
            .map(|&x| a - b * (2.0 * PI * (x - c) / p).cos())
            .collect();
        let f = metrics::centre_feature(&prof, &x, t, FeatureTone::Dark).unwrap();
        assert!((f.width_nm - exact).abs() < 2e-2, "c {c}: {}", f.width_nm);
        assert!(
            (f.centre_nm - c).abs() < 1e-2,
            "c {c}: centre {}",
            f.centre_nm
        );
    }
}

#[test]
fn one_reference_point_holds_where_the_image_reverses_through_focus() {
    // In focus a dark line at the centre, a − b·cos(2πx/p); far out of
    // focus the image reverses, a + b_r·cos(2πx/p), so the centre is a space
    // and the dark line is at the field's edge (one line, wrapped). The
    // reference point is taken once, from the focus nearest 0, so the
    // reversed column is NaN, not the line at the edge.
    let (a, b, b_r, p, t) = (0.5_f64, 0.4_f64, 0.35_f64, 180.0_f64, 0.3_f64);
    let x = engine_x(64, p / 64.0);
    let in_focus: Vec<f64> = x
        .iter()
        .map(|&x| a - b * (2.0 * PI * x / p).cos())
        .collect();
    let reversed: Vec<f64> = x
        .iter()
        .map(|&x| a + b_r * (2.0 * PI * x / p).cos())
        .collect();
    let width = |amp: f64| (p / PI) * ((a - t) / amp).acos();
    // The reversed image does print a dark line, at the edge: a reference
    // taken from it would measure that line (55.15 nm).
    let edge = metrics::centre_feature(&reversed, &x, t, FeatureTone::Dark).unwrap();
    assert!((edge.width_nm - width(b_r)).abs() < 0.05, "{edge:?}");
    assert!((edge.centre_nm.abs() - p / 2.0).abs() < 0.05, "{edge:?}");
    // Threshold 0.3 at dose 100 (E_th 30).
    for (focuses, profiles, j0, j1) in [
        ([0.0, 2000.0], [in_focus.clone(), reversed.clone()], 0, 1),
        ([2000.0, 0.0], [reversed.clone(), in_focus.clone()], 1, 0),
    ] {
        let pw = ProcessWindow::from_profiles(
            x.clone(),
            &focuses,
            profiles.to_vec(),
            &[100.0],
            ThresholdResist::new(30.0).unwrap(),
            FeatureTone::Dark,
            60.0,
            10.0,
        )
        .unwrap();
        let c0 = pw.cd_matrix[[0, j0]];
        assert!((c0 - width(b)).abs() < 0.05, "{c0} vs {}", width(b));
        assert!(pw.cd_matrix[[0, j1]].is_nan(), "{}", pw.cd_matrix[[0, j1]]);
    }
}

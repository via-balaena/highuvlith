//! Ported from the Python package's tests/python/test_masks_process.py: the tests whose Rust
//! counterpart was weaker or checked something else.
//!
//! Each test makes the core calls the Python binding (`crates/highuvlith-py`) makes for the
//! Python test, with the binding's defaults written out and cited by file and line. Tolerances
//! are the Python test's: `pytest.approx(e, abs=a)` is `|x − e| ≤ a`; `pytest.approx(e, rel=r)`
//! is `|x − e| ≤ max(r·|e|, 1e-12)` (pytest's default absolute tolerance still applies);
//! `numpy.testing.assert_allclose(x, d, rtol, atol)` is `|x − d| ≤ atol + rtol·|d|`, with `|·|`
//! the complex modulus for complex arrays.

use std::f64::consts::PI;

use approx::{abs_diff_eq, assert_abs_diff_eq};

use highuvlith_core::aerial::{
    AerialImageEngine, DefocusModel, ImageNormalization, ImagingModel, ImagingSettings,
};
use highuvlith_core::mask::{LineOrientation, Mask, MaskFeature, MaskType};
use highuvlith_core::math::fft2d::Fft2D;
use highuvlith_core::metrics::{self, FeatureTone};
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::process::{ProcessWindow, ThresholdResist};
use highuvlith_core::source::{SourceKind, VuvSource};
use highuvlith_core::types::{Complex64, Grid2D, GridConfig};

/// `pytest.approx(expected, rel=rel)`'s tolerance: `max(rel·|expected|, abs)`, `abs` 1e-12
/// unless given.
fn pytest_tol(expected: f64, rel: f64, abs: f64) -> f64 {
    (rel * expected.abs()).max(abs)
}

/// The Python file's `_line_engine()` (150 nm lines on a 300 nm pitch, F2 at σ 0.5, NA 0.75,
/// 64 pixels of 300/64 nm) and `huv.SimulationEngine(source, optics, mask, grid=grid,
/// max_kernels=10)`: the engine and the engine's own mask.
fn line_engine() -> (AerialImageEngine, Mask) {
    // huv.SourceConfig.f2_laser(sigma=0.5): SourceKind::Vuv(VuvSource::f2_laser(0.5))
    // (py_config.rs:87-92).
    let source = SourceKind::Vuv(VuvSource::f2_laser(0.5).unwrap());
    // huv.OpticsConfig(numerical_aperture=0.75): reduction 4.0 and flare_fraction 0.02 are the
    // binding's defaults (py_config.rs:1585), written over ProjectionOptics::new
    // (py_config.rs:1605-1613).
    let optics = ProjectionOptics {
        na: 0.75,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(0.75).unwrap()
    };
    // huv.MaskConfig.line_space(cd_nm=150, pitch_nm=300): orientation "vertical" and offset 0
    // are the binding's defaults (py_config.rs:2186-2191).
    let mask = Mask::line_space_with(150.0, 300.0, LineOrientation::Vertical, 0.0).unwrap();
    // huv.GridConfig(size=64, pixel_nm=300/64) (py_config.rs:2650-2655).
    let grid = GridConfig::new(64, 300.0 / 64.0).unwrap();
    // max_kernels=10 is a fixed count with no truncation target (py_simulation.rs:75); every
    // other setting is SimulationEngine's default (py_simulation.rs:146-151, 169-178):
    // defocus_model "exact", kernel_energy_fraction 1.0, source_points_per_axis None, no
    // vector settings, normalization "clear_field", kernel_cache_capacity 32. The engine is
    // built with AerialImageEngine::with_settings (py_simulation.rs:103-114).
    let settings = ImagingSettings {
        max_kernels: 10,
        max_truncation_error: None,
        kernel_energy_fraction: 1.0,
        source_points_per_axis: None,
        defocus_model: DefocusModel::Exact,
        imaging_model: ImagingModel::Scalar,
        normalization: ImageNormalization::ClearField,
        kernel_cache_capacity: 32,
    };
    let engine = AerialImageEngine::with_settings(&source, &optics, grid, settings).unwrap();
    (engine, mask)
}

/// The cross-section every `AerialImageResult` metric reads: pixel-centre x and
/// `metrics::centre_profile` (py_results.rs:85-88).
fn y0_profile(img: &Grid2D<f64>) -> (Vec<f64>, Vec<f64>) {
    let x = metrics::pixel_centres(img.data.ncols(), img.x_min_nm, img.x_max_nm);
    (x, metrics::centre_profile(&img.data))
}

/// `SimulationEngine.measure_cd` at its default focus 0 (py_simulation.rs:253-291): with
/// `dose_to_clear`, a constant-threshold resist sets the threshold to `E_th / dose` and
/// `threshold` is ignored; the tone follows the mask; the CD is `measure_cd_periodic` on the
/// y = 0 cross-section. `None` is the binding's RuntimeError.
fn measure_cd(
    engine: &AerialImageEngine,
    mask: &Mask,
    dose_mj_cm2: f64,
    threshold: f64,
    dose_to_clear_mj_cm2: Option<f64>,
) -> Option<f64> {
    let threshold = match dose_to_clear_mj_cm2 {
        Some(e_th) => {
            let resist = ThresholdResist::new(e_th).unwrap();
            assert!(dose_mj_cm2.is_finite() && dose_mj_cm2 > 0.0);
            resist.intensity_threshold(dose_mj_cm2)
        }
        None => threshold,
    };
    let tone = FeatureTone::of_mask(mask);
    let aerial = engine.compute(mask, 0.0);
    let x_nm = metrics::pixel_centres(aerial.nx(), aerial.x_min_nm, aerial.x_max_nm);
    let profile = metrics::centre_profile(&aerial.data);
    metrics::measure_cd_periodic(&profile, &x_nm, threshold, tone)
}

#[test]
fn test_cd_tones_are_complementary() {
    // Python: tests/python/test_masks_process.py::TestMetricsAerialResult::test_cd_tones_are_complementary
    let (engine, mask) = line_engine();
    // engine.compute_aerial_image(focus_nm=0.0) images the engine's own mask
    // (py_simulation.rs:203-215).
    let img = engine.compute(&mask, 0.0);
    let (x, prof) = y0_profile(&img);
    // img.cd(threshold=0.3, tone=...) (py_results.rs:229-239).
    let dark = metrics::measure_cd_periodic(&prof, &x, 0.3, FeatureTone::Dark).expect("dark CD");
    let bright =
        metrics::measure_cd_periodic(&prof, &x, 0.3, FeatureTone::Bright).expect("bright CD");
    // One line + one space per period: the widths tile the 300 nm field.
    assert_abs_diff_eq!(dark + bright, 300.0, epsilon = 1e-6);
    // img.features(threshold=0.3, tone="dark") (py_results.rs:268-276).
    let feats = metrics::periodic_features(&prof, &x, 0.3, FeatureTone::Dark);
    assert_eq!(feats.len(), 1);
    let f = feats[0];
    assert_abs_diff_eq!(f.width_nm, dark, epsilon = 1e-9);
    assert_abs_diff_eq!(f.right_nm - f.left_nm, f.width_nm, epsilon = 1e-9);
}

#[test]
fn test_nils_and_log_slope_consistent() {
    // Python: tests/python/test_masks_process.py::TestMetricsAerialResult::test_nils_and_log_slope_consistent
    let (engine, mask) = line_engine();
    let img = engine.compute(&mask, 0.0);
    let (x, prof) = y0_profile(&img);
    // cd, image_log_slope and nils_periodic at their default tone "dark" and nils_periodic at
    // its default width None (py_results.rs:229, 242, 258).
    let cd = metrics::measure_cd_periodic(&prof, &x, 0.3, FeatureTone::Dark).expect("CD");
    let ils = metrics::image_log_slope(&prof, &x, 0.3, FeatureTone::Dark).expect("ILS");
    let nils = metrics::nils_periodic(&prof, &x, 0.3, FeatureTone::Dark, None).expect("NILS");
    assert!(nils > 0.0 && ils > 0.0);
    assert_abs_diff_eq!(nils, cd * ils, epsilon = pytest_tol(cd * ils, 1e-12, 1e-12));
    let nils_150 =
        metrics::nils_periodic(&prof, &x, 0.3, FeatureTone::Dark, Some(150.0)).expect("NILS");
    assert_abs_diff_eq!(
        nils_150,
        150.0 * ils,
        epsilon = pytest_tol(150.0 * ils, 1e-12, 1e-12)
    );
}

#[test]
fn test_measure_cd_dose_aware_with_dose_to_clear() {
    // Python: tests/python/test_masks_process.py::TestMetricsMeasureCd::test_measure_cd_dose_aware_with_dose_to_clear
    let (engine, mask) = line_engine();
    // E_th = 9 mJ/cm^2 at 30 mJ/cm^2 is the 0.3 intensity contour.
    // engine.measure_cd(dose_mj_cm2=30.0, dose_to_clear_mj_cm2=9.0)
    let at_nominal = measure_cd(&engine, &mask, 30.0, 0.3, Some(9.0)).expect("CD at 30");
    // engine.measure_cd(threshold=0.3): dose at its default 30 (py_simulation.rs:253), unused.
    let at_threshold = measure_cd(&engine, &mask, 30.0, 0.3, None).expect("CD at 0.3");
    assert_abs_diff_eq!(at_nominal, at_threshold, epsilon = 1e-9);
    let low = measure_cd(&engine, &mask, 25.0, 0.3, Some(9.0)).expect("CD at 25");
    let high = measure_cd(&engine, &mask, 35.0, 0.3, Some(9.0)).expect("CD at 35");
    // A dark (opaque) line narrows as the dose rises.
    assert!(
        low > at_nominal && at_nominal > high,
        "{low} {at_nominal} {high}"
    );
    // engine.compute_aerial_image(focus_nm=0.0).cd(threshold=0.3, tone="dark")
    let img = engine.compute(&mask, 0.0);
    let (x, prof) = y0_profile(&img);
    let cd = metrics::measure_cd_periodic(&prof, &x, 0.3, FeatureTone::Dark).expect("CD");
    assert_abs_diff_eq!(cd, at_nominal, epsilon = 1e-9);
}

#[test]
fn test_rect_matches_closed_form() {
    // Python: tests/python/test_masks_process.py::TestExactSpectrum::test_rect_matches_closed_form
    // S[k] = N^2 c(m) exp(-i pi (mx + my)(N-1)/N), c = separable sinc product.
    let (n, p) = (64usize, 4.0);
    let l = n as f64 * p;
    let (x0, y0, w, h) = (3.3, -5.2, 41.7, 60.1);
    // huv.MaskConfig.from_features([{"type": "rect", ...}], dark_field=True): mask_type
    // "binary" is the binding's default (py_config.rs:2214); the mask is validated
    // (py_config.rs:2239-2245).
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::Rect { x: x0, y: y0, w, h }],
        dark_field: true,
    };
    mask.validate().unwrap();
    // mask.spectrum(huv.GridConfig(size=n, pixel_nm=p)) with a fresh Fft2D
    // (py_config.rs:2308-2318).
    let s = mask.spectrum(&GridConfig::new(n, p).unwrap(), &Fft2D::new());
    assert_eq!(s.dim(), (n, n));
    // _orders(n): k for k < n/2, else k - n.
    let m: Vec<f64> = (0..n)
        .map(|k| {
            if k < n / 2 {
                k as f64
            } else {
                k as f64 - n as f64
            }
        })
        .collect();
    // np.sinc(t) = sin(pi t)/(pi t), 1 at 0.
    let np_sinc = |t: f64| {
        if t == 0.0 {
            1.0
        } else {
            let y = PI * t;
            y.sin() / y
        }
    };
    let coeff = |m: f64, size: f64, centre: f64| {
        Complex64::from_polar(1.0, -2.0 * PI * m * centre / l)
            * ((size / l) * np_sinc(m * size / l))
    };
    let ph: Vec<Complex64> = m
        .iter()
        .map(|&m| Complex64::from_polar(1.0, -PI * m * (n as f64 - 1.0) / n as f64))
        .collect();
    let cx: Vec<Complex64> = (0..n).map(|j| coeff(m[j], w, x0) * ph[j]).collect();
    let cy: Vec<Complex64> = (0..n).map(|i| coeff(m[i], h, y0) * ph[i]).collect();
    // expected = n * n * np.outer(cy * ph, cx * ph): rows are y orders, columns x orders,
    // as the binding returns the core array unchanged.
    let expected = |i: usize, j: usize| (cy[i] * cx[j]) * (n * n) as f64;
    let atol = 1e-9 * expected(0, 0).norm();
    for i in 0..n {
        for j in 0..n {
            let e = expected(i, j);
            let err = (s[[i, j]] - e).norm();
            assert!(
                abs_diff_eq!(err, 0.0, epsilon = atol),
                "order ({i}, {j}): spectrum {} vs closed form {e}, |diff| {err:.3e} > {atol:.3e}",
                s[[i, j]]
            );
        }
    }
}

#[test]
fn test_grid_commensurate_values() {
    // Python: tests/python/test_masks_process.py::TestCommensurateGrid::test_grid_commensurate_values
    // huv.GridConfig.commensurate(180.0, size=256, target_pixel_nm=1.0): pitch_y None is the
    // binding's default (py_config.rs:2661-2671).
    let g = GridConfig::commensurate(180.0, None, 256, 1.0).unwrap();
    assert_abs_diff_eq!(g.pixel_nm, 0.703125, epsilon = 1e-15);
    assert!(g.is_commensurate_with(180.0));
    let g2 = GridConfig::commensurate(150.0, Some(200.0), 1024, 1.0).unwrap();
    assert_abs_diff_eq!(g2.field_size_nm(), 600.0, epsilon = 1e-9);
    // pytest.approx(4.0) at its defaults, rel 1e-6 and abs 1e-12.
    assert_abs_diff_eq!(
        g2.periods_in_field(150.0),
        4.0,
        epsilon = pytest_tol(4.0, 1e-6, 1e-12)
    );
    // huv.GridConfig.commensurate(100.0, 100.0 * math.sqrt(2.0)): size 256 and target pixel
    // 1.0 are the binding's defaults (py_config.rs:2661); the core error is the ValueError.
    assert!(GridConfig::commensurate(100.0, Some(100.0 * 2.0_f64.sqrt()), 256, 1.0).is_err());
}

#[test]
fn test_matches_fft_of_raster_in_fine_pixel_limit() {
    // Python: tests/python/test_masks_process.py::TestExactSpectrum::test_matches_fft_of_raster_in_fine_pixel_limit
    // huv.MaskConfig.from_features([{"type": "rect", ...}], dark_field=True): mask_type
    // "binary" is the binding's default (py_config.rs:2214); the mask is validated
    // (py_config.rs:2239-2245).
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::Rect {
            x: 3.3,
            y: -5.2,
            w: 41.7,
            h: 60.1,
        }],
        dark_field: true,
    };
    mask.validate().unwrap();
    let low_order_error = |n: usize| {
        // huv.GridConfig(size=n, pixel_nm=256.0 / n) (py_config.rs:2650-2655).
        let grid = GridConfig::new(n, 256.0 / n as f64).unwrap();
        // mask.spectrum(grid), with a fresh Fft2D (py_config.rs:2308-2318).
        let exact = mask.spectrum(&grid, &Fft2D::new());
        // np.fft.fft2(mask.rasterize(grid)) (rasterize: py_config.rs:2288-2295). The forward
        // transform here is core's Fft2D::forward (unnormalized, numpy.fft.fft2's layout and
        // scale) instead of numpy's FFT.
        let mut fft = mask.rasterize(&grid);
        Fft2D::new().forward(&mut fft);
        // idx = np.r_[0:4, n - 3 : n]: orders 0, 1, 2, 3, -3, -2, -1 on both axes.
        let idx: Vec<usize> = (0..4).chain(n - 3..n).collect();
        assert_eq!(idx.len(), 7);
        let mut worst: f64 = 0.0;
        for &i in &idx {
            for &j in &idx {
                worst = worst.max((fft[[i, j]] - exact[[i, j]]).norm());
            }
        }
        worst / exact[[0, 0]].norm()
    };
    let (coarse, fine) = (low_order_error(64), low_order_error(256));
    assert!(fine < 5e-4, "fine-pixel mismatch {fine}");
    assert!(
        fine < coarse / 3.0,
        "error must shrink with the pixel: {coarse} -> {fine}"
    );
}

#[test]
fn test_legacy_signature_is_dose_aware() {
    // Python: tests/python/test_masks_process.py::TestProcessWindowEngine::test_legacy_signature_is_dose_aware
    // huv.BatchSimulator(source, optics, mask, grid, max_kernels=10) on _line_engine(): its
    // other settings are the same defaults as SimulationEngine's (py_sweep.rs:27-31), passed
    // through the same imaging_settings and build_engine_nogil (py_sweep.rs:50-66;
    // py_simulation.rs:52-114), so line_engine() is its engine and mask. Its
    // incommensurate-grid warning (py_sweep.rs:49) is the binding's.
    let (engine, mask) = line_engine();
    let doses = [25.0, 30.0, 35.0];
    let focuses = [-100.0, 0.0, 100.0];
    // batch.process_window(doses, focuses, cd_threshold=0.3, cd_target_nm=150.0):
    // cd_tolerance_pct 10.0 is the binding's default (py_sweep.rs:80-86);
    // ProcessWindow::compute (py_sweep.rs:96-108).
    let pw = ProcessWindow::compute(&engine, &mask, &doses, &focuses, 0.3, 150.0, 10.0).unwrap();
    // np.asarray(pw.cd_matrix) (py_sweep.rs:315-318).
    let cd = &pw.cd_matrix;
    assert_eq!(cd.dim(), (3, 3));
    // Dose rows used to be identical; now the line narrows with dose.
    assert!(
        cd[[0, 1]] > cd[[1, 1]] && cd[[1, 1]] > cd[[2, 1]],
        "{} {} {}",
        cd[[0, 1]],
        cd[[1, 1]],
        cd[[2, 1]]
    );
    // pw.dose_to_clear_mj_cm2 (py_sweep.rs:347-350) == pytest.approx(9.0): None would fail
    // the comparison, as the expect does here.
    let e_th = pw.resist.expect("a resist").dose_to_clear_mj_cm2;
    assert_abs_diff_eq!(e_th, 9.0, epsilon = pytest_tol(9.0, 1e-6, 1e-12));
    // batch.process_window_threshold(doses, focuses, dose_to_clear_mj_cm2=9.0,
    // cd_target_nm=150.0): cd_tolerance_pct 10.0 is the binding's default
    // (py_sweep.rs:116-122); ThresholdResist::new and compute_threshold_model on the same
    // engine and mask (py_sweep.rs:132-146).
    let explicit = ProcessWindow::compute_threshold_model(
        &engine,
        &mask,
        &doses,
        &focuses,
        &ThresholdResist::new(9.0).unwrap(),
        150.0,
        10.0,
    )
    .unwrap();
    // np.testing.assert_allclose(explicit.cd_matrix, cd, equal_nan=True): same shape, NaN
    // exactly where the other is NaN, elsewhere |explicit − cd| ≤ 1e-7·|cd| (rtol 1e-7,
    // atol 0).
    assert_eq!(explicit.cd_matrix.dim(), cd.dim());
    for ((i, j), &e) in explicit.cd_matrix.indexed_iter() {
        let c = cd[[i, j]];
        if e.is_nan() || c.is_nan() {
            assert!(e.is_nan() && c.is_nan(), "({i}, {j}): {e} vs {c}");
        } else {
            assert!(
                (e - c).abs() <= 1e-7 * c.abs(),
                "({i}, {j}): explicit {e} vs legacy {c}"
            );
        }
    }
    // Left out: `"DOF" in repr(pw)`, the binding's __repr__ (py_sweep.rs:495-502).
}

/// The Python file's synthetic pitch `P` (nm).
const SYNTH_P: f64 = 180.0;

/// `TestProcessWindowSynthetic.focuses`: 40 − 200 + 10·k for k in 0..41 (−160 … 240 nm).
fn synth_focuses() -> Vec<f64> {
    (0..41).map(|k| 40.0 - 200.0 + 10.0 * k as f64).collect()
}

/// `TestProcessWindowSynthetic.doses`: 15 + k for k in 0..31 (15 … 45 mJ/cm²).
fn synth_doses() -> Vec<f64> {
    (0..31).map(|k| 15.0 + k as f64).collect()
}

/// The Python file's `_synthetic_profiles(focuses)` at its defaults (a 0.5, b0 0.45, z0 40,
/// s 150, n 128): x = `_engine_x(128)` = −P/2 + (k + 0.5)·P/128, and per focus
/// I(x; z) = a − b0·exp(−((z − z0)/s)²)·cos(2πx/P). Evaluated here with Rust's f64 exp and
/// cos where Python uses math.exp and numpy's cos.
fn synthetic_profiles(focuses: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let (a, b0, z0, s, n) = (0.5, 0.45, 40.0, 150.0, 128usize);
    let h = SYNTH_P / n as f64;
    let x: Vec<f64> = (0..n)
        .map(|k| -SYNTH_P / 2.0 + (k as f64 + 0.5) * h)
        .collect();
    let rows = focuses
        .iter()
        .map(|&z| {
            let b = b0 * (-((z - z0) / s).powi(2)).exp();
            x.iter()
                .map(|&x| a - b * (2.0 * PI * x / SYNTH_P).cos())
                .collect()
        })
        .collect();
    (x, rows)
}

/// `huv.ProcessWindowResult.from_profiles(x, focuses, profiles, doses,
/// dose_to_clear_mj_cm2=9.0, tone="dark", cd_target_nm=60.0, cd_tolerance_pct=10.0)`:
/// "dark" is FeatureTone::Dark (py_results.rs:30-38), the resist ThresholdResist::new(9.0),
/// the profile rows passed as they are, then ProcessWindow::from_profiles
/// (py_sweep.rs:251-270).
fn synthetic_window(focuses: &[f64]) -> ProcessWindow {
    let (x, profiles) = synthetic_profiles(focuses);
    ProcessWindow::from_profiles(
        x,
        focuses,
        profiles,
        &synth_doses(),
        ThresholdResist::new(9.0).unwrap(),
        FeatureTone::Dark,
        60.0,
        10.0,
    )
    .unwrap()
}

/// `self.focuses.index(40.0)`: the first focus equal to 40.
fn index_of_40(focuses: &[f64]) -> usize {
    focuses.iter().position(|&z| z == 40.0).unwrap()
}

#[test]
fn test_dose_limits_at_best_focus() {
    // Python: tests/python/test_masks_process.py::TestProcessWindowSynthetic::test_dose_limits_at_best_focus
    let focuses = synth_focuses();
    let pw = synthetic_window(&focuses);
    let j0 = index_of_40(&focuses);
    // d_min, d_max = pw.dose_limits[j0] (py_sweep.rs:334-337): unpacking None raises in
    // Python, as the expect does here.
    let (d_min, d_max) = pw.dose_limits[j0].expect("in spec at best focus");
    assert_abs_diff_eq!(
        d_min,
        28.3939877261,
        epsilon = pytest_tol(28.3939877261, 2e-4, 1e-12)
    );
    assert_abs_diff_eq!(
        d_max,
        38.2171063458,
        epsilon = pytest_tol(38.2171063458, 2e-4, 1e-12)
    );
    // pw.tone == "dark": the binding names core's stored tone (py_sweep.rs:339-343,
    // tone_name at py_results.rs:41-46); the name itself is the binding's.
    assert_eq!(pw.tone, Some(FeatureTone::Dark));
    // pw.dose_to_clear_mj_cm2 == pytest.approx(9.0) (py_sweep.rs:347-350).
    let e_th = pw.resist.expect("a resist").dose_to_clear_mj_cm2;
    assert_abs_diff_eq!(e_th, 9.0, epsilon = pytest_tol(9.0, 1e-6, 1e-12));
}

#[test]
fn test_ed_window() {
    // Python: tests/python/test_masks_process.py::TestProcessWindowSynthetic::test_ed_window
    let focuses = synth_focuses();
    let pw = synthetic_window(&focuses);
    // r5 = pw.dof_at_el(5.0), the rectangle's dict (py_sweep.rs:407-410, 179-195): None
    // would fail the subscript, as the expect does here.
    let r5 = pw.dof_at_el(5.0).expect("a 5 % EL rectangle");
    assert_abs_diff_eq!(
        r5.dof_nm(),
        160.7446581188,
        epsilon = pytest_tol(160.7446581188, 3e-3, 1e-12)
    );
    assert!(r5.exposure_latitude_pct() >= 5.0 - 1e-9);
    // dof, el = pw.el_vs_dof(n_points=11): both arrays are read off one curve
    // (py_sweep.rs:393-403), so each has the curve's length.
    let curve = pw.el_vs_dof(11);
    assert_eq!(curve.len(), 11);
    // np.all(np.diff(el) <= 1e-9)
    for w in curve.windows(2) {
        assert!(w[1].1 - w[0].1 <= 1e-9, "EL rises: {curve:?}");
    }
    assert!(pw.dof_at_el(40.0).is_none());
    // summary = pw.summary() (py_sweep.rs:456-479): "best_focus_nm" is core's best_focus
    // (py_sweep.rs:463), pytest.approx(40.0, abs=0.5).
    assert_abs_diff_eq!(pw.best_focus(), 40.0, epsilon = 0.5);
    // summary["dof_at_5pct_el"]["dof_nm"] == pytest.approx(r5["dof_nm"]): the summary calls
    // dof_at_el(5.0) again (py_sweep.rs:474-477).
    let again = pw.dof_at_el(5.0).expect("a 5 % EL rectangle");
    assert_abs_diff_eq!(
        again.dof_nm(),
        r5.dof_nm(),
        epsilon = pytest_tol(r5.dof_nm(), 1e-6, 1e-12)
    );
}

#[test]
fn test_cd_matrix_depends_on_dose() {
    // Python: tests/python/test_masks_process.py::TestProcessWindowSynthetic::test_cd_matrix_depends_on_dose
    let focuses = synth_focuses();
    let doses = synth_doses();
    let pw = synthetic_window(&focuses);
    // cd = np.asarray(pw.cd_matrix) (py_sweep.rs:315-318).
    let j0 = index_of_40(&focuses);
    // exact = (P/π)·acos((0.5 − 9/d)/0.45) per dose. Python's math.acos raises outside
    // [−1, 1] where Rust's acos gives NaN; for doses 15 … 45 the argument runs from −0.22
    // to 0.67.
    let exact: Vec<f64> = doses
        .iter()
        .map(|&d| (SYNTH_P / PI) * ((0.5 - 9.0 / d) / 0.45).acos())
        .collect();
    // NaN where the line merges (low dose): compare the printable rows.
    let finite: Vec<usize> = (0..doses.len())
        .filter(|&i| pw.cd_matrix[[i, j0]].is_finite())
        .collect();
    assert!(finite.len() > 10, "{} printable rows", finite.len());
    // np.testing.assert_allclose(cd[finite, j0], exact[finite], atol=2e-3): rtol keeps its
    // default 1e-7, so |cd − exact| ≤ 2e-3 + 1e-7·|exact|.
    for &i in &finite {
        let (got, want) = (pw.cd_matrix[[i, j0]], exact[i]);
        assert!(
            (got - want).abs() <= 2e-3 + 1e-7 * want.abs(),
            "dose {}: CD {got} vs closed form {want}",
            doses[i]
        );
    }
}

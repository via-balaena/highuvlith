//! Ported from the Python package's tests/python/test_sweep.py: the tests whose Rust counterpart
//! was weaker or checked something else.
//!
//! Each test makes the core calls the PyO3 binding (`crates/highuvlith-py`) makes for the Python
//! test, with every default the binding supplies spelled out and its file:line cited.

use highuvlith_core::aerial::{
    AerialImageEngine, DefocusModel, ImageNormalization, ImagingModel, ImagingSettings,
    DEFAULT_MAX_TRUNCATION_ERROR,
};
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::process::{self, ProcessWindow};
use highuvlith_core::source::{SourceKind, VuvSource};
use highuvlith_core::types::GridConfig;

#[test]
fn test_single_focus_batch() {
    // Python: tests/python/test_sweep.py::TestBatchSimulator::test_single_focus_batch
    // conftest `source`: SourceConfig.f2_laser(sigma=0.7) (py_config.rs:86-93).
    let source = SourceKind::Vuv(VuvSource::f2_laser(0.7).unwrap());
    // conftest `optics`: OpticsConfig(numerical_aperture=0.75), reduction 4.0 and flare_fraction
    // 0.02 defaults (py_config.rs:1585) over ProjectionOptics::new (py_config.rs:1605-1614).
    let optics = ProjectionOptics {
        na: 0.75,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(0.75).unwrap()
    };
    // conftest `mask`: MaskConfig.line_space(cd_nm=65.0, pitch_nm=180.0), orientation "vertical"
    // and offset 0.0 defaults (py_config.rs:2186-2191).
    let mask = Mask::line_space_with(65.0, 180.0, LineOrientation::Vertical, 0.0).unwrap();
    // conftest `grid`: mask.commensurate_grid(size=128, target_pixel_nm=2.0)
    // (py_config.rs:2278-2285).
    let grid = mask.commensurate_grid(128, 2.0).unwrap();
    // BatchSimulator(source, optics, mask, grid): the binding's defaults max_kernels None,
    // defocus_model "exact", kernel_energy_fraction 1.0, source_points_per_axis None, vector None,
    // normalization "clear_field", kernel_cache_capacity 32, max_truncation_error None
    // (py_sweep.rs:27-31), through imaging_settings (py_sweep.rs:49-58; py_simulation.rs:76-84:
    // no count, the default target).
    let settings = ImagingSettings {
        max_kernels: usize::MAX,
        kernel_energy_fraction: 1.0,
        max_truncation_error: Some(DEFAULT_MAX_TRUNCATION_ERROR),
        source_points_per_axis: None,
        defocus_model: DefocusModel::Exact,
        imaging_model: ImagingModel::Scalar,
        kernel_cache_capacity: 32,
        normalization: ImageNormalization::ClearField,
    };
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid.clone(), settings).unwrap();
    // batch.batch_defocus(focuses=[0.0]): process::batch_defocus (py_sweep.rs:153-166).
    let results = process::batch_defocus(&engine, &mask, &[0.0]);
    assert_eq!(results.len(), 1);
    let (focus_val, img) = &results[0];
    assert!((focus_val - 0.0).abs() < 1e-10);
    assert_eq!(img.dim(), (grid.size, grid.size));
}

/// `huv.BatchSimulator(source, optics, mask, grid)` on the conftest fixtures, built as
/// `test_single_focus_batch` above builds it: F2 at sigma 0.7, NA 0.75 with the binding's
/// reduction and flare defaults, `line_space(65, 180)` on `commensurate_grid(128, 2.0)`, and the
/// binding's keyword defaults (py_sweep.rs:27-31) through imaging_settings (py_sweep.rs:49-58;
/// py_simulation.rs:76-84: no count, the default target).
fn conftest_batch_simulator() -> (AerialImageEngine, Mask, GridConfig) {
    let source = SourceKind::Vuv(VuvSource::f2_laser(0.7).unwrap());
    let optics = ProjectionOptics {
        na: 0.75,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(0.75).unwrap()
    };
    let mask = Mask::line_space_with(65.0, 180.0, LineOrientation::Vertical, 0.0).unwrap();
    let grid = mask.commensurate_grid(128, 2.0).unwrap();
    let settings = ImagingSettings {
        max_kernels: usize::MAX,
        kernel_energy_fraction: 1.0,
        max_truncation_error: Some(DEFAULT_MAX_TRUNCATION_ERROR),
        source_points_per_axis: None,
        defocus_model: DefocusModel::Exact,
        imaging_model: ImagingModel::Scalar,
        kernel_cache_capacity: 32,
        normalization: ImageNormalization::ClearField,
    };
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid.clone(), settings).unwrap();
    (engine, mask, grid)
}

#[test]
fn test_batch_defocus() {
    // Python: tests/python/test_sweep.py::TestBatchSimulator::test_batch_defocus
    let (engine, mask, grid) = conftest_batch_simulator();
    // batch.batch_defocus(focuses=[-100.0, 0.0, 100.0]): process::batch_defocus
    // (py_sweep.rs:153-166).
    let results = process::batch_defocus(&engine, &mask, &[-100.0, 0.0, 100.0]);
    assert_eq!(results.len(), 3);
    for (focus, img) in &results {
        assert_eq!(img.dim(), (grid.size, grid.size));
        let min = img.iter().copied().fold(f64::INFINITY, f64::min);
        // `arr.min() >= -1e-10`: numpy's min is NaN if a pixel is, which fails the comparison;
        // `all` fails on a NaN pixel too.
        assert!(img.iter().all(|&v| v >= -1e-10), "focus {focus}: min {min}");
    }
}

#[test]
fn test_process_window() {
    // Python: tests/python/test_sweep.py::TestBatchSimulator::test_process_window
    let (engine, mask, _) = conftest_batch_simulator();
    // batch.process_window(doses, focuses): the binding's defaults cd_threshold 0.3,
    // cd_target_nm 65.0, cd_tolerance_pct 10.0 (py_sweep.rs:80-86) and ProcessWindow::compute
    // (py_sweep.rs:96-108); the binding raises on an Err, so Python expects a window.
    let pw = ProcessWindow::compute(
        &engine,
        &mask,
        &[20.0, 30.0, 40.0],
        &[-200.0, 0.0, 200.0],
        0.3,
        65.0,
        10.0,
    )
    .unwrap();
    // The cd_matrix, doses and focuses getters are the fields (py_sweep.rs:315-330).
    assert_eq!(pw.cd_matrix.dim(), (3, 3));
    assert_eq!(pw.doses.len(), 3);
    assert_eq!(pw.focuses.len(), 3);
}

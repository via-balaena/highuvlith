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
use highuvlith_core::process;
use highuvlith_core::source::{SourceKind, VuvSource};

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

//! Ported from the Python package's tests/python/test_bindings.py: the tests whose Rust counterpart
//! was weaker or checked something else.
//!
//! Each test makes the core calls the PyO3 binding (`crates/highuvlith-py`) makes for the Python
//! test, with every default the binding supplies spelled out and its file:line cited. A Python
//! `ValueError` is the binding's mapping of a core `Err`; the ports assert the `Err`.

use highuvlith_core::aerial::{
    AerialImageEngine, DefocusModel, ImageNormalization, ImagingModel, ImagingSettings,
};
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::metrics;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::{LithographySource, LpaFelSource, SourceKind, VuvSource};
use highuvlith_core::types::GridConfig;

/// `SourceConfig.f2_laser()`: the binding's default sigma 0.7 (py_config.rs:86) and
/// `SourceKind::Vuv(VuvSource::f2_laser(sigma))` (py_config.rs:87-93).
fn f2_laser_default() -> SourceKind {
    SourceKind::Vuv(VuvSource::f2_laser(0.7).unwrap())
}

/// `OpticsConfig()`: the binding's defaults numerical_aperture 0.75, reduction 4.0 and
/// flare_fraction 0.02 (py_config.rs:1585) over `ProjectionOptics::new(na)`
/// (py_config.rs:1605-1614).
fn optics_config_default() -> ProjectionOptics {
    ProjectionOptics {
        na: 0.75,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(0.75).unwrap()
    }
}

/// `MaskConfig.line_space(cd_nm, pitch_nm)`: orientation "vertical" and offset_nm 0.0 are the
/// binding's defaults (py_config.rs:2186-2191).
fn line_space(cd_nm: f64, pitch_nm: f64) -> Result<Mask, highuvlith_core::error::LithographyError> {
    Mask::line_space_with(cd_nm, pitch_nm, LineOrientation::Vertical, 0.0)
}

/// The settings `SimulationEngine(..., max_kernels=n)` builds (py_simulation.rs:146-151 defaults:
/// defocus_model "exact", kernel_energy_fraction 1.0, source_points_per_axis None, vector None,
/// normalization "clear_field", kernel_cache_capacity 32): a count with no target
/// (py_simulation.rs:75, :86-98).
fn count_settings(max_kernels: usize) -> ImagingSettings {
    ImagingSettings {
        max_kernels,
        kernel_energy_fraction: 1.0,
        max_truncation_error: None,
        source_points_per_axis: None,
        defocus_model: DefocusModel::Exact,
        imaging_model: ImagingModel::Scalar,
        kernel_cache_capacity: 32,
        normalization: ImageNormalization::ClearField,
    }
}

#[test]
fn test_lpa_fel_bella_25nm_defaults() {
    // Python: tests/python/test_bindings.py::TestSourceConfig::test_lpa_fel_bella_25nm_defaults
    // SourceConfig.lpa_fel_bella_25nm(): the binding's default sigma 0.7 (py_config.rs:166) and
    // SourceKind::LpaFel(LpaFelSource::bella_target_25nm(sigma)) (py_config.rs:167-173).
    let source = SourceKind::LpaFel(LpaFelSource::bella_target_25nm(0.7).unwrap());
    // `wavelength_nm` getter: inner.wavelength_nm() (py_config.rs:967-970).
    assert!((source.wavelength_nm() - 25.0).abs() < 1e-9);
    // `sigma_outer` getter: inner.sigma_outer().unwrap_or(0.0) (py_config.rs:977-980).
    assert!((source.sigma_outer().unwrap_or(0.0) - 0.7).abs() < 1e-9);
    // `kind` getter: inner.kind_label() (py_config.rs:988-991).
    assert_eq!(source.kind_label(), "lpa_fel");
    // `electron_energy_mev` getter: Some(s.electron_energy_mev) for LpaFel (py_config.rs:995-1009).
    let electron_energy_mev = match &source {
        SourceKind::LpaFel(s) => Some(s.electron_energy_mev),
        _ => None,
    };
    assert!(electron_energy_mev.is_some());
    assert!((electron_energy_mev.unwrap() - 500.0).abs() < 1e-9);
    // `pulse_duration_fs` getter: inner.pulse_duration_s().map(|s| s * 1e15)
    // (py_config.rs:1013-1016); Python asserts only that it is not None.
    assert!(source.pulse_duration_s().map(|s| s * 1e15).is_some());
    // `rep_rate_hz` getter: LithographySource::rep_rate_hz(&inner).unwrap_or(0.0)
    // (py_config.rs:1019-1022).
    let rep_rate_hz = LithographySource::rep_rate_hz(&source).unwrap_or(0.0);
    assert!((rep_rate_hz - 1000.0).abs() < 1e-9);
}

#[test]
fn test_invalid_not_power_of_two() {
    // Python: tests/python/test_bindings.py::TestGridConfig::test_invalid_not_power_of_two
    // GridConfig(size=100): the binding's default pixel_nm 1.0 (py_config.rs:2650) and
    // GridConfig::new(size, pixel_nm) (py_config.rs:2651-2655).
    assert!(GridConfig::new(100, 1.0).is_err());
}

#[test]
fn test_invalid_pitch_negative() {
    // Python: tests/python/test_bindings.py::TestMaskConfig::test_invalid_pitch_negative
    assert!(line_space(65.0, -180.0).is_err());
}

#[test]
fn test_nils() {
    // Python: tests/python/test_bindings.py::TestAerialImageResult::test_nils
    let source = f2_laser_default();
    let optics = optics_config_default();
    let mask = line_space(65.0, 180.0).unwrap();
    // mask.commensurate_grid(size=128, target_pixel_nm=2.0) (py_config.rs:2278-2285).
    let grid = mask.commensurate_grid(128, 2.0).unwrap();
    // SimulationEngine(source, optics, mask, grid=grid, max_kernels=10).
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid, count_settings(10)).unwrap();
    // engine.compute_aerial_image(focus_nm=0.0) (py_simulation.rs:202-215).
    let result = engine.compute(&mask, 0.0);
    // result.nils(threshold=0.3): metrics::nils on the y = 0 profile the binding takes
    // (py_results.rs:85-88, :217-221).
    let x_nm = metrics::pixel_centres(result.data.ncols(), result.x_min_nm, result.x_max_nm);
    let profile = metrics::centre_profile(&result.data);
    let nils = metrics::nils(&profile, &x_nm, 0.3);
    // NILS might be None for some configurations, or a positive float.
    if let Some(nils) = nils {
        assert!(nils > 0.0, "nils {nils}");
    }
}

#[test]
fn test_image_contrast() {
    // Python: tests/python/test_bindings.py::TestAerialImageResult::test_image_contrast
    let source = f2_laser_default();
    let optics = optics_config_default();
    let mask = line_space(65.0, 180.0).unwrap();
    // mask.commensurate_grid(size=64, target_pixel_nm=4.0) (py_config.rs:2278-2285).
    let grid = mask.commensurate_grid(64, 4.0).unwrap();
    // SimulationEngine(source, optics, mask, grid=grid, max_kernels=10).
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid, count_settings(10)).unwrap();
    let result = engine.compute(&mask, 0.0);
    // result.image_contrast(): metrics::image_extremes for the engine's band
    // (py_results.rs:61-82, :177-179).
    let c = metrics::image_extremes(&result, engine.intensity_cutoff_per_nm()).contrast;
    assert!((0.0..=1.0).contains(&c), "contrast {c}");
}

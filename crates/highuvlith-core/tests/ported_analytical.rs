//! Ported from the Python package's tests/python/test_analytical.py: the tests whose Rust
//! counterpart was weaker or checked something else.
//!
//! Each test makes the core calls the PyO3 binding (`crates/highuvlith-py`) makes for the Python
//! test, with every default the binding supplies spelled out and its file:line cited.

use highuvlith_core::aerial::{
    AerialImageEngine, DefocusModel, ImageNormalization, ImagingModel, ImagingSettings,
    DEFAULT_MAX_TRUNCATION_ERROR,
};
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::metrics;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::{SourceKind, VuvSource};

/// `SourceConfig.f2_laser(sigma)`: `SourceKind::Vuv(VuvSource::f2_laser(sigma))`
/// (py_config.rs:86-93).
fn f2_laser(sigma: f64) -> SourceKind {
    SourceKind::Vuv(VuvSource::f2_laser(sigma).unwrap())
}

/// `OpticsConfig(numerical_aperture=na)`: the binding's defaults reduction 4.0 and
/// flare_fraction 0.02 (py_config.rs:1585) over `ProjectionOptics::new(na)`
/// (py_config.rs:1605-1614).
fn optics_config(na: f64) -> ProjectionOptics {
    ProjectionOptics {
        na,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(na).unwrap()
    }
}

/// `MaskConfig.line_space(cd_nm, pitch_nm)`: orientation "vertical" and offset_nm 0.0 are the
/// binding's defaults (py_config.rs:2186-2191).
fn line_space(cd_nm: f64, pitch_nm: f64) -> Mask {
    Mask::line_space_with(cd_nm, pitch_nm, LineOrientation::Vertical, 0.0).unwrap()
}

/// The settings `SimulationEngine(...)` builds from its keyword defaults (py_simulation.rs:146-151:
/// defocus_model "exact", kernel_energy_fraction 1.0, source_points_per_axis None, vector None,
/// normalization "clear_field", kernel_cache_capacity 32, max_truncation_error None) through
/// `imaging_settings` (py_simulation.rs:52-99): `max_kernels` given is a count with no target
/// (py_simulation.rs:75); left out, the count is `usize::MAX` with the target
/// `DEFAULT_MAX_TRUNCATION_ERROR` (py_simulation.rs:76-84).
fn engine_settings(max_kernels: Option<usize>) -> ImagingSettings {
    let (max_kernels, max_truncation_error) = match max_kernels {
        Some(n) => (n, None),
        None => (usize::MAX, Some(DEFAULT_MAX_TRUNCATION_ERROR)),
    };
    ImagingSettings {
        max_kernels,
        kernel_energy_fraction: 1.0,
        max_truncation_error,
        source_points_per_axis: None,
        defocus_model: DefocusModel::Exact,
        imaging_model: ImagingModel::Scalar,
        kernel_cache_capacity: 32,
        normalization: ImageNormalization::ClearField,
    }
}

/// `engine.image_contrast(focus_nm)`: `metrics::image_extremes` of the engine's image for the
/// engine's band (py_simulation.rs:321-333).
fn engine_image_contrast(engine: &AerialImageEngine, mask: &Mask, focus_nm: f64) -> f64 {
    let aerial = engine.compute(mask, focus_nm);
    metrics::image_extremes(&aerial, engine.intensity_cutoff_per_nm()).contrast
}

#[test]
fn test_defocus_reduces_contrast() {
    // Python: tests/python/test_analytical.py::TestMonotonicity::test_defocus_reduces_contrast
    let source = f2_laser(0.7);
    let optics = optics_config(0.75);
    let mask = line_space(65.0, 180.0);
    // mask.commensurate_grid(size=128, target_pixel_nm=2.0) (py_config.rs:2278-2285).
    let grid = mask.commensurate_grid(128, 2.0).unwrap();
    // SimulationEngine(source, optics, mask, grid=grid): no max_kernels; the binding's default
    // resist (vuv_fluoropolymer, py_simulation.rs:183-185) does not enter the image.
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid, engine_settings(None)).unwrap();
    let c0 = engine_image_contrast(&engine, &mask, 0.0);
    let c100 = engine_image_contrast(&engine, &mask, 100.0);
    let c200 = engine_image_contrast(&engine, &mask, 200.0);
    assert!(
        c0 > c100,
        "Contrast at focus=0 ({c0:.4}) should exceed focus=100 ({c100:.4})"
    );
    assert!(
        c100 > c200,
        "Contrast at focus=100 ({c100:.4}) should exceed focus=200 ({c200:.4})"
    );
}

#[test]
fn test_higher_na_better_contrast() {
    // Python: tests/python/test_analytical.py::TestHigherNABetterContrast::test_higher_na_better_contrast
    let source = f2_laser(0.7);
    let mask = line_space(65.0, 180.0);
    let grid = mask.commensurate_grid(128, 2.0).unwrap();
    let optics_low = optics_config(0.5);
    let optics_high = optics_config(0.9);
    // SimulationEngine(source, optics, mask, grid=grid, max_kernels=10).
    let engine_low = AerialImageEngine::with_settings(
        &source,
        &optics_low,
        grid.clone(),
        engine_settings(Some(10)),
    )
    .unwrap();
    let engine_high =
        AerialImageEngine::with_settings(&source, &optics_high, grid, engine_settings(Some(10)))
            .unwrap();
    let c_low = engine_image_contrast(&engine_low, &mask, 0.0);
    let c_high = engine_image_contrast(&engine_high, &mask, 0.0);
    assert!(
        c_high > c_low,
        "Higher NA ({c_high:.4}) should give better contrast than lower NA ({c_low:.4})"
    );
}

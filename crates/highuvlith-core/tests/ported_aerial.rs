//! Ported from the Python package's tests/python/test_aerial.py: the tests whose Rust counterpart
//! was weaker or checked something else.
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
use highuvlith_core::resist::{self, ResistParams, ResistProfile};
use highuvlith_core::source::{SourceKind, VuvSource};
use highuvlith_core::types::GridConfig;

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

/// tests/python/conftest.py's `engine` fixture and the fixtures it is built from.
struct Fixture {
    source: SourceKind,
    optics: ProjectionOptics,
    mask: Mask,
    resist: ResistParams,
    grid: GridConfig,
    engine: AerialImageEngine,
}

fn conftest_engine() -> Fixture {
    // conftest `source`: SourceConfig.f2_laser(sigma=0.7).
    let source = f2_laser(0.7);
    // conftest `optics`: OpticsConfig(numerical_aperture=0.75).
    let optics = optics_config(0.75);
    // conftest `mask`: MaskConfig.line_space(cd_nm=65.0, pitch_nm=180.0).
    let mask = line_space(65.0, 180.0);
    // conftest `resist`: ResistConfig.vuv_fluoropolymer() (py_config.rs:2398-2403).
    let resist = ResistParams::vuv_fluoropolymer();
    // conftest `grid`: mask.commensurate_grid(size=128, target_pixel_nm=2.0)
    // (py_config.rs:2278-2285).
    let grid = mask.commensurate_grid(128, 2.0).unwrap();
    // conftest `engine`: SimulationEngine(source, optics, mask, resist, grid), no max_kernels
    // (py_simulation.rs:169-187).
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid.clone(), engine_settings(None))
            .unwrap();
    Fixture {
        source,
        optics,
        mask,
        resist,
        grid,
        engine,
    }
}

/// `engine.image_contrast(focus_nm)`: `metrics::image_extremes` of the engine's image for the
/// engine's band (py_simulation.rs:321-333).
fn engine_image_contrast(engine: &AerialImageEngine, mask: &Mask, focus_nm: f64) -> f64 {
    let aerial = engine.compute(mask, focus_nm);
    metrics::image_extremes(&aerial, engine.intensity_cutoff_per_nm()).contrast
}

/// `engine.compute_resist_profile(dose_mj_cm2, focus_nm=0.0, dev_time_s=60.0)`: the binding's
/// chain of core calls (py_simulation.rs:297-315).
fn resist_profile(f: &Fixture, dose_mj_cm2: f64) -> ResistProfile {
    // Binding defaults focus_nm=0.0, dev_time_s=60.0 (py_simulation.rs:297).
    let (focus_nm, dev_time_s) = (0.0, 60.0);
    let pixel_nm = f.grid.pixel_nm;
    let aerial = f.engine.compute(&f.mask, focus_nm);
    let mut latent = resist::expose(&aerial.data, dose_mj_cm2, &f.resist);
    resist::peb_diffuse(&mut latent, f.resist.peb_diffusion_nm, pixel_nm);
    resist::develop(&latent, &f.resist, dev_time_s, pixel_nm)
}

#[test]
fn test_defocus_reduces_contrast() {
    // Python: tests/python/test_aerial.py::TestAerialImage::test_defocus_reduces_contrast
    let f = conftest_engine();
    let c0 = engine_image_contrast(&f.engine, &f.mask, 0.0);
    let c100 = engine_image_contrast(&f.engine, &f.mask, 100.0);
    let c200 = engine_image_contrast(&f.engine, &f.mask, 200.0);
    assert!(c0 > c100 && c100 > c200, "{c0} > {c100} > {c200}");
}

#[test]
fn test_polychromatic() {
    // Python: tests/python/test_aerial.py::TestAerialImage::test_polychromatic
    let f = conftest_engine();
    // engine.compute_aerial_image(focus_nm=0.0) (py_simulation.rs:202-215) and its
    // image_contrast() for the engine's band (py_results.rs:61-82, :177-179).
    let mono = f.engine.compute(&f.mask, 0.0);
    // engine.compute_polychromatic(focus_nm=0.0) with the engine's own source and optics
    // (py_simulation.rs:221-241).
    let poly = f
        .engine
        .compute_polychromatic(&f.mask, 0.0, &f.source, &f.optics);
    let cutoff = f.engine.intensity_cutoff_per_nm();
    let mono_c = metrics::image_extremes(&mono, cutoff).contrast;
    let poly_c = metrics::image_extremes(&poly, cutoff).contrast;
    assert!(poly_c <= mono_c + 0.01, "poly {poly_c} mono {mono_c}");
}

#[test]
fn test_returns_profile() {
    // Python: tests/python/test_aerial.py::TestResistProfile::test_returns_profile
    let f = conftest_engine();
    let profile = resist_profile(&f, 30.0);
    assert_eq!(profile.x_nm.len(), profile.height_nm.len());
    assert_eq!(profile.thickness_nm, 150.0);
}

#[test]
fn test_height_non_negative() {
    // Python: tests/python/test_aerial.py::TestResistProfile::test_height_non_negative
    let f = conftest_engine();
    let profile = resist_profile(&f, 30.0);
    let min = profile
        .height_nm
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(min >= 0.0, "min height {min}");
}

#[test]
fn test_height_bounded_by_thickness() {
    // Python: tests/python/test_aerial.py::TestResistProfile::test_height_bounded_by_thickness
    let f = conftest_engine();
    let profile = resist_profile(&f, 30.0);
    let max = profile
        .height_nm
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max <= profile.thickness_nm + 1e-10,
        "max height {max}, thickness {}",
        profile.thickness_nm
    );
}

#[test]
fn test_small_cd_near_resolution_limit() {
    // Python: tests/python/test_aerial.py::TestEdgeCases::test_small_cd_near_resolution_limit
    let source = f2_laser(0.7);
    let optics = optics_config(0.75);
    let mask = line_space(30.0, 80.0);
    let grid = mask.commensurate_grid(128, 2.0).unwrap();
    // SimulationEngine(source, optics, mask, grid=grid, max_kernels=10).
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid, engine_settings(Some(10)))
            .unwrap();
    let intensity = engine.compute(&mask, 0.0).data;
    assert_eq!(intensity.dim(), (128, 128));
    let min = intensity.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(min >= -1e-10, "min intensity {min}");
}

#[test]
fn test_intensity_non_negative() {
    // Python: tests/python/test_aerial.py::TestAerialImage::test_intensity_non_negative
    let f = conftest_engine();
    // engine.compute_aerial_image(): the binding's default focus_nm 0.0 (py_simulation.rs:202-215).
    let intensity = f.engine.compute(&f.mask, 0.0).data;
    let min = intensity.iter().copied().fold(f64::INFINITY, f64::min);
    // `intensity.min() >= -1e-10`: numpy's min is NaN if a pixel is, which fails the comparison;
    // `all` fails on a NaN pixel too.
    assert!(
        intensity.iter().all(|&v| v >= -1e-10),
        "min intensity {min}"
    );
}

#[test]
fn test_symmetric_defocus() {
    // Python: tests/python/test_aerial.py::TestAerialImage::test_symmetric_defocus
    let f = conftest_engine();
    let c_pos = engine_image_contrast(&f.engine, &f.mask, 150.0);
    let c_neg = engine_image_contrast(&f.engine, &f.mask, -150.0);
    // np.testing.assert_allclose(c_pos, c_neg, rtol=0.01): |c_pos − c_neg| ≤ 0.01·|c_neg|, numpy's
    // atol 0.
    assert!(
        (c_pos - c_neg).abs() <= 0.01 * c_neg.abs(),
        "{c_pos} vs {c_neg}"
    );
}

#[test]
fn test_grid_size_64_works() {
    // Python: tests/python/test_aerial.py::TestEdgeCases::test_grid_size_64_works
    let source = f2_laser(0.7);
    let optics = optics_config(0.75);
    let mask = line_space(65.0, 180.0);
    // mask.commensurate_grid(size=64, target_pixel_nm=4.0) (py_config.rs:2278-2285).
    let grid = mask.commensurate_grid(64, 4.0).unwrap();
    // SimulationEngine(source, optics, mask, grid=grid, max_kernels=10).
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid, engine_settings(Some(10)))
            .unwrap();
    // engine.compute_aerial_image(focus_nm=0.0) (py_simulation.rs:202-215).
    let result = engine.compute(&mask, 0.0);
    assert_eq!(result.data.dim(), (64, 64));
    // result.image_contrast(): metrics::image_extremes for the engine's band
    // (py_results.rs:61-82, :177-179).
    let contrast = metrics::image_extremes(&result, engine.intensity_cutoff_per_nm()).contrast;
    assert!(contrast > 0.0, "contrast {contrast}");
}

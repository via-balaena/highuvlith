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
use highuvlith_core::optics::{OpticalSystem, ProjectionOptics};
use highuvlith_core::source::{
    validate_sigma, IlluminationShape, LithographySource, LpaFelSource, SourceKind, SpectralShape,
    VuvSource,
};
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

#[test]
fn test_disk_wider_than_the_pupil_below_64() {
    // Python: tests/python/test_bindings.py::TestSourceConfig::test_disk_wider_than_the_pupil_below_64
    // Not ported: `src.illumination == ("conventional", 11.76)` names the shape with the
    // binding's illumination_parts (py_config.rs:1414-1436); the port asserts the core shape
    // that names, from SourceKind::illumination (py_config.rs:1270-1277). Replacing the fill
    // (illumination_mut, py_config.rs:1309-1310, :1394-1411) and parsing "conventional"
    // (parse_illumination, py_config.rs:1442-1470) are the binding's too; the core call that
    // parse makes, validate_sigma (py_config.rs:1467-1468), is asserted.
    // SourceConfig(sigma_outer=11.76): the binding's defaults wavelength_nm 157.63,
    // bandwidth_pm 1.1, spectral_samples 5 (py_config.rs:44) pass its own checks
    // (py_config.rs:51-56, :59-70); validate_sigma (py_config.rs:57-58) and the VuvSource it
    // builds (py_config.rs:71-80).
    assert!(validate_sigma(11.76).is_ok());
    let source = SourceKind::Vuv(VuvSource {
        wavelength_nm: 157.63,
        bandwidth_pm: 1.1,
        spectral_samples: 5,
        spectral_shape: SpectralShape::Lorentzian,
        pulse_energy_mj: 10.0,
        rep_rate_hz: 4000.0,
        illumination: IlluminationShape::Conventional { sigma: 11.76 },
    });
    // `sigma_outer` getter: inner.sigma_outer().unwrap_or(0.0) (py_config.rs:977-980).
    assert!((source.sigma_outer().unwrap_or(0.0) - 11.76).abs() < 1e-12);
    // SourceConfig.hg_h_line(): the binding's default sigma 0.7 and VuvSource::hg_h_line
    // (py_config.rs:141-148); .with_illumination("conventional", 11.76): validate_sigma, then
    // the fill replaced.
    assert!(validate_sigma(11.76).is_ok());
    let mut lamp = VuvSource::hg_h_line(0.7).unwrap();
    lamp.illumination = IlluminationShape::Conventional { sigma: 11.76 };
    let lamp = SourceKind::Vuv(lamp);
    assert!(
        matches!(lamp.illumination(), IlluminationShape::Conventional { sigma } if *sigma == 11.76),
        "{:?}",
        lamp.illumination()
    );
    for bad in [64.0, 100.0, f64::NAN] {
        // SourceConfig(sigma_outer=bad): the binding's wavelength check passes, then
        // validate_sigma refuses (py_config.rs:57-58).
        assert!(validate_sigma(bad).is_err(), "sigma_outer {bad} accepted");
        // hg_h_line().with_illumination("conventional", bad): parse_illumination's
        // validate_sigma refuses (py_config.rs:1467-1468).
        assert!(validate_sigma(bad).is_err(), "conventional {bad} accepted");
    }
}

#[test]
fn test_rayleigh_resolution() {
    // Python: tests/python/test_bindings.py::TestOpticsConfig::test_rayleigh_resolution
    // OpticsConfig(numerical_aperture=0.75): reduction 4.0 and flare_fraction 0.02 defaults.
    let optics = optics_config_default();
    // optics.rayleigh_resolution(157.63): the OpticalSystem trait's method on the binding's
    // `&dyn OpticalSystem` (py_config.rs:1882-1884), not ProjectionOptics's inherent one.
    let dyn_optics: &dyn OpticalSystem = &optics;
    let res = dyn_optics.rayleigh_resolution(157.63);
    let expected = 0.61 * 157.63 / 0.75;
    assert!((res - expected).abs() < 5.0, "{res} vs {expected}");
}

#[test]
fn test_field_size() {
    // Python: tests/python/test_bindings.py::TestGridConfig::test_field_size
    // GridConfig(size=64, pixel_nm=4.0): GridConfig::new (py_config.rs:2650-2655); field_size_nm()
    // is core's (py_config.rs:2683-2685).
    let grid = GridConfig::new(64, 4.0).unwrap();
    assert!(
        (grid.field_size_nm() - 256.0).abs() < 1e-10,
        "{}",
        grid.field_size_nm()
    );
}

/// `SimulationEngine(SourceConfig.f2_laser(), OpticsConfig(), MaskConfig.line_space(65.0, 180.0),
/// grid=mask.commensurate_grid(size, target_pixel_nm), max_kernels=10)`, with the grid's
/// commensurate_grid (py_config.rs:2278-2285).
fn line_space_engine(size: usize, target_pixel_nm: f64) -> (AerialImageEngine, Mask) {
    let mask = line_space(65.0, 180.0).unwrap();
    let grid = mask.commensurate_grid(size, target_pixel_nm).unwrap();
    let engine = AerialImageEngine::with_settings(
        &f2_laser_default(),
        &optics_config_default(),
        grid,
        count_settings(10),
    )
    .unwrap();
    (engine, mask)
}

#[test]
fn test_num_kernels() {
    // Python: tests/python/test_bindings.py::TestSimulationEngine::test_num_kernels
    let (engine, _) = line_space_engine(64, 4.0);
    // engine.num_kernels(): AerialImageEngine::num_kernels (py_simulation.rs:335-338).
    assert!(engine.num_kernels() <= 10, "{}", engine.num_kernels());
    assert!(engine.num_kernels() > 0);
}

#[test]
fn test_image_contrast_is_between_the_pixels_where_the_grid_holds_it() {
    // Python: tests/python/test_bindings.py::TestAerialImageResult::test_image_contrast_is_between_the_pixels_where_the_grid_holds_it
    // Each result's getters read `metrics::image_extremes` of its image for the band the
    // engine gave it (PyAerialImageResult::from_engine, py_results.rs:61-66, :72-82):
    // `image_contrast()` its contrast (:177-179), `contrast_between_pixels` its band_limited
    // (:181-185), `contrast_pixels_only_reason` its pixels_only's reason (:188-193),
    // `extremes()` its (i_min, i_max) (:196-200); `contrast_of_pixels()` is
    // metrics::image_contrast of the pixels (:202-205).
    let (engine, mask) = line_space_engine(64, 4.0);
    // engine.compute_aerial_image(focus_nm=0.0) (py_simulation.rs:202-215).
    let result = engine.compute(&mask, 0.0);
    let cutoff = engine.intensity_cutoff_per_nm();
    assert!(cutoff > 0.0, "{cutoff}");
    let e = metrics::image_extremes(&result, cutoff);
    assert!(e.band_limited);
    assert!(e.pixels_only.is_none(), "{:?}", e.pixels_only);
    assert!(4.0 < 0.5 / cutoff, "{}", 0.5 / cutoff);
    let c = e.contrast;
    let pixels = metrics::image_contrast(&result.data);
    assert!(c > pixels + 1e-6, "{c} vs {pixels}");
    let (lo, hi) = (e.i_min, e.i_max);
    // img.min() and img.max(): NaN where a pixel is, as numpy's are.
    let nan_or = |m: f64, v: f64, pick: fn(f64, f64) -> f64| {
        if m.is_nan() || v.is_nan() {
            f64::NAN
        } else {
            pick(m, v)
        }
    };
    let min = result
        .data
        .iter()
        .fold(f64::INFINITY, |m, &v| nan_or(m, v, f64::min));
    let max = result
        .data
        .iter()
        .fold(f64::NEG_INFINITY, |m, &v| nan_or(m, v, f64::max));
    assert!(
        lo <= min + 1e-12 && hi >= max - 1e-12,
        "({lo}, {hi}) vs pixels ({min}, {max})"
    );
    // pytest.approx(..., abs=1e-15): an absolute tolerance alone.
    assert!(
        (c - (hi - lo) / (hi + lo)).abs() <= 1e-15,
        "{c} vs {}",
        (hi - lo) / (hi + lo)
    );
    // engine.image_contrast(focus_nm=0.0): its own image and image_extremes for the engine's
    // band (py_simulation.rs:321-333); pytest.approx(c, abs=1e-12).
    let engine_c = metrics::image_extremes(&engine.compute(&mask, 0.0), cutoff).contrast;
    assert!((engine_c - c).abs() <= 1e-12, "{engine_c} vs {c}");
    // engine.compute_through_focus([0.0, 50.0]) (py_simulation.rs:365-376).
    for each in engine.compute_through_focus(&mask, &[0.0, 50.0]) {
        assert!(metrics::image_extremes(&each, cutoff).band_limited);
    }
    // At about 75 nm the grid cannot hold the image: the pixels' own.
    let coarse = mask.commensurate_grid(16, 75.0).unwrap();
    assert!(
        coarse.pixel_nm > 0.5 / cutoff,
        "{} vs {}",
        coarse.pixel_nm,
        0.5 / cutoff
    );
    let (engine, mask) = line_space_engine(16, 75.0);
    let result = engine.compute(&mask, 0.0);
    let cutoff = engine.intensity_cutoff_per_nm();
    let e = metrics::image_extremes(&result, cutoff);
    assert!(!e.band_limited);
    let reason = e
        .pixels_only
        .map(|why| why.reason(cutoff))
        .expect("a reason (Python calls startswith on it)");
    assert!(
        reason.starts_with("the pixel is not under 1/(2·band) = "),
        "{reason}"
    );
    let pixels = metrics::image_contrast(&result.data);
    assert_eq!(e.contrast, pixels);
    let engine_c = metrics::image_extremes(&engine.compute(&mask, 0.0), cutoff).contrast;
    assert_eq!(engine_c, pixels);
}

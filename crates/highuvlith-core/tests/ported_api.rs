//! Ported from the Python package's tests/python/test_api.py: the tests whose Rust counterpart was
//! weaker or checked something else.
//!
//! Each test makes the core calls the PyO3 binding (`crates/highuvlith-py`) makes for the Python
//! test, with every default the binding supplies spelled out and its file:line cited.

use approx::assert_abs_diff_eq;
use highuvlith_core::aerial::{AerialImageEngine, ImagingSettings};
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::{IlluminationShape, SourceKind, SpectralShape, VuvSource};
use highuvlith_core::sraf::{self, LineCut};

/// `dose_to_size_threshold(source, optics, mask, grid, target_cd_nm, max_kernels=k)` with the
/// binding's defaults x_center_nm 0.0, y_nm 0.0, half_width_nm None, dark_line true,
/// illumination None (py_optim.rs:847-850): `build_engine` (py_optim.rs:48-86) makes the
/// settings — `None` is `ImagingSettings::default()`, `Some(n)` a count of `n` with no target
/// (py_optim.rs:68-75) — and `line_cut` takes the half width as 1.5 × the target
/// (py_optim.rs:829-842); then `sraf::dose_to_size_threshold` (py_optim.rs:874-875).
fn dose_to_size_threshold(
    source: &SourceKind,
    optics: &ProjectionOptics,
    mask: &Mask,
    grid: &highuvlith_core::types::GridConfig,
    target_cd_nm: f64,
    max_kernels: Option<usize>,
) -> f64 {
    let settings = match max_kernels {
        Some(n) => ImagingSettings {
            max_kernels: n,
            max_truncation_error: None,
            ..ImagingSettings::default()
        },
        None => ImagingSettings::default(),
    };
    let engine = AerialImageEngine::with_settings(source, optics, grid.clone(), settings).unwrap();
    let cut = LineCut {
        x_center_nm: 0.0,
        y_nm: 0.0,
        half_width_nm: 1.5 * target_cd_nm,
        dark_line: true,
    };
    sraf::dose_to_size_threshold(&engine, mask, &cut, target_cd_nm).unwrap()
}

#[test]
fn test_dose_to_size_takes_the_engine_s_target() {
    // Python: tests/python/test_api.py::test_dose_to_size_takes_the_engine_s_target
    // SourceConfig(wavelength_nm=157.63, sigma_outer=0.7): the binding's defaults
    // bandwidth_pm 1.1, spectral_samples 5 (py_config.rs:44) and the VuvSource it builds
    // (py_config.rs:71-81).
    let source = SourceKind::Vuv(VuvSource {
        wavelength_nm: 157.63,
        bandwidth_pm: 1.1,
        spectral_samples: 5,
        spectral_shape: SpectralShape::Lorentzian,
        pulse_energy_mj: 10.0,
        rep_rate_hz: 4000.0,
        illumination: IlluminationShape::Conventional { sigma: 0.7 },
    });
    // OpticsConfig(numerical_aperture=0.75): reduction 4.0 and flare_fraction 0.02 defaults
    // (py_config.rs:1585) over ProjectionOptics::new (py_config.rs:1605-1614).
    let optics = ProjectionOptics {
        na: 0.75,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(0.75).unwrap()
    };
    // MaskConfig.line_space(cd_nm=100.0, pitch_nm=400.0): orientation "vertical", offset 0.0
    // (py_config.rs:2186-2191).
    let mask = Mask::line_space_with(100.0, 400.0, LineOrientation::Vertical, 0.0).unwrap();
    // mask.commensurate_grid(size=128, target_pixel_nm=4.0) (py_config.rs:2278-2285).
    let grid = mask.commensurate_grid(128, 4.0).unwrap();
    let t_none = dose_to_size_threshold(&source, &optics, &mask, &grid, 100.0, None);
    let t_every = dose_to_size_threshold(&source, &optics, &mask, &grid, 100.0, Some(100_000));
    let t_16 = dose_to_size_threshold(&source, &optics, &mask, &grid, 100.0, Some(16));
    // t[None] == pytest.approx(t[100_000], abs=1e-12).
    assert_abs_diff_eq!(t_none, t_every, epsilon = 1e-12);
    assert!(
        (t_16 - t_every).abs() > 1e-6,
        "t16 {t_16} t_every {t_every}"
    );
}

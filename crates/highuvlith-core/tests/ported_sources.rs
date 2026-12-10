//! Ported from the Python package's tests/python/test_sources.py: the tests whose Rust
//! counterpart was weaker or checked something else.
//!
//! Each test makes the core calls the Python binding (crates/highuvlith-py) makes for the Python
//! test, with the binding's defaults spelled out and cited, and asserts what the Python test
//! asserts. `pytest.approx(x, rel=r)` passes when `|actual - x| <= max(r * |x|, 1e-12)` (r
//! defaults to 1e-6): [`approx_tol`] gives that bound and `assert_abs_diff_eq!` holds it.

use approx::assert_abs_diff_eq;

use highuvlith_core::aerial::{
    AerialImageEngine, DefocusModel, ImageNormalization, ImagingModel, ImagingSettings,
};
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::metrics;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::{
    EntangledPhotonSource, HhgSource, IcsSource, LithographySource, LppSource, SourceKind,
    SsmbSource, SynchrotronSource, XfelSource,
};
use highuvlith_core::source_models::lpp::LppDriveLaser;

/// A source factory, as the parametrized Python tests list them.
type Factory = fn() -> SourceKind;

/// `pytest.approx`'s bound for an expected value and a relative tolerance:
/// `max(rel * |expected|, 1e-12)`.
fn approx_tol(expected: f64, rel: f64) -> f64 {
    (rel * expected.abs()).max(1e-12)
}

/// The settings `SimulationEngine(..., max_kernels=8)` builds: `imaging_settings` with
/// `max_kernels` given, no `max_truncation_error`, and the binding's defaults
/// `defocus_model="exact"`, `kernel_energy_fraction=1.0`, `source_points_per_axis=None`,
/// `vector=None`, `normalization="clear_field"`, `kernel_cache_capacity=32`
/// (crates/highuvlith-py/src/py_simulation.rs:145-178 and 52-99).
fn engine_settings(max_kernels: usize) -> ImagingSettings {
    ImagingSettings {
        max_kernels,
        kernel_energy_fraction: 1.0,
        max_truncation_error: None,
        source_points_per_axis: None,
        defocus_model: DefocusModel::Exact,
        imaging_model: ImagingModel::Scalar,
        normalization: ImageNormalization::ClearField,
        kernel_cache_capacity: 32,
    }
}

#[test]
fn hhg_ne_13nm5_preset() {
    // Python: tests/python/test_sources.py::TestHhgSource::test_ne_13nm5_preset
    let src = SourceKind::Hhg(HhgSource::ne_800nm_13nm5().unwrap());
    assert_eq!(src.kind_label(), "hhg");
    let wavelength = 800.0 / 59.0;
    assert_abs_diff_eq!(
        src.wavelength_nm(),
        wavelength,
        epsilon = approx_tol(wavelength, 1e-6)
    );
    // The binding's transverse_coherence_fraction is the trait's value when positive, else None
    // (py_config.rs:1026-1034); `pytest.approx(0.9)` fails on None.
    let coherence = src.transverse_coherence();
    assert!(coherence > 0.0, "coherence {coherence} would read as None");
    assert_abs_diff_eq!(coherence, 0.9, epsilon = approx_tol(0.9, 1e-6));
}

#[test]
fn end_to_end_imaging_smoke() {
    // Python: tests/python/test_sources.py::test_end_to_end_imaging_smoke
    // Parametrized over seven (factory, NA) cases; one loop here, same cases in the same order.
    // Each factory at its Python defaults: lpp_sn_13nm5 sigma 0.9, drive_laser "co2"
    // (py_config.rs:313); synchrotron_undulator 0.538 GeV, 20 mm, K 1, 100 periods, harmonic 1,
    // ring current 200 mA, no emittances (py_config.rs:370-421); ics target 13.5 nm, laser
    // 1030 nm, a0 0.1, no collision or rep-rate fields (py_config.rs:597-664); entangled_noon
    // 157.63 nm, n 2, fidelity 1, pair rate 1e6 Hz (py_config.rs:751-769).
    let cases: [(&str, Factory, f64); 7] = [
        (
            "lpp_sn_13nm5",
            || SourceKind::Lpp(LppSource::sn_with_drive_laser(0.9, LppDriveLaser::Co2).unwrap()),
            0.33,
        ),
        (
            "synchrotron_undulator",
            || {
                let mut inner = SynchrotronSource::undulator(0.538, 20.0, 1.0, 100, 1).unwrap();
                inner.ring_current_ma = 200.0;
                SourceKind::Synchrotron(inner)
            },
            0.33,
        ),
        (
            "hhg_ne_13nm5",
            || SourceKind::Hhg(HhgSource::ne_800nm_13nm5().unwrap()),
            0.33,
        ),
        (
            "xfel_flash_13nm5",
            || SourceKind::Xfel(XfelSource::flash_13nm5()),
            0.33,
        ),
        (
            "ics",
            || SourceKind::Ics(IcsSource::for_wavelength(13.5, 1030.0, 0.1).unwrap()),
            0.33,
        ),
        (
            "ssmb_euv_13nm5",
            || SourceKind::Ssmb(SsmbSource::euv_1kw_13nm5().unwrap()),
            0.33,
        ),
        (
            "entangled_noon",
            || {
                let mut inner = EntangledPhotonSource::noon(157.63, 2, 1.0).unwrap();
                inner.pair_rate_hz = 1e6;
                SourceKind::Entangled(inner)
            },
            0.75,
        ),
    ];
    for (label, factory, na) in cases {
        let source = factory();
        // OpticsConfig(numerical_aperture=na): reduction 4, flare 0.02 by default, on
        // ProjectionOptics::new (py_config.rs:1585-1615).
        let optics = ProjectionOptics {
            na,
            reduction: 4.0,
            flare_fraction: 0.02,
            ..ProjectionOptics::new(na).unwrap()
        };
        let cd = f64::max(20.0, 2.0 * source.wavelength_nm());
        // MaskConfig.line_space(cd, 3 cd): orientation "vertical", offset 0 (py_config.rs:2186-2192).
        let mask = Mask::line_space_with(cd, 3.0 * cd, LineOrientation::Vertical, 0.0).unwrap();
        let grid = mask
            .commensurate_grid(64, f64::max(1.0, cd / 16.0))
            .unwrap();
        let engine =
            AerialImageEngine::with_settings(&source, &optics, grid, engine_settings(8)).unwrap();
        // compute_aerial_image(focus_nm=0.0).image_contrast(): the engine's image and
        // `metrics::image_extremes` at its intensity cutoff (py_simulation.rs:202-215,
        // py_results.rs:61-82, 177-179).
        let image = engine.compute(&mask, 0.0);
        let contrast = metrics::image_extremes(&image, engine.intensity_cutoff_per_nm()).contrast;
        assert!(
            contrast > 0.0 && contrast <= 1.0,
            "{label} ({}): contrast {contrast}",
            source.kind_label()
        );
    }
}

#[test]
fn xfel_sase_jitter_is_live() {
    // Python: tests/python/test_sources.py::TestXfelSource::test_sase_jitter_is_live
    // `SourceConfig.xfel_flash_13nm5()` is `XfelSource::flash_13nm5()` (py_config.rs:555-559);
    // the binding's `kind`, `wavelength_nm` and `shot_to_shot_rms` are the core's
    // (py_config.rs:968-970, 989-991, 1045-1047).
    let src = SourceKind::Xfel(XfelSource::flash_13nm5());
    assert_eq!(src.kind_label(), "xfel");
    assert_abs_diff_eq!(src.wavelength_nm(), 13.5, epsilon = approx_tol(13.5, 1e-6));
    let rms = src.shot_to_shot_rms();
    assert!(rms > 0.1, "SASE shot-to-shot rms {rms}");
}

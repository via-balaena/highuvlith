//! Ported from the Python package's tests/python/test_imaging_exact.py: the tests whose Rust
//! counterpart was weaker or checked something else.
//!
//! Each test makes the core calls the PyO3 binding (`crates/highuvlith-py`) makes for the Python
//! test, with every default the binding supplies spelled out and its file:line cited. A Python
//! `ValueError` is the binding's mapping of a core `Err`; the ports assert the `Err`. What only the
//! binding checks (a keyword string it parses, a type name it reports) is left out and said so in
//! the test.

use approx::assert_abs_diff_eq;
use highuvlith_core::aerial::{
    AerialImageEngine, DecompositionMethod, DefocusModel, ImageNormalization, ImagingModel,
    ImagingSettings, KernelDiagnostics, DEFAULT_MAX_TRUNCATION_ERROR,
};
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::materials::multilayer::MultilayerMirror;
use highuvlith_core::metrics;
use highuvlith_core::optics::euv::EuvProjectionOptics;
use highuvlith_core::optics::multilayer_pupil::{MirrorAngleMap, MultilayerPupil};
use highuvlith_core::optics::schwarzschild::SchwarzschildObjective;
use highuvlith_core::optics::vector::{IlluminationPolarization, VectorSettings};
use highuvlith_core::optics::{OpticalSystem, ProjectionOptics};
use highuvlith_core::process;
use highuvlith_core::source::{LppSource, SourceKind, VuvSource};
use highuvlith_core::source_models::lpp::LppDriveLaser;
use highuvlith_core::types::GridConfig;
use ndarray::Array2;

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

/// The settings `SimulationEngine(...)` and `BatchSimulator(...)` build from their keyword
/// defaults (py_simulation.rs:146-151, py_sweep.rs:27-31: defocus_model "exact",
/// kernel_energy_fraction 1.0, source_points_per_axis None, vector None, normalization
/// "clear_field", kernel_cache_capacity 32) through `imaging_settings` (py_simulation.rs:52-99):
/// `max_kernels` given is a count with no target (py_simulation.rs:75); left out, the count is
/// `usize::MAX` with the target `max_truncation_error`, or `DEFAULT_MAX_TRUNCATION_ERROR` when
/// that is left out too (py_simulation.rs:76-84). The binding's refusals of a count with a
/// target are not reached by these tests' arguments.
fn engine_settings(
    max_kernels: Option<usize>,
    max_truncation_error: Option<f64>,
) -> ImagingSettings {
    let (max_kernels, max_truncation_error) = match (max_kernels, max_truncation_error) {
        (Some(_), Some(_)) => unreachable!("the binding refuses a count with a target"),
        (Some(n), None) => (n, None),
        (None, target) => (
            usize::MAX,
            Some(target.unwrap_or(DEFAULT_MAX_TRUNCATION_ERROR)),
        ),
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

/// The system of the Python file's `_engine` and `_grating_engine`: SourceConfig.f2_laser(sigma=0.6),
/// MaskConfig.line_space(cd_nm=80.0, pitch_nm=160.0), GridConfig(size=64, pixel_nm=5.0)
/// (GridConfig::new, py_config.rs:2650-2655).
fn grating_system() -> (SourceKind, Mask, GridConfig) {
    (
        f2_laser(0.6),
        line_space(80.0, 160.0),
        GridConfig::new(64, 5.0).unwrap(),
    )
}

/// `_grating_engine(optics, **kwargs)`, and `_engine(**kwargs)` with
/// `optics = OpticsConfig(numerical_aperture=0.75)`: `max_kernels=16` and `settings` from
/// `engine_settings(Some(16), None)` with the keyword the test changes.
fn grating_engine(
    optics: &dyn OpticalSystem,
    settings: ImagingSettings,
) -> (AerialImageEngine, Mask) {
    let (source, mask, grid) = grating_system();
    let engine = AerialImageEngine::with_settings(&source, optics, grid, settings).unwrap();
    (engine, mask)
}

/// `engine.imaging_diagnostics()`: `kernel_diagnostics` at focus 0 and the engine's centre
/// wavelength (py_simulation.rs:466-475).
fn diagnostics(engine: &AerialImageEngine) -> KernelDiagnostics {
    engine
        .kernel_diagnostics(0.0, engine.wavelength_nm())
        .unwrap()
}

/// `numpy.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol)`: equal shapes and
/// `|actual − desired| ≤ atol + rtol·|desired|` at every element (numpy's own rule; its rtol
/// default is 1e-7).
fn assert_allclose(actual: &Array2<f64>, desired: &Array2<f64>, rtol: f64, atol: f64) {
    assert_eq!(actual.dim(), desired.dim());
    for (a, d) in actual.iter().zip(desired.iter()) {
        assert_abs_diff_eq!(*a, *d, epsilon = atol + rtol * d.abs());
    }
}

fn min(image: &Array2<f64>) -> f64 {
    image.iter().copied().fold(f64::INFINITY, f64::min)
}

#[test]
fn test_diagnostics_report_kernel_bookkeeping() {
    // Python: tests/python/test_imaging_exact.py::test_diagnostics_report_kernel_bookkeeping
    let optics = optics_config(0.75);
    let (engine, _) = grating_engine(&optics, engine_settings(Some(16), None));
    let info = diagnostics(&engine);
    assert!(
        0 < info.num_kernels && info.num_kernels <= 16,
        "{}",
        info.num_kernels
    );
    assert!(
        0.0 < info.captured_energy_fraction && info.captured_energy_fraction <= 1.0 + 1e-12,
        "{}",
        info.captured_energy_fraction
    );
    // `method in ("dense_tcc", "dense_gram", "randomized")`: the binding names every variant
    // (py_simulation.rs:483-490), so in Rust this holds for any method.
    assert!(matches!(
        info.method,
        DecompositionMethod::DenseTcc
            | DecompositionMethod::DenseGram
            | DecompositionMethod::Randomized
    ));
    // `num_source_points`: engine.source_points().len() (py_simulation.rs:501).
    assert!(
        engine.source_points().len() > 100,
        "{}",
        engine.source_points().len()
    );
    // `defocus_model == "exact"`: the engine's settings (py_simulation.rs:502-508).
    assert_eq!(engine.settings().defocus_model, DefocusModel::Exact);
    assert!(!info.support_exceeds_nyquist);
}

#[test]
fn test_kernels_stop_at_the_accuracy_target_by_default() {
    // Python: tests/python/test_imaging_exact.py::test_kernels_stop_at_the_accuracy_target_by_default
    let (source, mask, grid) = grating_system();
    let optics = optics_config(0.75);
    let build = |settings| {
        AerialImageEngine::with_settings(&source, &optics, grid.clone(), settings).unwrap()
    };
    // SimulationEngine(source, optics, mask, grid=grid): no count, the default target.
    let default = diagnostics(&build(engine_settings(None, None)));
    // max_kernels=100_000.
    let every = build(engine_settings(Some(100_000), None));
    let n_every = diagnostics(&every).num_kernels;
    let default_bound = default
        .truncation_error_bound
        .expect("a bound (Python compares it with 1e-3)");
    assert!(default_bound <= 1e-3, "{default_bound}");
    assert_eq!(default.num_kernels, n_every);
    // max_truncation_error=0.05.
    let loose = build(engine_settings(None, Some(0.05)));
    let d = diagnostics(&loose);
    let bound = d
        .truncation_error_bound
        .expect("a bound (Python compares it with 0 and 0.05)");
    assert!(0.0 < bound && bound <= 0.05, "{bound}");
    assert!(d.num_kernels < n_every, "{} < {n_every}", d.num_kernels);
    // max_kernels=4.
    let four = build(engine_settings(Some(4), None));
    assert_eq!(diagnostics(&four).num_kernels, 4);
    let four_bound = diagnostics(&four)
        .truncation_error_bound
        .expect("a bound (Python compares it with 0.05)");
    assert!(four_bound > 0.05, "{four_bound}");
    // BatchSimulator(source, optics, mask, grid, max_truncation_error=0.05) builds its engine
    // with the same settings (py_sweep.rs:48-66) and batch_defocus([0.0]) is
    // process::batch_defocus (py_sweep.rs:153-166).
    let batch_engine = build(engine_settings(None, Some(0.05)));
    let batch = process::batch_defocus(&batch_engine, &mask, &[0.0]);
    // np.testing.assert_allclose(batch[0][1], loose image, atol=1e-12): rtol is numpy's 1e-7.
    assert_allclose(&batch[0].1, &loose.compute(&mask, 0.0).data, 1e-7, 1e-12);
}

#[test]
fn test_defocus_models_agree_in_focus_only() {
    // Python: tests/python/test_imaging_exact.py::test_defocus_models_agree_in_focus_only
    // Not ported: `_engine(defocus_model="bogus")` raising ValueError is the binding's keyword
    // parser (parse_defocus_model, py_simulation.rs:24-32); core takes a DefocusModel.
    let optics = optics_config(0.75);
    let (exact, mask) = grating_engine(&optics, engine_settings(Some(16), None));
    let (legacy, _) = grating_engine(
        &optics,
        ImagingSettings {
            defocus_model: DefocusModel::KernelPhase,
            ..engine_settings(Some(16), None)
        },
    );
    let a = exact.compute(&mask, 0.0).data;
    let b = legacy.compute(&mask, 0.0).data;
    // np.testing.assert_allclose(a, b, atol=1e-12): rtol is numpy's 1e-7.
    assert_allclose(&a, &b, 1e-7, 1e-12);
    // imaging_diagnostics()["defocus_model"] == "kernel_phase": the engine's settings
    // (py_simulation.rs:502-508).
    assert_eq!(legacy.settings().defocus_model, DefocusModel::KernelPhase);
}

#[test]
fn test_immersion_and_euv_optics_factories() {
    // Python: tests/python/test_imaging_exact.py::test_immersion_and_euv_optics_factories
    // Not ported: the `kind` strings ("refractive", "euv_projection") are the binding's names of
    // its optics wrapper's variants (kind_label, py_config.rs:1563-1570; in Rust the type says
    // it), and `hna.add_aberration(9, 0.01)` succeeding is the binding's choice of which wrappers
    // take aberrations (py_config.rs:1766-1782; in Rust it is a push onto a public Vec).
    // OpticsConfig.immersion_193i(): ProjectionOptics::immersion_193i() (py_config.rs:1707-1712).
    let wet = ProjectionOptics::immersion_193i();
    // `numerical_aperture` and `immersion_index` getters: the OpticalSystem methods
    // (py_config.rs:1855-1870).
    assert_eq!(OpticalSystem::na(&wet), 1.35);
    assert!((OpticalSystem::immersion_index(&wet) - 1.437).abs() < 1e-12);
    // OpticsConfig.immersion(numerical_aperture=1.2, immersion_index=1.44): the binding's defaults
    // reduction 4.0, flare_fraction 0.02 (py_config.rs:1678) over ProjectionOptics::immersion
    // (py_config.rs:1695-1703).
    let custom = ProjectionOptics {
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::immersion(1.2, 1.44).unwrap()
    };
    assert_eq!(OpticalSystem::na(&custom), 1.2);
    // OpticsConfig.immersion(numerical_aperture=1.40, immersion_index=1.437) raises: its reduction
    // and flare defaults pass the binding's checks, and core refuses the NA.
    assert!(ProjectionOptics::immersion(1.40, 1.437).is_err());
    // OpticsConfig(numerical_aperture=1.2) raises. The binding refuses NA > 1 with its own check
    // first (py_config.rs:1587-1592); core's ProjectionOptics::new, which it calls next
    // (py_config.rs:1605), refuses it too, and is what is asserted here.
    assert!(ProjectionOptics::new(1.2).is_err());
    // OpticsConfig.euv_nxe() / euv_high_na(): EuvProjectionOptics::nxe_033() / high_na_055()
    // (py_config.rs:1748-1763).
    let nxe = EuvProjectionOptics::nxe_033();
    let hna = EuvProjectionOptics::high_na_055();
    assert_eq!(
        (OpticalSystem::na(&nxe), OpticalSystem::na(&hna)),
        (0.33, 0.55)
    );
    assert_eq!(OpticalSystem::immersion_index(&hna), 1.0);
    // OpticsConfig.euv_projection(numerical_aperture=0.55, central_obscuration=1.0) raises: its
    // reduction 4.0 and flare 0.0 defaults pass the binding's checks (py_config.rs:1719-1745),
    // and core refuses the obscuration.
    assert!(EuvProjectionOptics::new(0.55, 1.0).is_err());
}

#[test]
fn test_immersion_engine_runs_above_na_one() {
    // Python: tests/python/test_imaging_exact.py::test_immersion_engine_runs_above_na_one
    let optics = ProjectionOptics::immersion_193i();
    let (engine, mask) = grating_engine(&optics, engine_settings(Some(16), None));
    let img = engine.compute(&mask, 0.0);
    // engine.image_contrast(0.0): metrics::image_extremes of the image for the engine's band
    // (py_simulation.rs:321-333).
    let contrast = metrics::image_extremes(&img, engine.intensity_cutoff_per_nm()).contrast;
    let m = min(&img.data);
    assert!(
        m >= -1e-12 && contrast > 0.1,
        "min {m}, contrast {contrast}"
    );
}

#[test]
fn test_clear_field_normalization_and_absolute_mode() {
    // Python: tests/python/test_imaging_exact.py::test_clear_field_normalization_and_absolute_mode
    // Not ported: `_grating_engine(optics, normalization="bogus")` raising ValueError is the
    // binding's keyword parser (parse_normalization, py_simulation.rs:35-43); core takes an
    // ImageNormalization.
    // OpticsConfig.schwarzschild(flare=0.0): the binding's defaults numerical_aperture 0.33,
    // obscuration_ratio 0.25, reduction 4.0, mirror_reflectivity 0.67 (py_config.rs:1623) and the
    // objective it builds (py_config.rs:1649-1659).
    let optics = SchwarzschildObjective {
        numerical_aperture: 0.33,
        obscuration_ratio: 0.25,
        reduction_ratio: 4.0,
        mirror_reflectivity: 0.67,
        flare: 0.0,
        paraxial_defocus: false,
        multilayer: None,
    };
    let (rel, mask) = grating_engine(&optics, engine_settings(Some(16), None));
    let (abs, _) = grating_engine(
        &optics,
        ImagingSettings {
            normalization: ImageNormalization::Absolute,
            ..engine_settings(Some(16), None)
        },
    );
    // rel.clear_field_intensity(0.0) (py_simulation.rs:448-451).
    let c = rel.clear_field_intensity(0.0);
    assert!(0.0 < c && c < 1.0, "{c}");
    let info = diagnostics(&rel);
    assert!(
        info.normalized && (info.clear_field_intensity - c).abs() < 1e-15,
        "normalized {}, clear field {} vs {c}",
        info.normalized,
        info.clear_field_intensity
    );
    assert!(!diagnostics(&abs).normalized);
    let a = rel.compute(&mask, 0.0).data;
    let b = abs.compute(&mask, 0.0).data;
    // np.testing.assert_allclose(a * c, b, atol=1e-12): rtol is numpy's 1e-7.
    assert_allclose(&(a * c), &b, 1e-7, 1e-12);
}

#[test]
fn test_vector_settings_are_accepted() {
    // Python: tests/python/test_imaging_exact.py::test_vector_settings_are_accepted
    // VectorSettings(polarization="x"): the binding's defaults image_index 1.0, obliquity true,
    // reduction 4.0, film_n None (py_vector.rs:66-74, :115-123); angle_deg is not used by "x".
    let vs = VectorSettings {
        polarization: IlluminationPolarization::X,
        image_index: 1.0,
        obliquity: true,
        reduction: 4.0,
        film: None,
    };
    let optics = optics_config(0.75);
    // _grating_engine(OpticsConfig(numerical_aperture=0.75), vector=vs): ImagingModel::Vector
    // (py_simulation.rs:92-95).
    let (engine, mask) = grating_engine(
        &optics,
        ImagingSettings {
            imaging_model: ImagingModel::Vector(vs),
            ..engine_settings(Some(16), None)
        },
    );
    // imaging_diagnostics()["imaging_model"] == "vector": the engine's settings
    // (py_simulation.rs:494-500). The diagnostics are built as Python builds them.
    let _ = diagnostics(&engine);
    assert!(matches!(
        engine.settings().imaging_model,
        ImagingModel::Vector(_)
    ));
    let img = engine.compute(&mask, 0.0).data;
    let m = min(&img);
    assert!(m >= -1e-12, "min {m}");
}

/// `np.max(np.abs(a - b))`: NaN where any difference is NaN, as numpy's max is, so a comparison
/// with it fails as Python's does.
fn np_max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, |m: f64, d| {
            if m.is_nan() || d.is_nan() {
                f64::NAN
            } else {
                m.max(d)
            }
        })
}

#[test]
fn test_diagnostics_report_the_captured_clear_field() {
    // Python: tests/python/test_imaging_exact.py::test_diagnostics_report_the_captured_clear_field
    let optics = optics_config(0.75);
    // SimulationEngine(source, optics, mask, grid=grid, max_kernels=100_000) and max_kernels=2.
    let (full, _) = grating_engine(&optics, engine_settings(Some(100_000), None));
    let (cut, _) = grating_engine(&optics, engine_settings(Some(2), None));
    // imaging_diagnostics()["captured_clear_field"] (py_simulation.rs:479).
    let full_captured = diagnostics(&full).captured_clear_field;
    assert!((full_captured - 1.0).abs() < 1e-9, "{full_captured}");
    let cut_captured = diagnostics(&cut).captured_clear_field;
    assert!(
        0.0 < cut_captured && cut_captured < 1.0 - 1e-3,
        "{cut_captured}"
    );
}

#[test]
fn test_diagnostics_report_the_truncation_bound() {
    // Python: tests/python/test_imaging_exact.py::test_diagnostics_report_the_truncation_bound
    let optics = optics_config(0.75);
    let (full, mask) = grating_engine(&optics, engine_settings(Some(100_000), None));
    let (cut, _) = grating_engine(&optics, engine_settings(Some(2), None));
    // imaging_diagnostics()["truncation_error_bound"] (py_simulation.rs:480): Python compares
    // it with numbers, so a None (from the randomized solver) would fail it.
    let full_bound = diagnostics(&full)
        .truncation_error_bound
        .expect("a bound (Python compares it with 1e-9)");
    assert!(full_bound < 1e-9, "{full_bound}");
    let bound = diagnostics(&cut)
        .truncation_error_bound
        .expect("a bound (Python compares it with 0)");
    assert!(bound > 0.0, "{bound}");
    // compute_aerial_image(0.0) of each (py_simulation.rs:202-215).
    let a = full.compute(&mask, 0.0).data;
    let b = cut.compute(&mask, 0.0).data;
    let diff = np_max_abs_diff(&a, &b);
    assert!(diff <= bound * (1.0 + 1e-9), "{diff} > {bound}");
}

#[test]
fn test_multiwavelength_matches_polychromatic_for_narrow_band() {
    // Python: tests/python/test_imaging_exact.py::test_multiwavelength_matches_polychromatic_for_narrow_band
    let (source, mask, grid) = grating_system();
    let optics = optics_config(0.75);
    // _engine(): max_kernels=16.
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid, engine_settings(Some(16), None))
            .unwrap();
    // engine.compute_polychromatic(60.0): the engine's own source and optics
    // (py_simulation.rs:221-241).
    let poly = engine
        .compute_polychromatic(&mask, 60.0, &source, &optics)
        .data;
    // engine.compute_multiwavelength(60.0) (py_simulation.rs:346-360); the binding raises on an
    // Err, so Python expects an image.
    let multi = engine.compute_multiwavelength(&mask, 60.0).unwrap().data;
    // np.testing.assert_allclose(multi, poly, atol=1e-4): rtol is numpy's 1e-7.
    assert_allclose(&multi, &poly, 1e-7, 1e-4);
}

#[test]
fn test_through_focus_matches_single_images() {
    // Python: tests/python/test_imaging_exact.py::test_through_focus_matches_single_images
    let optics = optics_config(0.75);
    let (engine, mask) = grating_engine(&optics, engine_settings(Some(16), None));
    let focus = [-100.0, 0.0, 100.0];
    // engine.compute_through_focus(focus) (py_simulation.rs:365-376).
    let batch = engine.compute_through_focus(&mask, &focus);
    assert_eq!(batch.len(), 3);
    for (f, img) in focus.iter().zip(&batch) {
        // engine.compute_aerial_image(f) (py_simulation.rs:202-215).
        let single = engine.compute(&mask, *f).data;
        // np.testing.assert_allclose(img, single, atol=1e-13): rtol is numpy's 1e-7.
        assert_allclose(&img.data, &single, 1e-7, 1e-13);
    }
}

#[test]
fn test_coherent_source_override() {
    // Python: tests/python/test_imaging_exact.py::test_coherent_source_override
    let optics = optics_config(0.75);
    // _engine(source_points_per_axis=1) (py_simulation.rs:146-151, :52-99).
    let (engine, _) = grating_engine(
        &optics,
        ImagingSettings {
            source_points_per_axis: Some(1),
            ..engine_settings(Some(16), None)
        },
    );
    // imaging_diagnostics()["num_source_points"]: engine.source_points().len()
    // (py_simulation.rs:501).
    assert_eq!(engine.source_points().len(), 1);
}

#[test]
fn test_multilayer_pupil_on_reflective_optics() {
    // Python: tests/python/test_imaging_exact.py::test_multilayer_pupil_on_reflective_optics
    // Not ported: `uniform.has_multilayer_pupil and graded.has_multilayer_pupil` and
    // `plain.has_multilayer_pupil is False  # returns a copy` are the binding's own:
    // with_multilayer_pupil clones the wrapper and sets the copy's field
    // (py_config.rs:1832-1842), and the getter reads it (py_config.rs:1847-1853); here the copies
    // are made by hand. The two refusals are the binding's too: `OpticsConfig(...)` is
    // refractive optics, which in core has no multilayer field (py_config.rs:1836-1840), and
    // coating "gold" is its coating-name parser (py_config.rs:1809-1818).
    // OpticsConfig.euv_nxe(): EuvProjectionOptics::nxe_033() (py_config.rs:1748-1753).
    // `plain.has_multilayer_pupil is False`: the preset's multilayer is None
    // (py_config.rs:1850).
    let plain = EuvProjectionOptics::nxe_033();
    assert!(plain.multilayer.is_none());
    // plain.with_multilayer_pupil(mirrors): the binding's defaults coating "mo_si", periods 40,
    // period_nm 6.9, gamma 0.4 (py_config.rs:1795), MultilayerMirror::mo_si
    // (py_config.rs:1810), one MirrorAngleMap per tuple (py_config.rs:1820-1830) and
    // MultilayerPupil::new (py_config.rs:1831), set on a copy (py_config.rs:1832-1835).
    let with_maps = |maps: Vec<MirrorAngleMap>| {
        let pupil =
            MultilayerPupil::new(MultilayerMirror::mo_si(40, 6.9, 0.4).unwrap(), maps).unwrap();
        let mut copy = plain.clone();
        copy.multilayer = Some(pupil);
        copy
    };
    let map = |radial_deg: f64| MirrorAngleMap {
        center_deg: 0.0,
        tilt_deg: 0.0,
        azimuth_deg: 0.0,
        radial_deg,
    };
    let uniform = with_maps(vec![map(0.0), map(0.0)]);
    let graded = with_maps(vec![map(15.0); 2]);
    // SourceConfig.lpp_sn_13nm5(sigma=0.5): the binding's default drive_laser "co2" and
    // LppSource::sn_with_drive_laser (py_config.rs:313-329).
    let source = SourceKind::Lpp(LppSource::sn_with_drive_laser(0.5, LppDriveLaser::Co2).unwrap());
    let mask = line_space(30.0, 60.0);
    // GridConfig(size=32, pixel_nm=60.0 / 16.0) (py_config.rs:2650-2655).
    let grid = GridConfig::new(32, 60.0 / 16.0).unwrap();
    // SimulationEngine(source, o, mask, grid=grid, max_kernels=12).
    let engines: Vec<AerialImageEngine> = [&plain, &uniform, &graded]
        .into_iter()
        .map(|o| {
            AerialImageEngine::with_settings(
                &source,
                o,
                grid.clone(),
                engine_settings(Some(12), None),
            )
            .unwrap()
        })
        .collect();
    // compute_aerial_image(0.0) (py_simulation.rs:202-215).
    let imgs: Vec<Array2<f64>> = engines.iter().map(|e| e.compute(&mask, 0.0).data).collect();
    // np.testing.assert_allclose(imgs[0], imgs[1], atol=1e-12): rtol is numpy's 1e-7.
    assert_allclose(&imgs[0], &imgs[1], 1e-7, 1e-12);
    // clear_field_intensity(): the binding's default focus_nm 0.0 (py_simulation.rs:448-451).
    let (c0, c1) = (
        engines[0].clear_field_intensity(0.0),
        engines[1].clear_field_intensity(0.0),
    );
    assert!(c1 < 0.6 * c0, "{c1} vs {c0}");
    let graded_diff = np_max_abs_diff(&imgs[2], &imgs[0]);
    assert!(graded_diff > 1e-3, "{graded_diff}");
}

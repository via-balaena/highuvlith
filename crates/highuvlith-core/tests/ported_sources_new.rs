//! Ported from the Python package's tests/python/test_sources_new.py: the tests whose Rust
//! counterpart was weaker or checked something else.
//!
//! Each test makes the core calls the Python binding (crates/highuvlith-py) makes for the Python
//! test, with the binding's defaults spelled out and cited, and asserts what the Python test
//! asserts. `pytest.approx(x, rel=r)` passes when `|actual - x| <= max(r * |x|, 1e-12)` (r
//! defaults to 1e-6; `abs=a` alone makes the bound `a`): [`approx_tol`] gives that bound and
//! `assert_abs_diff_eq!` holds it.

use std::collections::HashMap;

use approx::assert_abs_diff_eq;

use highuvlith_core::aerial::{
    AerialImageEngine, DefocusModel, ImageNormalization, ImagingModel, ImagingSettings,
};
use highuvlith_core::deep_xray::{
    self, BeamFilter, DeepXrayConfig, LigaExposure, ProximityModel, XraySpectrum,
};
use highuvlith_core::error::LithographyError;
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::materials::attenuation::Compound;
use highuvlith_core::metrics;
use highuvlith_core::optics::schwarzschild::SchwarzschildObjective;
use highuvlith_core::source::{
    BetatronSource, DppSource, LithographySource, SmithPurcellSource, SourceKind, SxrlScheme,
    SxrlSource, XrayAnode, XrayTubeSource,
};
use highuvlith_core::types::GridConfig;

/// A source factory, as the parametrized Python tests list them.
type Factory = fn() -> SourceKind;

/// `pytest.approx`'s bound for an expected value and a relative tolerance:
/// `max(rel * |expected|, 1e-12)`.
fn approx_tol(expected: f64, rel: f64) -> f64 {
    (rel * expected.abs()).max(1e-12)
}

/// The Python test's `_dq(src)`: a `{name: value}` dict of `derived_quantities()`, where a name
/// that repeats keeps its last value, as a Python dict comprehension does.
fn dq_dict(src: &SourceKind) -> HashMap<String, f64> {
    src.derived_quantities()
        .into_iter()
        .map(|q| (q.name, q.value))
        .collect()
}

/// `SourceConfig.xray_tube(anode, kvp, current_ma, be_window_um)` as the binding builds it
/// (crates/highuvlith-py/src/py_config.rs:776-804): the anode parsed by `XrayAnode::from_name`
/// (an unknown name is the binding's error, py_config.rs:783-788), its preset, `kvp` and
/// `current_ma` overridden when given, the Be window set (Python default 250 µm,
/// py_config.rs:776), then `validate()`.
fn xray_tube(
    anode: &str,
    kvp: Option<f64>,
    current_ma: Option<f64>,
    be_window_um: f64,
) -> Result<SourceKind, String> {
    let anode = XrayAnode::from_name(anode).ok_or_else(|| format!("unknown anode '{anode}'"))?;
    let mut inner = XrayTubeSource::preset(anode).map_err(|e| e.to_string())?;
    if let Some(v) = kvp {
        inner.kvp = v;
    }
    if let Some(ma) = current_ma {
        inner.current_ma = ma;
    }
    inner.be_window_um = be_window_um;
    inner.validate().map_err(|e| e.to_string())?;
    Ok(SourceKind::XrayTube(inner))
}

/// `SourceConfig.sxrl(scheme, pulse_energy_uj, rep_rate_hz, pulse_duration_ps, rel_linewidth)`
/// as the binding builds it (py_config.rs:858-892): the scheme parsed by `SxrlScheme::from_name`
/// (an unknown name is the binding's error, py_config.rs:866-871), its preset, the given fields
/// overridden, then `validate()`. `pulse_duration_ps` is never given by these tests and is left
/// out.
fn sxrl(
    scheme: &str,
    pulse_energy_uj: Option<f64>,
    rep_rate_hz: Option<f64>,
    rel_linewidth: Option<f64>,
) -> Result<SourceKind, String> {
    let scheme =
        SxrlScheme::from_name(scheme).ok_or_else(|| format!("unknown scheme '{scheme}'"))?;
    let mut inner = SxrlSource::preset(scheme).map_err(|e| e.to_string())?;
    if let Some(v) = pulse_energy_uj {
        inner.pulse_energy_uj = v;
    }
    if let Some(v) = rep_rate_hz {
        inner.rep_rate_hz = v;
    }
    if let Some(v) = rel_linewidth {
        inner.rel_linewidth = v;
    }
    inner.validate().map_err(|e| e.to_string())?;
    Ok(SourceKind::Sxrl(inner))
}

/// `SourceConfig.dpp_sn_13nm5(sigma)` (py_config.rs:823-831; Python default sigma 0.9,
/// py_config.rs:824).
fn dpp_sn_13nm5(sigma: f64) -> Result<SourceKind, LithographyError> {
    DppSource::sn_13nm5(sigma).map(SourceKind::Dpp)
}

/// `SourceConfig.betatron()` with every Python default (py_config.rs:898): 200 MeV, 1e19 cm^-3,
/// 1 µm amplitude, 3 mm, 50 pC, 10 Hz.
fn betatron() -> SourceKind {
    SourceKind::Betatron(BetatronSource::new(200.0, 1e19, 1.0, 3.0, 50.0, 10.0).unwrap())
}

/// `SourceConfig.smith_purcell()` with every Python default (py_config.rs:927-965): no
/// `grating_period_nm`, so `for_wavelength(13.5 nm, 30 keV, order 1, 90°)`; then 100 periods,
/// 10 nA, coupling 1e-3, impact height 0 set on the source, and `validate()`.
fn smith_purcell() -> SourceKind {
    let mut inner = SmithPurcellSource::for_wavelength(13.5, 30.0, 1, 90.0).unwrap();
    inner.num_periods = 100;
    inner.beam_current_na = 10.0;
    inner.coupling_efficiency = 1e-3;
    inner.impact_height_nm = 0.0;
    inner.validate().unwrap();
    SourceKind::SmithPurcell(inner)
}

/// The binding's `xray_spectrum(n_bins)` (py_config.rs:1215-1232): the tube's
/// `binned_photon_rate` or the betatron's `photon_spectrum`, each divided by its total (0 where
/// the total is not positive); `None` for every other family.
fn xray_spectrum(src: &SourceKind, n_bins: usize) -> Option<Vec<(f64, f64)>> {
    let bins = match src {
        SourceKind::XrayTube(s) => s.binned_photon_rate(n_bins),
        SourceKind::Betatron(s) => s.photon_spectrum(n_bins),
        _ => return None,
    };
    let total: f64 = bins.iter().map(|(_, n)| n).sum();
    Some(
        bins.into_iter()
            .map(|(e, n)| (e, if total > 0.0 { n / total } else { 0.0 }))
            .collect(),
    )
}

/// The binding's `spectral_flux_density(distance_mm, n_bins)` (py_config.rs:1239-1260) for a
/// positive distance and `n_bins >= 1` (its own checks of both, py_config.rs:1244-1254, are not
/// core's: core returns an empty table for a non-positive distance).
fn spectral_flux_density(
    src: &SourceKind,
    distance_mm: f64,
    n_bins: usize,
) -> Option<Vec<(f64, f64)>> {
    assert!(distance_mm.is_finite() && distance_mm > 0.0 && n_bins >= 1);
    match src {
        SourceKind::XrayTube(s) => Some(s.spectral_flux_density(distance_mm, n_bins)),
        SourceKind::Betatron(s) => Some(s.spectral_flux_density(distance_mm, n_bins)),
        _ => None,
    }
}

/// `huv.simulate_liga(<spectrum>, resist_thickness_um=100.0, grid_size=32, pixel_nm=400.0,
/// nz=8, warn=False)` as python/highuvlith/api.py:449-581 and the binding
/// (py_volumetric.rs:1085-1174, py_xray.rs:205-240) run it, every other argument at its Python
/// default (api.py:449-476): cd 5000 nm, pitch 10000 nm, Fresnel diffraction, 100 µm gap, 100
/// energy bins, no photoelectron blur, no filters, 20 µm Au absorber, 2 µm Ti membrane, 3 kJ/cm^3
/// bottom target, 20 kJ/cm^3 damage ceiling, strict_sampling False. Returns the depth exposure
/// the result's `dose_ratio` and `exposure_time_s` read (py_volumetric.rs:883-909); the
/// volumetric dose and the developed depth are computed too, as the binding does, so an error
/// there fails the test as it would raise in Python.
fn simulate_liga(spectrum: XraySpectrum) -> LigaExposure {
    let (resist_thickness_um, grid_size, pixel_nm, nz) = (100.0, 32, 400.0, 8);
    let grid = GridConfig::new(grid_size, pixel_nm).unwrap();
    let mask = Mask::line_space(5000.0, 10000.0).unwrap();
    // build_liga_config (py_xray.rs:205-240).
    let mut config = DeepXrayConfig::pmma_default(spectrum);
    config.resist_thickness_um = resist_thickness_um;
    config.proximity_gap_um = 100.0;
    // The binding stores `energy_bins.max(1)` (py_xray.rs:213): 100 here.
    config.energy_bins = 100;
    config.photoelectron_blur = false;
    config.absorber = BeamFilter::new(Compound::from_spec("Au").unwrap(), 20.0);
    config.membrane = BeamFilter::new(Compound::from_spec("Ti").unwrap(), 2.0);
    config.target_bottom_dose_kj_cm3 = 3.0;
    config.damage_dose_kj_cm3 = 20.0;
    config.proximity_model = ProximityModel::Fresnel;
    // py_volumetric.rs:1142-1164: the sampling report (strict_sampling False, warn False: it
    // raises nothing), the depth exposure, the volume and the developed depth.
    let _sampling = deep_xray::fresnel_sampling(&config, &grid);
    let exposure = deep_xray::expose_depth(&config);
    let volume = deep_xray::expose_volumetric(&config, &mask, &grid, nz).unwrap();
    let _developed = deep_xray::develop_depth(&volume, config.target_bottom_dose_kj_cm3);
    exposure
}

/// The settings `SimulationEngine(..., max_kernels=8)` builds: `imaging_settings` with
/// `max_kernels` given, no `max_truncation_error`, and the binding's defaults
/// `defocus_model="exact"`, `kernel_energy_fraction=1.0`, `source_points_per_axis=None`,
/// `vector=None`, `normalization="clear_field"`, `kernel_cache_capacity=32`
/// (py_simulation.rs:145-178 and 52-99).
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

/// `engine.compute_aerial_image(focus_nm).image_contrast()`: the engine's image
/// (py_simulation.rs:202-215) and `metrics::image_extremes` of it at the engine's intensity
/// cutoff (py_results.rs:61-82, 177-179).
fn aerial_contrast(engine: &AerialImageEngine, mask: &Mask, focus_nm: f64) -> f64 {
    let image = engine.compute(mask, focus_nm);
    metrics::image_extremes(&image, engine.intensity_cutoff_per_nm()).contrast
}

#[test]
fn xray_tube_voltage_hardens_spectrum() {
    // Python: tests/python/test_sources_new.py::TestXrayTube::test_voltage_hardens_spectrum
    let soft = xray_tube("W", Some(30.0), None, 250.0).unwrap();
    let hard = xray_tube("W", Some(90.0), None, 250.0).unwrap();
    assert!(
        hard.wavelength_nm() < soft.wavelength_nm(),
        "90 kV {} nm vs 30 kV {} nm",
        hard.wavelength_nm(),
        soft.wavelength_nm()
    );
}

#[test]
fn xray_tube_bad_inputs_rejected() {
    // Python: tests/python/test_sources_new.py::TestXrayTube::test_bad_inputs_rejected
    // Python asserts a ValueError for each; the binding raises it for any core error and for an
    // anode `XrayAnode::from_name` does not know. Here each is the rejection itself.
    assert!(XrayAnode::from_name("Xx").is_none());
    assert!(xray_tube("Xx", None, None, 250.0).is_err());
    assert!(xray_tube("W", Some(2.0), None, 250.0).is_err());
    assert!(xray_tube("W", None, Some(0.0), 250.0).is_err());
    assert!(xray_tube("W", None, None, -1.0).is_err());
    // Not ported: `xray_tube().spectral_flux_density(0.0)` raising. The refusal is the binding's
    // own check (py_config.rs:1244-1249); core's `XrayTubeSource::spectral_flux_density`
    // returns an empty table for a non-positive distance (xray_tube.rs:537-539).
}

#[test]
fn xray_tube_absolute_flux_feeds_liga_manually() {
    // Python: tests/python/test_sources_new.py::TestXrayTube::test_absolute_flux_feeds_liga_manually
    let tube = xray_tube("W", Some(60.0), Some(30.0), 250.0).unwrap();
    let flux = spectral_flux_density(&tube, 100.0, 59).unwrap();
    // simulate_liga(flux_density=flux): XraySpectrum::from_flux_density (py_xray.rs:79-84).
    let absolute = simulate_liga(XraySpectrum::from_flux_density(&flux).unwrap());
    let t = absolute
        .exposure_time_estimate
        .expect("an absolute spectrum has an exposure time");
    assert!(t > 0.0, "exposure time {t}");
    // simulate_liga(spectrum_table=tube.xray_spectrum(n_bins=59)): a non-empty table becomes
    // XraySpectrum::Tabulated (py_xray.rs:85-96).
    let table = xray_spectrum(&tube, 59).unwrap();
    assert!(!table.is_empty());
    let relative = simulate_liga(XraySpectrum::Tabulated {
        energies_kev: table.iter().map(|(e, _)| *e).collect(),
        relative_flux: table.iter().map(|(_, w)| *w).collect(),
    });
    assert!(relative.exposure_time_estimate.is_none());
    assert_abs_diff_eq!(
        absolute.dose_ratio,
        relative.dose_ratio,
        epsilon = approx_tol(relative.dose_ratio, 1e-6)
    );
}

#[test]
fn dpp_sn_power_chain() {
    // Python: tests/python/test_sources_new.py::TestDpp::test_sn_power_chain
    let src = dpp_sn_13nm5(0.9).unwrap();
    assert_eq!(src.kind_label(), "dpp");
    assert_abs_diff_eq!(src.wavelength_nm(), 13.5, epsilon = approx_tol(13.5, 1e-6));
    let p_if = 216.0 / (2.0 * std::f64::consts::PI);
    assert_abs_diff_eq!(
        src.average_power_w().unwrap(),
        p_if,
        epsilon = approx_tol(p_if, 1e-12)
    );
    let dq = dq_dict(&src);
    assert_abs_diff_eq!(
        dq["in_band_power_2pi_w"],
        360.0,
        epsilon = approx_tol(360.0, 1e-6)
    );
    assert_abs_diff_eq!(
        dq["in_band_pulse_energy_2pi_mj"],
        180.0,
        epsilon = approx_tol(180.0, 1e-6)
    );
    assert_abs_diff_eq!(
        dq["etendue_usable_fraction"],
        1.0,
        epsilon = approx_tol(1.0, 1e-6)
    );
    let gap = 250.0 * 2.0 * std::f64::consts::PI / 216.0;
    assert_abs_diff_eq!(dq["hvm_power_gap"], gap, epsilon = approx_tol(gap, 1e-12));
}

#[test]
fn dpp_bad_sigma_rejected() {
    // Python: tests/python/test_sources_new.py::TestDpp::test_bad_sigma_rejected
    // Python asserts a ValueError; the binding raises it for the core error asserted here.
    assert!(dpp_sn_13nm5(0.0).is_err());
}

#[test]
fn sxrl_fixed_lasing_lines() {
    // Python: tests/python/test_sources_new.py::TestSxrl::test_fixed_lasing_lines
    let cases = [
        (SourceKind::Sxrl(SxrlSource::ar_46nm9().unwrap()), 46.9),
        (SourceKind::Sxrl(SxrlSource::ag_13nm9().unwrap()), 13.9),
        (sxrl("cd_13nm2", None, None, None).unwrap(), 13.2),
        (sxrl("mo_18nm9", None, None, None).unwrap(), 18.9),
    ];
    for (src, wavelength) in cases {
        assert_abs_diff_eq!(
            src.wavelength_nm(),
            wavelength,
            epsilon = approx_tol(wavelength, 1e-6)
        );
    }
}

#[test]
fn sxrl_overrides_and_errors() {
    // Python: tests/python/test_sources_new.py::TestSxrl::test_overrides_and_errors
    let src = sxrl("ag_13nm9", Some(5.0), Some(100.0), None).unwrap();
    assert_abs_diff_eq!(
        src.average_power_w().unwrap(),
        5e-4,
        epsilon = approx_tol(5e-4, 1e-6)
    );
    // Python asserts a ValueError for each: the binding raises it for an unknown scheme
    // (`SxrlScheme::from_name` gives None) and for the core error of `validate()`.
    assert!(SxrlScheme::from_name("krypton").is_none());
    assert!(sxrl("krypton", None, None, None).is_err());
    // `scheme` keeps its Python default "ag_13nm9" (py_config.rs:858).
    assert!(sxrl("ag_13nm9", None, None, Some(0.5)).is_err());
}

#[test]
fn betatron_spectrum_and_flux() {
    // Python: tests/python/test_sources_new.py::TestBetatron::test_spectrum_and_flux
    let src = betatron();
    let spectrum = xray_spectrum(&src, 32).unwrap();
    let sum: f64 = spectrum.iter().map(|(_, w)| w).sum();
    assert_abs_diff_eq!(sum, 1.0, epsilon = 1e-12);
    let flux = spectral_flux_density(&src, 1000.0, 16).unwrap();
    assert_eq!(flux.len(), 16);
    assert!(flux.iter().all(|(_, v)| *v > 0.0), "{flux:?}");
}

#[test]
fn derived_quantities_are_finite() {
    // Python: tests/python/test_sources_new.py::test_derived_quantities_are_finite
    // Parametrized over five factories; one loop here, same cases in the same order.
    let factories: [(&str, Factory); 5] = [
        ("xray_tube()", || xray_tube("W", None, None, 250.0).unwrap()),
        ("dpp_sn_13nm5()", || dpp_sn_13nm5(0.9).unwrap()),
        ("sxrl_ar_46nm9()", || {
            SourceKind::Sxrl(SxrlSource::ar_46nm9().unwrap())
        }),
        ("betatron()", betatron),
        ("smith_purcell()", smith_purcell),
    ];
    for (label, factory) in factories {
        let src = factory();
        let dq = src.derived_quantities();
        assert!(dq.len() >= 7, "{label}: {} derived quantities", dq.len());
        // `isinstance(unit, str) and isinstance(note, str)` holds by the type: DerivedQuantity's
        // unit and note are Strings.
        for q in &dq {
            assert!(q.value.is_finite(), "{label}: {} = {}", q.name, q.value);
        }
        // `xray_spectrum()` with the binding's default n_bins = 200 (py_config.rs:1214).
        if let Some(weights) = xray_spectrum(&src, 200) {
            let sum: f64 = weights.iter().map(|(_, w)| w).sum();
            assert_abs_diff_eq!(sum, 1.0, epsilon = 1e-12);
        }
    }
}

#[test]
fn euv_families_drive_imaging() {
    // Python: tests/python/test_sources_new.py::test_euv_families_drive_imaging
    // Parametrized over four factories; one loop here, same cases in the same order.
    let factories: [Factory; 4] = [
        || dpp_sn_13nm5(0.9).unwrap(),
        || SourceKind::Sxrl(SxrlSource::ag_13nm9().unwrap()),
        || SourceKind::Sxrl(SxrlSource::ar_46nm9().unwrap()),
        smith_purcell,
    ];
    // OpticsConfig.schwarzschild(numerical_aperture=0.33) with the binding's defaults
    // obscuration_ratio 0.25, reduction 4, mirror_reflectivity 0.67, flare 0.03
    // (py_config.rs:1623-1660).
    let optics = SchwarzschildObjective {
        numerical_aperture: 0.33,
        obscuration_ratio: 0.25,
        reduction_ratio: 4.0,
        mirror_reflectivity: 0.67,
        flare: 0.03,
        paraxial_defocus: false,
        multilayer: None,
    };
    for factory in factories {
        let source = factory();
        let cd = f64::max(20.0, 2.0 * source.wavelength_nm());
        // MaskConfig.line_space(cd, 3 cd): orientation "vertical", offset 0 (py_config.rs:2186-2192).
        let mask = Mask::line_space_with(cd, 3.0 * cd, LineOrientation::Vertical, 0.0).unwrap();
        let grid = mask
            .commensurate_grid(64, f64::max(1.0, cd / 16.0))
            .unwrap();
        let engine =
            AerialImageEngine::with_settings(&source, &optics, grid, engine_settings(8)).unwrap();
        let contrast = aerial_contrast(&engine, &mask, 0.0);
        assert!(
            contrast > 0.0 && contrast <= 1.0,
            "{}: contrast {contrast}",
            source.kind_label()
        );
    }
}

/// `SourceConfig.betatron(plasma_density_cm3=n)` with the other Python defaults 200 MeV, 1 µm
/// amplitude, 3 mm, 50 pC, 10 Hz (py_config.rs:898-922): `BetatronSource::new`.
fn betatron_at_density(plasma_density_cm3: f64) -> SourceKind {
    SourceKind::Betatron(
        BetatronSource::new(200.0, plasma_density_cm3, 1.0, 3.0, 50.0, 10.0).unwrap(),
    )
}

#[test]
fn betatron_critical_energy_scales_with_density() {
    // Python: tests/python/test_sources_new.py::TestBetatron::test_critical_energy_scales_with_density
    let low = dq_dict(&betatron_at_density(1e19));
    let high = dq_dict(&betatron_at_density(2e19));
    let ratio = high["critical_energy_kev"] / low["critical_energy_kev"];
    assert_abs_diff_eq!(ratio, 2.0, epsilon = approx_tol(2.0, 1e-6));
}

#[test]
fn betatron_derived_physics() {
    // Python: tests/python/test_sources_new.py::TestBetatron::test_derived_physics
    let src = betatron();
    assert_eq!(src.kind_label(), "betatron");
    // The binding's `electron_energy_mev` is the betatron's own field (py_config.rs:996-1009).
    let SourceKind::Betatron(inner) = &src else {
        panic!("betatron() is not a betatron source");
    };
    assert_abs_diff_eq!(
        inner.electron_energy_mev,
        200.0,
        epsilon = approx_tol(200.0, 1e-6)
    );
    let dq = dq_dict(&src);
    assert_abs_diff_eq!(
        dq["betatron_strength_k"],
        8.3352,
        epsilon = approx_tol(8.3352, 1e-4)
    );
    assert_abs_diff_eq!(
        dq["critical_energy_kev"],
        8.06911,
        epsilon = approx_tol(8.06911, 1e-5)
    );
    assert_abs_diff_eq!(
        dq["photons_per_shot"],
        8.72986e8,
        epsilon = approx_tol(8.72986e8, 1e-5)
    );
    assert_abs_diff_eq!(
        src.wavelength_nm(),
        0.499002,
        epsilon = approx_tol(0.499002, 1e-5)
    );
    assert_abs_diff_eq!(
        src.average_power_w().unwrap(),
        3.47521e-6,
        epsilon = approx_tol(3.47521e-6, 1e-5)
    );
}

#[test]
fn dpp_xe_etendue_limited() {
    // Python: tests/python/test_sources_new.py::TestDpp::test_xe_etendue_limited
    // `SourceConfig.dpp_xe_13nm5()` at its Python default sigma 0.9 (py_config.rs:810-818).
    let src = SourceKind::Dpp(DppSource::xe_13nm5(0.9).unwrap());
    let dq = dq_dict(&src);
    assert_abs_diff_eq!(
        dq["source_etendue_mm2_sr"],
        4.5,
        epsilon = approx_tol(4.5, 1e-6)
    );
    let fraction = 3.3 / 4.5;
    assert_abs_diff_eq!(
        dq["etendue_usable_fraction"],
        fraction,
        epsilon = approx_tol(fraction, 1e-6)
    );
    // The binding's `shot_to_shot_rms` is the trait's (py_config.rs:1045-1047).
    assert_abs_diff_eq!(
        src.shot_to_shot_rms(),
        0.05,
        epsilon = approx_tol(0.05, 1e-6)
    );
}

/// The arguments of `SourceConfig.smith_purcell(...)`, defaulting to the Python defaults
/// (py_config.rs:927): target 13.5 nm, 30 keV, order 1, 90°, no grating period, 100 periods,
/// 10 nA, coupling 1e-3, impact height 0.
#[derive(Clone, Copy)]
struct SmithPurcellArgs {
    target_wavelength_nm: f64,
    electron_energy_kev: f64,
    diffraction_order: usize,
    observation_angle_deg: f64,
    grating_period_nm: Option<f64>,
    num_periods: usize,
    beam_current_na: f64,
    coupling_efficiency: f64,
    impact_height_nm: f64,
}

impl Default for SmithPurcellArgs {
    fn default() -> Self {
        Self {
            target_wavelength_nm: 13.5,
            electron_energy_kev: 30.0,
            diffraction_order: 1,
            observation_angle_deg: 90.0,
            grating_period_nm: None,
            num_periods: 100,
            beam_current_na: 10.0,
            coupling_efficiency: 1e-3,
            impact_height_nm: 0.0,
        }
    }
}

/// `SourceConfig.smith_purcell(...)` as the binding builds it (py_config.rs:927-965):
/// `SmithPurcellSource::new` with a grating period, else `for_wavelength` for the target; then
/// the periods, current, coupling and impact height set on the source, and `validate()`.
fn smith_purcell_from(a: SmithPurcellArgs) -> Result<SourceKind, LithographyError> {
    let mut inner = match a.grating_period_nm {
        Some(period) => SmithPurcellSource::new(
            a.electron_energy_kev,
            period,
            a.diffraction_order,
            a.observation_angle_deg,
        ),
        None => SmithPurcellSource::for_wavelength(
            a.target_wavelength_nm,
            a.electron_energy_kev,
            a.diffraction_order,
            a.observation_angle_deg,
        ),
    }?;
    inner.num_periods = a.num_periods;
    inner.beam_current_na = a.beam_current_na;
    inner.coupling_efficiency = a.coupling_efficiency;
    inner.impact_height_nm = a.impact_height_nm;
    inner.validate()?;
    Ok(SourceKind::SmithPurcell(inner))
}

#[test]
fn smith_purcell_bad_inputs_rejected() {
    // Python: tests/python/test_sources_new.py::TestSmithPurcell::test_bad_inputs_rejected
    // Python asserts a ValueError for each; the binding raises it for the core error asserted
    // here. With no grating period each goes through `for_wavelength` (py_config.rs:940-954).
    for args in [
        SmithPurcellArgs {
            diffraction_order: 0,
            ..SmithPurcellArgs::default()
        },
        SmithPurcellArgs {
            observation_angle_deg: 180.0,
            ..SmithPurcellArgs::default()
        },
        SmithPurcellArgs {
            coupling_efficiency: 2.0,
            ..SmithPurcellArgs::default()
        },
    ] {
        assert!(
            smith_purcell_from(args).is_err(),
            "order {}, angle {}, coupling {} accepted",
            args.diffraction_order,
            args.observation_angle_deg,
            args.coupling_efficiency
        );
    }
}

#[test]
fn smith_purcell_default_targets_13nm5() {
    // Python: tests/python/test_sources_new.py::TestSmithPurcell::test_default_targets_13nm5
    let src = smith_purcell_from(SmithPurcellArgs::default()).unwrap();
    assert_eq!(src.kind_label(), "smith_purcell");
    assert_abs_diff_eq!(src.wavelength_nm(), 13.5, epsilon = approx_tol(13.5, 1e-6));
    // The binding's `electron_energy_mev` is the source's `electron_energy_kev * 1e-3`
    // (py_config.rs:1006).
    let SourceKind::SmithPurcell(inner) = &src else {
        panic!("smith_purcell() is not a Smith-Purcell source");
    };
    assert_abs_diff_eq!(
        inner.electron_energy_kev * 1e-3,
        0.03,
        epsilon = approx_tol(0.03, 1e-6)
    );
    let dq = dq_dict(&src);
    assert_abs_diff_eq!(
        dq["interaction_height_nm"],
        0.373484,
        epsilon = approx_tol(0.373484, 1e-5)
    );
    assert_abs_diff_eq!(
        src.average_power_w().unwrap(),
        6.7019e-10,
        epsilon = approx_tol(6.7019e-10, 1e-4)
    );
    assert_abs_diff_eq!(
        dq["ideal_coupling_power_w"],
        6.7019e-7,
        epsilon = approx_tol(6.7019e-7, 1e-4)
    );
    let gap = dq["hvm_power_gap"];
    assert!(gap > 1e11, "HVM power gap {gap}");
    assert_abs_diff_eq!(
        dq["photon_rate_per_na"],
        4.5546492e6,
        epsilon = approx_tol(4.5546492e6, 1e-7)
    );
}

#[test]
fn sxrl_ar_capillary_preset() {
    // Python: tests/python/test_sources_new.py::TestSxrl::test_ar_capillary_preset
    // `SourceConfig.sxrl_ar_46nm9()` is `SxrlSource::ar_46nm9()` (py_config.rs:836-842).
    let src = SourceKind::Sxrl(SxrlSource::ar_46nm9().unwrap());
    assert_eq!(src.kind_label(), "sxrl");
    assert_abs_diff_eq!(
        src.average_power_w().unwrap(),
        1.56e-4,
        epsilon = approx_tol(1.56e-4, 1e-6)
    );
    // The binding's `pulse_duration_fs` is the trait's seconds times 1e15 (py_config.rs:1014-1016).
    let fs = src.pulse_duration_s().unwrap() * 1e15;
    assert_abs_diff_eq!(fs, 1.2e6, epsilon = approx_tol(1.2e6, 1e-6));
    // The binding's `transverse_coherence_fraction` is the trait's value when positive, else None
    // (py_config.rs:1027-1034); `pytest.approx(0.3)` fails on None.
    let coherence = src.transverse_coherence();
    assert!(coherence > 0.0, "coherence {coherence} would read as None");
    assert_abs_diff_eq!(coherence, 0.3, epsilon = approx_tol(0.3, 1e-6));
    assert_abs_diff_eq!(src.bandwidth_pm(), 4.69, epsilon = approx_tol(4.69, 1e-6));
    let dq = dq_dict(&src);
    assert_abs_diff_eq!(
        dq["coherence_length_um"],
        469.0,
        epsilon = approx_tol(469.0, 1e-6)
    );
    let half_pitch = 46.9 / 4.0;
    assert_abs_diff_eq!(
        dq["interference_min_half_pitch_nm"],
        half_pitch,
        epsilon = approx_tol(half_pitch, 1e-6)
    );
    assert_abs_diff_eq!(
        dq["photons_per_pulse"],
        3.0693010e12,
        epsilon = approx_tol(3.0693010e12, 1e-7)
    );
    // `{name: note for ...}`: a name that repeats keeps its last note, as the dict does.
    let notes: HashMap<String, String> = src
        .derived_quantities()
        .into_iter()
        .map(|q| (q.name, q.note))
        .collect();
    assert!(
        notes["average_power_w"].contains("Heinbuch"),
        "{}",
        notes["average_power_w"]
    );
}

#[test]
fn xray_tube_w_preset_physics() {
    // Python: tests/python/test_sources_new.py::TestXrayTube::test_w_preset_physics
    let src = xray_tube("W", None, None, 250.0).unwrap();
    assert_eq!(src.kind_label(), "xray_tube");
    assert_abs_diff_eq!(
        src.wavelength_nm(),
        0.1525608,
        epsilon = approx_tol(0.1525608, 1e-6)
    );
    assert_abs_diff_eq!(
        src.average_power_w().unwrap(),
        8.8599205,
        epsilon = approx_tol(8.8599205, 1e-6)
    );
    let dq = dq_dict(&src);
    assert_abs_diff_eq!(
        dq["bremsstrahlung_efficiency"],
        4.884e-3,
        epsilon = approx_tol(4.884e-3, 1e-12)
    );
    let lambda_min = 1.23984193 / 60.0;
    assert_abs_diff_eq!(
        dq["duane_hunt_min_wavelength_nm"],
        lambda_min,
        epsilon = approx_tol(lambda_min, 1e-6)
    );
    // `transverse_coherence_fraction is None`: the binding gives None when the trait's coherence
    // is not positive (py_config.rs:1027-1034). It gives None for a NaN too, which `<= 0.0` here
    // refuses: the one way this check is stricter than Python's.
    let coherence = src.transverse_coherence();
    assert!(
        coherence <= 0.0,
        "coherence {coherence} would not read as None"
    );
    // `rep_rate_hz == 0.0`: the binding's value is the trait's, 0 when None (py_config.rs:1020-1022).
    assert_eq!(LithographySource::rep_rate_hz(&src).unwrap_or(0.0), 0.0);
}

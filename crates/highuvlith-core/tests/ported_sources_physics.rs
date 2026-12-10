//! Ported from the Python package's tests/python/test_sources_physics.py: the tests whose Rust
//! counterpart was weaker or checked something else.
//!
//! Each test makes the core calls the Python binding (crates/highuvlith-py) makes for the Python
//! test, with the binding's defaults spelled out and cited, and asserts what the Python test
//! asserts. `pytest.approx(x, rel=r)` passes when `|actual - x| <= max(r * |x|, 1e-12)` (r
//! defaults to 1e-6; `abs=a` alone makes the bound `a`): [`approx_tol`] gives that bound and
//! `assert_abs_diff_eq!` holds it.

use approx::assert_abs_diff_eq;

use highuvlith_core::aerial::{
    AerialImageEngine, DefocusModel, ImageNormalization, ImagingModel, ImagingSettings,
};
use highuvlith_core::error::LithographyError;
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::metrics;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::{
    EntangledPhotonSource, HhgGas, HhgSource, IcsSource, LithographySource, LpaFelSource,
    LppSource, SourceKind, SsmbSource, SynchrotronSource, VuvSource, XfelSource,
};
use highuvlith_core::source_models::ics::IcsCollision;
use highuvlith_core::source_models::lpp::LppDriveLaser;
use highuvlith_core::source_models::physics::{self, ElectronBeamParams, UndulatorParams};
use highuvlith_core::source_models::ssmb::SsmbRadiator;
use highuvlith_core::source_models::synchrotron::StorageRingBeam;
use highuvlith_core::source_models::throughput::{self, ThroughputParams, ThroughputResult};
use highuvlith_core::types::GridConfig;

/// The Python test's `HC_EV_NM`.
const HC_EV_NM: f64 = 1239.84193;

/// A source factory, as the parametrized Python tests list them.
type Factory = fn() -> SourceKind;

/// `pytest.approx`'s bound for an expected value and a relative tolerance:
/// `max(rel * |expected|, 1e-12)`.
fn approx_tol(expected: f64, rel: f64) -> f64 {
    (rel * expected.abs()).max(1e-12)
}

/// The Python test's `dq(src, name)`: `derived_quantity(name)` (the first quantity of that
/// name, py_config.rs:1062-1064), asserted to be reported.
fn dq(src: &SourceKind, name: &str) -> f64 {
    src.derived_quantity(name)
        .unwrap_or_else(|| panic!("{} does not report {name}", src.kind_label()))
}

/// `SourceConfig.lpp_sn_13nm5()` with its Python defaults sigma 0.9 and drive_laser "co2"
/// (py_config.rs:313-329).
fn lpp_sn_13nm5() -> SourceKind {
    SourceKind::Lpp(LppSource::sn_with_drive_laser(0.9, LppDriveLaser::Co2).unwrap())
}

/// `SourceConfig.entangled_noon(pair_rate_hz=...)` with the Python defaults wavelength 157.63
/// nm, n 2, fidelity 1.0 (py_config.rs:751-769): `noon`, then the pair rate set. The binding's
/// own refusal of a negative or non-finite rate (py_config.rs:760-764) is not core's: core has
/// no check of `pair_rate_hz`.
fn entangled_noon(pair_rate_hz: f64) -> SourceKind {
    let mut inner = EntangledPhotonSource::noon(157.63, 2, 1.0).unwrap();
    inner.pair_rate_hz = pair_rate_hz;
    SourceKind::Entangled(inner)
}

/// `SourceConfig.synchrotron_undulator(ring_current_ma=...)` with the Python defaults 0.538 GeV,
/// 20 mm, K 1, 100 periods, harmonic 1, no emittances (py_config.rs:370-421): `undulator`, then
/// the ring current set; with no emittance no ring beam is attached.
fn synchrotron_undulator(ring_current_ma: f64) -> SourceKind {
    let mut inner = SynchrotronSource::undulator(0.538, 20.0, 1.0, 100, 1).unwrap();
    inner.ring_current_ma = ring_current_ma;
    SourceKind::Synchrotron(inner)
}

/// `SourceConfig.hhg()` with every Python default (py_config.rs:452-530): 800 nm driver, neon,
/// 4e14 W/cm^2, harmonic 59, 15 pm monochromator, no comb; `driver_average_power_w` None leaves
/// the constructor's value, and the binding sets `conversion_efficiency` and `comb_passband_nm`
/// to None.
fn hhg_default() -> SourceKind {
    let mut inner = HhgSource::new(800.0, HhgGas::Neon, 4e14, 59, 15.0).unwrap();
    inner.conversion_efficiency = None;
    inner.comb_passband_nm = None;
    SourceKind::Hhg(inner)
}

/// `SourceConfig.ics(bunch_charge_pc=..., laser_pulse_energy_mj=..., rep_rate_hz=...)` as the
/// binding builds it (py_config.rs:597-664), with the Python defaults target 13.5 nm, laser
/// 1030 nm, a0 0.1, no spots and no collection angle: `for_wavelength`, the rep rate set when
/// given; when a collision field is given, the missing ones from
/// `IcsCollision::high_average_power_design()`, the collection half-angle of the 2 % band, then
/// `with_collision`.
fn ics(
    bunch_charge_pc: Option<f64>,
    laser_pulse_energy_mj: Option<f64>,
    rep_rate_hz: Option<f64>,
) -> Result<SourceKind, LithographyError> {
    let mut inner = IcsSource::for_wavelength(13.5, 1030.0, 0.1)?;
    if let Some(rr) = rep_rate_hz {
        inner.rep_rate_hz = rr;
    }
    if bunch_charge_pc.is_some() || laser_pulse_energy_mj.is_some() {
        let d = IcsCollision::high_average_power_design();
        let collision = IcsCollision {
            bunch_charge_pc: bunch_charge_pc.unwrap_or(d.bunch_charge_pc),
            laser_pulse_energy_mj: laser_pulse_energy_mj.unwrap_or(d.laser_pulse_energy_mj),
            electron_spot_um: d.electron_spot_um,
            laser_spot_um: d.laser_spot_um,
        };
        inner.collection_half_angle_mrad =
            physics::ics_half_angle_for_bandwidth(inner.gamma(), inner.laser_a0, 0.02) * 1e3;
        inner = inner.with_collision(collision)?;
    }
    Ok(SourceKind::Ics(inner))
}

/// `SourceConfig.lpa_fel(wavelength_nm, ...)` as the binding builds it (py_config.rs:191-305),
/// with the Python defaults sigma 0.7, 500 MeV, 10 fs, 1 kHz, no pulse energy, 200 periods, and
/// no emittance or beta (beam defaults 1000 A, 0.5 µm, 0.01, 1 m fill the missing beam fields).
/// `undulator` is `(undulator_period_mm, undulator_k)`; only the binding's branches with both
/// or neither are core paths: a period without K, and beam parameters without an undulator,
/// are refused by the binding itself (py_config.rs:286-300).
fn lpa_fel(
    wavelength_nm: f64,
    bandwidth_pm: Option<f64>,
    undulator: Option<(f64, f64)>,
    peak_current_a: Option<f64>,
    energy_spread_rel: Option<f64>,
) -> Result<SourceKind, LithographyError> {
    let mut inner = LpaFelSource::new(wavelength_nm, 0.7)?;
    inner.electron_energy_mev = 500.0;
    if let Some(bw) = bandwidth_pm {
        inner.bandwidth_pm = bw;
        inner.bandwidth_override_pm = Some(bw);
    }
    inner.pulse_duration_fs = 10.0;
    inner.rep_rate_hz = 1000.0;
    let any_beam = peak_current_a.is_some() || energy_spread_rel.is_some();
    match undulator {
        Some((period_mm, k)) => {
            let und = UndulatorParams {
                period_mm,
                k,
                num_periods: 200,
            };
            let beam = any_beam.then(|| ElectronBeamParams {
                peak_current_a: peak_current_a.unwrap_or(1000.0),
                norm_emittance_um: 0.5,
                energy_spread_rel: energy_spread_rel.unwrap_or(0.01),
                beta_m: 1.0,
            });
            inner = inner.with_machine(und, beam)?;
        }
        None => assert!(
            !any_beam,
            "beam parameters without an undulator are the binding's own refusal"
        ),
    }
    Ok(SourceKind::LpaFel(inner))
}

/// `src.wafer_throughput(dose_mj_cm2=..., max_scan_speed_mm_s=...)` with the binding's preset
/// "euv" (py_config.rs:1078-1175): `ThroughputParams::euv_hvm_like(dose)` and its mirror train,
/// every field the preset's unless given, then `throughput::wafer_throughput`. The binding's
/// own refusal of a dose that is not positive (py_config.rs:1116-1120) is not core's.
fn wafer_throughput(
    src: &SourceKind,
    dose_mj_cm2: f64,
    max_scan_speed_mm_s: Option<f64>,
) -> Option<ThroughputResult> {
    let base = ThroughputParams::euv_hvm_like(dose_mj_cm2);
    let params = ThroughputParams {
        optics_transmission: base.optics_transmission,
        mask_efficiency: base.mask_efficiency,
        dose_mj_cm2,
        wafer_diameter_mm: base.wafer_diameter_mm,
        field_width_mm: base.field_width_mm,
        field_height_mm: base.field_height_mm,
        slit_height_mm: base.slit_height_mm,
        fields_per_wafer: base.fields_per_wafer,
        max_scan_speed_mm_s: max_scan_speed_mm_s.or(base.max_scan_speed_mm_s),
        field_overhead_s: base.field_overhead_s,
        wafer_overhead_s: base.wafer_overhead_s,
    };
    // The binding's range check of the two efficiencies (py_config.rs:1163-1172).
    assert!((0.0..=1.0).contains(&params.optics_transmission));
    assert!((0.0..=1.0).contains(&params.mask_efficiency));
    throughput::wafer_throughput(src, &params)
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

#[test]
fn every_family_reports_derived_physics() {
    // Python: tests/python/test_sources_physics.py::test_every_family_reports_derived_physics
    // Parametrized over the 18 presets of ALL_PRESETS; one loop here, same cases in the same
    // order. The VUV presets take the Python default sigma 0.7 (py_config.rs:86-158), the LPA-FEL
    // preset 0.7 (py_config.rs:166), the LPP presets 0.9 (py_config.rs:313, 355).
    let presets: [(&str, Factory); 18] = [
        ("f2_laser", || {
            SourceKind::Vuv(VuvSource::f2_laser(0.7).unwrap())
        }),
        ("ar2_laser", || {
            SourceKind::Vuv(VuvSource::ar2_laser(0.7).unwrap())
        }),
        ("arf_laser", || {
            SourceKind::Vuv(VuvSource::arf_laser(0.7).unwrap())
        }),
        ("krf_laser", || {
            SourceKind::Vuv(VuvSource::krf_laser(0.7).unwrap())
        }),
        ("hg_i_line", || {
            SourceKind::Vuv(VuvSource::hg_i_line(0.7).unwrap())
        }),
        ("hg_h_line", || {
            SourceKind::Vuv(VuvSource::hg_h_line(0.7).unwrap())
        }),
        ("hg_g_line", || {
            SourceKind::Vuv(VuvSource::hg_g_line(0.7).unwrap())
        }),
        ("lpa_fel_bella_25nm", || {
            SourceKind::LpaFel(LpaFelSource::bella_target_25nm(0.7).unwrap())
        }),
        ("lpp_sn_13nm5", lpp_sn_13nm5),
        ("lpp_gd_6nm7", || {
            SourceKind::Lpp(LppSource::gd_6nm7(0.9).unwrap())
        }),
        ("synchrotron_compact_euv", || {
            SourceKind::Synchrotron(SynchrotronSource::compact_euv_undulator().unwrap())
        }),
        ("synchrotron_liga_bending_magnet", || {
            SourceKind::Synchrotron(SynchrotronSource::liga_bending_magnet())
        }),
        ("hhg_ne_13nm5", || {
            SourceKind::Hhg(HhgSource::ne_800nm_13nm5().unwrap())
        }),
        ("xfel_flash_13nm5", || {
            SourceKind::Xfel(XfelSource::flash_13nm5())
        }),
        ("xfel_erl_13nm5", || {
            SourceKind::Xfel(XfelSource::erl_13nm5())
        }),
        ("ics_compact_euv_13nm5", || {
            SourceKind::Ics(IcsSource::compact_euv_13nm5().unwrap())
        }),
        ("ssmb_euv_13nm5", || {
            SourceKind::Ssmb(SsmbSource::euv_1kw_13nm5().unwrap())
        }),
        ("entangled_noon", || entangled_noon(1e6)),
    ];
    for (label, factory) in presets {
        let src = factory();
        let quantities = src.derived_quantities();
        assert!(
            quantities.len() >= 3,
            "{label}: {} quantities",
            quantities.len()
        );
        for q in &quantities {
            assert!(
                !q.name.is_empty() && !q.unit.is_empty() && !q.note.is_empty(),
                "{label}: {q:?}"
            );
            assert!(!q.value.is_nan(), "{}.{} is NaN", src.kind_label(), q.name);
        }
        if let Some(energy) = src.derived_quantity("photon_energy") {
            let expected = HC_EV_NM / src.wavelength_nm();
            assert_abs_diff_eq!(energy, expected, epsilon = approx_tol(expected, 1e-9));
        }
        assert!(
            src.derived_quantity("no_such_quantity").is_none(),
            "{label}"
        );
    }
}

#[test]
fn heritage_wavelengths_and_photon_energy() {
    // Python: tests/python/test_sources_physics.py::TestHeritage::test_wavelengths_and_photon_energy
    // Parametrized over five (factory, wavelength, energy) cases; one loop here, same cases in
    // the same order, each factory at its Python default sigma 0.7 (py_config.rs:110-158).
    let cases: [(Factory, f64, f64); 5] = [
        (
            || SourceKind::Vuv(VuvSource::arf_laser(0.7).unwrap()),
            193.368,
            6.411826,
        ),
        (
            || SourceKind::Vuv(VuvSource::krf_laser(0.7).unwrap()),
            248.3,
            4.993322,
        ),
        (
            || SourceKind::Vuv(VuvSource::hg_i_line(0.7).unwrap()),
            365.0153,
            3.396685,
        ),
        (
            || SourceKind::Vuv(VuvSource::hg_h_line(0.7).unwrap()),
            404.6563,
            3.063938,
        ),
        (
            || SourceKind::Vuv(VuvSource::hg_g_line(0.7).unwrap()),
            435.8328,
            2.844765,
        ),
    ];
    for (factory, wavelength, energy_ev) in cases {
        let src = factory();
        assert_eq!(src.kind_label(), "vuv");
        assert_abs_diff_eq!(src.wavelength_nm(), wavelength, epsilon = 1e-12);
        assert_abs_diff_eq!(
            dq(&src, "photon_energy"),
            energy_ev,
            epsilon = approx_tol(energy_ev, 1e-6)
        );
        let ratio = wavelength / 13.5;
        assert_abs_diff_eq!(
            dq(&src, "photons_vs_13nm5"),
            ratio,
            epsilon = approx_tol(ratio, 1e-6)
        );
    }
}

#[test]
fn heritage_lasers_vs_lamps() {
    // Python: tests/python/test_sources_physics.py::TestHeritage::test_lasers_vs_lamps
    let arf = SourceKind::Vuv(VuvSource::arf_laser(0.7).unwrap());
    assert_abs_diff_eq!(
        arf.average_power_w().unwrap(),
        90.0,
        epsilon = approx_tol(90.0, 1e-6)
    );
    // The binding's rep_rate_hz is the trait's, 0 when None (py_config.rs:1020-1022).
    let arf_rep = LithographySource::rep_rate_hz(&arf).unwrap_or(0.0);
    assert_abs_diff_eq!(arf_rep, 6000.0, epsilon = approx_tol(6000.0, 1e-6));
    assert_abs_diff_eq!(
        dq(&arf, "e95_bandwidth"),
        0.332928,
        epsilon = approx_tol(0.332928, 1e-5)
    );
    let krf = SourceKind::Vuv(VuvSource::krf_laser(0.7).unwrap());
    assert_abs_diff_eq!(
        krf.average_power_w().unwrap(),
        40.0,
        epsilon = approx_tol(40.0, 1e-6)
    );
    let lamp = SourceKind::Vuv(VuvSource::hg_i_line(0.7).unwrap());
    assert!(lamp.average_power_w().is_none());
    assert_eq!(LithographySource::rep_rate_hz(&lamp).unwrap_or(0.0), 0.0);
    assert_eq!(lamp.spectral_samples(), 1);
    assert_eq!(dq(&lamp, "continuous_wave"), 1.0);
    assert!(lamp.derived_quantity("photons_per_pulse").is_none());
    // Python asserts a ValueError; the binding raises it for the core error asserted here.
    assert!(VuvSource::hg_g_line(0.0).is_err());
}

#[test]
fn heritage_lamp_images_like_a_monochromatic_source() {
    // Python: tests/python/test_sources_physics.py::TestHeritage::test_lamp_images_like_a_monochromatic_source
    let src = SourceKind::Vuv(VuvSource::hg_i_line(0.6).unwrap());
    // OpticsConfig(numerical_aperture=0.6): reduction 4, flare 0.02 by default, on
    // ProjectionOptics::new (py_config.rs:1585-1615).
    let optics = ProjectionOptics {
        na: 0.6,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(0.6).unwrap()
    };
    // MaskConfig.line_space(350, 700): orientation "vertical", offset 0 (py_config.rs:2186-2192).
    let mask = Mask::line_space_with(350.0, 700.0, LineOrientation::Vertical, 0.0).unwrap();
    let grid = GridConfig::new(64, 21.875).unwrap();
    let engine = AerialImageEngine::with_settings(&src, &optics, grid, engine_settings(8)).unwrap();
    let cutoff = engine.intensity_cutoff_per_nm();
    let mono = metrics::image_extremes(&engine.compute(&mask, 0.0), cutoff).contrast;
    // compute_polychromatic with the engine's own source and optics (py_simulation.rs:221-241).
    let poly = metrics::image_extremes(
        &engine.compute_polychromatic(&mask, 0.0, &src, &optics),
        cutoff,
    )
    .contrast;
    assert!(mono > 0.0 && mono <= 1.0, "mono contrast {mono}");
    assert_abs_diff_eq!(poly, mono, epsilon = approx_tol(mono, 1e-9));
}

#[test]
fn lpa_fel_factory_undulator_and_five_percent_rule() {
    // Python: tests/python/test_sources_physics.py::TestLpaFel::test_factory_undulator_and_five_percent_rule
    let ok = lpa_fel(25.0, None, Some((20.0, 1.6724)), None, Some(1e-3)).unwrap();
    let ratio = dq(&ok, "energy_spread_over_rho");
    assert!(ratio < 1.0, "spread/rho {ratio}");
    // Python asserts a ValueError; the binding raises it for the core error asserted here (the
    // 5 % resonance rule of `with_machine`).
    assert!(lpa_fel(25.0, None, Some((20.0, 1.2)), None, None).is_err());
    // Not ported: `lpa_fel(25.0, undulator_period_mm=20.0)` (a period without K) and
    // `lpa_fel(25.0, peak_current_a=1000.0)` (beam without an undulator) raising. Both are the
    // binding's own refusals (py_config.rs:286-300); core's `with_machine` takes a whole
    // `UndulatorParams` and its beam only beside one, so neither input reaches core.
}

#[test]
fn lpa_fel_bandwidth_derived_from_beam_unless_overridden() {
    // Python: tests/python/test_sources_physics.py::TestLpaFel::test_bandwidth_derived_from_beam_unless_overridden
    let src = SourceKind::LpaFel(LpaFelSource::bella_target_25nm(0.7).unwrap());
    let sase = 2.0 * dq(&src, "pierce_parameter_1d") * 25.0 * 1e3;
    assert_abs_diff_eq!(sase, 266.197, epsilon = approx_tol(266.197, 1e-4));
    assert_abs_diff_eq!(src.bandwidth_pm(), sase, epsilon = approx_tol(sase, 1e-12));
    assert_abs_diff_eq!(
        dq(&src, "bandwidth_fwhm"),
        sase,
        epsilon = approx_tol(sase, 1e-12)
    );
    // machine = dict(undulator_period_mm=20.0, undulator_k=1.6724, peak_current_a=1000.0)
    let derived = lpa_fel(25.0, None, Some((20.0, 1.6724)), Some(1000.0), None).unwrap();
    let from_rho = dq(&derived, "sase_bandwidth_from_rho");
    assert_abs_diff_eq!(
        derived.bandwidth_pm(),
        from_rho,
        epsilon = approx_tol(from_rho, 1e-6)
    );
    let pinned = lpa_fel(25.0, Some(2.5), Some((20.0, 1.6724)), Some(1000.0), None).unwrap();
    assert_abs_diff_eq!(pinned.bandwidth_pm(), 2.5, epsilon = approx_tol(2.5, 1e-6));
    let bare = lpa_fel(13.5, None, None, None, None).unwrap();
    assert_abs_diff_eq!(bare.bandwidth_pm(), 13.5, epsilon = approx_tol(13.5, 1e-6));
    // Not ported: `lpa_fel(25.0, bandwidth_pm=-1.0)` raising. The refusal is the binding's own
    // check (py_config.rs:224-230); core's `LpaFelSource` takes the field as set.
}

#[test]
fn synchrotron_absolute_flux_and_sinc2_line() {
    // Python: tests/python/test_sources_physics.py::TestSynchrotron::test_absolute_flux_and_sinc2_line
    let src = SourceKind::Synchrotron(SynchrotronSource::compact_euv_undulator().unwrap());
    assert_abs_diff_eq!(
        src.average_power_w().unwrap(),
        0.232372,
        epsilon = approx_tol(0.232372, 1e-5)
    );
    let rel_fwhm = src.bandwidth_pm() / (src.wavelength_nm() * 1e3);
    assert_abs_diff_eq!(rel_fwhm, 0.0088589, epsilon = approx_tol(0.0088589, 1e-4));
    let half = synchrotron_undulator(100.0);
    let full = synchrotron_undulator(200.0);
    let ratio = full.average_power_w().unwrap() / half.average_power_w().unwrap();
    assert_abs_diff_eq!(ratio, 2.0, epsilon = approx_tol(2.0, 1e-6));
}

#[test]
fn hhg_phase_matching_and_efficiency() {
    // Python: tests/python/test_sources_physics.py::TestHhg::test_phase_matching_and_efficiency
    let ne = SourceKind::Hhg(HhgSource::ne_800nm_13nm5().unwrap());
    assert_abs_diff_eq!(
        dq(&ne, "keldysh_parameter"),
        0.671891,
        epsilon = approx_tol(0.671891, 1e-5)
    );
    assert_abs_diff_eq!(
        dq(&ne, "critical_ionization"),
        0.008613,
        epsilon = approx_tol(0.008613, 1e-3)
    );
    let driver = dq(&ne, "driver_power_for_hvm");
    assert!(driver > 1e9, "driver power for HVM {driver}");
}

#[test]
fn hhg_default_powers_anchored_to_measured_records() {
    // Python: tests/python/test_sources_physics.py::TestHhg::test_default_powers_anchored_to_measured_records
    let ar = SourceKind::Hhg(HhgSource::ar_800nm_30nm().unwrap());
    assert_abs_diff_eq!(
        ar.average_power_w().unwrap(),
        3e-5,
        epsilon = approx_tol(3e-5, 1e-9)
    );
    let ne = SourceKind::Hhg(HhgSource::ne_800nm_13nm5().unwrap());
    let p_ne = ne.average_power_w().unwrap();
    assert!((4.3e-7..=1e-6).contains(&p_ne), "Ne preset power {p_ne}");
    let generic = hhg_default();
    let quarter = p_ne / 4.0;
    assert_abs_diff_eq!(
        generic.average_power_w().unwrap(),
        quarter,
        epsilon = approx_tol(quarter, 1e-9)
    );
    for src in [&ar, &ne, &generic] {
        let r = dq(src, "power_vs_measured_record");
        assert!(r <= 1.0, "power vs record {r}");
    }
    assert_abs_diff_eq!(
        dq(&ne, "measured_power_record"),
        1.05e-6,
        epsilon = approx_tol(1.05e-6, 1e-2)
    );
}

#[test]
fn ics_factory_collision_parameters() {
    // Python: tests/python/test_sources_physics.py::TestIcs::test_factory_collision_parameters
    let base = ics(None, None, None).unwrap();
    assert_abs_diff_eq!(
        base.average_power_w().unwrap(),
        1e-5,
        epsilon = approx_tol(1e-5, 1e-6)
    );
    let derived = ics(Some(100.0), Some(10.0), Some(1e8)).unwrap();
    assert_abs_diff_eq!(
        derived.average_power_w().unwrap(),
        7.12266e-5,
        epsilon = approx_tol(7.12266e-5, 1e-5)
    );
    // Python asserts a ValueError; the binding raises it for the core error asserted here
    // (`with_collision` refuses a charge that is not positive).
    assert!(ics(Some(-1.0), None, None).is_err());
}

#[test]
fn entangled_exposure_time_range() {
    // Python: tests/python/test_sources_physics.py::TestEntangled::test_exposure_time_range
    let src = entangled_noon(1e6);
    for (name, expected) in [
        ("exposure_time_bound", 1e16),
        ("exposure_time_bound_tight", 1e18),
        ("exposure_time_claims_optimistic", 1e10),
        ("exposure_time_claims_pessimistic", 1e14),
    ] {
        assert_abs_diff_eq!(
            dq(&src, name),
            expected,
            epsilon = approx_tol(expected, 1e-6)
        );
    }
    let bright = entangled_noon(1e9);
    assert_abs_diff_eq!(
        dq(&bright, "exposure_time_bound"),
        1e13,
        epsilon = approx_tol(1e13, 1e-6)
    );
    assert_abs_diff_eq!(
        dq(&src, "entangled_flux_ceiling"),
        1e13,
        epsilon = approx_tol(1e13, 1e-6)
    );
    let over = dq(&src, "hvm_rate_over_flux_ceiling");
    assert!(over > 1e4, "HVM rate over ceiling {over}");
    // Not ported: `entangled_noon(pair_rate_hz=-1.0)` raising. The refusal is the binding's own
    // check (py_config.rs:760-764); core's `EntangledPhotonSource` has no check of the field.
}

#[test]
fn throughput_power_ranking_and_saturation() {
    // Python: tests/python/test_sources_physics.py::TestThroughput::test_power_ranking_and_saturation
    // `wafer_throughput()` at its Python default dose 30 mJ/cm^2 (py_config.rs:1079).
    let low = wafer_throughput(
        &SourceKind::Ics(IcsSource::compact_euv_13nm5().unwrap()),
        30.0,
        None,
    )
    .unwrap();
    let lpp = wafer_throughput(&lpp_sn_13nm5(), 30.0, None).unwrap();
    let erl = wafer_throughput(&SourceKind::Xfel(XfelSource::erl_13nm5()), 30.0, None).unwrap();
    assert!(
        low.wafers_per_hour < 1e-3,
        "ICS {} wph",
        low.wafers_per_hour
    );
    assert!(
        lpp.wafers_per_hour < erl.wafers_per_hour,
        "LPP {} vs ERL {} wph",
        lpp.wafers_per_hour,
        erl.wafers_per_hour
    );
    assert!(erl.wafers_per_hour < 3600.0 / (84.0 * 0.1 + 10.0));
}

#[test]
fn throughput_stage_limit_and_no_power() {
    // Python: tests/python/test_sources_physics.py::TestThroughput::test_stage_limit_and_no_power
    let src = SourceKind::Xfel(XfelSource::erl_13nm5());
    let r = wafer_throughput(&src, 30.0, Some(500.0)).unwrap();
    assert!(r.stage_limited);
    assert_abs_diff_eq!(r.scan_speed_mm_s, 500.0, epsilon = approx_tol(500.0, 1e-6));
    let bm = SourceKind::Synchrotron(SynchrotronSource::liga_bending_magnet());
    assert!(wafer_throughput(&bm, 30.0, None).is_none());
    // Not ported: `wafer_throughput(dose_mj_cm2=0.0)` raising. The refusal is the binding's own
    // check (py_config.rs:1116-1120); core's `wafer_throughput_from_power` takes a zero dose
    // (an infinite dose-limited speed, throughput.rs:211-215).
}

/// `SourceConfig.hhg(gas=..., driver_intensity_w_cm2=..., harmonic=..., full_comb=...,
/// comb_passband_nm=...)` as the binding builds it (py_config.rs:452-530), with the Python
/// defaults 800 nm driver and 15 pm monochromator: `HhgSource::new`, no driver power given (the
/// constructor's stays), `conversion_efficiency` None, the passband pair set, and the
/// monochromator dropped for the full comb. The binding's own refusal of a passband that is not
/// a pair (py_config.rs:514-523) is not core's.
fn hhg_comb(
    gas: HhgGas,
    driver_intensity_w_cm2: f64,
    harmonic: usize,
    full_comb: bool,
    comb_passband_nm: Option<[f64; 2]>,
) -> Result<SourceKind, LithographyError> {
    let mut inner = HhgSource::new(800.0, gas, driver_intensity_w_cm2, harmonic, 15.0)?;
    inner.conversion_efficiency = None;
    inner.comb_passband_nm = comb_passband_nm;
    if full_comb {
        inner.monochromator = None;
    }
    Ok(SourceKind::Hhg(inner))
}

#[test]
fn hhg_comb_passband() {
    // Python: tests/python/test_sources_physics.py::TestHhg::test_comb_passband
    let comb = hhg_comb(HhgGas::Argon, 2e14, 27, true, Some([25.0, 35.0])).unwrap();
    assert_eq!(dq(&comb, "comb_line_count"), 5.0);
    // `comb_passband_nm=[25.0, 35.0]` as a list: the binding takes a tuple and a list alike
    // into the same pair (py_config.rs:514-516), so core builds the same source; the check is
    // made again on it, as Python does.
    let as_list = hhg_comb(HhgGas::Argon, 2e14, 27, true, Some([25.0, 35.0])).unwrap();
    assert_eq!(dq(&as_list, "comb_line_count"), 5.0);
    // Not ported: `hhg(full_comb=True, comb_passband_nm=[25.0])` raising. The refusal is the
    // binding's own check that the passband is a pair (py_config.rs:517-522); core's field is a
    // `[f64; 2]`, which cannot hold one value.
    assert!(
        comb.bandwidth_pm() > 0.0,
        "comb bandwidth {}",
        comb.bandwidth_pm()
    );
    // `SourceConfig.hhg_ar_30nm()` is `HhgSource::ar_800nm_30nm()` (py_config.rs:535-540).
    let ar = SourceKind::Hhg(HhgSource::ar_800nm_30nm().unwrap());
    let wavelength = 800.0 / 27.0;
    assert_abs_diff_eq!(
        ar.wavelength_nm(),
        wavelength,
        epsilon = approx_tol(wavelength, 1e-6)
    );
}

#[test]
fn ics_derived_yield_and_gap() {
    // Python: tests/python/test_sources_physics.py::TestIcs::test_derived_yield_and_gap
    // `SourceConfig.ics_compact_euv_13nm5()` is `IcsSource::compact_euv_13nm5()`
    // (py_config.rs:669-674).
    let src = SourceKind::Ics(IcsSource::compact_euv_13nm5().unwrap());
    assert_abs_diff_eq!(
        dq(&src, "photons_per_collision"),
        1.713257e6,
        epsilon = approx_tol(1.713257e6, 1e-6)
    );
    assert_abs_diff_eq!(
        dq(&src, "collected_fraction"),
        0.0282538,
        epsilon = approx_tol(0.0282538, 1e-5)
    );
    assert_abs_diff_eq!(
        src.average_power_w().unwrap(),
        7.12266e-5,
        epsilon = approx_tol(7.12266e-5, 1e-5)
    );
    let gap = dq(&src, "hvm_power_gap");
    assert!(3e6 < gap && gap < 4e6, "HVM power gap {gap}");
}

#[test]
fn lpa_fel_preset_violates_energy_spread_criterion() {
    // Python: tests/python/test_sources_physics.py::TestLpaFel::test_preset_violates_energy_spread_criterion
    // `SourceConfig.lpa_fel_bella_25nm()` at its Python default sigma 0.7 (py_config.rs:166-173).
    let src = SourceKind::LpaFel(LpaFelSource::bella_target_25nm(0.7).unwrap());
    assert_abs_diff_eq!(
        dq(&src, "resonant_wavelength"),
        25.0,
        epsilon = approx_tol(25.0, 1e-9)
    );
    assert_abs_diff_eq!(
        dq(&src, "pierce_parameter_1d"),
        5.3239e-3,
        epsilon = approx_tol(5.3239e-3, 1e-4)
    );
    let spread = dq(&src, "energy_spread_over_rho");
    assert!(spread > 1.5, "energy spread / rho {spread}");
    let undulator = dq(&src, "undulator_over_saturation_length");
    assert!(undulator < 0.1, "undulator / saturation length {undulator}");
}

#[test]
fn lpp_drive_laser_options() {
    // Python: tests/python/test_sources_physics.py::TestLpp::test_drive_laser_options
    // `lpp_sn_13nm5(drive_laser=...)` at the Python default sigma 0.9; the binding maps "co2",
    // "thulium_2um" and "solid_state_1um" to the core's drive lasers (py_config.rs:313-329).
    let co2 = lpp_sn_13nm5();
    let tm =
        SourceKind::Lpp(LppSource::sn_with_drive_laser(0.9, LppDriveLaser::Thulium2um).unwrap());
    let yag =
        SourceKind::Lpp(LppSource::sn_with_drive_laser(0.9, LppDriveLaser::SolidState1um).unwrap());
    let (p_co2, p_tm, p_yag) = (
        co2.average_power_w().unwrap(),
        tm.average_power_w().unwrap(),
        yag.average_power_w().unwrap(),
    );
    assert!(
        p_co2 > p_tm && p_tm > p_yag,
        "CO2 {p_co2} W, Tm {p_tm} W, 1 um {p_yag} W"
    );
    let ratio = dq(&yag, "critical_density") / dq(&co2, "critical_density");
    let expected = (10.6_f64 / 1.064).powi(2);
    assert_abs_diff_eq!(ratio, expected, epsilon = approx_tol(expected, 1e-9));
    // Not ported: `lpp_sn_13nm5(drive_laser="ruby")` raising. The refusal is the binding's own
    // parse of the name (py_config.rs:315-323); core takes an `LppDriveLaser`.
}

#[test]
fn lpp_power_at_intermediate_focus() {
    // Python: tests/python/test_sources_physics.py::TestLpp::test_power_at_intermediate_focus
    let src = lpp_sn_13nm5();
    assert_abs_diff_eq!(
        src.average_power_w().unwrap(),
        250.0,
        epsilon = approx_tol(250.0, 1e-6)
    );
    assert_abs_diff_eq!(
        dq(&src, "in_band_emission_2pi"),
        1290.0,
        epsilon = approx_tol(1290.0, 1e-6)
    );
    assert_abs_diff_eq!(
        dq(&src, "etendue_margin"),
        21.0085,
        epsilon = approx_tol(21.0085, 1e-4)
    );
    assert_abs_diff_eq!(
        dq(&src, "hvm_power_ratio"),
        1.0,
        epsilon = approx_tol(1.0, 1e-6)
    );
    // `SourceConfig.lpp_gd_6nm7()` at its Python default sigma 0.9 (py_config.rs:355-362); the
    // note of the first `in_band_power_at_if`, as `[...][0][3]` reads it.
    let gd = SourceKind::Lpp(LppSource::gd_6nm7(0.9).unwrap());
    let note = gd
        .derived_quantities()
        .into_iter()
        .find(|q| q.name == "in_band_power_at_if")
        .expect("Gd reports in_band_power_at_if")
        .note;
    assert!(note.contains("PROJECTION"), "{note}");
    // `SourceConfig.lpp_sn_13nm5_500w()` at its Python default sigma 0.9 (py_config.rs:335-340).
    let e = SourceKind::Lpp(LppSource::sn_13nm5_500w(0.9).unwrap());
    assert_abs_diff_eq!(
        e.average_power_w().unwrap(),
        500.0,
        epsilon = approx_tol(500.0, 1e-6)
    );
    assert_abs_diff_eq!(
        dq(&e, "hvm_power_ratio"),
        2.0,
        epsilon = approx_tol(2.0, 1e-6)
    );
}

/// `SourceConfig.ssmb(bunching_factor=..., average_power_w=...)` as the binding builds it
/// (py_config.rs:693-745), with the Python defaults 400 MeV ring, 1053 nm modulation, 13.5 nm
/// target: `SsmbSource::new`; when a bunching factor is given, a radiator with the binding's
/// defaults 1 A average and peak current, 100 periods, K 1.6, and `with_radiator`.
fn ssmb(
    bunching_factor: Option<f64>,
    average_power_w: f64,
) -> Result<SourceKind, LithographyError> {
    let mut inner = SsmbSource::new(400.0, 1053.0, 13.5, average_power_w)?;
    if let Some(b) = bunching_factor {
        inner = inner.with_radiator(SsmbRadiator {
            average_current_a: 1.0,
            peak_current_a: 1.0,
            bunching_factor: b,
            num_periods: 100,
            k: 1.6,
        })?;
    }
    Ok(SourceKind::Ssmb(inner))
}

#[test]
fn ssmb_quadratic_bunching_sensitivity() {
    // Python: tests/python/test_sources_physics.py::TestSsmb::test_quadratic_bunching_sensitivity
    // `SourceConfig.ssmb_euv_13nm5()` is `SsmbSource::euv_1kw_13nm5()` (py_config.rs:679-685).
    let preset = SourceKind::Ssmb(SsmbSource::euv_1kw_13nm5().unwrap());
    assert_abs_diff_eq!(
        preset.average_power_w().unwrap(),
        1000.0,
        epsilon = approx_tol(1000.0, 1e-6)
    );
    assert_abs_diff_eq!(
        dq(&preset, "bunching_factor"),
        0.145800,
        epsilon = approx_tol(0.145800, 1e-5)
    );
    assert_abs_diff_eq!(
        dq(&preset, "microbunch_rms_length"),
        4.21641,
        epsilon = approx_tol(4.21641, 1e-5)
    );
    let weak = ssmb(Some(0.1), 1000.0).unwrap();
    let p_weak = weak.average_power_w().unwrap();
    assert_abs_diff_eq!(p_weak, 470.421, epsilon = approx_tol(470.421, 1e-5));
    let weaker = ssmb(Some(0.05), 1000.0).unwrap();
    let ratio = p_weak / weaker.average_power_w().unwrap();
    assert_abs_diff_eq!(ratio, 4.0, epsilon = approx_tol(4.0, 1e-6));
    // `== 750.0`: exact equality.
    assert_eq!(ssmb(None, 750.0).unwrap().average_power_w(), Some(750.0));
}

#[test]
fn synchrotron_emittance_derives_coherence() {
    // Python: tests/python/test_sources_physics.py::TestSynchrotron::test_emittance_derives_coherence
    // The binding's `transverse_coherence_fraction` is the trait's value when positive, else None
    // (py_config.rs:1027-1034); `pytest.approx` fails on None.
    let legacy = synchrotron_undulator(200.0);
    let c_legacy = legacy.transverse_coherence();
    assert!(c_legacy > 0.0, "coherence {c_legacy} would read as None");
    assert_abs_diff_eq!(c_legacy, 0.2, epsilon = approx_tol(0.2, 1e-6));
    // `synchrotron_undulator(emittance_x_nm_rad=10.0, emittance_y_nm_rad=0.1)`: the Python
    // defaults 0.538 GeV, 20 mm, K 1, 100 periods, harmonic 1, 200 mA, and energy spread 5e-4
    // in the ring beam (py_config.rs:370-421).
    let mut inner = SynchrotronSource::undulator(0.538, 20.0, 1.0, 100, 1).unwrap();
    inner.ring_current_ma = 200.0;
    let src = SourceKind::Synchrotron(inner.with_ring_beam(StorageRingBeam {
        emittance_x_nm_rad: 10.0,
        emittance_y_nm_rad: 0.1,
        energy_spread_rel: 5e-4,
    }));
    let coherence = src.transverse_coherence();
    assert!(coherence > 0.0, "coherence {coherence} would read as None");
    assert_abs_diff_eq!(coherence, 0.0887892, epsilon = approx_tol(0.0887892, 1e-5));
    assert_abs_diff_eq!(
        dq(&src, "coherent_fraction"),
        coherence,
        epsilon = approx_tol(coherence, 1e-12)
    );
}

#[test]
fn throughput_euv_hvm_like() {
    // Python: tests/python/test_sources_physics.py::TestThroughput::test_euv_hvm_like
    let src = lpp_sn_13nm5();
    let r = wafer_throughput(&src, 30.0, None).unwrap();
    // Python's `250.0 * 0.7**10 * 0.65` is 4.590222796249997 (ran).
    let p_wafer = 250.0 * 0.7_f64.powf(10.0) * 0.65;
    assert_abs_diff_eq!(
        r.power_at_wafer_w,
        p_wafer,
        epsilon = approx_tol(p_wafer, 1e-9)
    );
    assert_eq!(r.fields_per_wafer, 84);
    assert!(
        100.0 < r.wafers_per_hour && r.wafers_per_hour < 200.0,
        "{} wph",
        r.wafers_per_hour
    );
    // The binding hands over `pulses_per_point` as given, None for CW (py_config.rs:1194);
    // `None > 50.0` raises in Python.
    let pulses = r
        .pulses_per_point
        .expect("a pulsed source reports pulses per point");
    assert!(pulses > 50.0, "{pulses} pulses per point");
    // With `cd_nm=16.0` the binding adds the photon count and its shot noise at the source's
    // wavelength (py_config.rs:1195-1205).
    let wavelength = src.wavelength_nm();
    let photons = throughput::photons_per_square(30.0, wavelength, 16.0);
    assert_abs_diff_eq!(photons, 5219.6, epsilon = approx_tol(5219.6, 1e-4));
    let noise = throughput::relative_shot_noise(30.0, wavelength, 16.0);
    let expected_noise = 1.0 / photons.sqrt();
    assert_abs_diff_eq!(
        noise,
        expected_noise,
        epsilon = approx_tol(expected_noise, 1e-12)
    );
}

#[test]
fn xfel_flash_rho_derived() {
    // Python: tests/python/test_sources_physics.py::TestXfel::test_flash_rho_derived
    // `SourceConfig.xfel_flash_13nm5()` is `XfelSource::flash_13nm5()` (py_config.rs:555-559).
    let src = SourceKind::Xfel(XfelSource::flash_13nm5());
    let rho = dq(&src, "pierce_parameter_1d");
    assert_abs_diff_eq!(rho, 2.31367e-3, epsilon = approx_tol(2.31367e-3, 1e-5));
    let expected = 2.0 * rho * 13.5e3;
    assert_abs_diff_eq!(
        src.bandwidth_pm(),
        expected,
        epsilon = approx_tol(expected, 1e-9)
    );
}

#[test]
fn xfel_machine_class_presets() {
    // Python: tests/python/test_sources_physics.py::TestXfel::test_machine_class_presets
    // `xfel_cw_sc_13nm5()` and `xfel_erl_13nm5()` are `XfelSource::cw_sc_13nm5()` and
    // `XfelSource::erl_13nm5()` (py_config.rs:572-585).
    let cw = SourceKind::Xfel(XfelSource::cw_sc_13nm5());
    let erl = SourceKind::Xfel(XfelSource::erl_13nm5());
    assert_abs_diff_eq!(
        cw.average_power_w().unwrap(),
        134.95,
        epsilon = approx_tol(134.95, 1e-4)
    );
    assert_abs_diff_eq!(
        erl.average_power_w().unwrap(),
        10536.6,
        epsilon = approx_tol(10536.6, 1e-4)
    );
    assert_abs_diff_eq!(
        dq(&erl, "beam_power_average"),
        7.8e6,
        epsilon = approx_tol(7.8e6, 1e-9)
    );
    // The binding's `electron_energy_mev` for an XFEL is its machine's, None without one
    // (py_config.rs:1001); `pytest.approx` fails on None.
    let SourceKind::Xfel(inner) = &erl else {
        panic!("xfel_erl_13nm5() is not an XFEL source");
    };
    let energy = inner
        .machine
        .map(|m| m.electron_energy_mev)
        .expect("the ERL preset has a machine");
    assert_abs_diff_eq!(energy, 800.0, epsilon = approx_tol(800.0, 1e-6));
}

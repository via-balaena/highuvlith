//! Ported from the Python package's tests/python/test_liga.py: the tests whose Rust counterpart was weaker or checked something else.
//!
//! `api.simulate_liga` (python/highuvlith/api.py:449-581) validates its arguments and passes
//! them, with its own defaults, to the binding's `simulate_liga`
//! (crates/highuvlith-py/src/py_volumetric.rs:1056-1174). The binding builds a
//! `DeepXrayConfig` in `build_liga_config` (crates/highuvlith-py/src/py_xray.rs:205-240), then
//! runs `fresnel_sampling`, `expose_depth` and `expose_volumetric` on a 2D grid and a
//! line/space mask; the result's `warnings` are the sampling warnings followed by the
//! exposure's (py_volumetric.rs:978-986). The helpers below make the same core calls.
//!
//! Tolerances are the Python ones: `pytest.approx(e, rel=r)` passes when
//! `|a - e| <= max(r·|e|, 1e-12)`, `pytest.approx(e, abs=t)` when `|a - e| <= t`, and
//! `np.testing.assert_allclose(a, d, rtol)` when `|a - d| <= rtol·|d|`.

use approx::assert_abs_diff_eq;
use highuvlith_core::deep_xray::{
    self, BeamFilter, BendingMagnetBeamline, DeepXrayConfig, FresnelSampling, LigaExposure,
    ProximityModel, XraySpectrum,
};
use highuvlith_core::error::Result;
use highuvlith_core::mask::Mask;
use highuvlith_core::materials::attenuation::Compound;
use highuvlith_core::materials::henke::Material;
use highuvlith_core::materials::multilayer::MultilayerMirror;
use highuvlith_core::source::SynchrotronSource;
use highuvlith_core::types::{Grid3D, GridConfig, Polarization};

/// The Python file's `SMALL = dict(grid_size=16, pixel_nm=500.0, nz=4, cd_nm=2000.0,
/// pitch_nm=4000.0)`.
const GRID_SIZE: usize = 16;
const PIXEL_NM: f64 = 500.0;
const NZ: usize = 4;
const CD_NM: f64 = 2000.0;
const PITCH_NM: f64 = 4000.0;

/// `api.simulate_liga` with no spectrum selector passes none to the binding, whose default
/// `critical_energy_kev=6.23` (py_volumetric.rs:1058) then selects the relative bending-magnet
/// spectrum (py_xray.rs:173-183).
fn default_spectrum() -> XraySpectrum {
    XraySpectrum::BendingMagnet {
        critical_energy_kev: 6.23,
    }
}

/// The binding's `build_liga_config` (py_xray.rs:205-240) with the api's stack defaults
/// (api.py:451-468): `proximity_gap_um=100.0`, `photoelectron_blur=False`, `absorber="Au"`,
/// `absorber_thickness_um=20.0`, `membrane="Ti"`, `membrane_thickness_um=2.0`,
/// `target_bottom_dose_kj_cm3=3.0`, `damage_dose_kj_cm3=20.0`. `model = None` keeps
/// `DeepXrayConfig::pmma_default`'s proximity model; the binding always sets its parse of the
/// `diffraction` argument, whose default is `"fresnel"` (api.py:458).
fn liga_config(
    spectrum: XraySpectrum,
    resist_thickness_um: f64,
    energy_bins: usize,
    filters: &[(&str, f64)],
    model: Option<ProximityModel>,
) -> Result<DeepXrayConfig> {
    let mut config = DeepXrayConfig::pmma_default(spectrum);
    config.resist_thickness_um = resist_thickness_um;
    config.proximity_gap_um = 100.0;
    config.energy_bins = energy_bins.max(1);
    config.photoelectron_blur = false;
    config.absorber = BeamFilter::new(Compound::from_spec("Au")?, 20.0);
    config.membrane = BeamFilter::new(Compound::from_spec("Ti")?, 2.0);
    for (spec, t) in filters {
        // The binding refuses a negative or NaN thickness before this (py_xray.rs:225-229).
        assert!(*t >= 0.0);
        config
            .filters
            .push(BeamFilter::new(Compound::from_spec(spec)?, *t));
    }
    config.target_bottom_dose_kj_cm3 = 3.0;
    config.damage_dose_kj_cm3 = 20.0;
    if let Some(model) = model {
        config.proximity_model = model;
    }
    Ok(config)
}

/// What `simulate_liga` computes from a config on the SMALL grid (py_volumetric.rs:1113-1164).
/// The binding's `develop_depth` map is not computed: no ported assertion reads it.
struct Liga {
    exposure: LigaExposure,
    sampling: FresnelSampling,
    volume: Grid3D<f64>,
}

impl Liga {
    /// `LigaResult.warnings`: sampling warnings, then the exposure's.
    fn warnings(&self) -> Vec<String> {
        self.sampling
            .warnings
            .iter()
            .chain(self.exposure.warnings.iter())
            .cloned()
            .collect()
    }
}

fn small_grid() -> GridConfig {
    GridConfig::new(GRID_SIZE, PIXEL_NM).unwrap()
}

fn simulate_liga(config: &DeepXrayConfig) -> Liga {
    let grid = small_grid();
    let mask = Mask::line_space(CD_NM, PITCH_NM).unwrap();
    let sampling = deep_xray::fresnel_sampling(config, &grid);
    let exposure = deep_xray::expose_depth(config);
    let volume = deep_xray::expose_volumetric(config, &mask, &grid, NZ).unwrap();
    Liga {
        exposure,
        sampling,
        volume,
    }
}

#[test]
fn fresnel_is_default_and_reports_sampling() {
    // Python: tests/python/test_liga.py::test_fresnel_is_default_and_reports_sampling
    // Python checks the result's label `diffraction == "fresnel"`, the api's default string
    // (api.py:458). Here: the core preset the binding starts from defaults to Fresnel, and the
    // run keeps that default.
    let config = liga_config(default_spectrum(), 200.0, 24, &[], None).unwrap();
    assert_eq!(config.proximity_model, ProximityModel::Fresnel);
    let r = simulate_liga(&config);
    let (top, bottom) = (
        r.sampling.fresnel_scale_top_nm,
        r.sampling.fresnel_scale_bottom_nm,
    );
    assert!(50.0 < top && top < bottom, "top {top}, bottom {bottom}");
    // 500 nm pixels cannot resolve a ~0.2 um Fresnel scale: flagged.
    assert!(!r.sampling.resolved);
    let warnings = r.warnings();
    assert!(
        warnings.iter().any(|w| w.contains("under-resolves")),
        "{warnings:?}"
    );
    // `result.volume.shape == (4, 16, 16)`: (nz, ny, nx).
    assert_eq!(r.volume.data.dim(), (NZ, GRID_SIZE, GRID_SIZE));
    // Relative spectrum: no exposure time.
    assert!(r.exposure.exposure_time_estimate.is_none());
}

#[test]
fn gaussian_option_same_depth_dose() {
    // Python: tests/python/test_liga.py::test_gaussian_option_same_depth_dose
    // Not ported: the label check `gauss.diffraction == "gaussian"` (the binding's lower-cased
    // copy of its argument, py_volumetric.rs:1169) and the refusal of diffraction="kirchhoff"
    // (api.py:545-546, then the binding's parse_diffraction, py_xray.rs:44-52); core's
    // ProximityModel cannot name an unknown model.
    let fresnel = simulate_liga(
        &liga_config(
            default_spectrum(),
            200.0,
            24,
            &[],
            Some(ProximityModel::Fresnel),
        )
        .unwrap(),
    );
    let gauss = simulate_liga(
        &liga_config(
            default_spectrum(),
            200.0,
            24,
            &[],
            Some(ProximityModel::Gaussian),
        )
        .unwrap(),
    );
    // The depth dose does not depend on the lateral model: `depth_dose[1]` is
    // `exposure.dose_kj_cm3` (py_volumetric.rs:870-879); assert_allclose(rtol=1e-12).
    let (g, f) = (&gauss.exposure.dose_kj_cm3, &fresnel.exposure.dose_kj_cm3);
    assert_eq!(g.len(), f.len());
    for (a, d) in g.iter().zip(f.iter()) {
        assert_abs_diff_eq!(*a, *d, epsilon = 1e-12 * d.abs());
    }
}

#[test]
fn coarse_grid_warns_and_strict_raises() {
    // Python: tests/python/test_liga.py::test_coarse_grid_warns_and_strict_raises
    // `pytest.warns(UserWarning, match="under-resolves")`: api.py turns each of the result's
    // warnings into a UserWarning (api.py:576-580); the text is core's (deep_xray.rs:1429-1442).
    let config = liga_config(default_spectrum(), 100.0, 16, &[], None).unwrap();
    let r = simulate_liga(&config);
    let warnings = r.warnings();
    assert!(
        warnings.iter().any(|w| w.contains("under-resolves")),
        "{warnings:?}"
    );
    // `strict_sampling=True`: the binding raises before exposing, with core's
    // `require_resolved` error followed by the sampling warnings (py_volumetric.rs:1143-1147);
    // `match="Fresnel"` is a search of that message.
    let sampling = deep_xray::fresnel_sampling(&config, &small_grid());
    let err = sampling
        .require_resolved()
        .expect_err("strict sampling must refuse a 500 nm pixel");
    let msg = format!("{err}: {}", sampling.warnings.join("; "));
    assert!(msg.contains("Fresnel"), "{msg}");
}

#[test]
fn filters_harden_beam_and_accept_formula_specs() {
    // Python: tests/python/test_liga.py::test_filters_harden_beam_and_accept_formula_specs
    let run = |filters: &[(&str, f64)]| {
        simulate_liga(&liga_config(default_spectrum(), 500.0, 40, filters, None).unwrap())
    };
    let bare = run(&[]);
    let al = run(&[("Al", 20.0)]);
    let kapton = run(&[("C22H10N2O5@1.42", 100.0)]);
    assert!(
        al.exposure.dose_ratio < bare.exposure.dose_ratio,
        "Al {} vs bare {}",
        al.exposure.dose_ratio,
        bare.exposure.dose_ratio
    );
    assert!(
        kapton.exposure.dose_ratio < bare.exposure.dose_ratio,
        "Kapton {} vs bare {}",
        kapton.exposure.dose_ratio,
        bare.exposure.dose_ratio
    );
    assert!(
        al.exposure.mean_energy_top_kev > bare.exposure.mean_energy_top_kev,
        "Al {} vs bare {}",
        al.exposure.mean_energy_top_kev,
        bare.exposure.mean_energy_top_kev
    );
    // `api.simulate_liga(filters=[("unobtainium", 1.0)], **SMALL)` raises ValueError: the
    // binding's config build fails on `Compound::from_spec` (py_xray.rs:230-233). Python's call
    // has the api defaults resist_thickness_um=500.0 and energy_bins=100.
    assert!(liga_config(
        default_spectrum(),
        500.0,
        100,
        &[("unobtainium", 1.0)],
        None
    )
    .is_err());
}

#[test]
fn absolute_bending_magnet_exposure_time() {
    // Python: tests/python/test_liga.py::test_absolute_bending_magnet_exposure_time
    // 2.5 GeV / 1.5 T / 200 mA, 15 m, 50 mm scan, 2 um Ti, 500 um PMMA, 3 kJ/cm^3 bottom dose:
    // an independent numpy implementation gives t = 605.265 s and a top/bottom ratio of 20.777.
    // `huv.SourceConfig.synchrotron_liga_bending_magnet()` is
    // `SynchrotronSource::liga_bending_magnet()` (py_config.rs:434-439); with both a distance
    // and a scan the binding builds the beamline from it and validates it
    // (py_xray.rs:124-143). Python's call keeps the api defaults resist_thickness_um=500.0 and
    // energy_bins=100.
    let beamline = BendingMagnetBeamline::from_synchrotron(
        &SynchrotronSource::liga_bending_magnet(),
        15.0,
        5.0,
        50.0,
    )
    .expect("a bending-magnet source");
    beamline.validate().unwrap();
    let r = simulate_liga(
        &liga_config(
            XraySpectrum::BendingMagnetBeamline(beamline),
            500.0,
            100,
            &[],
            None,
        )
        .unwrap(),
    );
    let e = &r.exposure;
    let t = e.exposure_time_estimate.expect("absolute spectrum");
    assert_abs_diff_eq!(t, 605.265, epsilon = 1e-4 * 605.265);
    assert_abs_diff_eq!(e.dose_ratio, 20.777, epsilon = 1e-4 * 20.777);
    let charge = 200.0 * 605.265 / 3600.0;
    assert_abs_diff_eq!(
        e.exposure_charge_ma_h.expect("bending-magnet beamline"),
        charge,
        epsilon = 1e-4 * charge
    );
    let top_dose = e.top_dose_kj_cm3;
    assert_abs_diff_eq!(
        e.top_dose_rate_kj_cm3_s.expect("absolute spectrum") * t,
        top_dose,
        epsilon = f64::max(1e-6 * top_dose.abs(), 1e-12)
    );
    // Behind 2 um Ti the default [0.1, 8] E_c window clips only the ~0.1 % tail above 8 E_c.
    let w = e.window_power_fraction;
    assert!(0.995 < w && w <= 1.0, "window power fraction {w}");
}

/// numpy's `.max()`: NaN propagates (Rust's `f64::max` would skip it).
fn np_max(values: &[f64]) -> f64 {
    values.iter().fold(f64::NEG_INFINITY, |acc, &v| {
        if acc.is_nan() || v.is_nan() {
            f64::NAN
        } else {
            acc.max(v)
        }
    })
}

#[test]
fn mo_si_multilayer_matches_cxro() {
    // Python: tests/python/test_liga.py::test_mo_si_multilayer_matches_cxro
    // CXRO multilayer calculator: Si/Mo 40 x 6.9 nm, Gamma 0.4, on SiO2: R(13.5 nm) = 0.7293,
    // peak 0.7300 at 13.48 nm. `api.MultilayerMirror.mo_si()` is the binding's constructor with
    // its defaults periods=40, period_nm=6.9, gamma=0.4 (py_xray.rs:428-434); its reflectance,
    // reflectance_curve, peak and bandwidth_fwhm_nm default to angle_deg=0.0 and
    // polarization="unpolarized" (py_xray.rs:495-606), and the angle reaches core as
    // `angle_deg.to_radians()`.
    let u = Polarization::Unpolarized;
    let normal = 0f64.to_radians();
    let m = MultilayerMirror::mo_si(40, 6.9, 0.4).unwrap();
    let r_13_5 = m.reflectance(13.5, normal, u).unwrap();
    assert_abs_diff_eq!(r_13_5, 0.7293, epsilon = 3e-3);
    let (lam, r) = m.peak(normal, u, 13.0, 14.0).unwrap();
    assert_abs_diff_eq!(lam, 13.48, epsilon = 0.01);
    assert_abs_diff_eq!(r, 0.7300, epsilon = 3e-3);
    // `np.linspace(13.0, 14.0, 11)`: start + i·step, the last point set to the stop value.
    let step = (14.0 - 13.0) / 10.0;
    let wavelengths: Vec<f64> = (0..11)
        .map(|i| {
            if i == 10 {
                14.0
            } else {
                i as f64 * step + 13.0
            }
        })
        .collect();
    let curve: Vec<f64> = wavelengths
        .iter()
        .map(|l| m.reflectance(*l, normal, u).unwrap())
        .collect();
    assert_eq!(curve.len(), 11);
    assert!(np_max(&curve) < 0.75, "{curve:?}");
    // `pupil_response(13.5, 0.0)` (py_xray.rs:625-642).
    let resp = m.pupil_response(13.5, normal).unwrap();
    // pytest.approx(m.reflectance(13.5), rel=1e-12).
    assert_abs_diff_eq!(
        resp.reflectance_unpolarized,
        r_13_5,
        epsilon = f64::max(1e-12 * r_13_5.abs(), 1e-12)
    );
    assert!(
        (resp.rs - resp.rp).norm() < 1e-12,
        "rs {} rp {}",
        resp.rs,
        resp.rp
    );
    let fwhm = m.bandwidth_fwhm_nm(normal, u, 12.8, 14.2).unwrap();
    assert!(0.45 < fwhm && fwhm < 0.7, "FWHM {fwhm}");
    // `with_capping("Ru", 2.0)` takes the CXRO default density (py_xray.rs:458-473);
    // `with_roughness(0.3)` (py_xray.rs:476-480).
    let capped = m
        .clone()
        .with_capping(Material::with_default_density("Ru").unwrap(), 2.0)
        .with_roughness(0.3);
    let (_, r_capped) = capped.peak(normal, u, 13.0, 14.0).unwrap();
    assert!(r_capped < 0.76, "capped peak {r_capped}");
}

/// numpy's `argmax`: the first index of the maximum, or of the first NaN when there is one.
fn np_argmax(values: &[f64]) -> usize {
    if let Some(i) = values.iter().position(|v| v.is_nan()) {
        return i;
    }
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

/// numpy's `argmin` on NaN-free values: the first index of the minimum.
fn np_argmin(values: &[f64]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v < values[best] {
            best = i;
        }
    }
    best
}

#[test]
fn edge_profile_reproduces_fresnel_straight_edge() {
    // Python: tests/python/test_liga.py::test_edge_profile_reproduces_fresnel_straight_edge
    // Monochromatic 8 keV, opaque absorber (200 um Au), 100 um gap: the surface dose is the
    // textbook straight-edge pattern - 1/4 of the open level at the geometric edge, first maximum
    // 1.3704 at v = 1.2172 with v = x sqrt(2 / (lambda g)).
    let lam: f64 = 1.23984193 / 8.0;
    let g = 100e3;
    let scale = (lam * g / 2.0).sqrt();
    // `api.liga_edge_profile(spectrum_table=[(8.0, 1.0)], ...)` (api.py:584-638) passes the
    // table on; the binding's `liga_edge_profile` (crates/highuvlith-py/src/py_xray.rs:334-412)
    // turns it into a one-line `Tabulated` spectrum (py_xray.rs:85-96) and builds the stack with
    // `build_liga_config` and its own defaults `energy_bins=100`, `absorber="Au"`,
    // `membrane="Ti"`, `target_bottom_dose_kj_cm3=3.0`, damage 20.0 and Fresnel
    // (py_xray.rs:336-353, 386-399), which `liga_config` writes out. The call's own arguments:
    // resist 100 um, gap 100 um (liga_config's), absorber 200 um, membrane 0 um.
    let spectrum = XraySpectrum::Tabulated {
        energies_kev: vec![8.0],
        relative_flux: vec![1.0],
    };
    let mut config = liga_config(spectrum, 100.0, 100, &[], None).unwrap();
    config.absorber = BeamFilter::new(Compound::from_spec("Au").unwrap(), 200.0);
    config.membrane = BeamFilter::new(Compound::from_spec("Ti").unwrap(), 0.0);
    let p = deep_xray::fresnel_edge_profile_1d(&config, -400.0, 400.0, 0.5, &[0.0]).unwrap();
    let x = &p.x_nm;
    // `rel = p.dose_kj_cm3[0] / p.open_dose_kj_cm3[0]`.
    let rel: Vec<f64> = p.dose_kj_cm3[0]
        .iter()
        .map(|d| d / p.open_dose_kj_cm3[0])
        .collect();
    assert_eq!(rel.len(), x.len());
    // `rel[np.argmin(np.abs(x))] == pytest.approx(0.25, abs=1e-9)`.
    let abs_x: Vec<f64> = x.iter().map(|v| v.abs()).collect();
    let i0 = np_argmin(&abs_x);
    assert_abs_diff_eq!(rel[i0], 0.25, epsilon = 1e-9);
    // `i = np.argmax(rel)`; `rel[i] == pytest.approx(1.37044, rel=1e-4)`.
    let i = np_argmax(&rel);
    assert_abs_diff_eq!(rel[i], 1.37044, epsilon = f64::max(1e-4 * 1.37044, 1e-12));
    // `x[i] / scale == pytest.approx(1.2172, abs=5e-3)`.
    assert_abs_diff_eq!(x[i] / scale, 1.2172, epsilon = 5e-3);
}

#[test]
fn edge_profile_sidewall_metrics() {
    // Python: tests/python/test_liga.py::test_edge_profile_sidewall_metrics
    // `api.liga_edge_profile(resist_thickness_um=200.0, energy_bins=24, x_min_nm=-2000.0,
    // x_max_nm=2000.0, dx_nm=10.0, depths_um=[0.0, 100.0, 200.0])`: no spectrum selector, so the
    // binding's `critical_energy_kev=6.23` (py_xray.rs:336) selects the relative bending magnet
    // (py_xray.rs:173-183); the stack is the defaults `liga_config` writes out.
    let config = liga_config(default_spectrum(), 200.0, 24, &[], None).unwrap();
    let depths = [0.0, 100.0, 200.0];
    let p = deep_xray::fresnel_edge_profile_1d(&config, -2000.0, 2000.0, 10.0, &depths).unwrap();
    // `p.dose_kj_cm3.shape == (3, len(p.x_nm))`: the binding reshapes the rows into
    // (rows, len(x_nm)) (py_xray.rs:265-272); here each row's length is checked, which is
    // tighter than the reshape's total-length check.
    assert_eq!(p.dose_kj_cm3.len(), 3);
    for row in &p.dose_kj_cm3 {
        assert_eq!(row.len(), p.x_nm.len());
    }
    // `p.open_dose_kj_cm3[-1] == pytest.approx(3.0, rel=1e-9)`.
    let open_bottom = *p.open_dose_kj_cm3.last().unwrap();
    assert_abs_diff_eq!(open_bottom, 3.0, epsilon = f64::max(1e-9 * 3.0, 1e-12));
    let edges = p.edge_positions_nm(2.7);
    assert!(edges.iter().all(|e| e.is_some()), "{edges:?}");
    // `0.0 < angle < 5.0`: a `None` angle would raise in Python's comparison.
    let angle = p
        .sidewall_angle_deg(2.7)
        .expect("a sidewall angle at threshold 2.7");
    assert!(0.0 < angle && angle < 5.0, "sidewall angle {angle} deg");
}

#[test]
fn window_clipping_is_reported() {
    // Python: tests/python/test_liga.py::test_window_clipping_is_reported
    // No membrane: the soft end of the bending-magnet spectrum reaches the resist, and the result
    // reports the power outside the sampled energy window. The Python comment's "~4.6 %" is not
    // asserted and is left out. `_quiet_liga(membrane_thickness_um=0.0, **SMALL)` keeps the api
    // defaults `resist_thickness_um=500.0` and `energy_bins=100` (api.py:449-477) and the
    // binding's `critical_energy_kev=6.23`; only the membrane's thickness changes.
    let mut config = liga_config(default_spectrum(), 500.0, 100, &[], None).unwrap();
    config.membrane = BeamFilter::new(Compound::from_spec("Ti").unwrap(), 0.0);
    let r = simulate_liga(&config);
    let w = r.exposure.window_power_fraction;
    assert!(0.93 < w && w < 0.97, "window power fraction {w}");
    let warnings = r.warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("outside the sampled energy window")),
        "{warnings:?}"
    );
}

#[test]
fn xray_optical_constants_match_cxro() {
    // Python: tests/python/test_liga.py::test_xray_optical_constants_match_cxro
    // CXRO calculator (henke.lbl.gov): Mo at 10.22 g/cm^3, 13.5 nm: delta = 0.0762065,
    // beta = 0.00643542. `api.xray_optical_constants` is the binding's
    // `xray_optical_constants` (py_xray.rs:703-723): with no density it takes
    // `Material::with_default_density` (py_xray.rs:712), then `delta_beta` at each wavelength
    // (py_xray.rs:718), its error turned into a ValueError.
    let mo = Material::with_default_density("Mo").unwrap();
    let (delta, beta) = mo.delta_beta(13.5).unwrap();
    // pytest.approx(e, rel=5e-4): |a - e| <= max(5e-4 |e|, 1e-12).
    assert_abs_diff_eq!(
        delta,
        0.0762065,
        epsilon = f64::max(5e-4 * 0.0762065, 1e-12)
    );
    assert_abs_diff_eq!(
        beta,
        0.00643542,
        epsilon = f64::max(5e-4 * 0.00643542, 1e-12)
    );
    // `xray_optical_constants("B4C", [6.7], density_g_cm3=2.52)`: `Material::new`.
    let (d2, _) = Material::new("B4C", 2.52).unwrap().delta_beta(6.7).unwrap();
    assert_abs_diff_eq!(d2, 0.00103261, epsilon = 3e-6);
    // `xray_optical_constants("Mo", [100.0])` raises ValueError: core's range refusal.
    assert!(mo.delta_beta(100.0).is_err());
}

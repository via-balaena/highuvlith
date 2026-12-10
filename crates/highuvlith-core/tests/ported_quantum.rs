//! Ported from the Python package's tests/python/test_quantum.py: the tests whose Rust
//! counterpart was weaker or checked something else.
//!
//! Each test makes the core calls the Python binding (`crates/highuvlith-py`) makes for the
//! Python test, with the binding's defaults written out and cited by file and line. Tolerances
//! are the Python test's: `pytest.approx(e, abs=a)` is `|x − e| ≤ a`; `pytest.approx(e, rel=r)`
//! is `|x − e| ≤ max(r·|e|, 1e-12)` (pytest's default absolute tolerance still applies), and
//! `pytest.approx(e)` is the same with `r = 1e-6`; `numpy.testing.assert_allclose(x, d, rtol,
//! atol)` is `|x − d| ≤ atol + rtol·|d|`. Fixture numbers are computed here, independently of
//! the crate, as the Python file computes them.

use std::f64::consts::PI;

use approx::{abs_diff_eq, assert_abs_diff_eq};
use ndarray::Array2;

use highuvlith_core::aerial::{
    AerialImageEngine, DefocusModel, ImageNormalization, ImagingModel, ImagingSettings,
};
use highuvlith_core::error::Result;
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::metrics;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::quantum::{
    self, FluxBudget, NoonExposure, NoonImage, QuantumLithographyParams, TwoBeamNPhoton,
};
use highuvlith_core::source::{IlluminationShape, SourceKind, SpectralShape, VuvSource};
use highuvlith_core::types::{Grid2D, GridConfig};

/// `pytest.approx(expected, rel=rel)`'s tolerance: `max(rel·|expected|, abs)`.
fn pytest_tol(expected: f64, rel: f64, abs: f64) -> f64 {
    (rel * expected.abs()).max(abs)
}

/// `numpy.testing.assert_allclose`'s tolerance for one element: `atol + rtol·|desired|`.
fn allclose_tol(desired: f64, rtol: f64, atol: f64) -> f64 {
    atol + rtol * desired.abs()
}

/// `math.comb(n, k)`.
fn comb(n: u64, k: u64) -> u64 {
    (1..=k).fold(1, |c, i| c * (n + 1 - i) / i)
}

/// `numpy.linspace(start, stop, num, endpoint)`: `i·step + start` with `step = (stop −
/// start)/(num − 1)` (or `/num` without the endpoint), and the endpoint set to `stop`.
fn linspace(start: f64, stop: f64, num: usize, endpoint: bool) -> Vec<f64> {
    let div = if endpoint { num - 1 } else { num };
    let step = (stop - start) / div as f64;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    if endpoint && num > 1 {
        y[num - 1] = stop;
    }
    y
}

/// `huv.TwoBeamNPhoton(wavelength_nm, half_angle_deg, num_photons=..., fidelity=...,
/// phase_rad=...)`: the struct as given, then `validate` (py_quantum.rs:112-130); `Err` is the
/// binding's ValueError.
fn two_beam(
    wavelength_nm: f64,
    half_angle_deg: f64,
    num_photons: usize,
    fidelity: f64,
    phase_rad: f64,
) -> Result<TwoBeamNPhoton> {
    let inner = TwoBeamNPhoton {
        wavelength_nm,
        half_angle_deg,
        num_photons,
        fidelity,
        phase_rad,
    };
    inner.validate()?;
    Ok(inner)
}

/// The Python file's `_noon_engine(pixel_nm)`: the engine's source, optics, mask, grid and the
/// engine `huv.SimulationEngine(source, optics, mask, grid=grid, max_kernels=20)` itself.
struct NoonEngine {
    source: SourceKind,
    optics: ProjectionOptics,
    mask: Mask,
    grid: GridConfig,
    engine: AerialImageEngine,
}

fn noon_engine(pixel_nm: f64) -> NoonEngine {
    // huv.SourceConfig(wavelength_nm=157.63, sigma_outer=0.5): bandwidth_pm 1.1 and
    // spectral_samples 5 are the binding's defaults (py_config.rs:44), the rest its
    // constructor's (py_config.rs:70-79).
    let source = SourceKind::Vuv(VuvSource {
        wavelength_nm: 157.63,
        bandwidth_pm: 1.1,
        spectral_samples: 5,
        spectral_shape: SpectralShape::Lorentzian,
        pulse_energy_mj: 10.0,
        rep_rate_hz: 4000.0,
        illumination: IlluminationShape::Conventional { sigma: 0.5 },
    });
    // huv.OpticsConfig(numerical_aperture=0.75): reduction 4.0 and flare_fraction 0.02 are the
    // binding's defaults (py_config.rs:1585), written over ProjectionOptics::new
    // (py_config.rs:1605-1613).
    let optics = ProjectionOptics {
        na: 0.75,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(0.75).unwrap()
    };
    // huv.MaskConfig.line_space(cd_nm=50.0, pitch_nm=100.0): orientation "vertical" and
    // offset 0 are the binding's defaults (py_config.rs:2186-2191).
    let mask = Mask::line_space_with(50.0, 100.0, LineOrientation::Vertical, 0.0).unwrap();
    // mask.commensurate_grid(size=64, target_pixel_nm=pixel_nm) (py_config.rs:2278-2285).
    let grid = mask.commensurate_grid(64, pixel_nm).unwrap();
    // max_kernels=20 is a fixed count with no truncation target (py_simulation.rs:75); every
    // other setting is SimulationEngine's default (py_simulation.rs:146-151, 169-178). The
    // engine is built with AerialImageEngine::with_settings (py_simulation.rs:103-114).
    let settings = ImagingSettings {
        max_kernels: 20,
        max_truncation_error: None,
        kernel_energy_fraction: 1.0,
        source_points_per_axis: None,
        defocus_model: DefocusModel::Exact,
        imaging_model: ImagingModel::Scalar,
        normalization: ImageNormalization::ClearField,
        kernel_cache_capacity: 32,
    };
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid.clone(), settings).unwrap();
    NoonEngine {
        source,
        optics,
        mask,
        grid,
        engine,
    }
}

/// `SimulationEngine.compute_noon_ideal_image(num_photons, fidelity)` at its default focus 0
/// on the engine's own mask, with the engine's settings (py_simulation.rs:388-416); `Err` is
/// the binding's ValueError, whose message is the core error's.
fn compute_noon_ideal_image(
    e: &NoonEngine,
    num_photons: usize,
    fidelity: f64,
) -> Result<NoonImage> {
    quantum::noon_ideal_image(
        &e.source,
        &e.optics,
        e.grid.clone(),
        e.engine.settings().clone(),
        &e.mask,
        0.0,
        &NoonExposure {
            num_photons,
            fidelity,
        },
    )
}

/// `image_contrast()` of an `AerialImageResult` that carries no band, as the binding wraps
/// every `NoonImage` image (py_quantum.rs:266-267, py_results.rs:49-58): `image_extremes`
/// with a NaN cutoff (py_results.rs:72-82).
fn contrast_no_band(img: &Grid2D<f64>) -> f64 {
    metrics::image_extremes(img, f64::NAN).contrast
}

#[test]
fn test_two_beam_periods_and_harmonics_fixture() {
    // Python: tests/python/test_quantum.py::test_two_beam_periods_and_harmonics_fixture
    // huv.TwoBeamNPhoton(157.63, 30.0, num_photons=3, fidelity=0.7): phase_rad 0.0 is the
    // binding's default (py_quantum.rs:113).
    let tb = two_beam(157.63, 30.0, 3, 0.7, 0.0).unwrap();
    // sin 30° = 1/2: classical period λ/(2·½) = λ, N00N period λ/3.
    assert_abs_diff_eq!(
        tb.classical_period_nm(),
        157.63,
        epsilon = pytest_tol(157.63, 1e-12, 1e-12)
    );
    assert_abs_diff_eq!(
        tb.noon_period_nm(),
        157.63 / 3.0,
        epsilon = pytest_tol(157.63 / 3.0, 1e-12, 1e-12)
    );
    let k = 2.0 * PI / 157.63;
    assert_abs_diff_eq!(
        tb.fringe_wavenumber_per_nm(),
        k,
        epsilon = pytest_tol(k, 1e-12, 1e-12)
    );
    // a_j = F·[j = N] + (1 − F)·2C(2N, N−j)/C(2N, N), N = 3: 0.45, 0.18, 0.73.
    let mut expected = vec![1.0];
    for j in 1..=3u64 {
        let noon = if j == 3 { 0.7 } else { 0.0 };
        expected.push(noon + 0.3 * 2.0 * comb(6, 3 - j) as f64 / comb(6, 3) as f64);
    }
    expected.push(0.0);
    for (a, fixture) in expected[1..4].iter().zip([0.45, 0.18, 0.73]) {
        assert_abs_diff_eq!(*a, fixture, epsilon = 1e-12);
    }
    for (j, &a) in expected.iter().enumerate() {
        assert_abs_diff_eq!(tb.harmonic_amplitude(j), a, epsilon = 1e-12);
    }
    // tb.status == "🧪" and tb.notes: strings the binding writes (py_quantum.rs:214-228), not
    // ported.
}

#[test]
fn test_two_beam_profile_matches_closed_form() {
    // Python: tests/python/test_quantum.py::test_two_beam_profile_matches_closed_form
    let (lam, theta, n, f, phi) = (193.0, 20.0, 2usize, 0.6, 0.3);
    let tb = two_beam(lam, theta, n, f, phi).unwrap();
    let k = 4.0 * PI * f64::to_radians(theta).sin() / lam;
    let x = linspace(-300.0, 300.0, 41, true);
    let u: Vec<f64> = x.iter().map(|&x| k * x + phi).collect();
    let noon: Vec<f64> = u.iter().map(|&u| 1.0 + (n as f64 * u).cos()).collect();
    // _classical_fringe(u, n) = (1 + cos u)^n / (C(2n, n)/2^n).
    let mean = comb(2 * n as u64, n as u64) as f64 / 2_f64.powi(n as i32);
    let classical: Vec<f64> = u
        .iter()
        .map(|&u| (1.0 + u.cos()).powi(n as i32) / mean)
        .collect();
    let profile = tb.profile(&x);
    assert_eq!(profile.len(), x.len());
    for i in 0..x.len() {
        let d = f * noon[i] + (1.0 - f) * classical[i];
        assert!(
            abs_diff_eq!(profile[i], d, epsilon = allclose_tol(d, 1e-12, 1e-12)),
            "x = {}: profile {} vs closed form {d}",
            x[i],
            profile[i]
        );
    }
    assert_abs_diff_eq!(tb.noon_exposure(x[3]), noon[3], epsilon = 1e-12);
    assert_abs_diff_eq!(tb.classical_exposure(x[3]), classical[3], epsilon = 1e-12);
    assert_abs_diff_eq!(
        tb.exposure(x[3]),
        f * noon[3] + (1.0 - f) * classical[3],
        epsilon = 1e-12
    );
    // Unit mean over one classical period for any F.
    let xp = linspace(0.0, 2.0 * PI / k, 4096, false);
    let p = tb.profile(&xp);
    let p_mean = p.iter().sum::<f64>() / p.len() as f64;
    assert_abs_diff_eq!(p_mean, 1.0, epsilon = 1e-9);
}

#[test]
fn test_two_beam_rejects_bad_parameters() {
    // Python: tests/python/test_quantum.py::test_two_beam_rejects_bad_parameters
    // Parametrized over five cases in Python; one loop over the same five here.
    // args = {wavelength_nm 157.63, half_angle_deg 30.0, num_photons 2, fidelity 1.0}, and
    // phase_rad at the binding's default 0.0 (py_quantum.rs:113).
    let base = (157.63, 30.0, 2usize, 1.0);
    // Not in the Python test: the unmodified arguments are accepted, so each refusal below is
    // the modified argument's.
    assert!(two_beam(base.0, base.1, base.2, base.3, 0.0).is_ok());
    let cases = [
        ("half_angle_deg 0.0", (base.0, 0.0, base.2, base.3)),
        ("half_angle_deg 90.0", (base.0, 90.0, base.2, base.3)),
        ("num_photons 0", (base.0, base.1, 0, base.3)),
        ("fidelity 1.5", (base.0, base.1, base.2, 1.5)),
        ("wavelength_nm -1.0", (-1.0, base.1, base.2, base.3)),
    ];
    for (name, (wavelength_nm, half_angle_deg, num_photons, fidelity)) in cases {
        assert!(
            two_beam(wavelength_nm, half_angle_deg, num_photons, fidelity, 0.0).is_err(),
            "{name} was accepted"
        );
    }
}

#[test]
fn test_n_photon_absorption_is_the_power_law_and_alias_ignores_fidelity() {
    // Python: tests/python/test_quantum.py::test_n_photon_absorption_is_the_power_law_and_alias_ignores_fidelity
    // np.random.default_rng(1).uniform(0.0, 1.4, size=(8, 8)), printed with repr by numpy
    // 2.5.5 (the version uv.lock pins for Python >= 3.12; numpy 2.4.2 prints the same values).
    const RNG_1_UNIFORM_0_1P4: [[f64; 8]; 8] = [
        [
            0.7165502745803594,
            1.3306491748563094,
            0.20182345780748723,
            1.3281092259921414,
            0.4365640328146796,
            0.5926570285616058,
            1.1587836313486184,
            0.5728787909168257,
        ],
        [
            0.7694311627422833,
            0.03858275854029571,
            1.0549183521447292,
            0.7534006385069895,
            0.461624403098729,
            1.103800184799766,
            0.42447276100830295,
            0.634897045272912,
        ],
        [
            0.18765837614603065,
            0.5643581810259809,
            0.28483733694660945,
            0.3672386766185893,
            1.0505105416820735,
            0.39257226118045585,
            0.679267364204289,
            1.373032079721734,
        ],
        [
            1.3463200711293013,
            1.014705917082947,
            0.7577175977664079,
            0.38764768566351915,
            0.2249128122851776,
            1.3578955785025855,
            0.7224960197670302,
            0.16221185745907843,
        ],
        [
            0.8728856577525005,
            1.087356360079217,
            0.8582046214742566,
            1.2842167867072636,
            0.055430027329883995,
            0.7400249685640302,
            0.6430702360395651,
            0.08728941080982583,
        ],
        [
            0.8978594367951249,
            1.1936859738729193,
            0.8301174253459975,
            0.36413642683211245,
            1.1758341294439723,
            0.7132942341301131,
            0.7152444382531462,
            1.0542422907830489,
        ],
        [
            0.20709085009893916,
            1.1474774067669877,
            0.95660166840456,
            1.1019357181767213,
            0.2682627626281893,
            1.123309825588342,
            0.2678534964800804,
            0.11417366430891779,
        ],
        [
            1.1973177640018982,
            1.2057968946487356,
            1.2271519349832127,
            0.6606736071023063,
            0.38366774405920556,
            0.009928560044432766,
            0.9040092538049269,
            1.0078731369121703,
        ],
    ];
    let mut img = Array2::from_shape_fn((8, 8), |(i, j)| RNG_1_UNIFORM_0_1P4[i][j]);
    // roundoff below zero is clamped
    img[[0, 0]] = -1e-12;
    // huv.n_photon_absorption_image(img, 3) (py_quantum.rs:52-64).
    let out = quantum::n_photon_absorption_image(&img, 3).unwrap();
    assert_eq!(out.dim(), (8, 8));
    // expected = np.clip(img, 0.0, None) ** 3, computed here with powf(3.0); rtol 1e-14,
    // atol 0.
    for ((i, j), &v) in img.indexed_iter() {
        let expected = v.max(0.0).powf(3.0);
        assert!(
            abs_diff_eq!(
                out[[i, j]],
                expected,
                epsilon = allclose_tol(expected, 1e-14, 0.0)
            ),
            "({i}, {j}): {} vs {expected}",
            out[[i, j]]
        );
    }
    // huv.quantum_aerial_image(img, n=3, fidelity=fidelity): wavelength_nm 157.63 and na 0.75
    // are the binding's defaults (py_volumetric.rs:1386-1406).
    for fidelity in [0.0, 0.5, 1.0] {
        let params = QuantumLithographyParams {
            num_entangled_photons: 3,
            wavelength_nm: 157.63,
            na: 0.75,
            fidelity,
        };
        assert_eq!(
            quantum::compute_quantum_aerial_image(&img, &params).unwrap(),
            out,
            "fidelity {fidelity}"
        );
    }
    assert!(quantum::n_photon_absorption_image(&img, 0).is_err());
}

#[test]
fn test_noon_ideal_image_resolves_below_the_classical_cutoff() {
    // Python: tests/python/test_quantum.py::test_noon_ideal_image_resolves_below_the_classical_cutoff
    // 100 nm pitch at 157.63 nm, NA 0.75, σ 0.5: below the classical cutoff
    // λ/(NA(1 + σ)) = 140.1 nm → classical (and I²) contrast 0; at λ/2 the
    // cutoff is 70 nm, so the pitch images.
    // Constant arithmetic, asserted as the Python test asserts it (clippy sees it is constant).
    #[allow(clippy::assertions_on_constants, clippy::nonminimal_bool)]
    {
        assert!(157.63 / (0.75 * 1.5) > 100.0 && 100.0 > 157.63 / 2.0 / (0.75 * 1.5));
    }
    // _noon_engine().compute_noon_ideal_image(num_photons=2, fidelity=1.0)
    let res = compute_noon_ideal_image(&noon_engine(2.0), 2, 1.0).unwrap();
    assert_abs_diff_eq!(contrast_no_band(&res.classical), 0.0, epsilon = 1e-9);
    assert_abs_diff_eq!(
        contrast_no_band(&res.n_photon_absorption),
        0.0,
        epsilon = 1e-9
    );
    let noon_contrast = contrast_no_band(&res.noon_limit);
    assert!(noon_contrast > 0.6, "N00N contrast {noon_contrast}");
    // These results carry no band, so their contrast is the pixels'. That they carry none
    // (intensity_cutoff_per_nm None) is the binding's wrapping (py_results.rs:49-58), not
    // ported; the rest is image_extremes with the NaN cutoff the binding gives it.
    for (name, img) in [
        ("classical", &res.classical),
        ("n_photon_absorption", &res.n_photon_absorption),
        ("noon_limit", &res.noon_limit),
        ("exposure", &res.exposure),
    ] {
        let e = metrics::image_extremes(img, f64::NAN);
        // contrast_between_pixels is False (py_results.rs:181-185).
        assert!(!e.band_limited, "{name}");
        // contrast_pixels_only_reason (py_results.rs:187-193).
        assert_eq!(
            e.pixels_only.map(|why| why.reason(f64::NAN)).as_deref(),
            Some("no band is known for this image"),
            "{name}"
        );
        // image_contrast() == contrast_of_pixels() (py_results.rs:177-179, 202-205).
        assert_eq!(e.contrast, metrics::image_contrast(&img.data), "{name}");
    }
    // The classical image is the engine's own, pixel for pixel:
    // _noon_engine().compute_aerial_image(focus_nm=0.0) (py_simulation.rs:203-215).
    let own_engine = noon_engine(2.0);
    let own = own_engine.engine.compute(&own_engine.mask, 0.0);
    assert_eq!(own.data, res.classical.data);
    // own.intensity_cutoff_per_nm is not None and own != res.classical: the binding's
    // wrapping (py_results.rs:61-66) and its __eq__ (py_results.rs:278-298), not ported.
    // own == _noon_engine().compute_aerial_image(focus_nm=0.0): __eq__ written out
    // (py_results.rs:278-298): field edges within 1e-9, the same shape, the same band (each
    // engine's intensity_cutoff_per_nm, as from_engine records it), every pixel within 1e-12
    // (a strict <, as __eq__ has it).
    let again_engine = noon_engine(2.0);
    let again = again_engine.engine.compute(&again_engine.mask, 0.0);
    assert!((own.x_min_nm - again.x_min_nm).abs() < 1e-9);
    assert!((own.x_max_nm - again.x_max_nm).abs() < 1e-9);
    assert!((own.y_min_nm - again.y_min_nm).abs() < 1e-9);
    assert!((own.y_max_nm - again.y_max_nm).abs() < 1e-9);
    assert_eq!(own.data.shape(), again.data.shape());
    assert_eq!(
        own_engine.engine.intensity_cutoff_per_nm(),
        again_engine.engine.intensity_cutoff_per_nm()
    );
    assert!(own
        .data
        .iter()
        .zip(again.data.iter())
        .all(|(a, b)| (a - b).abs() < 1e-12));
    // assert_allclose(exposure, noon_limit, rtol=0, atol=1e-12)
    for (a, d) in res.exposure.data.iter().zip(res.noon_limit.data.iter()) {
        assert_abs_diff_eq!(*a, *d, epsilon = 1e-12);
    }
    assert_eq!(res.exposure.data.shape(), res.noon_limit.data.shape());
    // pytest.approx at its defaults, rel 1e-6 and abs 1e-12.
    let lam_eff = 157.63 / 2.0;
    assert_abs_diff_eq!(
        res.effective_wavelength_nm,
        lam_eff,
        epsilon = pytest_tol(lam_eff, 1e-6, 1e-12)
    );
    let classical_res = 0.61 * 157.63 / 0.75;
    assert_abs_diff_eq!(
        res.classical_resolution_nm,
        classical_res,
        epsilon = pytest_tol(classical_res, 1e-6, 1e-12)
    );
    let noon_res = 0.61 * 157.63 / 1.5;
    assert_abs_diff_eq!(
        res.noon_limit_resolution_nm,
        noon_res,
        epsilon = pytest_tol(noon_res, 1e-6, 1e-12)
    );
    // res.flux == huv.quantum_flux_budget(157.63, 2): both dicts are FluxBudget's eight
    // fields (py_quantum.rs:28-45, 77-96).
    assert_eq!(res.flux, FluxBudget::new(157.63, 2));
    // res.status == "🧪" and len(res.notes) == 3: strings the binding writes
    // (py_quantum.rs:349-363), not ported.
}

#[test]
fn test_noon_ideal_image_fidelity_mixture_and_grid_check() {
    // Python: tests/python/test_quantum.py::test_noon_ideal_image_fidelity_mixture_and_grid_check
    let engine = noon_engine(2.0);
    let res = compute_noon_ideal_image(&engine, 2, 0.25).unwrap();
    // assert_allclose(exposure, 0.25 * noon_limit + 0.75 * classical ** 2, rtol=1e-12,
    // atol=1e-12); classical ** 2 is computed here as c * c.
    assert_eq!(res.exposure.data.shape(), res.classical.data.shape());
    for ((idx, &e), (&noon, &c)) in res
        .exposure
        .data
        .indexed_iter()
        .zip(res.noon_limit.data.iter().zip(res.classical.data.iter()))
    {
        let d = 0.25 * noon + 0.75 * (c * c);
        assert!(
            abs_diff_eq!(e, d, epsilon = allclose_tol(d, 1e-12, 1e-12)),
            "{idx:?}: exposure {e} vs mixture {d}"
        );
    }
    // N = 1 is classical imaging exactly.
    let one = compute_noon_ideal_image(&engine, 1, 1.0).unwrap();
    assert_eq!(one.noon_limit.data, one.classical.data);
    // pixel must be ≤ λ/(4·N·NA) = 13.1 nm for N = 4.
    // _noon_engine(pixel_nm=25.0).compute_noon_ideal_image(num_photons=4): fidelity at the
    // binding's default 1.0 (py_simulation.rs:388); the ValueError's message is the core
    // error's text (py_simulation.rs:414), which must match "pixel".
    let err = compute_noon_ideal_image(&noon_engine(25.0), 4, 1.0).unwrap_err();
    assert!(err.to_string().contains("pixel"), "{err}");
}

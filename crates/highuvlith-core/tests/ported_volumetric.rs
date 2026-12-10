//! Ported from the Python package's tests/python/test_volumetric.py: the tests whose Rust counterpart was weaker or checked something else.
//!
//! Each test makes the core calls the Python binding (crates/highuvlith-py/src/py_volumetric.rs,
//! py_config.rs) and the Python layer (python/highuvlith/api.py) made, with every default they
//! supplied written out. Tolerances are the Python ones: `pytest.approx(e, rel=r)` passes when
//! `|a - e| <= max(r·|e|, 1e-12)`, `pytest.approx(e, abs=t)` when `|a - e| <= t`, and
//! `np.testing.assert_allclose(a, d, rtol, atol)` when `|a - d| <= atol + rtol·|d|` (rtol
//! default 1e-7, atol default 0).

use approx::assert_abs_diff_eq;
use highuvlith_core::aerial::AerialImageEngine;
use highuvlith_core::interference::{self, ExposureKinetics, InterferenceSetup};
use highuvlith_core::mask::{LineOrientation, Mask};
use highuvlith_core::metrics;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::resist::{
    CarParams, CarPebResult, DevelopmentModel, DiffusionBoundary, PebDiffusion, ResistParams,
};
use highuvlith_core::source::{LithographySource, SourceKind, VuvSource};
use highuvlith_core::thinfilm::FilmStack;
use highuvlith_core::types::{Complex64, Grid3D, GridConfig};
use highuvlith_core::volumetric::{
    self, DeveloperDepletion, DevelopmentOptions, LevelSetConfig, PebModel, SurfaceInhibition,
    VolumetricExposureConfig, VolumetricLatentImage,
};

/// `huv.ResistConfig(...)`: the binding's constructor (py_config.rs:2345-2395) with its
/// defaults `thickness_nm=150.0, dill_a=0.2, dill_b=0.45, dill_c=0.02, peb_diffusion_nm=30.0,
/// model="mack"`; `"mack"` is `DevelopmentModel::default()` and `"threshold"` is
/// `Threshold { threshold: 0.5 }` (py_config.rs:2375-2376).
fn resist_config(
    thickness_nm: f64,
    dill_a: f64,
    dill_b: f64,
    dill_c: f64,
    development: DevelopmentModel,
) -> ResistParams {
    ResistParams {
        thickness_nm,
        dill_a,
        dill_b,
        dill_c,
        peb_diffusion_nm: 30.0,
        development,
    }
}

/// `huv.ResistConfig()` (all binding defaults, Mack model).
fn default_resist() -> ResistParams {
    resist_config(150.0, 0.2, 0.45, 0.02, DevelopmentModel::default())
}

/// `huv.ResistConfig(model="threshold")`.
fn threshold_resist() -> ResistParams {
    resist_config(
        150.0,
        0.2,
        0.45,
        0.02,
        DevelopmentModel::Threshold { threshold: 0.5 },
    )
}

/// `huv.VolumetricResult.from_array(values, x_range, y_range, z_range)`: the binding builds
/// `Grid3D::new(nx, ny, nz, ...)` and replaces its data (py_volumetric.rs:78-92).
fn from_array(
    data: ndarray::Array3<f64>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    z_range: (f64, f64),
) -> Grid3D<f64> {
    let (nz, ny, nx) = data.dim();
    let mut grid = Grid3D::<f64>::new(nx, ny, nz, x_range, y_range, z_range).unwrap();
    grid.data = data;
    grid
}

/// The Python file's `_uniform_volume(value, nx=4, ny=4, nz=20, dx=5.0, dz=5.0)`.
fn uniform_volume(value: f64, nx: usize, ny: usize, nz: usize, dx: f64, dz: f64) -> Grid3D<f64> {
    from_array(
        ndarray::Array3::from_elem((nz, ny, nx), value),
        (0.0, nx as f64 * dx),
        (0.0, ny as f64 * dx),
        (0.0, nz as f64 * dz),
    )
}

/// The binding's `parse_inhibition` (py_volumetric.rs:381-388): validate the pair, and pass
/// `None` when it is a no-op (`surface_rate_ratio == 1` or `inhibition_depth_nm <= 0`).
fn parse_inhibition(
    surface_rate_ratio: f64,
    inhibition_depth_nm: f64,
) -> Option<SurfaceInhibition> {
    let inhibition = SurfaceInhibition::new(surface_rate_ratio, inhibition_depth_nm).unwrap();
    (surface_rate_ratio != 1.0 && inhibition_depth_nm > 0.0).then_some(inhibition)
}

/// `huv.develop_fast_marching(volume, resist, pixel_xy_nm, pixel_z_nm, surface_rate_ratio=1.0,
/// inhibition_depth_nm=0.0, lateral="reflecting")` (py_volumetric.rs:309-349).
fn develop_fast_marching(
    volume: &Grid3D<f64>,
    resist: &ResistParams,
    pixel_xy_nm: f64,
    pixel_z_nm: f64,
    surface_rate_ratio: f64,
    inhibition_depth_nm: f64,
) -> Grid3D<f64> {
    let options = DevelopmentOptions {
        surface_inhibition: parse_inhibition(surface_rate_ratio, inhibition_depth_nm),
        lateral_boundary: DiffusionBoundary::Reflecting,
    };
    let latent = VolumetricLatentImage {
        pac: volume.clone(),
    };
    volumetric::develop_fast_marching_with(&latent, resist, pixel_xy_nm, pixel_z_nm, &options)
        .unwrap()
}

/// `highuvlith.api.develop_level_set(volume, resist, dev_time_s, ...)` with the api's defaults
/// (api.py:1506-1521: `surface_rate_ratio=1.0, inhibition_depth_nm=0.0, lateral="periodic",
/// cfl=0.5, reinit_interval=4, band_cells=6.0, max_steps=2_000_000`), passed on unchanged to the
/// binding's `develop_level_set` (py_volumetric.rs:559-623).
fn develop_level_set(
    volume: &Grid3D<f64>,
    resist: &ResistParams,
    dev_time_s: f64,
    depletion: DeveloperDepletion,
) -> volumetric::LevelSetResult {
    let options = DevelopmentOptions {
        surface_inhibition: parse_inhibition(1.0, 0.0),
        lateral_boundary: DiffusionBoundary::Periodic,
    };
    let config = LevelSetConfig {
        dev_time_s,
        depletion,
        cfl: 0.5,
        reinit_interval: 4,
        band_cells: 6.0,
        max_steps: 2_000_000,
    };
    let latent = VolumetricLatentImage {
        pac: volume.clone(),
    };
    volumetric::develop_level_set(&latent, resist, &options, &config).unwrap()
}

/// `highuvlith.api.peb_gaussian(volume, lateral_nm, vertical_nm=..., vertical_surface_ratio=...,
/// vertical_decay_nm=...)` with `lateral="periodic"` (api.py:1574-1604) and no
/// `vertical_scale`, through the binding's glue (py_volumetric.rs:654-708): vertical length
/// defaults to the lateral one; a ratio and a decay together make the exponential depth profile
/// on the volume's own `nz` and z pixel.
fn peb_gaussian(
    volume: &Grid3D<f64>,
    lateral_nm: f64,
    vertical_nm: Option<f64>,
    profile: Option<(f64, f64)>,
) -> Grid3D<f64> {
    let mut peb = PebDiffusion::anisotropic(lateral_nm, vertical_nm.unwrap_or(lateral_nm));
    peb.lateral_boundary = DiffusionBoundary::Periodic;
    if let Some((ratio, decay)) = profile {
        assert!(decay.is_finite() && decay > 0.0);
        peb = peb.with_exponential_depth_profile(volume.nz(), volume.pixel_size_z(), ratio, decay);
    }
    let mut latent = VolumetricLatentImage {
        pac: volume.clone(),
    };
    volumetric::peb_diffuse_3d_anisotropic(&mut latent, &peb).unwrap();
    latent.pac
}

/// `numpy`'s `.min()`: NaN propagates (Rust's `f64::min` would skip it).
fn np_min<'a>(values: impl Iterator<Item = &'a f64>) -> f64 {
    values.fold(f64::INFINITY, |acc, &v| {
        if acc.is_nan() || v.is_nan() {
            f64::NAN
        } else {
            acc.min(v)
        }
    })
}

/// The Python file's module-scoped fixture `volumetric_setup`: the PAC volume and the resist.
struct VolumetricSetup {
    volume: Grid3D<f64>,
    resist: ResistParams,
}

const NZ: usize = 8;
const NY: usize = 32;
const NX: usize = 32;
const PIXEL_NM: f64 = 8.0;
const THICKNESS_NM: f64 = 150.0;

fn volumetric_setup() -> VolumetricSetup {
    // huv.SourceConfig.f2_laser(sigma=0.7): SourceKind::Vuv(VuvSource::f2_laser(0.7))
    // (py_config.rs:85-93).
    let source = SourceKind::Vuv(VuvSource::f2_laser(0.7).unwrap());
    // huv.OpticsConfig(numerical_aperture=0.75): the binding's defaults reduction=4.0,
    // flare_fraction=0.02 over ProjectionOptics::new (py_config.rs:1584-1615).
    let optics = ProjectionOptics {
        na: 0.75,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(0.75).unwrap()
    };
    // huv.MaskConfig.line_space(cd_nm=64.0, pitch_nm=128.0): orientation="vertical",
    // offset_nm=0.0 (py_config.rs:2185-2192).
    let mask = Mask::line_space_with(64.0, 128.0, LineOrientation::Vertical, 0.0).unwrap();
    // huv.GridConfig(size=32, pixel_nm=8.0) (py_config.rs:2649-2655).
    let grid = GridConfig::new(32, PIXEL_NM).unwrap();
    // huv.FilmStackConfig() is FilmStack::default() (py_config.rs:2454-2493: no layers or
    // substrate given, superstrate_n=1.0); film.set_substrate(1.65, 0.02) (py_config.rs:2505).
    let film = FilmStack {
        superstrate: Complex64::new(1.0, 0.0),
        substrate: Complex64::new(1.65, 0.02),
        ..FilmStack::default()
    };
    // huv.ResistConfig(thickness_nm=150.0, dill_a=0.5, dill_b=3.0, dill_c=0.03).
    let resist = resist_config(THICKNESS_NM, 0.5, 3.0, 0.03, DevelopmentModel::default());
    // huv.expose_volumetric(..., dose_mj_cm2=30.0, nz=8, n_defocus_planes=2, max_kernels=8):
    // the binding's other defaults dose_steps=1, base_defocus_nm=0.0, resist_layer=0, and the
    // wavelength from the source (py_volumetric.rs:234-298).
    let config = VolumetricExposureConfig {
        dose_mj_cm2: 30.0,
        nz: NZ,
        n_defocus_planes: 2,
        dose_steps: 1,
        base_defocus_nm: 0.0,
        resist_layer: 0,
    };
    let engine = AerialImageEngine::new(&source, &optics, grid, 8).unwrap();
    let latent = volumetric::expose_volumetric(
        &engine,
        &mask,
        &film,
        &resist,
        source.wavelength_nm(),
        &config,
    )
    .unwrap();
    VolumetricSetup {
        volume: latent.pac,
        resist,
    }
}

#[test]
fn height_map_from_depth_map() {
    // Python: tests/python/test_volumetric.py::test_height_map_from_depth_map
    // `vol.depth_map(threshold=0.5)` is develop_depth_map on the volume as a PAC latent image
    // (py_volumetric.rs:150-157). The Python `isinstance(hm, huv.HeightMapResult)` is a binding
    // type check and has no counterpart here.
    let s = volumetric_setup();
    let latent = VolumetricLatentImage {
        pac: s.volume.clone(),
    };
    let hm = volumetric::develop_depth_map(&latent, 0.5);
    assert_eq!(hm.data.dim(), (NY, NX));
    // `hm.x_nm` / `hm.y_nm` have one entry per column / row (py_volumetric.rs:193-204).
    assert_eq!(hm.nx(), NX);
    assert_eq!(hm.ny(), NY);
    // Development depth cannot exceed the resist thickness.
    for &v in hm.data.iter() {
        assert!(v >= 0.0, "{v}");
        assert!(v <= THICKNESS_NM + 1e-9, "{v}");
    }
}

#[test]
fn expose_volumetric_bounds_and_depth_trend() {
    // Python: tests/python/test_volumetric.py::test_expose_volumetric_bounds_and_depth_trend
    let s = volumetric_setup();
    let values = &s.volume.data;
    // PAC concentration stays in [0, 1].
    for &v in values.iter() {
        assert!(v >= 0.0, "{v}");
        assert!(v <= 1.0, "{v}");
    }
    // Deeper slices are less exposed (higher PAC) for an absorbing stack: the per-slice mean PAC
    // increases monotonically with depth (`values.mean(axis=(1, 2))`).
    let slice_means: Vec<f64> = values
        .outer_iter()
        .map(|slice| slice.mean().unwrap())
        .collect();
    assert_eq!(slice_means.len(), NZ);
    assert!(
        slice_means[0] < slice_means[NZ - 1],
        "slice means {slice_means:?}"
    );
    for w in slice_means.windows(2) {
        assert!(w[1] - w[0] >= -1e-9, "slice means {slice_means:?}");
    }
}

#[test]
fn fast_marching_and_height_map() {
    // Python: tests/python/test_volumetric.py::test_fast_marching_and_height_map
    let s = volumetric_setup();
    let times = develop_fast_marching(
        &s.volume,
        &s.resist,
        PIXEL_NM,
        THICKNESS_NM / NZ as f64,
        1.0,
        0.0,
    );
    assert_eq!(times.data.dim(), (NZ, NY, NX));
    // Every voxel is reached (connected grid) with a finite, non-negative time.
    for &t in times.data.iter() {
        assert!(t.is_finite(), "{t}");
        assert!(t >= 0.0, "{t}");
    }
    // huv.height_map_from_times(times, dev_time_s=2.0) (py_volumetric.rs:353-363). Not ported:
    // `isinstance(hm, huv.HeightMapResult)`, the binding's wrapper type.
    let hm = volumetric::height_map_from_times(&times, 2.0);
    assert_eq!(hm.data.dim(), (NY, NX));
    for &h in hm.data.iter() {
        assert!(h >= 0.0, "{h}");
        assert!(h <= THICKNESS_NM + 1e-9, "{h}");
    }
}

#[test]
fn interference_two_beam_period() {
    // Python: tests/python/test_volumetric.py::test_interference_two_beam_period
    // huv.simulate_interference("two_beam", ...) through api.simulate_interference (api.py:641)
    // to the binding (py_volumetric.rs:1304-1375): preset, Grid3D over (0, span) on each axis,
    // setup.intensity, then interference::expose with one-photon kinetics (two_photon=False).
    let (wavelength, half_angle_deg, x_span, nx) = (200.0, 30.0, 1000.0, 128);
    let setup = InterferenceSetup::two_beam(wavelength, 1.0, half_angle_deg).unwrap();
    let mut grid = Grid3D::<f64>::new(nx, 4, 4, (0.0, x_span), (0.0, 32.0), (0.0, 64.0)).unwrap();
    setup.intensity(&mut grid);
    let vol = interference::expose(&grid, 1.0, 0.01, ExposureKinetics::OnePhoton);
    assert_eq!(vol.data.dim(), (4, 4, nx));

    // Period from the dominant FFT mode of a single row. Expected fringe period is
    // lambda / (2 sin theta_air) = 200 / (2 * 0.5) = 200 nm. numpy's rfft magnitude is computed
    // here as a direct DFT over the rfft bins 0..=nx/2; the first maximum wins, as with argmax.
    let row: Vec<f64> = (0..nx).map(|j| vol.data[[0, 0, j]]).collect();
    let mean = row.iter().sum::<f64>() / nx as f64;
    let centred: Vec<f64> = row.iter().map(|v| v - mean).collect();
    let spectrum: Vec<f64> = (0..=nx / 2)
        .map(|k| {
            let (re, im) = centred
                .iter()
                .enumerate()
                .fold((0.0, 0.0), |(re, im), (j, v)| {
                    let phase = -2.0 * std::f64::consts::PI * (j * k) as f64 / nx as f64;
                    (re + v * phase.cos(), im + v * phase.sin())
                });
            re.hypot(im)
        })
        .collect();
    let mut k = 1;
    for (i, &a) in spectrum.iter().enumerate().skip(1) {
        if a > spectrum[k] {
            k = i;
        }
    }
    let measured_period = x_span / k as f64;
    assert_abs_diff_eq!(measured_period, 200.0, epsilon = 10.0);
}

#[test]
fn interference_two_photon_less_consumed() {
    // Python: tests/python/test_volumetric.py::test_interference_two_photon_less_consumed
    let run = |kinetics| {
        let setup = InterferenceSetup::three_beam_hex(200.0, 1.5, 20.0).unwrap();
        let mut grid =
            Grid3D::<f64>::new(16, 16, 4, (0.0, 400.0), (0.0, 400.0), (0.0, 50.0)).unwrap();
        setup.intensity(&mut grid);
        interference::expose(&grid, 2.0, 0.5, kinetics)
    };
    let one = run(ExposureKinetics::OnePhoton);
    let two = run(ExposureKinetics::TwoPhoton);
    // Two-photon (I^2) kinetics sharpen the lattice: bright antinodes (I > 1) are consumed more
    // completely, so the minimum PAC is lower than one-photon.
    let (min_one, min_two) = (np_min(one.data.iter()), np_min(two.data.iter()));
    assert!(
        min_two < min_one,
        "two-photon {min_two}, one-photon {min_one}"
    );
}

#[test]
fn level_set_planar_front_is_exact() {
    // Python: tests/python/test_volumetric.py::test_level_set_planar_front_is_exact
    // Fully exposed resist, threshold model (1000 nm/s): the front is planar and arrives at
    // depth z at t = z / R exactly.
    let vol = uniform_volume(0.0, 4, 4, 20, 5.0, 5.0);
    let resist = threshold_resist();
    let result = develop_level_set(&vol, &resist, 0.08, DeveloperDepletion::None);
    let mut reached = 0usize;
    for k in 0..vol.nz() {
        let t = result.arrival_times.data[[k, 1, 1]];
        let expected = vol.z_at(k) / 1000.0;
        if expected < 0.08 {
            reached += 1;
            // assert_allclose(rtol=1e-9): |t - e| <= 1e-9 |e|.
            assert_abs_diff_eq!(t, expected, epsilon = 1e-9 * expected.abs());
        } else {
            assert!(t.is_infinite(), "slice {k}: {t}");
        }
    }
    // pytest.approx(80.0, rel=1e-9).
    assert_abs_diff_eq!(
        result.dissolved_thickness_nm,
        80.0,
        epsilon = f64::max(1e-9 * 80.0, 1e-12)
    );
    // `result.height_map()` (py_volumetric.rs:507-511).
    assert_eq!(result.height_map().data.dim(), (4, 4));
    // `result.developed()` at the end of development (py_volumetric.rs:516-521).
    let developed = volumetric::developed_indicator(&result.arrival_times, result.dev_time_s);
    assert_eq!(developed.data.sum(), (reached * 16) as f64);
}

#[test]
fn surface_inhibition_rate_and_top_arrival() {
    // Python: tests/python/test_volumetric.py::test_surface_inhibition_rate_and_top_arrival
    // The Python test's last check, that `lateral="sideways"` raises ValueError, is the binding's
    // `parse_lateral` (py_volumetric.rs:370-378): core's DiffusionBoundary cannot name it, so it
    // is not ported.
    let vol = uniform_volume(0.0, 4, 4, 40, 5.0, 2.0);
    let resist = default_resist(); // Mack: R(m = 0) = rmax + rmin = 100.1 nm/s
                                   // `development_rate(vol, resist, surface_rate_ratio=0.1, inhibition_depth_nm=10.0)`
                                   // (py_volumetric.rs:627-645).
    let latent = VolumetricLatentImage { pac: vol.clone() };
    let rate =
        volumetric::development_rate_volume(&latent, &resist, parse_inhibition(0.1, 10.0).as_ref())
            .unwrap();
    for k in 0..vol.nz() {
        let expected = 100.1 * (1.0 - 0.9 * (-vol.z_at(k) / 10.0).exp());
        // assert_allclose(rtol=1e-12).
        assert_abs_diff_eq!(
            rate.data[[k, 0, 0]],
            expected,
            epsilon = 1e-12 * expected.abs()
        );
    }

    let fresh = develop_fast_marching(&vol, &resist, 5.0, 2.0, 1.0, 0.0);
    let inhibited = develop_fast_marching(&vol, &resist, 5.0, 2.0, 0.1, 10.0);
    // Top voxel: seeded at (dz/2) / R, so the ratio is 1 / f_inh(1 nm).
    let f_top = 1.0 - 0.9 * (-0.1f64).exp();
    let ratio = inhibited.data[[0, 1, 1]] / fresh.data[[0, 1, 1]];
    // pytest.approx(1 / f_top, rel=1e-9).
    assert_abs_diff_eq!(
        ratio,
        1.0 / f_top,
        epsilon = f64::max(1e-9 * (1.0 / f_top).abs(), 1e-12)
    );
    for (a, b) in inhibited.data.iter().zip(fresh.data.iter()) {
        assert!(a >= b, "inhibited {a} < fresh {b}");
    }
}

#[test]
fn level_set_exponential_developer_ageing() {
    // Python: tests/python/test_volumetric.py::test_level_set_exponential_developer_ageing
    // The Python test's last check, that depletion="exponential" without a time constant raises
    // ValueError, is the binding's `parse_depletion` (py_volumetric.rs:391-416): core's
    // DeveloperDepletion::Exponential cannot be built without one, so it is not ported.
    let vol = uniform_volume(0.0, 4, 4, 20, 5.0, 5.0);
    let resist = threshold_resist();
    let (tau, t_end) = (0.02, 0.05);
    let result = develop_level_set(
        &vol,
        &resist,
        t_end,
        DeveloperDepletion::Exponential {
            time_constant_s: tau,
        },
    );
    let expected_factor = (-t_end / tau).exp();
    // pytest.approx(exp(-t_end / tau), rel=1e-12).
    assert_abs_diff_eq!(
        result.final_rate_factor,
        expected_factor,
        epsilon = f64::max(1e-12 * expected_factor.abs(), 1e-12)
    );
    // Planar front: depth z reached at t = -tau ln(1 - z / (R tau)).
    let limit = tau * (1.0 - (-t_end / tau).exp());
    for k in 0..vol.nz() {
        let t = result.arrival_times.data[[k, 1, 1]];
        let pseudo = vol.z_at(k) / 1000.0;
        if pseudo < limit {
            let expected = -tau * (1.0 - pseudo / tau).ln();
            // assert_allclose(rtol=1e-9).
            assert_abs_diff_eq!(t, expected, epsilon = 1e-9 * expected.abs());
        } else {
            assert!(t.is_infinite(), "slice {k}: {t}");
        }
    }
}

#[test]
fn peb_gaussian_anisotropic_moments() {
    // Python: tests/python/test_volumetric.py::test_peb_gaussian_anisotropic_moments
    // The Python check that a depth profile given only `vertical_surface_ratio` raises
    // ValueError is the binding's argument match (py_volumetric.rs:695-700), not ported.
    let (n, nz, dx, dz) = (32usize, 32usize, 2.0, 1.0);
    let mut values = ndarray::Array3::<f64>::zeros((nz, n, n));
    values[[nz / 2, n / 2, n / 2]] = 1.0;
    let vol = from_array(
        values,
        (0.0, n as f64 * dx),
        (0.0, n as f64 * dx),
        (0.0, nz as f64 * dz),
    );
    let baked = peb_gaussian(&vol, 6.0, Some(3.0), None).data;
    // pytest.approx(1.0, rel=1e-12).
    assert_abs_diff_eq!(baked.sum(), 1.0, epsilon = 1e-12);
    // (baked.sum(axis=(1, 2)) * z**2).sum() and (baked.sum(axis=(0, 1)) * x**2).sum().
    let z_moment: f64 = (0..nz)
        .map(|k| {
            let z = (k as f64 - (nz / 2) as f64) * dz;
            baked.index_axis(ndarray::Axis(0), k).sum() * z * z
        })
        .sum();
    let x_moment: f64 = (0..n)
        .map(|j| {
            let x = (j as f64 - (n / 2) as f64) * dx;
            baked.index_axis(ndarray::Axis(2), j).sum() * x * x
        })
        .sum();
    assert_abs_diff_eq!(z_moment, 9.0, epsilon = 1e-6 * 9.0);
    assert_abs_diff_eq!(x_moment, 36.0, epsilon = 1e-6 * 36.0);

    // Vertical-only diffusion leaves an x-only pattern untouched.
    let stripes =
        ndarray::Array3::from_shape_fn((4, n, n), |(_, _, j)| if j % 8 < 4 { 1.0 } else { 0.0 });
    let svol = from_array(
        stripes.clone(),
        (0.0, n as f64 * dx),
        (0.0, n as f64 * dx),
        (0.0, 20.0),
    );
    let vertical_only = peb_gaussian(&svol, 0.0, Some(5.0), None).data;
    for (a, d) in vertical_only.iter().zip(stripes.iter()) {
        // assert_allclose(atol=1e-12) with numpy's default rtol=1e-7.
        assert_abs_diff_eq!(*a, *d, epsilon = 1e-12 + 1e-7 * d.abs());
    }
    let graded = peb_gaussian(&svol, 2.0, None, Some((3.0, 5.0))).data;
    // pytest.approx(stripes.sum(), rel=1e-12).
    let mass = stripes.sum();
    assert_abs_diff_eq!(
        graded.sum(),
        mass,
        epsilon = f64::max(1e-12 * mass.abs(), 1e-12)
    );
}

#[test]
fn cd_at_z_returns_per_slice() {
    // Python: tests/python/test_volumetric.py::test_cd_at_z_returns_per_slice
    // `vol.cd_at_z(threshold=0.5)` is core's `metrics::cd_at_z` on the volume
    // (crates/highuvlith-py/src/py_volumetric.rs:143-145). Not ported: `isinstance(cds, list)`,
    // the binding's conversion of the Vec into a Python list.
    let s = volumetric_setup();
    let cds = metrics::cd_at_z(&s.volume, 0.5);
    assert_eq!(cds.len(), NZ);
    // Entries are either None or a positive width.
    for c in &cds {
        assert!(c.is_none_or(|w| w > 0.0), "{cds:?}");
    }
}

/// `huv.develop_fast_marching(volume, resist, pixel_xy_nm, pixel_z_nm, surface_rate_ratio,
/// inhibition_depth_nm, lateral)` with the lateral boundary given (py_volumetric.rs:309-349).
fn develop_fast_marching_lateral(
    volume: &Grid3D<f64>,
    resist: &ResistParams,
    pixel_xy_nm: f64,
    pixel_z_nm: f64,
    lateral_boundary: DiffusionBoundary,
) -> Grid3D<f64> {
    // The binding's defaults `surface_rate_ratio=1.0, inhibition_depth_nm=0.0`
    // (py_volumetric.rs:315-316).
    let options = DevelopmentOptions {
        surface_inhibition: parse_inhibition(1.0, 0.0),
        lateral_boundary,
    };
    let latent = VolumetricLatentImage {
        pac: volume.clone(),
    };
    volumetric::develop_fast_marching_with(&latent, resist, pixel_xy_nm, pixel_z_nm, &options)
        .unwrap()
}

/// numpy's `median`: NaN when any value is NaN, else the middle value, or the mean of the two
/// middle values for an even count.
fn np_median(mut values: Vec<f64>) -> f64 {
    assert!(!values.is_empty());
    if values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

#[test]
fn level_set_agrees_with_fast_marching() {
    // Python: tests/python/test_volumetric.py::test_level_set_agrees_with_fast_marching
    // Not ported: the last check, that `develop_fast_marching(vol, resist, 8.0, dz)` equals the
    // same call with `surface_rate_ratio=1.0, inhibition_depth_nm=0.0, lateral="reflecting"`
    // spelled out. Those are the binding's defaults (py_volumetric.rs:315-317), so both calls
    // reach core with the same arguments; core keeps no default of its own to compare.
    let s = volumetric_setup();
    let dz = THICKNESS_NM / NZ as f64;
    let t_end = 30.0;
    // `huv.develop_fast_marching(vol, resist, pixel_xy_nm=8.0, pixel_z_nm=dz, lateral="periodic")`.
    let fmm = develop_fast_marching_lateral(
        &s.volume,
        &s.resist,
        PIXEL_NM,
        dz,
        DiffusionBoundary::Periodic,
    );
    // `develop_level_set(vol, resist, dev_time_s=t_end, lateral="periodic")`: the api's
    // `depletion="none"` (api.py:1514).
    let ls = develop_level_set(&s.volume, &s.resist, t_end, DeveloperDepletion::None);
    let (a, b) = (&fmm.data, &ls.arrival_times.data);
    // Added: the two volumes have one shape (numpy compares them element by element).
    assert_eq!(a.dim(), b.dim());
    // `both = (a <= 0.9 * t_end) & np.isfinite(b)`; `rel = |a - b| / a` over `both`.
    let rel: Vec<f64> = a
        .iter()
        .zip(b.iter())
        .filter(|(&a, &b)| a <= 0.9 * t_end && b.is_finite())
        .map(|(&a, &b)| (a - b).abs() / a)
        .collect();
    assert!(rel.len() > 100, "{} voxels in both", rel.len());
    let median = np_median(rel);
    assert!(median < 0.05, "median relative difference {median}");
}

/// `highuvlith.api.peb_car(volume, ...)` (api.py:1607-1647) through the binding's `peb_car`
/// (py_volumetric.rs:796-851): `CarParams` from the arguments, then `apply_peb` with the
/// chemically amplified model on the volume as the latent image. Returns the protected volume
/// (`.protected`) and the bake's state (`.acid`, `.quencher`, `.neutralized_total`).
#[allow(clippy::too_many_arguments)]
fn peb_car(
    volume: &Grid3D<f64>,
    peb_time_s: f64,
    k_amp: f64,
    k_quench: f64,
    quencher: f64,
    acid_diffusivity_nm2_s: f64,
    quencher_diffusivity_nm2_s: f64,
    vertical_ratio: f64,
    lateral_boundary: DiffusionBoundary,
    max_time_step_s: Option<f64>,
) -> (Grid3D<f64>, CarPebResult) {
    let params = CarParams {
        peb_time_s,
        k_amp_per_s: k_amp,
        k_quench_per_s: k_quench,
        quencher_initial: quencher,
        acid_diffusivity_nm2_s,
        quencher_diffusivity_nm2_s,
        vertical_diffusivity_ratio: vertical_ratio,
        lateral_boundary,
        max_time_step_s,
    };
    let mut latent = VolumetricLatentImage {
        pac: volume.clone(),
    };
    let state = volumetric::apply_peb(&mut latent, &PebModel::ChemicallyAmplified(params))
        .unwrap()
        .expect("the CAR bake returns its state");
    (latent.pac, state)
}

/// `peb_car(volume, quencher=q)` with the api's other defaults `peb_time_s=60.0, k_amp=0.1,
/// k_quench=10.0, acid_diffusivity_nm2_s=2.0, quencher_diffusivity_nm2_s=0.5,
/// vertical_ratio=1.0, lateral="periodic", max_time_step_s=None` (api.py:1610-1618).
fn peb_car_quencher(volume: &Grid3D<f64>, quencher: f64) -> (Grid3D<f64>, CarPebResult) {
    peb_car(
        volume,
        60.0,
        0.1,
        10.0,
        quencher,
        2.0,
        0.5,
        1.0,
        DiffusionBoundary::Periodic,
        None,
    )
}

/// `np.random.default_rng(7).uniform(0.2, 1.0, size=(4, 8, 8))`, printed with `repr` by numpy
/// 2.4.2 under Python 3.14.
#[rustfmt::skip]
const RNG_7_UNIFORM_0P2_1: [[[f64; 8]; 8]; 4] = [
    [
        [0.7000763732837336, 0.9177710407756604, 0.8205485521961549, 0.3801657519924735, 0.44013302792898035, 0.8988427563170096, 0.2042122436524598, 0.8569827347062131],
        [0.837655543001637, 0.5743479622749766, 0.44242594145545083, 0.42274048968061867, 0.4038956701232997, 0.5560610447061173, 0.6036386071663626, 0.6427978816595941],
        [0.9964002267475142, 0.8341295353710025, 0.6977433835529302, 0.991168118145508, 0.37224695858847917, 0.3281696270862757, 0.6900316834184247, 0.2351536063691067],
        [0.22854422301887692, 0.6119110562170963, 0.5729648202602313, 0.9337342185542818, 0.7033810035928084, 0.6112941172796111, 0.5974987483148034, 0.3980119376218647],
        [0.2094352204340047, 0.35392171518824855, 0.7536256967054714, 0.36048537918959617, 0.49562904848176537, 0.20298739364166077, 0.8640381838413965, 0.3235688648491519],
        [0.4140794436510284, 0.9042657231846629, 0.6078326478947386, 0.8777201970926956, 0.7117737335540211, 0.7934167578894857, 0.27319648405043656, 0.632915057101191],
        [0.60621778904028, 0.8970715013543046, 0.4890112472113261, 0.6785472537657705, 0.2474013138764029, 0.510105440888583, 0.4584290770065653, 0.3201597832563615],
        [0.8530704830552606, 0.50355693724025, 0.9829983075289773, 0.6719933544084883, 0.684045003063881, 0.7103972646306658, 0.7411601950502307, 0.320630415334695],
    ],
    [
        [0.5522507737505501, 0.39165116946361866, 0.5219986384831853, 0.2773632751453965, 0.9742624408390572, 0.372003229884704, 0.737412130089028, 0.44033606518325624],
        [0.8992616209196036, 0.729771790670763, 0.3052926526466446, 0.8760594566996424, 0.9559585369159836, 0.9231334305567415, 0.6557753182874219, 0.31636796300874154],
        [0.3539707959746659, 0.9423245477956196, 0.641861190133811, 0.34444199875912934, 0.907245515357176, 0.7132573641779847, 0.6557554195790464, 0.5010302689039361],
        [0.5287642257257039, 0.3915913701454759, 0.2304458293529913, 0.9009750464874169, 0.5741841734512769, 0.6381081593709883, 0.4577306478241801, 0.8010599358839423],
        [0.2201574966414083, 0.4977482180521632, 0.22428023550728932, 0.29831368176400747, 0.9737185883178943, 0.7262085840308116, 0.5425761971115851, 0.6189920863283843],
        [0.8982473668518196, 0.47536853359682096, 0.6722327858317718, 0.746947498671635, 0.4843310216188097, 0.6152787891967921, 0.8121979066228181, 0.9273434511924402],
        [0.32084982246145244, 0.9467355138459429, 0.20414309265234573, 0.8023820028782032, 0.8484214642537962, 0.30941124123406527, 0.5351229207305481, 0.8522050223960366],
        [0.2114169517476885, 0.7027695582930327, 0.8344189264784273, 0.6104028662577669, 0.7806795364408697, 0.3811387861577153, 0.3588169183941383, 0.4905015604402813],
    ],
    [
        [0.34352482205371726, 0.4768491512899828, 0.9584992491286518, 0.6586661740888968, 0.4720544539366719, 0.4172196958470282, 0.9616315925660178, 0.5555825677176907],
        [0.9843158007044717, 0.6124181352850169, 0.6169329032209792, 0.9172324189728007, 0.7942139345720317, 0.6645222910822581, 0.5413196030690067, 0.9025502875346244],
        [0.5293169199255108, 0.938207660934774, 0.25497228169748926, 0.5439974895209304, 0.6156118559022872, 0.9607505564654799, 0.40079939733180653, 0.8448313178096871],
        [0.7411769599988748, 0.7736687234248985, 0.7036977462721629, 0.9772485667692641, 0.4661451673690599, 0.5186204477434965, 0.36232940177081296, 0.2405632442178164],
        [0.37032655598027137, 0.9323715176991266, 0.8721350537267117, 0.2899245931940632, 0.6830232202534923, 0.5833571959116999, 0.6757478963906229, 0.7274200052872506],
        [0.44532759271109756, 0.9690806757891656, 0.5726720280488999, 0.7024806838919255, 0.7081809471197706, 0.34711151720775296, 0.24949233452509934, 0.52921345879838],
        [0.811224070750775, 0.8521774306334174, 0.7839913992016521, 0.2905639620201784, 0.9306838892248365, 0.8416292623978271, 0.9021530933196269, 0.6186433223801419],
        [0.932508348080586, 0.23732179036310974, 0.2242310671452816, 0.21617245868491752, 0.40221494236196514, 0.3988558185671863, 0.35000266748477327, 0.6536446547083166],
    ],
    [
        [0.2311886728264363, 0.6723102942678815, 0.33280892243777366, 0.7422989668538476, 0.2168602835551129, 0.4484561576425559, 0.9506730294916912, 0.6307171039017958],
        [0.8492699221974007, 0.7264208652893807, 0.688600628490821, 0.3530021440679179, 0.6595157986062449, 0.23174913476720002, 0.8413315240734986, 0.9680567336209409],
        [0.8832072570734762, 0.24056771677284897, 0.4709280667041748, 0.45440255828982584, 0.290173593378296, 0.7012894554624969, 0.8379665402930667, 0.4509771776017951],
        [0.8902473879349878, 0.8377015302769037, 0.30331035317945987, 0.8134873253905243, 0.9060965759215347, 0.35782605586539723, 0.6589129435988186, 0.7109999728176823],
        [0.68746740599408, 0.2769965421024348, 0.7289531688119594, 0.705563779743615, 0.8591083912016115, 0.8428101593042627, 0.46173456634612453, 0.7776378663412431],
        [0.8938187100578848, 0.9143582065526317, 0.3292098615575994, 0.2213618800690277, 0.7206459547377829, 0.3717410181950107, 0.6509677794136555, 0.9558436238454728],
        [0.5034556994020541, 0.4022196403074454, 0.5652080399694955, 0.725795130616587, 0.28087917428372705, 0.5044678108004342, 0.3069769510708182, 0.7299569772914031],
        [0.8644420258105472, 0.501483025127026, 0.49737916221953465, 0.6316173271579477, 0.3720462237104749, 0.3979276732934167, 0.4638818266259313, 0.565940558510574],
    ],
];

#[test]
fn peb_car_exact_limit_and_mass_balance() {
    // Python: tests/python/test_volumetric.py::test_peb_car_exact_limit_and_mass_balance
    // The random volume is numpy's, copied in as `RNG_7_UNIFORM_0P2_1`. The sums here are
    // ndarray's; they differ from numpy's in the last digits (ran: `acid0` is
    // 101.69002546880469 here and 101.69002546880468 from numpy 2.4.2), far inside rel 1e-10.
    let m_exp = ndarray::Array3::from_shape_fn((4, 8, 8), |(k, i, j)| RNG_7_UNIFORM_0P2_1[k][i][j]);
    let vol = from_array(m_exp.clone(), (0.0, 16.0), (0.0, 16.0), (0.0, 20.0));

    // No quencher, no diffusion: m = exp(-k_amp (1 - m_exp) t) exactly.
    // `peb_car(vol, peb_time_s=30.0, k_amp=0.2, quencher=0.0, acid_diffusivity_nm2_s=0.0,
    // quencher_diffusivity_nm2_s=0.0)`, the other arguments at the api's defaults.
    let (exact, _) = peb_car(
        &vol,
        30.0,
        0.2,
        10.0,
        0.0,
        0.0,
        0.0,
        1.0,
        DiffusionBoundary::Periodic,
        None,
    );
    assert_eq!(exact.data.dim(), m_exp.dim());
    for (a, m) in exact.data.iter().zip(m_exp.iter()) {
        let d = (-0.2 * (1.0 - m) * 30.0).exp();
        // assert_allclose(rtol=1e-12), atol 0.
        assert!((a - d).abs() <= 1e-12 * d.abs(), "{a} vs {d}");
    }

    // Coupled bake: acid + neutralized = initial acid, and (acid - quencher) is conserved by the
    // 1:1 neutralization. `peb_car(vol, quencher=0.2)`.
    let (protected, coupled) = peb_car_quencher(&vol, 0.2);
    let acid0 = m_exp.mapv(|m| 1.0 - m).sum();
    // pytest.approx(acid0, rel=1e-10).
    assert_abs_diff_eq!(
        coupled.acid.sum() + coupled.neutralized_total,
        acid0,
        epsilon = f64::max(1e-10 * acid0.abs(), 1e-12)
    );
    let conserved = acid0 - 0.2 * m_exp.len() as f64;
    assert_abs_diff_eq!(
        coupled.acid.sum() - coupled.quencher.sum(),
        conserved,
        epsilon = f64::max(1e-10 * conserved.abs(), 1e-12)
    );
    for &p in protected.data.iter() {
        assert!((0.0..=1.0).contains(&p), "{p}");
    }
    // `peb_car(vol, quencher=0.4)`: more base leaves more of the resist protected.
    let (more_base, _) = peb_car_quencher(&vol, 0.4);
    let (more, less) = (
        more_base.data.mean().unwrap(),
        protected.data.mean().unwrap(),
    );
    assert!(more > less, "quencher 0.4: {more}, quencher 0.2: {less}");
}

#[test]
fn volumetric_result_from_array_round_trip() {
    // Python: tests/python/test_volumetric.py::test_volumetric_result_from_array_round_trip
    // `VolumetricResult.from_array` (py_volumetric.rs:78-92) is `Grid3D::new` with its data
    // replaced; `from_array` here does the same. Not ported:
    // `np.testing.assert_array_equal(vol.values, values)`, the binding's copy of the array into
    // the grid and its read-only view of it (py_volumetric.rs:86-90, 96-99), which core does not
    // touch.
    let values = ndarray::Array3::from_shape_fn((2, 3, 4), |(k, i, j)| (k * 12 + i * 4 + j) as f64);
    let vol = from_array(values, (0.0, 8.0), (-3.0, 3.0), (0.0, 20.0));
    // `vol.shape` is `(nz, ny, nx)` (py_volumetric.rs:135-138).
    assert_eq!((vol.nz(), vol.ny(), vol.nx()), (2, 3, 4));
    // `vol.x_nm` / `vol.z_nm` are the cell centres `x_at` / `z_at` (py_volumetric.rs:102-106,
    // 116-120); assert_allclose with numpy's default rtol=1e-7, atol 0.
    let x: Vec<f64> = (0..vol.nx()).map(|j| vol.x_at(j)).collect();
    let z: Vec<f64> = (0..vol.nz()).map(|k| vol.z_at(k)).collect();
    for (got, want) in [(x, vec![1.0, 3.0, 5.0, 7.0]), (z, vec![5.0, 15.0])] {
        assert_eq!(got.len(), want.len(), "{got:?}");
        for (a, d) in got.iter().zip(want.iter()) {
            assert!((a - d).abs() <= 1e-7 * d.abs(), "{got:?} vs {want:?}");
        }
    }
    // `from_array(values, (1.0, 0.0), (0.0, 1.0), (0.0, 1.0))` raises ValueError: core refuses
    // the reversed x range.
    assert!(Grid3D::<f64>::new(4, 3, 2, (1.0, 0.0), (0.0, 1.0), (0.0, 1.0)).is_err());
}

#[test]
fn volumetric_result_shape_and_coords() {
    // Python: tests/python/test_volumetric.py::test_volumetric_result_shape_and_coords
    // Not ported: `values.dtype == np.float64`, the binding's array type; core's volume is a
    // `Grid3D<f64>`.
    let vol = volumetric_setup().volume;
    // `vol.values` is a view of the grid's data (py_volumetric.rs:94-98) and `vol.shape` is
    // `(nz, ny, nx)` (py_volumetric.rs:134-138).
    assert_eq!(vol.data.dim(), (NZ, NY, NX));
    assert_eq!((vol.nz(), vol.ny(), vol.nx()), (NZ, NY, NX));
    // `vol.x_nm` / `y_nm` / `z_nm` are the cell centres `x_at` / `y_at` / `z_at`
    // (py_volumetric.rs:103-120).
    let x: Vec<f64> = (0..vol.nx()).map(|j| vol.x_at(j)).collect();
    let y: Vec<f64> = (0..vol.ny()).map(|i| vol.y_at(i)).collect();
    let z: Vec<f64> = (0..vol.nz()).map(|k| vol.z_at(k)).collect();
    assert_eq!((x.len(), y.len(), z.len()), (NX, NY, NZ));
    // z runs from the resist top downward, strictly increasing.
    assert!(z.windows(2).all(|w| w[1] - w[0] > 0.0), "{z:?}");
}

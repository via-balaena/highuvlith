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
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::resist::{DevelopmentModel, DiffusionBoundary, PebDiffusion, ResistParams};
use highuvlith_core::source::{LithographySource, SourceKind, VuvSource};
use highuvlith_core::thinfilm::FilmStack;
use highuvlith_core::types::{Complex64, Grid3D, GridConfig};
use highuvlith_core::volumetric::{
    self, DeveloperDepletion, DevelopmentOptions, LevelSetConfig, SurfaceInhibition,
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
    // huv.height_map_from_times(times, dev_time_s=2.0) (py_volumetric.rs:353-363).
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

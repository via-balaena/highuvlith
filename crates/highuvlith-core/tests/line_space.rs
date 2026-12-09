//! `simulate::LineSpace`: one call from a line/space grating to its image, contrast, CD, NILS
//! and process window, and the constructors it builds on (`VuvSource::new`,
//! `SchwarzschildObjective::new`, `AerialImageEngine::image_contrast`,
//! `LithographySource::derived_quantity`).
//!
//! Some are ported from the Python package's tests of `simulate_line_space` and
//! `process_window` (tests/python/test_api.py, test_api_highlevel.py): a ported test names the
//! one it replaces in its first comment.

use highuvlith_core::aerial::{AerialImageEngine, ImagingSettings};
use highuvlith_core::error::LithographyError;
use highuvlith_core::mask::Mask;
use highuvlith_core::metrics;
use highuvlith_core::optics::schwarzschild::SchwarzschildObjective;
use highuvlith_core::optics::vector::{IlluminationPolarization, VectorSettings};
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::process::ProcessWindow;
use highuvlith_core::simulate::{FocusExposure, LineSpace, WATER_INDEX_193};
use highuvlith_core::source::{IlluminationShape, LithographySource, VuvSource};
use highuvlith_core::source_models::lpp::LppSource;

/// The name of the parameter an error refuses, or a panic if it is not a refusal.
fn refused<T: std::fmt::Debug>(result: Result<T, LithographyError>) -> &'static str {
    match result {
        Err(LithographyError::InvalidParameter { name, .. }) => name,
        other => panic!("expected an InvalidParameter refusal, got {other:?}"),
    }
}

/// A refusal whole: the parameter it names, the value and the reason.
fn refusal<T: std::fmt::Debug>(
    result: Result<T, LithographyError>,
) -> (&'static str, f64, &'static str) {
    match result {
        Err(LithographyError::InvalidParameter {
            name,
            value,
            reason,
        }) => (name, value, reason),
        other => panic!("expected an InvalidParameter refusal, got {other:?}"),
    }
}

fn small(cd: f64, pitch: f64) -> LineSpace {
    LineSpace {
        grid_size: 64,
        pixel_nm: 4.0,
        ..LineSpace::new(cd, pitch)
    }
}

fn pixel_contrast(image: &ndarray::Array2<f64>) -> f64 {
    let (max, min) = image
        .iter()
        .fold((f64::MIN, f64::MAX), |(hi, lo), &v| (hi.max(v), lo.min(v)));
    (max - min) / (max + min)
}

#[test]
fn the_run_is_the_engine_s_own_image_and_metrics() {
    // The defaults: the F2 line (157.63 nm, 1.1 pm, 5 samples), σ 0.7, dry NA 0.75 (2 % flare),
    // a commensurate grid; contrast between the pixels, CD and NILS at 0.3 on the centre row.
    let run = small(65.0, 180.0);
    let result = run.simulate().unwrap();
    let source = VuvSource::f2_laser(0.7).unwrap();
    let optics = ProjectionOptics::new(0.75).unwrap();
    let mask = Mask::line_space(65.0, 180.0).unwrap();
    let grid = mask.commensurate_grid(64, 4.0).unwrap();
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid, ImagingSettings::default())
            .unwrap();
    let image = engine.compute(&mask, 0.0);
    assert_eq!(result.image.data, image.data);
    assert_eq!(result.grid.size, 64);
    assert_eq!(result.image_index, 1.0);
    assert_eq!(result.contrast, engine.image_contrast(&image));
    assert_eq!(
        engine.image_contrast(&image),
        metrics::image_extremes(&image, engine.intensity_cutoff_per_nm()).contrast
    );
    let x = metrics::pixel_centres(64, image.x_min_nm, image.x_max_nm);
    let row = metrics::centre_profile(&image.data);
    let dark = metrics::FeatureTone::Dark;
    assert_eq!(
        result.cd_nm,
        metrics::measure_cd_periodic(&row, &x, 0.3, dark)
    );
    assert_eq!(
        result.nils,
        metrics::nils_periodic(&row, &x, 0.3, dark, None)
    );
    assert!(result.contrast > 0.0 && result.cd_nm.is_some() && result.nils.is_some());
}

#[test]
fn vuv_source_new_is_the_f2_preset_at_any_line() {
    let a = VuvSource::new(157.63, 0.7, 1.1, 5).unwrap();
    let b = VuvSource::f2_laser(0.7).unwrap();
    assert_eq!(toml::to_string(&a).unwrap(), toml::to_string(&b).unwrap());
    let c = VuvSource::new(193.368, 0.5, 0.35, 7).unwrap();
    assert_eq!(
        (c.wavelength_nm, c.bandwidth_pm, c.spectral_samples),
        (193.368, 0.35, 7)
    );
    assert_eq!(
        VuvSource::new(193.0, 0.5, 0.0, 1).unwrap().bandwidth_pm,
        0.0
    );
    for (wavelength, bandwidth, samples, name) in [
        (0.0, 1.1, 5, "wavelength_nm"),
        (f64::NAN, 1.1, 5, "wavelength_nm"),
        (f64::INFINITY, 1.1, 5, "wavelength_nm"),
        (157.63, -1.0, 5, "bandwidth_pm"),
        (157.63, f64::NAN, 5, "bandwidth_pm"),
        (157.63, 1.1, 0, "spectral_samples"),
    ] {
        assert_eq!(
            refused(VuvSource::new(wavelength, 0.7, bandwidth, samples)),
            name
        );
    }
    assert_eq!(refused(VuvSource::new(157.63, 64.0, 1.1, 5)), "sigma");
}

#[test]
fn schwarzschild_new_is_the_euv_standard_at_another_na() {
    let s = SchwarzschildObjective::new(0.2).unwrap();
    let e = SchwarzschildObjective::euv_standard();
    assert_eq!(s.numerical_aperture, 0.2);
    assert_eq!(
        (
            s.obscuration_ratio,
            s.reduction_ratio,
            s.mirror_reflectivity,
            s.flare
        ),
        (
            e.obscuration_ratio,
            e.reduction_ratio,
            e.mirror_reflectivity,
            e.flare
        )
    );
    assert_eq!((s.paraxial_defocus, s.multilayer.is_none()), (false, true));
    for na in [0.0, 1.0, -0.1, f64::NAN] {
        assert_eq!(
            refused(SchwarzschildObjective::new(na)),
            "numerical_aperture"
        );
    }
}

#[test]
fn refuses_what_simulate_line_space_refused() {
    // test_api.py: test_invalid_cd_negative, _cd_exceeds_pitch, _na_zero, _grid_not_power_of_two.
    let run = LineSpace::new(65.0, 180.0);
    let refuse = |r: LineSpace| refused(r.simulate());
    assert_eq!(refuse(LineSpace::new(-10.0, 180.0)), "cd_nm");
    assert_eq!(refuse(LineSpace::new(200.0, 180.0)), "cd_nm");
    assert_eq!(refuse(LineSpace::new(180.0, 180.0)), "cd_nm");
    assert_eq!(refuse(LineSpace::new(65.0, 0.0)), "pitch_nm");
    assert_eq!(
        refuse(LineSpace {
            na: 0.0,
            ..run.clone()
        }),
        "na"
    );
    assert_eq!(
        refuse(LineSpace {
            grid_size: 100,
            ..run.clone()
        }),
        "grid_size"
    );
    assert_eq!(
        refuse(LineSpace {
            grid_size: 0,
            ..run.clone()
        }),
        "grid_size"
    );
    assert_eq!(
        refuse(LineSpace {
            pixel_nm: 0.0,
            ..run.clone()
        }),
        "pixel_nm"
    );
    assert_eq!(
        refuse(LineSpace {
            immersion_index: Some(0.9),
            ..run.clone()
        }),
        "immersion_index"
    );
    // And what api.py's validators refused before the binding saw it: σ outside [0.01, 64), a
    // dry NA above 0.99, an immersion NA above 0.95 of the index.
    for sigma in [0.005, 64.0] {
        assert_eq!(
            refuse(LineSpace {
                sigma,
                ..run.clone()
            }),
            "sigma"
        );
    }
    assert_eq!(
        refuse(LineSpace {
            na: 1.0,
            ..run.clone()
        }),
        "na"
    );
    let water = Some(WATER_INDEX_193);
    assert_eq!(
        refuse(LineSpace {
            na: 1.4,
            immersion_index: water,
            ..run.clone()
        }),
        "na"
    );
    assert!(LineSpace {
        na: 1.35,
        immersion_index: water,
        ..run
    }
    .simulate()
    .is_ok());
}

#[test]
fn refuses_the_fills_the_package_refused() {
    // New: the Python package's `with_illumination` refused these fills, and no pytest test
    // gave it one. Each is refused here by parameter, value and reason.
    use IlluminationShape::*;
    let run = small(65.0, 180.0);
    let fill = |shape| {
        refusal(
            LineSpace {
                illumination: Some(shape),
                ..run.clone()
            }
            .simulate(),
        )
    };
    let annular = |sigma_inner, sigma_outer| Annular {
        sigma_inner,
        sigma_outer,
    };
    let below = "must be below sigma_outer";
    assert_eq!(fill(annular(0.9, 0.5)), ("sigma_inner", 0.9, below));
    assert_eq!(fill(annular(0.5, 0.5)), ("sigma_inner", 0.5, below));
    let unit = "must be in [0, 1]";
    let open_unit = "must be in (0, 1]";
    assert_eq!(fill(annular(-0.1, 0.5)), ("sigma_inner", -0.1, unit));
    assert_eq!(fill(annular(0.5, 1.2)), ("sigma_outer", 1.2, open_unit));
    assert_eq!(fill(annular(0.0, 0.0)), ("sigma_outer", 0.0, open_unit));
    let dipole = |sigma_center, sigma_radius, orientation_deg| Dipole {
        sigma_center,
        sigma_radius,
        orientation_deg,
    };
    let quadrupole = |sigma_center, sigma_radius, opening_angle_deg| Quadrupole {
        sigma_center,
        sigma_radius,
        opening_angle_deg,
    };
    let sum = "sigma_center + sigma_radius";
    assert_eq!(fill(dipole(0.8, 0.5, 0.0)), (sum, 0.8 + 0.5, open_unit));
    assert_eq!(
        fill(quadrupole(0.6, 0.5, 45.0)),
        (sum, 0.6 + 0.5, open_unit)
    );
    assert_eq!(fill(dipole(1.1, 0.1, 0.0)), ("sigma_center", 1.1, unit));
    assert_eq!(
        fill(quadrupole(-0.2, 0.1, 45.0)),
        ("sigma_center", -0.2, unit)
    );
    assert_eq!(
        fill(quadrupole(0.5, 0.0, 45.0)),
        ("sigma_radius", 0.0, open_unit)
    );
    assert_eq!(
        fill(dipole(0.5, 1.5, 0.0)),
        ("sigma_radius", 1.5, open_unit)
    );
    let (name, angle, reason) = fill(dipole(0.5, 0.2, f64::NAN));
    assert!(name == "orientation_deg" && angle.is_nan() && reason == "must be finite");
    let quad_inf = fill(quadrupole(0.5, 0.2, f64::INFINITY));
    assert_eq!(
        quad_inf,
        ("opening_angle_deg", f64::INFINITY, "must be finite")
    );
    let disk = refusal(highuvlith_core::source::validate_sigma(64.0));
    assert_eq!(fill(Conventional { sigma: 64.0 }), disk);
    assert_eq!(
        fill(CoherentGaussian { sigma: 0.0 }),
        ("sigma", 0.0, open_unit)
    );
    assert_eq!(
        fill(CoherentGaussian { sigma: 1.2 }),
        ("sigma", 1.2, open_unit)
    );
    let infinite = fill(CoherentGaussian {
        sigma: f64::INFINITY,
    });
    assert_eq!(infinite, ("sigma", f64::INFINITY, open_unit));
    // The edges the package took are taken.
    for shape in [
        annular(0.0, 1.0),
        dipole(0.5, 0.5, 90.0),
        quadrupole(0.0, 1.0, 45.0),
        Conventional { sigma: 1.5 },
        CoherentGaussian { sigma: 0.3 },
        CoherentGaussian { sigma: 1.0 },
    ] {
        let taken = LineSpace {
            illumination: Some(shape.clone()),
            ..run.clone()
        };
        assert!(
            taken.simulate().is_ok(),
            "{shape:?}: {:?}",
            taken.simulate().err()
        );
    }
    // The process window builds the same engine, so it refuses the same fills.
    let scan = FocusExposure {
        doses_mj_cm2: vec![28.0, 30.0, 32.0],
        focuses_nm: vec![-50.0, 0.0, 50.0],
        ..Default::default()
    };
    let overfilled = LineSpace {
        illumination: Some(dipole(0.8, 0.5, 0.0)),
        ..run.clone()
    };
    assert_eq!(
        refusal(overfilled.process_window(&scan)),
        (sum, 0.8 + 0.5, open_unit)
    );
}

#[test]
fn the_process_window_takes_its_focus_from_the_scan() {
    // New: the scan's focus planes are absolute, so the grating's own focus is refused
    // rather than ignored. The package's process_window took no focus.
    let run = small(90.0, 180.0);
    let scan = FocusExposure {
        doses_mj_cm2: vec![28.0, 30.0, 32.0],
        focuses_nm: vec![-50.0, 0.0, 50.0],
        ..Default::default()
    };
    let reason = "must be 0 for a process window: its focus planes are the scan's";
    for focus in [150.0, -150.0] {
        let shifted = LineSpace {
            focus_nm: focus,
            ..run.clone()
        };
        assert_eq!(
            refusal(shifted.process_window(&scan)),
            ("focus_nm", focus, reason)
        );
    }
    assert!(run.process_window(&scan).is_ok());
}

#[test]
fn the_focus_is_the_engine_s_defocus() {
    let run = LineSpace {
        focus_nm: 150.0,
        ..small(65.0, 180.0)
    };
    let result = run.simulate().unwrap();
    let source = VuvSource::f2_laser(0.7).unwrap();
    let optics = ProjectionOptics::new(0.75).unwrap();
    let mask = Mask::line_space(65.0, 180.0).unwrap();
    let grid = mask.commensurate_grid(64, 4.0).unwrap();
    let engine =
        AerialImageEngine::with_settings(&source, &optics, grid, ImagingSettings::default())
            .unwrap();
    assert_eq!(result.image.data, engine.compute(&mask, 150.0).data);
    assert_ne!(result.image.data, engine.compute(&mask, 0.0).data);
}

#[test]
fn takes_the_grid_it_is_given() {
    // test_api.py: test_different_grid_sizes, test_aerial_image_shape.
    for n in [64, 128] {
        let result = LineSpace {
            grid_size: n,
            ..small(65.0, 180.0)
        }
        .simulate()
        .unwrap();
        assert!(result.contrast > 0.0);
        assert_eq!(result.image.data.dim(), (n, n));
    }
}

#[test]
fn contrast_is_between_the_pixels() {
    // test_api.py: test_contrast_is_simulate_line_space_s_between_the_pixels (audit D7).
    let result = LineSpace {
        max_kernels: Some(30),
        ..small(65.0, 180.0)
    }
    .simulate()
    .unwrap();
    assert!(result.contrast > pixel_contrast(&result.image.data) + 1e-6);
}

#[test]
fn without_a_count_the_kernels_meet_the_engine_s_target() {
    // test_api.py: test_imaging_wrappers_default_to_the_engine_s_accuracy_target. For 100 nm
    // lines on a 400 nm pitch the default image is the every-kernel image to 1e-12, and
    // 20 kernels give another.
    let run = LineSpace {
        grid_size: 128,
        pixel_nm: 4.0,
        ..LineSpace::new(100.0, 400.0)
    };
    assert_eq!(run.max_kernels, None);
    let image = |max_kernels| {
        LineSpace {
            max_kernels,
            ..run.clone()
        }
        .simulate()
        .unwrap()
        .image
        .data
    };
    let (default, every, twenty) = (image(None), image(Some(100_000)), image(Some(20)));
    let largest = |a: &ndarray::Array2<f64>, b: &ndarray::Array2<f64>| {
        a.iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    };
    assert!(largest(&default, &every) <= 1e-12);
    assert!(largest(&default, &twenty) > 1e-4);
}

#[test]
fn immersion_resolves_a_pitch_dry_optics_cannot() {
    // test_api_highlevel.py: test_immersion_resolves_a_pitch_dry_optics_cannot. 90 nm pitch at
    // 193.368 nm, annular 0.7–0.9. Dry NA 0.93 cuts off at λ/(NA(1 + σ)) = 109 nm > 90 nm (no
    // first order, contrast 0); water NA 1.35 at 75 nm.
    let common = LineSpace {
        wavelength_nm: 193.368,
        illumination: Some(IlluminationShape::Annular {
            sigma_inner: 0.7,
            sigma_outer: 0.9,
        }),
        grid_size: 64,
        pixel_nm: 1.5,
        ..LineSpace::new(45.0, 90.0)
    };
    let dry = LineSpace {
        na: 0.93,
        ..common.clone()
    }
    .simulate()
    .unwrap();
    let wet = LineSpace {
        na: 1.35,
        immersion_index: Some(WATER_INDEX_193),
        ..common.clone()
    };
    let wet = wet.simulate().unwrap();
    assert!(dry.contrast.abs() <= 1e-9, "dry contrast {}", dry.contrast);
    assert!(wet.contrast > 0.3, "wet contrast {}", wet.contrast);
    assert_eq!(wet.image_index, 1.437);
    // Dry NA must be below 1; immersed, at most 0.95 n = 1.365.
    assert_eq!(
        refused(
            LineSpace {
                na: 1.35,
                ..common.clone()
            }
            .simulate()
        ),
        "na"
    );
    let too_wide = LineSpace {
        na: 1.40,
        immersion_index: Some(WATER_INDEX_193),
        ..common
    };
    assert_eq!(refused(too_wide.simulate()), "na");
}

#[test]
fn vector_te_beats_tm_for_dense_lines() {
    // test_api_highlevel.py: test_vector_te_beats_tm_for_dense_lines. 90 nm pitch, lines along
    // y, x-dipole at σ 0.8 (≈ two-beam): the orders meet in water at sin θ = λ/(2 p n) = 0.748.
    // TE keeps full overlap, like scalar imaging; TM fringes scale with |cos 2θ| = 0.118.
    let common = LineSpace {
        wavelength_nm: 193.368,
        na: 1.35,
        immersion_index: Some(WATER_INDEX_193),
        illumination: Some(IlluminationShape::Dipole {
            sigma_center: 0.8,
            sigma_radius: 0.1,
            orientation_deg: 0.0,
        }),
        grid_size: 64,
        pixel_nm: 1.5,
        ..LineSpace::new(45.0, 90.0)
    };
    let polarized = |polarization| {
        let vector = VectorSettings {
            polarization,
            ..Default::default()
        };
        LineSpace {
            vector: Some(vector),
            ..common.clone()
        }
        .simulate()
        .unwrap()
        .contrast
    };
    let scalar = common.simulate().unwrap().contrast;
    let te = polarized(IlluminationPolarization::Te);
    let tm = polarized(IlluminationPolarization::Tm);
    let y = polarized(IlluminationPolarization::Y);
    let sin_t: f64 = 193.368 / (2.0 * 90.0 * 1.437);
    let cos2t = (1.0 - 2.0 * sin_t * sin_t).abs();
    assert!((cos2t - 0.118).abs() <= 1e-3);
    assert!((te - scalar).abs() <= 0.03, "te {te} scalar {scalar}");
    assert!((y - te).abs() <= 0.02, "y {y} te {te}");
    assert!(tm < 2.0 * cos2t * te, "tm {tm} te {te}");
}

#[test]
fn takes_a_disk_wider_than_the_pupil() {
    // test_api_highlevel.py: test_helpers_take_a_disk_wider_than_the_pupil (simulate_line_space
    // and process_window): σ below the core's bound of 64 runs; 64, 0 and NaN are refused.
    let run = LineSpace {
        sigma: 1.5,
        grid_size: 64,
        pixel_nm: 3.0,
        ..LineSpace::new(90.0, 180.0)
    };
    let scan = FocusExposure {
        doses_mj_cm2: vec![27.0, 30.0, 33.0],
        focuses_nm: vec![-100.0, 0.0, 100.0],
        ..Default::default()
    };
    run.simulate().unwrap();
    run.process_window(&scan).unwrap();
    for sigma in [64.0, 0.0, f64::NAN] {
        let bad = LineSpace {
            sigma,
            ..run.clone()
        };
        assert_eq!(refused(bad.simulate()), "sigma");
        assert_eq!(refused(bad.process_window(&scan)), "sigma");
    }
}

#[test]
fn the_process_window_anchors_dose_to_size() {
    // test_api_highlevel.py: test_process_window_anchors_dose_to_size. E_th is chosen so the
    // line prints at 90 nm in focus at 30 mJ/cm²; giving that E_th back gives the same matrix.
    let run = LineSpace {
        grid_size: 64,
        pixel_nm: 3.0,
        ..LineSpace::new(90.0, 180.0)
    };
    let scan = FocusExposure {
        doses_mj_cm2: (0..7).map(|i| 24.0 + 2.0 * i as f64).collect(),
        focuses_nm: (0..7).map(|i| -150.0 + 50.0 * i as f64).collect(),
        ..Default::default()
    };
    let pw = run.process_window(&scan).unwrap();
    assert_eq!(ProcessWindow::STATUS, "🔶");
    assert!(ProcessWindow::NOTES.iter().all(|note| !note.is_empty()));
    let cd = pw.cd_at(30.0, 0.0).unwrap();
    assert!((cd - 90.0).abs() <= 0.5, "cd {cd}");
    let dose = pw.dose_to_size().unwrap();
    assert!((dose - 30.0).abs() <= 0.02 * 30.0, "dose-to-size {dose}");
    assert!(pw.depth_of_focus() > 0.0 && pw.exposure_latitude() > 0.0);
    let chosen = pw.resist.unwrap().dose_to_clear_mj_cm2;
    let given = FocusExposure {
        dose_to_clear_mj_cm2: Some(chosen),
        cd_tolerance_pct: 5.0,
        ..scan.clone()
    };
    let explicit = run.process_window(&given).unwrap();
    for (a, b) in explicit.cd_matrix.iter().zip(&pw.cd_matrix) {
        assert!(a == b || (a.is_nan() && b.is_nan()), "{a} vs {b}");
    }
    // The same CDs judged against ±5 % instead of ±10 %.
    assert_eq!(
        (pw.cd_tolerance_pct, explicit.cd_tolerance_pct),
        (10.0, 5.0)
    );
    assert!(explicit.exposure_latitude() < pw.exposure_latitude());
    // A line wider than its space prints at its CD too: the cut spans the whole pitch.
    let wide = LineSpace {
        grid_size: 64,
        pixel_nm: 3.0,
        ..LineSpace::new(120.0, 180.0)
    };
    let cd = wide
        .process_window(&scan)
        .unwrap()
        .cd_at(30.0, 0.0)
        .unwrap();
    assert!((cd - 120.0).abs() <= 0.5, "cd {cd}");
    let refuse = FocusExposure {
        dose_to_clear_mj_cm2: Some(0.0),
        ..Default::default()
    };
    assert!(run.process_window(&refuse).is_err());
}

#[test]
fn the_default_scan_is_21_doses_by_17_planes() {
    let scan = FocusExposure::default();
    assert_eq!(scan.doses_mj_cm2.len(), 21);
    assert_eq!((scan.doses_mj_cm2[0], scan.doses_mj_cm2[20]), (24.0, 36.0));
    assert!((scan.doses_mj_cm2[1] - 24.6).abs() <= 1e-12);
    assert_eq!(scan.focuses_nm.len(), 17);
    assert_eq!(
        (scan.focuses_nm[0], scan.focuses_nm[8], scan.focuses_nm[16]),
        (-200.0, 0.0, 200.0)
    );
    assert_eq!(
        (scan.dose_to_clear_mj_cm2, scan.cd_tolerance_pct),
        (None, 10.0)
    );
}

#[test]
fn derived_quantity_is_the_named_entry() {
    let source = LppSource::sn_13nm5(0.9).unwrap();
    let all = source.derived_quantities();
    assert!(!all.is_empty());
    for q in &all {
        let first = all.iter().find(|p| p.name == q.name).unwrap();
        assert_eq!(source.derived_quantity(&q.name), Some(first.value));
    }
    assert_eq!(source.derived_quantity("no such quantity"), None);
}

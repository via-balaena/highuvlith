//! `grayscale::simulate` and `GrayscaleMap::printed_height`: a target relief designed into a
//! mask and printed through the optics.
//!
//! The first two tests are ported from the Python package's `test_grayscale_blazed_round_trip`
//! and `test_grayscale_transmittance_helpers` (tests/python/test_volumetric.py), which called
//! `simulate_grayscale` and `grayscale_transmittance_for_target`. The engine here is the one
//! `simulate_grayscale` built from its own defaults.

use highuvlith_core::aerial::AerialImageEngine;
use highuvlith_core::error::LithographyError;
use highuvlith_core::grayscale::{
    blazed_grating, height_map, microlens_array, simulate, ContrastCurve, GrayscaleMap,
};
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::VuvSource;
use highuvlith_core::types::GridConfig;
use ndarray::Array2;

/// The engine `simulate_grayscale` built for an `n`-pixel target by default: a 157.63 nm line
/// with its `SourceConfig`'s 1.1 pm bandwidth and five spectral samples, sigma 0.7, NA 0.75 and
/// 20 kernels.
fn engine(n: usize, pixel_nm: f64) -> AerialImageEngine {
    let source = VuvSource::new(157.63, 0.7, 1.1, 5).unwrap();
    let optics = ProjectionOptics::new(0.75).unwrap();
    AerialImageEngine::new(&source, &optics, GridConfig::new(n, pixel_nm).unwrap(), 20).unwrap()
}

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    cov / (va * vb).sqrt()
}

#[test]
fn a_blazed_grating_prints_its_sawtooth() {
    let (n, period_px, thickness) = (64, 32, 200.0);
    let target = blazed_grating(n, period_px, 120.0, thickness);
    let curve = ContrastCurve::new(10.0, 100.0).unwrap();
    let print = simulate(&target, thickness, &curve, 100.0, &engine(n, 8.0)).unwrap();
    let printed = &print.height_map.data;
    assert_eq!(printed.dim(), (n, n));

    // The printed relief tracks the target (both low where much resist is removed).
    let corr = correlation(target.as_slice().unwrap(), printed.as_slice().unwrap());
    assert!(corr > 0.5, "correlation {corr}");

    // Within a period the sawtooth ramps down: the centre row averaged over the periods has a
    // clear negative slope along x.
    let centre = printed.row(n / 2);
    let periods = n / period_px;
    let profile: Vec<f64> = (0..period_px)
        .map(|j| (0..periods).map(|p| centre[p * period_px + j]).sum::<f64>() / periods as f64)
        .collect();
    let ramp: Vec<f64> = (0..period_px).map(|j| j as f64).collect();
    let slope = correlation(&ramp, &profile);
    assert!(slope < -0.7, "slope correlation {slope}");
}

#[test]
fn a_microlens_mask_stays_physical() {
    let n = 32;
    let target = microlens_array(n, 16, 80.0, 200.0);
    let curve = ContrastCurve::new(10.0, 100.0).unwrap();
    let mask = GrayscaleMap::from_target_height(&target, 200.0, &curve, 200.0).unwrap();
    assert_eq!(mask.transmittance.dim(), (n, n));
    // Intensity transmittance stays physical.
    assert!(mask
        .transmittance
        .iter()
        .all(|&t| (0.0..=1.0 + 1e-9).contains(&t)));
}

#[test]
fn simulate_is_the_mask_then_its_print() {
    let n = 32;
    let target = microlens_array(n, 16, 80.0, 200.0);
    let curve = ContrastCurve::new(10.0, 100.0).unwrap();
    let e = engine(n, 8.0);
    // A dose of 150 mJ/cm2 on 200 nm of resist: unequal, so a swap of the two shows.
    let print = simulate(&target, 200.0, &curve, 150.0, &e).unwrap();

    let mask = GrayscaleMap::from_target_height(&target, 200.0, &curve, 150.0).unwrap();
    assert_eq!(print.mask.transmittance, mask.transmittance);
    let aerial = e.compute_from_transmittance(&mask.to_complex(), 0.0);
    let by_hand = height_map(&aerial, 150.0, &curve, 200.0);
    assert_eq!(print.height_map.data, by_hand.data);
    assert_eq!(
        [
            print.height_map.x_min_nm,
            print.height_map.x_max_nm,
            print.height_map.y_min_nm,
            print.height_map.y_max_nm
        ],
        [
            by_hand.x_min_nm,
            by_hand.x_max_nm,
            by_hand.y_min_nm,
            by_hand.y_max_nm
        ]
    );
}

#[test]
fn a_mask_off_the_engine_grid_is_refused() {
    // compute_from_transmittance panics on these; printed_height returns the error instead.
    let e = engine(32, 8.0);
    let curve = ContrastCurve::new(10.0, 100.0).unwrap();
    for (rows, cols) in [(16, 16), (32, 16), (16, 32), (64, 64)] {
        let mask = GrayscaleMap {
            transmittance: Array2::from_elem((rows, cols), 0.5),
        };
        let err = mask.printed_height(&e, 100.0, &curve, 200.0).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("dimension mismatch: expected 32x32 (the engine's grid), got {rows}x{cols}")
        );
    }
    let small = microlens_array(16, 8, 80.0, 200.0);
    assert!(matches!(
        simulate(&small, 200.0, &curve, 200.0, &e),
        Err(LithographyError::DimensionMismatch { .. })
    ));
}

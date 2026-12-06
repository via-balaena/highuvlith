//! An image's contrast from its extremes between the samples, not only at
//! them (Tentzhen audit of fork main 32aaf58, finding D7).
//!
//! Before: the CLI's, GUI's and Python's image contrast was
//! `image_contrast`, the samples' extremes. The engines' pixel centres sit
//! at ±Δx/2 around the field centre, so a line centred there is sampled
//! half a pixel off its peak: a cosine with an even number N of samples per
//! period reads low by cos(π/N), and the stepper's one-mirror lines at
//! 67.5 nm pixels read 0.1900 for 0.1937. Now
//! [`metrics::band_limited_contrast`] takes the extremes of the image's
//! Fourier series up to its cutoff `2·NA/λ`: the image itself where it lies
//! within that band and the pixel is under `λ/(4·NA)`.

use std::f64::consts::PI;

use highuvlith_core::aerial::AerialImageEngine;
use highuvlith_core::incoherent::IncoherentImager;
use highuvlith_core::mask::{LineOrientation, Mask, MaskFeature, MaskType};
use highuvlith_core::metrics;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::VuvSource;
use highuvlith_core::types::{Grid2D, GridConfig};
use ndarray::Array2;

/// A `ny × nx` image over a field `lx × ly` centred on 0, from a function
/// of the pixel centres `(x, y)`.
fn image(nx: usize, ny: usize, lx: f64, ly: f64, f: impl Fn(f64, f64) -> f64) -> Grid2D<f64> {
    let (dx, dy) = (lx / nx as f64, ly / ny as f64);
    Grid2D {
        data: Array2::from_shape_fn((ny, nx), |(l, k)| {
            f(
                -lx / 2.0 + (k as f64 + 0.5) * dx,
                -ly / 2.0 + (l as f64 + 0.5) * dy,
            )
        }),
        x_min_nm: -lx / 2.0,
        x_max_nm: lx / 2.0,
        y_min_nm: -ly / 2.0,
        y_max_nm: ly / 2.0,
    }
}

fn michelson(hi: f64, lo: f64) -> f64 {
    (hi - lo) / (hi + lo)
}

#[test]
fn a_cosine_s_contrast_is_found_between_its_samples() {
    let (a, b, p) = (0.5, 0.2, 300.0);
    for n in [4, 5, 7, 16] {
        for periods in [1, 3] {
            for shift in [0.0, 0.3, 0.5, 11.7] {
                let lx = periods as f64 * p;
                let c = shift * p / n as f64; // in pixels of this grid
                let img = image(periods * n, 3, lx, 30.0, |x, _| {
                    a - b * (2.0 * PI * (x - c) / p).cos()
                });
                // Any cutoff from the cosine's frequency to below Nyquist.
                for cutoff in [1.0 / p, 1.2 / p] {
                    let (lo, hi) = metrics::band_limited_extremes(&img, cutoff).unwrap();
                    assert!(
                        (lo - (a - b)).abs() < 1e-13 && (hi - (a + b)).abs() < 1e-13,
                        "n {n} periods {periods} shift {shift}: {lo} {hi}"
                    );
                    let bl = metrics::band_limited_contrast(&img, cutoff).unwrap();
                    assert!((bl - b / a).abs() < 1e-12, "{bl}");
                    assert!(bl >= metrics::image_contrast(&img.data) - 1e-14);
                }
            }
        }
    }
    // With 16 samples per period and the trough at the field centre, the
    // samples miss each extreme by half a pixel: cos(π/16) low.
    let img = image(16, 3, p, 30.0, |x, _| a - b * (2.0 * PI * x / p).cos());
    let sampled = metrics::image_contrast(&img.data);
    assert!(
        (sampled - b / a * (PI / 16.0).cos()).abs() < 1e-14,
        "{sampled}"
    );
    let bl = metrics::band_limited_contrast(&img, 1.0 / p).unwrap();
    assert!((bl - b / a).abs() < 1e-12, "{bl}");
    // A cutoff below the cosine's frequency keeps only the mean.
    let (lo, hi) = metrics::band_limited_extremes(&img, 0.9 / p).unwrap();
    assert!(
        (lo - a).abs() < 1e-14 && (hi - a).abs() < 1e-14,
        "{lo} {hi}"
    );
    assert_eq!(metrics::band_limited_contrast(&img, 0.9 / p), Some(0.0));
}

#[test]
fn a_peak_between_samples_on_both_axes_and_a_ridge_off_the_axes() {
    let (a, b, b2, p, q) = (0.5, 0.15, 0.1, 300.0, 200.0);
    // Extremes at the field centre and corners, between samples on both
    // axes (an even count on each).
    let img = image(12, 10, p, q, |x, y| {
        a + b * (2.0 * PI * x / p).cos() + b2 * (2.0 * PI * y / q).cos()
    });
    let (lo, hi) = metrics::band_limited_extremes(&img, 0.006).unwrap();
    assert!((lo - (a - b - b2)).abs() < 1e-13, "{lo}");
    assert!((hi - (a + b + b2)).abs() < 1e-13, "{hi}");
    // The samples nearest each extreme are half a pixel off on both axes.
    let sampled = (b * (PI / 12.0).cos() + b2 * (PI / 10.0).cos()) / a;
    assert!((metrics::image_contrast(&img.data) - sampled).abs() < 1e-14);
    // A diagonal grating: its extremes are ridges along x/p + y/q = const.
    // At sample (j, l) the phase is (10j + 12l + 11)/120 of a period, odd
    // over 120, so the nearest samples are 1/120 of a period off a ridge.
    let diag = image(12, 10, p, q, |x, y| {
        a - b * (2.0 * PI * (x / p + y / q)).cos()
    });
    let f = (1.0 / (p * p) + 1.0 / (q * q)).sqrt();
    let bl = metrics::band_limited_contrast(&diag, 1.05 * f).unwrap();
    assert!((bl - b / a).abs() < 1e-12, "{bl}");
    let sampled = b / a * (PI / 60.0).cos();
    assert!((metrics::image_contrast(&diag.data) - sampled).abs() < 1e-14);
}

#[test]
fn none_where_the_samples_cannot_hold_the_image() {
    let (p, n) = (300.0, 16);
    // Four rows over 400 nm: y's pixel (100 nm) is the coarser.
    let img = image(n, 4, p, 400.0, |x, _| 0.5 - 0.2 * (2.0 * PI * x / p).cos());
    let nyquist_x = 0.5 / (p / n as f64);
    let nyquist_y = 0.5 / (400.0 / 4.0);
    assert!(nyquist_y < nyquist_x);
    // The lower of the two axes' Nyquist frequencies is the limit.
    assert!(metrics::band_limited_contrast(&img, nyquist_y * (1.0 - 1e-9)).is_some());
    assert_eq!(metrics::band_limited_contrast(&img, nyquist_y), None);
    for bad in [f64::NAN, -1e-6, f64::INFINITY] {
        assert_eq!(metrics::band_limited_contrast(&img, bad), None, "{bad}");
    }
    let mut holed = img.clone();
    holed.data[[1, 3]] = f64::NAN;
    assert_eq!(metrics::band_limited_contrast(&holed, 0.004), None);
    let mut flat_x = img.clone();
    flat_x.x_max_nm = flat_x.x_min_nm;
    assert_eq!(metrics::band_limited_contrast(&flat_x, 0.004), None);
    let empty = Grid2D {
        data: Array2::<f64>::zeros((0, 0)),
        x_min_nm: 0.0,
        x_max_nm: 1.0,
        y_min_nm: 0.0,
        y_max_nm: 1.0,
    };
    assert_eq!(metrics::band_limited_contrast(&empty, 0.004), None);
    // An axis of one sample has no Nyquist limit and needs no length.
    let mut row = image(n, 1, p, 40.0, |x, _| 0.5 - 0.2 * (2.0 * PI * x / p).cos());
    row.y_max_nm = row.y_min_nm;
    let bl = metrics::band_limited_contrast(&row, 1.0 / p).unwrap();
    assert!((bl - 0.4).abs() < 1e-12, "{bl}");
}

/// Incoherent transfer function of a clear circular pupil, `ν` in units of
/// its cutoff `2·NA/λ`.
fn mtf(nu: f64) -> f64 {
    if nu >= 1.0 {
        0.0
    } else {
        2.0 / PI * (nu.acos() - nu * (1.0 - nu * nu).sqrt())
    }
}

/// Incoherent image of an infinite grating of clear lines of `k` mirrors
/// (0.54 µm each) with equal spaces, a line centred at x = 0, in focus:
/// `I(x) = 1/2 + Σ_{q odd > 0} 2·c_q·MTF(q/p)·cos(2πqx/p)`,
/// `c_q = sin(πq/2)/(πq)`.
fn grating_image(k: usize, lambda: f64, na: f64, x: f64) -> f64 {
    let p = 2.0 * k as f64 * 540.0;
    let cutoff = 2.0 * na / lambda;
    0.5 + (1..)
        .step_by(2)
        .take_while(|&q| q as f64 / p < cutoff)
        .map(|q| {
            let q = q as f64;
            2.0 * (PI * q / 2.0).sin() / (PI * q)
                * mtf(q / p / cutoff)
                * (2.0 * PI * q * x / p).cos()
        })
        .sum::<f64>()
}

/// The series' extremes over a period: the best of 20 000 points, then of
/// 20 000 more across the two steps around it.
fn grating_extremes(k: usize, lambda: f64, na: f64) -> (f64, f64) {
    let p = 2.0 * k as f64 * 540.0;
    let n = 20_000;
    let h = p / n as f64;
    let refine = |sign: f64| {
        let at = |x: f64| sign * grating_image(k, lambda, na, x);
        let x0 = (0..n)
            .map(|i| i as f64 * h)
            .max_by(|&u, &v| at(u).total_cmp(&at(v)))
            .unwrap();
        (0..=n)
            .map(|i| at(x0 - h + 2.0 * h * i as f64 / n as f64))
            .fold(f64::NEG_INFINITY, f64::max)
            * sign
    };
    (refine(-1.0), refine(1.0))
}

#[test]
fn the_stepper_s_line_contrasts_are_the_closed_forms_between_the_samples() {
    // The DMD stepper preset at 400 nm (NA 0.25): lines of 1 to 4 mirrors,
    // one period on a grid of 16, 32, 64 and 64 pixels (67.5 nm, Toronto's
    // simulation pixel, except 50.625 nm for 3 mirrors: grids are powers
    // of two), a line centred on the field centre, so between two pixel
    // centres.
    let optics = ProjectionOptics::dmd_stepper();
    let source = VuvSource::dmd_projector(400.0).unwrap();
    for k in 1..=4_usize {
        let w = k as f64 * 540.0;
        let n = (16 * k).next_power_of_two();
        let grid = GridConfig::new(n, 2.0 * w / n as f64).unwrap();
        let imager = IncoherentImager::new(&source, &optics, grid).unwrap();
        let mask = Mask {
            mask_type: MaskType::Binary,
            features: vec![MaskFeature::LineSpace {
                cd: w,
                pitch: 2.0 * w,
                orientation: LineOrientation::Vertical,
                offset: 0.0,
            }],
            dark_field: true,
        };
        let img = imager.compute(&mask, 0.0).unwrap();
        let cutoff = imager.intensity_cutoff_per_nm();
        assert_eq!(cutoff, 2.0 * 0.25 / 400.0);
        let (lo, hi) = grating_extremes(k, 400.0, 0.25);
        let exact = michelson(hi, lo);
        let bl = metrics::band_limited_contrast(&img, cutoff).unwrap();
        let sampled = metrics::image_contrast(&img.data);
        println!("{k} mirror(s): exact {exact:.6}, band-limited {bl:.6}, samples {sampled:.6}");
        assert!((bl - exact).abs() < 1e-11, "{k}: {bl} vs {exact}");
        if k == 1 {
            // One harmonic: the closed form (4/π)·MTF(800/1080), and the
            // samples half a pixel off each extreme, cos(π/16) low.
            let closed = 4.0 / PI * mtf(800.0 / 1080.0);
            assert!((exact - closed).abs() < 1e-14);
            assert!((closed - 0.193_727).abs() < 5e-7);
            assert!((sampled - closed * (PI / 16.0).cos()).abs() < 1e-11);
            assert!((sampled - 0.190_005).abs() < 5e-7);
        }
    }
}

#[test]
fn an_engine_s_cutoff_is_at_its_shortest_wavelength() {
    let source = VuvSource::f2_laser(0.5).unwrap();
    let optics = ProjectionOptics::new(0.75).unwrap();
    let grid = GridConfig::new(32, 4.0).unwrap();
    let engine = AerialImageEngine::new(&source, &optics, grid, 4).unwrap();
    let shortest = engine
        .spectral_samples()
        .iter()
        .map(|&(w, _)| w)
        .fold(f64::INFINITY, f64::min);
    assert!(shortest < engine.wavelength_nm(), "{shortest}");
    assert_eq!(engine.intensity_cutoff_per_nm(), 2.0 * 0.75 / shortest);
    let imager =
        IncoherentImager::new(&source, &optics, GridConfig::new(32, 4.0).unwrap()).unwrap();
    assert_eq!(imager.intensity_cutoff_per_nm(), 2.0 * 0.75 / shortest);
}

#[test]
fn the_highest_sample_on_a_lower_peak_does_not_hide_the_higher_one() {
    // Three harmonics on 8 samples per field: the highest sample (1.3728,
    // at 25 nm) lies on a peak of 1.3755, while the image's maximum, 1.5723,
    // falls between the samples at −125 and −75 nm; the lowest sample
    // likewise lies in a trough above the image's minimum. The search
    // climbs from every sampled extreme (up to 64), so it finds both.
    let l = 400.0;
    let (amp, ph) = ([0.284, 0.083, 0.299], [0.81, 3.697, 4.853]);
    let f = |x: f64| {
        1.0 + (0..3)
            .map(|k| amp[k] * (2.0 * PI * (k as f64 + 1.0) * x / l + ph[k]).cos())
            .sum::<f64>()
    };
    let img = image(8, 1, l, 40.0, |x, _| f(x));
    // The image's extremes from 400 000 points (curvature error < 1e-10).
    let (mut dmin, mut dmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..400_000 {
        let v = f(-l / 2.0 + l * i as f64 / 400_000.0);
        dmin = dmin.min(v);
        dmax = dmax.max(v);
    }
    let top = img.data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let bottom = img.data.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(top < dmax - 0.19 && bottom > dmin + 0.02, "{top} {bottom}");
    let (lo, hi) = metrics::band_limited_extremes(&img, 3.5 / l).unwrap();
    assert!((hi - dmax).abs() < 1e-8, "{hi} vs {dmax}");
    assert!((lo - dmin).abs() < 1e-8, "{lo} vs {dmin}");
}

#[test]
fn a_term_at_the_nyquist_frequency_is_never_kept() {
    // Samples alternating ±0.2 (the Nyquist term, whose sign between the
    // samples is ambiguous) on a cosine of the field's period. A cutoff a
    // hair below Nyquist would pass the term by its frequency (the band is
    // widened by 1e-12 for rounding); it is dropped all the same, and the
    // extremes are the cosine's.
    let (p, n) = (300.0, 16);
    let mut img = image(n, 1, p, 40.0, |x, _| 0.5 + 0.1 * (2.0 * PI * x / p).cos());
    for k in 0..n {
        img.data[[0, k]] += if k % 2 == 0 { 0.2 } else { -0.2 };
    }
    let nyquist = 0.5 / (p / n as f64);
    let (lo, hi) = metrics::band_limited_extremes(&img, nyquist * (1.0 - 1e-14)).unwrap();
    assert!(
        (lo - 0.4).abs() < 1e-12 && (hi - 0.6).abs() < 1e-12,
        "{lo} {hi}"
    );
}

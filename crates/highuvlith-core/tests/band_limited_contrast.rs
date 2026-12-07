//! An image's contrast from its extremes between the samples, not only at
//! them (Tentzhen audit of fork main 32aaf58, finding D7).
//!
//! Before: the CLI's, GUI's and Python's image contrast was
//! `image_contrast`, the samples' extremes. The engines' pixel centres sit
//! at ±Δx/2 around the field centre, so a line centred there is sampled
//! half a pixel off its peak: a cosine with an even number N of samples per
//! period reads cos(π/N) times its contrast, and the stepper's one-mirror
//! lines at 67.5 nm pixels read 0.1900 for 0.1937. Now
//! [`metrics::image_extremes`] takes the extremes of the image's Fourier
//! series up to its band, where the pixel is under half the band's shortest
//! period and the series passes through every sample: the image itself.
//! The band is the imager's `2·NA/λ`, and the engine's `2·(1 + σ_max)·NA/λ`,
//! the widest its kernels hold (a truncated kernel set's image reaches past
//! `2·NA/λ`).

use std::f64::consts::PI;

use highuvlith_core::aerial::AerialImageEngine;
use highuvlith_core::incoherent::IncoherentImager;
use highuvlith_core::mask::{LineOrientation, Mask, MaskFeature, MaskType};
use highuvlith_core::metrics;
use highuvlith_core::optics::zone_plate::FresnelZonePlate;
use highuvlith_core::optics::{OpticalSystem, ProjectionOptics};
use highuvlith_core::source::{LithographySource, VuvSource};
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
    // samples miss each extreme by half a pixel and read cos(π/16) times
    // its contrast.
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
            // samples half a pixel off each extreme read cos(π/16) times it.
            let closed = 4.0 / PI * mtf(800.0 / 1080.0);
            assert!((exact - closed).abs() < 1e-14);
            assert!((closed - 0.193_727).abs() < 5e-7);
            assert!((sampled - closed * (PI / 16.0).cos()).abs() < 1e-11);
            assert!((sampled - 0.190_005).abs() < 5e-7);
        }
    }
}

#[test]
fn an_engine_s_cutoff_is_its_kernels_band_at_its_shortest_wavelength() {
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
    // The kernels hold mask frequencies to (1 + σ_max)·NA/λ, σ_max the
    // farthest source point (a σ 0.5 disk's points lie inside it).
    let sigma_max = engine
        .source_points()
        .iter()
        .map(|p| p.sx.hypot(p.sy))
        .fold(0.0, f64::max);
    assert!(sigma_max > 0.45 && sigma_max <= 0.5, "{sigma_max}");
    let want = 2.0 * (1.0 + sigma_max) * 0.75 / shortest;
    assert!((engine.intensity_cutoff_per_nm() / want - 1.0).abs() < 1e-15);
    let imager =
        IncoherentImager::new(&source, &optics, GridConfig::new(32, 4.0).unwrap()).unwrap();
    assert!((imager.intensity_cutoff_per_nm() / (2.0 * 0.75 / shortest) - 1.0).abs() < 1e-15);
}

/// A light source of one wavelength filling a disk of the pupil.
struct Disk {
    wavelength_nm: f64,
    sigma: f64,
}

impl LithographySource for Disk {
    fn wavelength_nm(&self) -> f64 {
        self.wavelength_nm
    }
    fn bandwidth_pm(&self) -> f64 {
        0.0
    }
    fn intensity_at(&self, x: f64, y: f64) -> f64 {
        if x.hypot(y) <= self.sigma {
            1.0
        } else {
            0.0
        }
    }
    fn spectral_weights(&self) -> Vec<(f64, f64)> {
        vec![(self.wavelength_nm, 1.0)]
    }
}

fn pixel_extremes(img: &Grid2D<f64>) -> (f64, f64) {
    (
        img.data.iter().copied().fold(f64::INFINITY, f64::min),
        img.data.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    )
}

#[test]
fn a_truncated_kernel_set_s_image_reaches_past_2na_over_lambda() {
    // Lines 65/180 nm, two periods on 128 pixels, F2 at NA 0.75 with a
    // σ 0.9 fill. Twenty kernels leave out part of the TCC; the sum of all
    // its kernels does not.
    let optics = ProjectionOptics::new(0.75).unwrap();
    let mask = Mask::line_space(65.0, 180.0).unwrap();
    let source = VuvSource::f2_laser(0.9).unwrap();
    let grid = || GridConfig::new(128, 360.0 / 128.0).unwrap();
    let truncated = AerialImageEngine::new(&source, &optics, grid(), 20).unwrap();
    let full = AerialImageEngine::new(&source, &optics, grid(), 200).unwrap();
    assert!(truncated.captured_energy_fraction() < 0.99);
    assert!(full.captured_energy_fraction() > 1.0 - 1e-12);
    let band_2na = 2.0 * 0.75 / truncated.wavelength_nm();
    // The full set's image lies within 2·NA/λ; the truncated set's does not.
    let img_full = full.compute(&mask, 0.0);
    assert_eq!(
        metrics::image_extremes(&img_full, band_2na).pixels_only,
        None
    );
    let img = truncated.compute(&mask, 0.0);
    assert_eq!(
        metrics::image_extremes(&img, band_2na).pixels_only,
        Some(metrics::PixelsOnly::ContentBeyondBand)
    );
    // Cut to 2·NA/λ, its maximum falls below the highest pixel.
    let (pmin, pmax) = pixel_extremes(&img);
    let (_, cut_max) = metrics::band_limited_extremes(&img, band_2na).unwrap();
    assert!(cut_max < pmax - 1e-4, "{cut_max} vs {pmax}");
    // With the engine's band, the extremes are the image's between the
    // pixels: beyond every pixel, and a contrast above the pixels'.
    let e = metrics::image_extremes(&img, truncated.intensity_cutoff_per_nm());
    assert!(e.band_limited && e.pixels_only.is_none(), "{e:?}");
    assert!(e.i_max > pmax && e.i_min < pmin, "{e:?} vs {pmin} {pmax}");
    assert!(
        e.contrast > metrics::image_contrast(&img.data) + 1e-6,
        "{e:?}"
    );
}

#[test]
fn a_zone_plate_s_band_is_its_cutoff_at_every_wavelength() {
    // A zone plate's cutoff 1/(2Δr) holds at every wavelength, while its
    // NA is the design wavelength's: off design, 2·NA/λ is not its band.
    let zp = FresnelZonePlate::new(25.0, 1.0).unwrap();
    let mask = Mask::line_space(30.0, 60.0).unwrap();
    for lambda in [1.0, 1.5] {
        let src = Disk {
            wavelength_nm: lambda,
            sigma: 0.3,
        };
        let grid = GridConfig::new(64, 120.0 / 64.0).unwrap();
        let engine = AerialImageEngine::new(&src, &zp, grid, 30).unwrap();
        let sigma_max = engine
            .source_points()
            .iter()
            .map(|p| p.sx.hypot(p.sy))
            .fold(0.0, f64::max);
        let want = 2.0 * (1.0 + sigma_max) * zp.cutoff_frequency(lambda);
        assert!((engine.intensity_cutoff_per_nm() / want - 1.0).abs() < 1e-15);
        // The incoherent imager's band is twice the cutoff, at every
        // wavelength too.
        let imager =
            IncoherentImager::new(&src, &zp, GridConfig::new(64, 120.0 / 64.0).unwrap()).unwrap();
        let want = 2.0 * zp.cutoff_frequency(lambda);
        assert!((imager.intensity_cutoff_per_nm() / want - 1.0).abs() < 1e-15);
        let img = engine.compute(&mask, 0.0);
        let e = metrics::image_extremes(&img, engine.intensity_cutoff_per_nm());
        let (pmin, pmax) = pixel_extremes(&img);
        assert!(e.band_limited, "{lambda}: {e:?}");
        assert!(
            e.i_max >= pmax && e.i_min <= pmin && e.i_min >= 0.0,
            "{lambda}: {e:?}"
        );
        assert!(e.contrast < 1.0, "{lambda}: {e:?}");
        // 2·NA/λ, the band this fix first used (cf513de): on design it is
        // 2·f_c, which holds the whole kernel set's image; at 1.5 nm it is
        // two thirds of that, and cutting the image to it gives I_min < 0
        // and a contrast above 1. The guard refuses it there.
        assert!(engine.captured_energy_fraction() > 1.0 - 1e-12);
        let na_band = 2.0 * zp.na() / lambda;
        let (lo, hi) = metrics::band_limited_extremes(&img, na_band).unwrap();
        let why = metrics::image_extremes(&img, na_band).pixels_only;
        if lambda == 1.0 {
            assert!((na_band / (2.0 * zp.cutoff_frequency(lambda)) - 1.0).abs() < 1e-15);
            assert_eq!(why, None);
        } else {
            assert!(lo < 0.0 && michelson(hi, lo) > 1.0, "{lo} {hi}");
            assert_eq!(why, Some(metrics::PixelsOnly::ContentBeyondBand));
        }
    }
}

#[test]
fn image_extremes_says_why_it_gives_the_pixels() {
    use metrics::PixelsOnly;
    let (p, n) = (300.0, 16);
    let img = image(n, 4, p, 400.0, |x, _| 0.5 - 0.2 * (2.0 * PI * x / p).cos());
    let why = |g: &Grid2D<f64>, cutoff: f64| {
        let e = metrics::image_extremes(g, cutoff);
        if e.pixels_only.is_some() {
            // The pixels' own extremes, and not called band-limited.
            assert!(!e.band_limited);
            assert_eq!((e.i_min, e.i_max), pixel_extremes(g));
        } else {
            assert!(e.band_limited);
        }
        e.pixels_only
    };
    assert_eq!(why(&img, 1.0 / p), None);
    for bad in [f64::NAN, -1e-6, f64::INFINITY] {
        assert_eq!(why(&img, bad), Some(PixelsOnly::NoBand), "{bad}");
    }
    // y's pixel (100 nm) is the coarser: its Nyquist frequency is the limit.
    assert_eq!(why(&img, 0.5 / 100.0), Some(PixelsOnly::PixelTooCoarse));
    let mut holed = img.clone();
    holed.data[[1, 3]] = f64::NAN;
    assert_eq!(why(&holed, 1.0 / p), Some(PixelsOnly::NonFiniteSample));
    let mut flat_x = img.clone();
    flat_x.x_max_nm = flat_x.x_min_nm;
    assert_eq!(why(&flat_x, 1.0 / p), Some(PixelsOnly::Grid));
    // A cutoff below the cosine's frequency leaves it out: the band-limited
    // part is the mean, which misses every sample.
    assert_eq!(why(&img, 0.9 / p), Some(PixelsOnly::ContentBeyondBand));
    // Content beyond the cutoff of 1e-10 of the largest sample passes; of
    // 1e-8 does not.
    for (eps, want) in [(1e-10, None), (1e-8, Some(PixelsOnly::ContentBeyondBand))] {
        let mut wiggle = img.clone();
        for k in 0..n {
            wiggle.data[[0, k]] += eps * 0.7 * if k % 4 < 2 { 1.0 } else { -1.0 };
        }
        assert_eq!(why(&wiggle, 1.0 / p), want, "{eps}");
    }
    // The 1e-9 is of the largest sample: a million times the image with
    // a million times the content beyond the cutoff passes the same way.
    let mut big = img.clone();
    big.data.mapv_inplace(|v| 1e6 * v);
    for k in 0..n {
        big.data[[0, k]] += 1e6 * 1e-10 * 0.7 * if k % 4 < 2 { 1.0 } else { -1.0 };
    }
    assert_eq!(why(&big, 1.0 / p), None);
    // Each reason as the frontends print it; the pixel's limit is
    // 1/(2·band).
    let texts = [
        (
            PixelsOnly::NoBand,
            f64::NAN,
            "no band is known for this image",
        ),
        (PixelsOnly::Grid, 1.0, "the grid has no extent on an axis"),
        (
            PixelsOnly::PixelTooCoarse,
            0.004,
            "the pixel is not under 1/(2·band) = 125.000 nm",
        ),
        (PixelsOnly::NonFiniteSample, 1.0, "a sample is not finite"),
        (
            PixelsOnly::ContentBeyondBand,
            1.0,
            "the image holds content beyond its band",
        ),
    ];
    for (why, cutoff, text) in texts {
        assert_eq!(why.reason(cutoff), text);
    }
}

/// A seeded uniform draw in [0, 1).
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[test]
fn the_higher_of_two_peaks_whose_best_samples_are_equal_is_found() {
    // Two Fejér bumps on 256 samples: one peaked on a sample, the other
    // between two, its height set so that its best sample equals the
    // first's. Its peak, between the samples, is the image's maximum.
    let (n, k_max) = (256_usize, 40_usize);
    let fejer = |u: f64| -> f64 {
        let th = PI * u / n as f64;
        if th.sin().abs() < 1e-300 {
            1.0
        } else {
            let m = (k_max + 1) as f64;
            ((m * th).sin() / (m * th.sin())).powi(2)
        }
    };
    // Sample k sits at u = k + 0.5.
    let (c1, c2) = (60.5, 180.0);
    let tail = fejer(179.5 - c1).max(fejer(180.5 - c1));
    let alpha = (1.0 - tail) / (fejer(0.5) - fejer(c1 - c2));
    let f = |u: f64| fejer(u - c1) + alpha * fejer(u - c2);
    let l = n as f64;
    let img = image(n, 1, l, 1.0, |x, _| f(x + l / 2.0));
    let top1 = f(c1);
    let top2 = f(179.5).max(f(180.5));
    assert!((top1 - top2).abs() < 1e-14, "{top1} {top2}");
    assert_eq!(pixel_extremes(&img).1, top1.max(top2));
    let truth = (0..=20_000)
        .map(|i| f(c2 - 1.0 + i as f64 / 10_000.0))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(truth > top1 + 0.01, "{truth} {top1}");
    let (_, hi) = metrics::band_limited_extremes(&img, k_max as f64 / l * (1.0 + 1e-9)).unwrap();
    assert!((hi - truth).abs() < 1e-8, "{hi} vs {truth}");
}

#[test]
fn random_band_limited_images_reach_what_a_dense_search_finds() {
    // Sums of random cosines up to a cutoff (0.2 to 0.45 cycles per
    // sample), evaluated from their formula on a grid 16 times finer per
    // axis. The extremes found must reach the dense grid's, and pass them
    // by no more than the most the sum can rise between dense points (half
    // its curvature bound Σ|a|·(2π|f|)² times the squared distance to the
    // nearest dense point).
    for (nx, ny, frac, seed) in [
        (64, 1, 0.45, 1),
        (48, 40, 0.2, 2),
        (40, 32, 0.35, 3),
        (32, 32, 0.45, 4),
        (36, 30, 0.3, 5),
    ] {
        let (lx, ly) = (nx as f64, ny as f64); // 1 nm pixels
        let mut rnd = lcg(seed);
        let k_x = (frac * lx).floor() as i64;
        let k_y = if ny > 1 {
            (frac * ly).floor() as i64
        } else {
            0
        };
        let mut terms = Vec::new();
        for kx in 0..=k_x {
            for ky in -k_y..=k_y {
                let (fx, fy) = (kx as f64 / lx, ky as f64 / ly);
                if (kx == 0 && ky <= 0) || fx.hypot(fy) > frac {
                    continue;
                }
                terms.push((fx, fy, rnd() - 0.5, 2.0 * PI * rnd()));
            }
        }
        let f = |x: f64, y: f64| {
            2.0 + terms
                .iter()
                .map(|&(fx, fy, a, ph)| a * (2.0 * PI * (fx * x + fy * y) + ph).cos())
                .sum::<f64>()
        };
        let img = image(nx, ny, lx, ly, f);
        let (lo, hi) = metrics::band_limited_extremes(&img, frac * (1.0 + 1e-9)).unwrap();
        let m = 16;
        let (mx, my) = (nx * m, if ny > 1 { ny * m } else { 1 });
        let (mut dmin, mut dmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for j in 0..my {
            for i in 0..mx {
                let x = -lx / 2.0 + (i as f64 + 0.5) * lx / mx as f64;
                let y = -ly / 2.0 + (j as f64 + 0.5) * ly / my as f64;
                let v = f(x, y);
                dmin = dmin.min(v);
                dmax = dmax.max(v);
            }
        }
        let curvature: f64 = terms
            .iter()
            .map(|&(fx, fy, a, _)| a.abs() * (2.0 * PI * fx.hypot(fy)).powi(2))
            .sum();
        let r2 = 0.25 * (1.0 / m as f64).powi(2) * if ny > 1 { 2.0 } else { 1.0 };
        let slack = 0.5 * curvature * r2;
        let case =
            format!("{nx}x{ny} {frac} seed {seed}: {lo} {hi} vs {dmin} {dmax} (slack {slack:.2e})");
        assert!(hi >= dmax - 1e-9 && hi <= dmax + slack + 1e-9, "{case}");
        assert!(lo <= dmin + 1e-9 && lo >= dmin - slack - 1e-9, "{case}");
    }
}

#[test]
fn a_peak_whose_best_sample_ranks_below_99_others_is_found() {
    // A row of 100 Fejér bumps (each a trigonometric polynomial of degree
    // K): 99 of height 1 within a quarter sample of a sample, and one 1.06
    // high exactly between two samples, whose best sample then ranks below
    // all 99 others'. The image's maximum is that bump's peak.
    let (n, k_max) = (1024_usize, 400_usize);
    let l = n as f64; // 1 nm pixels
    let fejer = |u: f64| -> f64 {
        // Normalized to 1 at u = 0; u in samples.
        let th = PI * u / n as f64;
        if th.sin().abs() < 1e-300 {
            1.0
        } else {
            let m = (k_max + 1) as f64;
            ((m * th).sin() / (m * th.sin())).powi(2)
        }
    };
    let mut seed: u64 = 11;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    // Sample k sits at u = k + 0.5 (pixel centres).
    let mut bumps: Vec<(f64, f64)> = (0..100)
        .map(|j| {
            (
                (5.0 + 10.24 * j as f64).floor() + 0.5 + 0.5 * (rnd() - 0.5),
                1.0,
            )
        })
        .collect();
    let odd = 50;
    bumps[odd] = ((5.0 + 10.24 * odd as f64).floor(), 1.06);
    let f = |u: f64| bumps.iter().map(|&(c, h)| h * fejer(u - c)).sum::<f64>();
    let img = image(n, 1, l, 1.0, |x, _| f(x + l / 2.0));
    // The odd bump's best sample ranks below every other bump's.
    let best = |c: f64| {
        f(c.floor() + 0.5)
            .max(f(c.floor() - 0.5))
            .max(f(c.floor() + 1.5))
    };
    let odd_best = best(bumps[odd].0);
    let above = bumps.iter().filter(|&&(c, _)| best(c) > odd_best).count();
    assert_eq!(above, 99, "{odd_best}");
    // The truth: the odd bump's peak, from 20 001 points over ±1 sample.
    let c = bumps[odd].0;
    let truth = (0..=20_000)
        .map(|i| f(c - 1.0 + i as f64 / 10_000.0))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(truth > 1.05 && odd_best < truth - 0.1, "{truth} {odd_best}");
    let (_, hi) = metrics::band_limited_extremes(&img, k_max as f64 / l * (1.0 + 1e-9)).unwrap();
    assert!((hi - truth).abs() < 1e-8, "{hi} vs {truth}");
}

#[test]
fn a_peak_whose_cell_bound_ranks_below_99_others_is_found() {
    // The search takes its starts in order of each cell's bound. Here 99
    // bumps of height 1 lie exactly between two samples, where the
    // gradient at the samples is steep and their cells' bounds are high,
    // and one bump 1.03 high lies a tenth of a sample off a sample, where
    // its cell's bound is lower. That bump's peak is the image's maximum,
    // so every start that may hold more than the best found is climbed,
    // not a fixed number of the highest.
    let (n, k_max) = (1024_usize, 400_usize);
    let l = n as f64; // 1 nm pixels
    let fejer = |u: f64| -> f64 {
        let th = PI * u / n as f64;
        if th.sin().abs() < 1e-300 {
            1.0
        } else {
            let m = (k_max + 1) as f64;
            ((m * th).sin() / (m * th.sin())).powi(2)
        }
    };
    let mut rnd = lcg(12);
    // Sample k sits at u = k + 0.5; whole u is between two samples. The
    // spacing varies, so no whole-sample shift maps the image to itself.
    let mut bumps: Vec<(f64, f64)> = (0..100)
        .map(|j| ((5.0 + 10.24 * j as f64 + 2.0 * (rnd() - 0.5)).floor(), 1.0))
        .collect();
    let odd = 50;
    bumps[odd] = (bumps[odd].0 + 0.6, 1.03);
    let f = |u: f64| bumps.iter().map(|&(c, h)| h * fejer(u - c)).sum::<f64>();
    let img = image(n, 1, l, 1.0, |x, _| f(x + l / 2.0));
    // The bound's parts that differ between cells, at a sample: its value,
    // the gradient's reach over half a sample and the upward curvature's
    // (the cubic term is the same for every cell), from the formula by
    // central differences.
    let bound = |u: f64| {
        let e = 1e-4;
        let g = (f(u + e) - f(u - e)) / (2.0 * e);
        let h = (f(u + e) - 2.0 * f(u) + f(u - e)) / (e * e);
        f(u) + 0.5 * g.abs() + 0.125 * h.max(0.0)
    };
    let odd_bound = bound(bumps[odd].0 - 0.1);
    let above = bumps
        .iter()
        .enumerate()
        .filter(|&(j, &(c, _))| j != odd && bound(c - 0.5).max(bound(c + 0.5)) > odd_bound + 1e-3)
        .count();
    assert_eq!(above, 99, "{odd_bound}");
    // The truth: the odd bump's peak, from 20 001 points over ±1 sample,
    // above every sample by more than the search's tolerance.
    let c = bumps[odd].0;
    let truth = (0..=20_000)
        .map(|i| f(c - 1.0 + i as f64 / 10_000.0))
        .fold(f64::NEG_INFINITY, f64::max);
    let top_sample = img.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        truth > 1.02 && truth > top_sample + 1e-3,
        "{truth} {top_sample}"
    );
    // And it is the image's maximum: the highest of 32 points per sample
    // over the whole row lies within a sample of it.
    let (u_top, _) = (0..32 * n)
        .map(|i| {
            let u = i as f64 / 32.0;
            (u, f(u))
        })
        .fold(
            (0.0, f64::NEG_INFINITY),
            |a, b| if b.1 > a.1 { b } else { a },
        );
    assert!((u_top - c).abs() < 1.0, "{u_top} vs {c}");
    let (_, hi) = metrics::band_limited_extremes(&img, k_max as f64 / l * (1.0 + 1e-9)).unwrap();
    assert!((hi - truth).abs() < 1e-8, "{hi} vs {truth}");
}

#[test]
fn the_highest_sample_on_a_lower_peak_does_not_hide_the_higher_one() {
    // Three harmonics on 8 samples per field: the highest sample (1.3728,
    // at 25 nm) lies on a peak of 1.3755, while the image's maximum, 1.5723,
    // falls between the samples at −125 and −75 nm; the lowest sample
    // (0.5893, at −175 nm) lies in a trough of 0.5818, while the image's
    // minimum, 0.5639, falls between the samples at 75 and 125 nm. Both
    // are found.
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
    // Where the extremes and the samples' extremes lie: (value, x).
    let best = |lo_x: f64, hi_x: f64, sign: f64| {
        (0..=100_000)
            .map(|i| lo_x + (hi_x - lo_x) * i as f64 / 100_000.0)
            .map(|x| (sign * f(x), x))
            .fold(
                (f64::NEG_INFINITY, 0.0),
                |a, b| if b.0 > a.0 { b } else { a },
            )
    };
    let at = |k: usize| img.data[[0, k]];
    assert!(
        (top - at(4)).abs() < 1e-15 && (top - 1.3728).abs() < 5e-5,
        "{top}"
    );
    let (peak, _) = best(-25.0, 75.0, 1.0);
    assert!((peak - 1.3755).abs() < 5e-5, "{peak}");
    let (max, x_max) = best(-125.0, -75.0, 1.0);
    assert!(
        (max - dmax).abs() < 1e-9 && (max - 1.5723).abs() < 5e-5,
        "{max}"
    );
    assert!(x_max > -125.0 + 1.0 && x_max < -75.0 - 1.0, "{x_max}");
    assert!(
        (bottom - at(0)).abs() < 1e-15 && (bottom - 0.5893).abs() < 5e-5,
        "{bottom}"
    );
    let (trough, _) = best(-200.0, -125.0, -1.0);
    assert!((-trough - 0.5818).abs() < 5e-5, "{trough}");
    let (min, x_min) = best(75.0, 125.0, -1.0);
    assert!(
        (-min - dmin).abs() < 1e-9 && (-min - 0.5639).abs() < 5e-5,
        "{min}"
    );
    assert!(x_min > 75.0 + 1.0 && x_min < 125.0 - 1.0, "{x_min}");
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

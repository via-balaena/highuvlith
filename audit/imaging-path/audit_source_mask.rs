//! Audit of the illumination (source.rs) and mask (mask.rs) parts of the
//! imaging path, for Tentzhen's planned maskless stepper: a DMD whose mirrors
//! land 540 nm apart on the wafer (10x objective, NA 0.25, LED at 400 or
//! 410 nm, illumination cone much wider than the objective accepts, i.e.
//! sigma well above 1, threshold resist).
//!
//! Each test is named for the claim it checks. Tests whose name starts with
//! `defect_` assert the claim as stated and FAIL at fork main 32aaf58; the
//! failure message carries the measurement. The others pass at 32aaf58.
//! Every reference value is computed here from a closed form or an
//! independent quadrature, never from the code under test.
//!
//! Run: cargo +1.96.0 test -p highuvlith-core --test audit_source_mask -- --nocapture --test-threads=1

use std::f64::consts::PI;

use highuvlith_core::aerial::{sample_source, AerialImageEngine, ImagingSettings};
use highuvlith_core::mask::{LineOrientation, Mask, MaskFeature, MaskType, SpectrumMethod};
use highuvlith_core::math::fft2d::Fft2D;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::{
    e95_bandwidth_pm, sigma_from_coherence, IlluminationShape, SourceKind, SpectralShape,
    VuvSource, E95_OVER_FWHM_GAUSSIAN, E95_OVER_FWHM_LORENTZIAN, E95_OVER_FWHM_SINC2,
    SINC2_FWHM_X,
};
use highuvlith_core::types::{Complex64, GridConfig};

// ---------------------------------------------------------------- helpers

const MIRROR_NM: f64 = 540.0;
const NA: f64 = 0.25;

fn led(sigma: f64, wavelength_nm: f64) -> VuvSource {
    VuvSource {
        wavelength_nm,
        bandwidth_pm: 15_000.0,
        spectral_samples: 1,
        spectral_shape: SpectralShape::Gaussian,
        pulse_energy_mj: 0.0,
        rep_rate_hz: 0.0,
        illumination: IlluminationShape::Conventional { sigma },
    }
}

fn led_spectrum(fwhm_pm: f64, samples: usize, shape: SpectralShape) -> VuvSource {
    VuvSource {
        bandwidth_pm: fwhm_pm,
        spectral_samples: samples,
        spectral_shape: shape,
        ..led(1.0, 405.0)
    }
}

fn optics() -> ProjectionOptics {
    let mut o = ProjectionOptics::new(NA).unwrap();
    o.flare_fraction = 0.0;
    o.axial_chromatic_nm_per_pm = 0.0;
    o
}

fn sinc(u: f64) -> f64 {
    if u.abs() < 1e-12 {
        1.0
    } else {
        u.sin() / u
    }
}

fn moments(w: &[(f64, f64)]) -> (f64, f64, f64) {
    let sum: f64 = w.iter().map(|p| p.1).sum();
    let mean = w.iter().map(|p| p.0 * p.1).sum::<f64>() / sum;
    let var = w.iter().map(|p| (p.0 - mean).powi(2) * p.1).sum::<f64>() / sum;
    (sum, mean, var.sqrt())
}

/// Circular-pupil incoherent OTF at normalized frequency nu = f / (2 NA / lambda).
fn otf_circ(nu: f64) -> f64 {
    if nu >= 1.0 {
        0.0
    } else {
        2.0 / PI * (nu.acos() - nu * (1.0 - nu * nu).sqrt())
    }
}

/// Signed order of FFT index k on an n-point axis (k < n/2 -> k, else k - n).
fn order(k: usize, n: usize) -> i64 {
    if k < n / 2 {
        k as i64
    } else {
        k as i64 - n as i64
    }
}

/// Fourier-series coefficient c(m) of a clear line of width `w` centred at
/// `x0` on a grating of period `p` (dark background).
fn grating_coeff(q: i64, w: f64, p: f64, x0: f64) -> Complex64 {
    let amp = w / p * sinc(PI * q as f64 * w / p);
    Complex64::from_polar(amp, -2.0 * PI * q as f64 * x0 / p)
}

/// Pixel-centre x positions of the grid, `-L/2 + (j + 1/2) p`.
fn pixel_centres(g: &GridConfig) -> Vec<f64> {
    let l = g.field_size_nm();
    (0..g.size)
        .map(|j| -l / 2.0 + (j as f64 + 0.5) * g.pixel_nm)
        .collect()
}

fn contrast(v: &[f64]) -> f64 {
    let mx = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
    (mx - mn) / (mx + mn)
}

/// Incoherent image of a binary clear-line grating (|m|^2 = m), evaluated at
/// the given x positions: I(x) = sum_q c(q) OTF(q / (P 2NA/lambda)) e^{2 pi i q x / P}.
fn incoherent_image(xs: &[f64], w: f64, p: f64, x0: f64, lambda: f64) -> Vec<f64> {
    let fc2 = 2.0 * NA / lambda;
    let qmax = (fc2 * p).ceil() as i64 + 1;
    xs.iter()
        .map(|&x| {
            let mut acc = 0.0;
            for q in -qmax..=qmax {
                let t = otf_circ((q as f64).abs() / p / fc2);
                let c = grating_coeff(q, w, p, x0);
                acc += (c * Complex64::from_polar(t, 2.0 * PI * q as f64 * x / p)).re;
            }
            acc
        })
        .collect()
}

/// Independent Abbe reference of a clear-line grating under a uniform disk
/// source of radius `sigma` (sigma units, NA/lambda), uniform circular pupil,
/// in focus, scalar, no flare: a midpoint grid of `n_src` x `n_src` points
/// over the disk's bounding square, each point imaging the orders it lets
/// through the pupil. Returns I(x) at the given positions (arbitrary scale).
fn abbe_disk_image(
    xs: &[f64],
    w: f64,
    p: f64,
    x0: f64,
    lambda: f64,
    sigma: f64,
    n_src: usize,
) -> Vec<f64> {
    let g = lambda / (p * NA); // order spacing in sigma units
    let amax = ((sigma + 1.0) / g).ceil() as i64 + 1;
    let na = (2 * amax + 1) as usize;
    let mut t = vec![0.0f64; na * na];
    let h = 2.0 * sigma / n_src as f64;
    for iy in 0..n_src {
        let sy = -sigma + (iy as f64 + 0.5) * h;
        for ix in 0..n_src {
            let sx = -sigma + (ix as f64 + 0.5) * h;
            if sx * sx + sy * sy > sigma * sigma {
                continue;
            }
            let r2 = 1.0 - sy * sy;
            if r2 < 0.0 {
                continue;
            }
            let r = r2.sqrt();
            let lo = ((-r - sx) / g).ceil() as i64;
            let hi = ((r - sx) / g).floor() as i64;
            for a in lo.max(-amax)..=hi.min(amax) {
                for b in lo.max(-amax)..=hi.min(amax) {
                    t[((a + amax) as usize) * na + (b + amax) as usize] += 1.0;
                }
            }
        }
    }
    xs.iter()
        .map(|&x| {
            let mut acc = 0.0;
            for a in -amax..=amax {
                for b in -amax..=amax {
                    let tab = t[((a + amax) as usize) * na + (b + amax) as usize];
                    if tab == 0.0 {
                        continue;
                    }
                    let ca = grating_coeff(a, w, p, x0);
                    let cb = grating_coeff(b, w, p, x0);
                    acc += (ca
                        * cb.conj()
                        * Complex64::from_polar(tab, 2.0 * PI * (a - b) as f64 * x / p))
                    .re;
                }
            }
            acc
        })
        .collect()
}

/// Engine image row (lines along y, so every row is the same) of a
/// dark-field 1:1 DMD grating with lines `w` wide on `p`, one line centred
/// at `x0`, for a Conventional source of radius `sigma`.
fn engine_row(sigma: f64, lambda: f64, w: f64, p: f64, x0: f64, g: &GridConfig) -> (Vec<f64>, f64) {
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::LineSpace {
            cd: w,
            pitch: p,
            orientation: LineOrientation::Vertical,
            offset: x0,
        }],
        dark_field: true,
    };
    let settings = ImagingSettings {
        max_kernels: 512,
        ..ImagingSettings::default()
    };
    let engine = AerialImageEngine::with_settings(&led(sigma, lambda), &optics(), g.clone(), settings)
        .expect("engine builds");
    let captured = engine.kernels(0.0).captured_energy_fraction;
    let img = engine.compute(&mask, 0.0).data;
    (img.row(0).to_vec(), captured)
}

/// Exact N^2 c(m) e^{-i pi (mx+my)(N-1)/N} of a sum of clear rectangles
/// (dark field), from the separable closed form, at orders |m| <= mmax.
fn rect_sum_spectrum(rects: &[(f64, f64, f64, f64)], g: &GridConfig, mmax: i64) -> Vec<((usize, usize), Complex64)> {
    let n = g.size;
    let nf = n as f64;
    let l = g.field_size_nm();
    let axis = |m: i64, c: f64, w: f64| {
        Complex64::from_polar(w / l * sinc(PI * m as f64 * w / l), -2.0 * PI * m as f64 * c / l)
    };
    let mut out = Vec::new();
    for ky in 0..n {
        let my = order(ky, n);
        if my.abs() > mmax {
            continue;
        }
        for kx in 0..n {
            let mx = order(kx, n);
            if mx.abs() > mmax {
                continue;
            }
            let mut acc = Complex64::new(0.0, 0.0);
            for &(x, y, w, h) in rects {
                acc += axis(mx, x, w) * axis(my, y, h);
            }
            let phase =
                Complex64::from_polar(nf * nf, -PI * (mx + my) as f64 * (nf - 1.0) / nf);
            out.push(((ky, kx), acc * phase));
        }
    }
    out
}

/// Deterministic pseudo-random DMD bitmap (rows x cols, true = mirror on).
fn bitmap(rows: usize, cols: usize, seed: u64) -> Vec<Vec<bool>> {
    let mut s = seed;
    (0..rows)
        .map(|_| {
            (0..cols)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (s >> 33) % 2 == 1
                })
                .collect()
        })
        .collect()
}

/// Rect list (x, y, w, h) of the on mirrors of a bitmap: mirror (i, j)
/// centred at ((j - cols/2 + 1/2) a, (i - rows/2 + 1/2) a), side a - gap.
fn dmd_rects(bits: &[Vec<bool>], gap: f64) -> Vec<(f64, f64, f64, f64)> {
    let rows = bits.len();
    let cols = bits[0].len();
    let mut out = Vec::new();
    for (i, row) in bits.iter().enumerate() {
        for (j, &on) in row.iter().enumerate() {
            if on {
                let x = (j as f64 - cols as f64 / 2.0 + 0.5) * MIRROR_NM;
                let y = (i as f64 - rows as f64 / 2.0 + 0.5) * MIRROR_NM;
                out.push((x, y, MIRROR_NM - gap, MIRROR_NM - gap));
            }
        }
    }
    out
}

fn rect_mask(rects: &[(f64, f64, f64, f64)]) -> Mask {
    Mask {
        mask_type: MaskType::Binary,
        features: rects
            .iter()
            .map(|&(x, y, w, h)| MaskFeature::Rect { x, y, w, h })
            .collect(),
        dark_field: true,
    }
}

// ============================================================ SOURCE: sigma

/// sigma of a conventional source = illumination NA / objective NA: the
/// pupil-fill coordinate is normalized to NA/lambda, so a 1:1 grating of
/// pitch P images iff P > lambda / (NA (1 + sigma)) (wafer-scale pitch).
#[test]
fn sigma_is_illumination_na_over_objective_na_cutoff_pitch() {
    let lambda = 405.0;
    for sigma in [0.3, 0.6, 0.9] {
        let cutoff_pitch = lambda / (NA * (1.0 + sigma));
        let mut out = Vec::new();
        for factor in [1.03, 0.97] {
            let p = cutoff_pitch * factor;
            let g = GridConfig::new(64, 2.0 * p / 64.0).unwrap();
            let (row, _) = engine_row(sigma, lambda, p / 2.0, p, 0.0, &g);
            out.push(contrast(&row));
        }
        println!(
            "sigma {sigma}: cutoff pitch {cutoff_pitch:.1} nm; contrast at 1.03x {:.4}, at 0.97x {:.2e}",
            out[0], out[1]
        );
        assert!(out[0] > 1e-3, "pitch above lambda/(NA(1+sigma)) must image");
        assert!(out[1] < 1e-9, "pitch below lambda/(NA(1+sigma)) must not image");
    }
}

#[test]
fn conventional_fill_is_a_hard_disk_of_radius_sigma() {
    let s = led(0.6, 405.0);
    assert_eq!(s.intensity_at(0.6, 0.0), 1.0);
    assert_eq!(s.intensity_at(0.0, -0.6), 1.0);
    assert_eq!(s.intensity_at(0.6 + 1e-12, 0.0), 0.0);
    assert_eq!(s.intensity_at(0.43, 0.43), 0.0); // rho = 0.608
    // Sampled by the engine: weighted <sx^2> = sigma^2 / 4 for a uniform disk.
    let pts = sample_source(&s, None, 0.01).unwrap();
    let sxx: f64 = pts.iter().map(|p| p.weight * p.sx * p.sx).sum();
    let rmax = pts.iter().map(|p| p.sx.hypot(p.sy)).fold(0.0, f64::max);
    println!("sigma 0.6: {} points, <sx^2> {sxx:.6} (disk 0.09), max radius {rmax:.4}", pts.len());
    assert!((sxx - 0.09).abs() < 0.09 * 0.01);
    assert!(rmax <= 0.6);
}

/// The presets and the CLI refuse sigma > 1 (validate_sigma).
#[test]
fn presets_refuse_sigma_above_one() {
    assert!(VuvSource::hg_h_line(1.0).is_ok());
    assert!(VuvSource::hg_h_line(1.0001).is_err());
    assert!(VuvSource::hg_h_line(3.0).is_err());
    assert!(VuvSource::f2_laser(2.0).is_err());
}

/// What a struct-literal Conventional source with sigma > 1 becomes in the
/// engine's source sampling. Claim checked: the sampled fill is the disk of
/// radius sigma (<sx^2> = sigma^2/4, max radius sigma).
#[test]
fn defect_sigma_above_two_is_sampled_as_the_disk() {
    let mut worst: Vec<String> = Vec::new();
    for sigma in [1.0, 1.5, 2.0, 2.5, 3.0, 8.0] {
        let s = led(sigma, 405.0);
        let pts = sample_source(&s, None, 0.01).unwrap();
        let sxx: f64 = pts.iter().map(|p| p.weight * p.sx * p.sx).sum();
        let rmax = pts.iter().map(|p| p.sx.hypot(p.sy)).fold(0.0, f64::max);
        let axmax = pts.iter().map(|p| p.sx.abs()).fold(0.0, f64::max);
        let disk = sigma * sigma / 4.0;
        println!(
            "sigma {sigma}: {} points, <sx^2> {sxx:.4} (disk {disk:.4}, ratio {:.3}), max |sx| {axmax:.3}, max radius {rmax:.3}",
            pts.len(),
            sxx / disk
        );
        if (sxx / disk - 1.0).abs() > 0.01 || rmax > sigma + 1e-9 {
            worst.push(format!(
                "sigma {sigma}: <sx^2>/disk {:.3}, max radius {rmax:.3}",
                sxx / disk
            ));
        }
    }
    assert!(worst.is_empty(), "sampled fill is not the disk: {worst:?}");
}

/// Engine vs an independent Abbe quadrature for the DMD 1-mirror and
/// 2-mirror line gratings (pitch 1080 and 2160 nm) at sigma 0.5..3.
/// Claim checked: the engine images a Conventional source of any accepted
/// sigma as the disk it describes (contrast within 0.005 of the quadrature).
#[test]
fn defect_engine_matches_abbe_disk_reference_for_dmd_gratings_at_any_sigma() {
    let lambda = 405.0;
    let mut bad = Vec::new();
    for (lines, p) in [(1usize, 2.0 * MIRROR_NM), (2, 4.0 * MIRROR_NM)] {
        let w = p / 2.0;
        let g = GridConfig::new(64, 2160.0 / 64.0).unwrap();
        let x0 = g.pixel_nm / 2.0; // line centre on a pixel centre
        let xs = pixel_centres(&g);
        for sigma in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] {
            let (row, captured) = engine_row(sigma, lambda, w, p, x0, &g);
            let reference = abbe_disk_image(&xs, w, p, x0, lambda, sigma, 1200);
            let (ce, cr) = (contrast(&row), contrast(&reference));
            println!(
                "{lines}-mirror lines (pitch {p}): sigma {sigma}: engine {ce:.4}, Abbe disk {cr:.4}, diff {:+.4}, captured {captured:.6}",
                ce - cr
            );
            if (ce - cr).abs() > 0.005 {
                bad.push(format!("{lines}-mirror sigma {sigma}: engine {ce:.4} vs {cr:.4}"));
            }
        }
    }
    assert!(bad.is_empty(), "engine departs from the disk: {bad:?}");
}

/// The near-incoherent stepper. Closed form for an incoherently lit binary
/// 1:1 grating: C = (4/pi) OTF(nu1), nu1 = lambda / (2 NA P). Claim checked:
/// the most incoherent fill the presets and CLI accept (sigma = 1) images
/// the DMD gratings at the incoherent contrast (within 0.02).
#[test]
fn defect_sigma_one_is_not_the_incoherent_limit_for_dmd_gratings() {
    let mut bad = Vec::new();
    for lambda in [400.0, 405.0, 410.0] {
        for (lines, p) in [(1usize, 2.0 * MIRROR_NM), (2, 4.0 * MIRROR_NM)] {
            let w = p / 2.0;
            let g = GridConfig::new(64, 2160.0 / 64.0).unwrap();
            let x0 = g.pixel_nm / 2.0;
            let xs = pixel_centres(&g);
            let nu1 = lambda / (2.0 * NA * p);
            let closed = 4.0 / PI * otf_circ(nu1);
            let inc = contrast(&incoherent_image(&xs, w, p, x0, lambda));
            let (row, _) = engine_row(1.0, lambda, w, p, x0, &g);
            let c1 = contrast(&row);
            let big = contrast(&abbe_disk_image(&xs, w, p, x0, lambda, 8.0, 1600));
            println!(
                "lambda {lambda}: {lines}-mirror lines: incoherent closed form {closed:.4} (sampled {inc:.4}); engine sigma 1 {c1:.4}; Abbe disk sigma 8 {big:.4}"
            );
            assert!((closed - inc).abs() < 1e-9, "closed form vs sampled incoherent image");
            if (c1 - closed).abs() > 0.02 {
                bad.push(format!("{lambda} nm {lines}-mirror: sigma 1 {c1:.4} vs incoherent {closed:.4}"));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

// ======================================================= SOURCE: spectrum

#[test]
fn spectral_weights_sum_to_one_and_are_symmetric_for_an_led() {
    for n in [2usize, 3, 4, 5, 9, 21] {
        for shape in [SpectralShape::Gaussian, SpectralShape::Lorentzian] {
            let w = led_spectrum(15_000.0, n, shape.clone()).spectral_weights();
            let (sum, mean, _) = moments(&w);
            assert_eq!(w.len(), n);
            assert!((sum - 1.0).abs() < 1e-12);
            assert!((mean - 405.0).abs() < 1e-9, "{shape:?} n {n}: mean {mean}");
        }
    }
}

/// Claim: `bandwidth_pm` is the FWHM of the sampled line (source.rs:202,
/// :1262). Checked: the weighted rms width of the samples equals the line's
/// rms (Gaussian: FWHM / 2.3548) within 5 %.
#[test]
fn defect_gaussian_samples_keep_the_line_rms_width() {
    let fwhm = 15_000.0; // a 15 nm LED
    let true_rms = fwhm * 1e-3 / (2.0 * (2.0 * 2f64.ln()).sqrt());
    let mut bad = Vec::new();
    for n in [3usize, 5, 7, 9, 11, 15, 21, 41] {
        let w = led_spectrum(fwhm, n, SpectralShape::Gaussian).spectral_weights();
        let (_, _, rms) = moments(&w);
        let rel = rms / true_rms - 1.0;
        println!("Gaussian 15 nm FWHM, {n:2} samples: sampled rms {rms:.4} nm vs {true_rms:.4} nm ({:+.1} %)", 100.0 * rel);
        if rel.abs() > 0.05 {
            bad.push(format!("{n} samples: {:+.1} %", 100.0 * rel));
        }
    }
    assert!(bad.is_empty(), "sampled rms width off: {bad:?}");
}

/// Claim: the derived `e95_bandwidth` describes the line that is imaged.
/// Checked for the Lorentzian: the samples span +-2.5 FWHM, which holds
/// (2/pi) atan(5) = 87.4 % of the line, while E95 = 12.7 FWHM.
#[test]
fn defect_lorentzian_samples_span_the_reported_e95() {
    let fwhm = 1.1; // F2 preset
    let f2 = VuvSource::f2_laser(0.7).unwrap();
    let w = f2.spectral_weights();
    let span_pm = (w.last().unwrap().0 - w[0].0) * 1e3;
    let e95 = e95_bandwidth_pm(&SpectralShape::Lorentzian, fwhm);
    let held = 2.0 / PI * 5.0f64.atan();
    println!("F2 Lorentzian: samples span {span_pm:.3} pm (+-2.5 FWHM holds {:.1} % of the line); E95 {e95:.3} pm", 100.0 * held);
    assert!(span_pm >= e95, "sampled span {span_pm:.3} pm < E95 {e95:.3} pm");
}

/// The E95/FWHM constants against independent quadrature of each line.
#[test]
fn e95_over_fwhm_constants_match_quadrature() {
    // Gaussian: 95 % inside +-1.959964 sigma; FWHM = 2.354820 sigma.
    let z = 1.959_963_984_540_054;
    let g = 2.0 * z / (2.0 * (2.0 * 2f64.ln()).sqrt());
    assert!((g - E95_OVER_FWHM_GAUSSIAN).abs() < 1e-12, "{g}");
    // Lorentzian: CDF within +-a gamma is (2/pi) atan(a).
    let a = (0.475 * PI).tan();
    assert!((a - E95_OVER_FWHM_LORENTZIAN).abs() < 1e-9, "{a}");
    // sinc^2(pi x): half maximum, then the 95 % half-width by Simpson.
    let f = |x: f64| sinc(PI * x).powi(2);
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if f(m) > 0.5 {
            lo = m
        } else {
            hi = m
        }
    }
    let fwhm_x = 2.0 * lo;
    assert!((fwhm_x - SINC2_FWHM_X).abs() < 1e-12, "{fwhm_x}");
    let integral = |b: f64| {
        let n = 200_000;
        let h = b / n as f64;
        let mut s = f(0.0) + f(b);
        for i in 1..n {
            s += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        s * h / 3.0
    };
    let (mut lo, mut hi) = (1.0, 4.0);
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        if 2.0 * integral(m) < 0.95 {
            lo = m
        } else {
            hi = m
        }
    }
    let ratio = 2.0 * lo / fwhm_x;
    let main_lobe = 2.0 * integral(1.0);
    println!("sinc^2: FWHM_x {fwhm_x:.12}, E95/FWHM {ratio:.9} (const {E95_OVER_FWHM_SINC2}), main lobe {main_lobe:.5}");
    assert!((ratio - E95_OVER_FWHM_SINC2).abs() < 1e-6);
    // "side lobes carry ~10 % of the line energy"
    assert!((1.0 - main_lobe - 0.0972).abs() < 0.001);
}

/// Claim: a `Tabulated` spectrum is the measured spectrum. Checked: no
/// sample carries light at wavelengths outside the table.
#[test]
fn defect_tabulated_spectrum_has_no_light_outside_the_table() {
    // A 405 nm, 15 nm FWHM LED measured over 395-415 nm only.
    let sig = 15.0 / 2.354_820_045;
    let xs: Vec<f64> = (0..=200).map(|i| 395.0 + 0.1 * i as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|x| (-(x - 405.0f64).powi(2) / (2.0 * sig * sig)).exp()).collect();
    println!("table ends: I(395) = {:.3}, I(415) = {:.3}", ys[0], ys[200]);
    let src = led_spectrum(
        15_000.0,
        21,
        SpectralShape::Tabulated {
            wavelengths_nm: xs,
            intensities: ys,
        },
    );
    let w = src.spectral_weights();
    let outside: f64 = w.iter().filter(|p| p.0 < 395.0 || p.0 > 415.0).map(|p| p.1).sum();
    println!(
        "21 samples from {:.1} to {:.1} nm; weight outside the 395-415 nm table: {:.3}",
        w[0].0,
        w.last().unwrap().0,
        outside
    );
    assert!(outside < 1e-12, "weight {outside:.3} placed outside the table");
}

/// Claim: the samples of a tabulated LED spectrum follow the table. Checked
/// with an asymmetric LED table (peak 405, sigma 5 nm blue side, 8 nm red
/// side), `bandwidth_pm` set to its FWHM, `wavelength_nm` at the peak: the
/// sampled mean and rms vs the table's own (trapezoid) moments.
#[test]
fn tabulated_led_samples_follow_the_table_moments() {
    let (sl, sr) = (5.0f64, 8.0f64);
    let xs: Vec<f64> = (0..=1400).map(|i| 360.0 + 0.1 * i as f64).collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|&x| {
            let s = if x < 405.0 { sl } else { sr };
            (-(x - 405.0).powi(2) / (2.0 * s * s)).exp()
        })
        .collect();
    let fwhm_nm = (2.0 * 2f64.ln()).sqrt() * (sl + sr);
    // table moments by the trapezoid rule
    let mut m0 = 0.0;
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    for i in 1..xs.len() {
        let dx = xs[i] - xs[i - 1];
        for (x, y) in [(xs[i - 1], ys[i - 1]), (xs[i], ys[i])] {
            m0 += 0.5 * dx * y;
            m1 += 0.5 * dx * y * x;
            m2 += 0.5 * dx * y * x * x;
        }
    }
    let tmean = m1 / m0;
    let trms = (m2 / m0 - tmean * tmean).sqrt();
    for n in [5usize, 9, 21, 41] {
        let src = VuvSource {
            bandwidth_pm: fwhm_nm * 1e3,
            ..led_spectrum(
                0.0,
                n,
                SpectralShape::Tabulated {
                    wavelengths_nm: xs.clone(),
                    intensities: ys.clone(),
                },
            )
        };
        let (_, mean, rms) = moments(&src.spectral_weights());
        println!(
            "asymmetric LED table, {n:2} samples: mean {mean:.3} (table {tmean:.3}), rms {rms:.3} (table {trms:.3})"
        );
        if n >= 21 {
            assert!((mean - tmean).abs() < 0.05 && (rms / trms - 1.0).abs() < 0.01);
        }
    }
}

/// Input validation: a NaN or negative FWHM should be refused or flagged.
#[test]
fn defect_nan_or_negative_bandwidth_is_refused() {
    let nan = led_spectrum(f64::NAN, 5, SpectralShape::Gaussian).spectral_weights();
    let neg = led_spectrum(-15_000.0, 5, SpectralShape::Gaussian).spectral_weights();
    println!("NaN FWHM weights: {nan:?}");
    println!("negative FWHM weights: {neg:?}");
    let finite = nan.iter().all(|p| p.0.is_finite() && p.1.is_finite());
    let ordered = neg.windows(2).all(|p| p[1].0 > p[0].0);
    assert!(finite && ordered, "NaN FWHM gives NaN weights: {}; negative FWHM accepted (reversed order): {}", !finite, !ordered);
}

/// sigma_from_coherence: documented "clamped to [sigma_core, 1]".
#[test]
fn defect_sigma_from_coherence_total_over_its_documented_inputs() {
    assert_eq!(sigma_from_coherence(1.0, 0.05), 0.05);
    assert_eq!(sigma_from_coherence(0.0, 0.05), 1.0);
    let nan = sigma_from_coherence(f64::NAN, 0.05);
    let panics = std::panic::catch_unwind(|| sigma_from_coherence(0.5, 1.5)).is_err();
    println!("sigma_from_coherence(NaN, 0.05) = {nan}; sigma_from_coherence(0.5, 1.5) panics: {panics}");
    assert!(!panics && nan.is_finite());
}

/// Doc claim (source.rs:197-199, test comment "fully incoherent fill"):
/// zero coherence maps to sigma 1 = a fully incoherent (uniform) fill.
/// Checked: the CoherentGaussian fill it is used in, at rho = 1.
#[test]
fn defect_coherent_gaussian_at_sigma_one_is_a_uniform_fill() {
    let s = VuvSource {
        illumination: IlluminationShape::CoherentGaussian {
            sigma: sigma_from_coherence(0.0, 0.05),
        },
        ..led(1.0, 405.0)
    };
    let edge = s.intensity_at(0.999, 0.0);
    let centre = s.intensity_at(0.0, 0.0);
    println!("CoherentGaussian sigma 1: I(0) = {centre}, I(0.999) = {edge:.4}");
    assert!((edge / centre - 1.0).abs() < 0.01, "edge/centre {:.3}", edge / centre);
}

/// Quadrupole: four equal poles on the axes (0/90/180/270 deg), each the
/// intersection of a disk and a wedge; Dipole: two equal disks.
#[test]
fn quadrupole_and_dipole_poles_are_equal_and_where_documented() {
    let q = VuvSource {
        illumination: IlluminationShape::Quadrupole {
            sigma_center: 0.6,
            sigma_radius: 0.25,
            opening_angle_deg: 30.0,
        },
        ..led(1.0, 405.0)
    };
    let mut area = [0usize; 4];
    let n = 801;
    for i in 0..n {
        for j in 0..n {
            let x = -1.0 + 2.0 * (i as f64 + 0.5) / n as f64;
            let y = -1.0 + 2.0 * (j as f64 + 0.5) / n as f64;
            if q.intensity_at(x, y) > 0.0 {
                let a = y.atan2(x).to_degrees();
                let k = (((a + 45.0).rem_euclid(360.0)) / 90.0) as usize;
                area[k] += 1;
            }
        }
    }
    println!("quadrupole pole cell counts (0, 90, 180, 270 deg): {area:?}");
    assert!(area.iter().all(|&a| a == area[0] && a > 0));
    // At 45 deg nothing is lit (no "quasar" orientation parameter).
    assert_eq!(q.intensity_at(0.6 * 0.5f64.sqrt(), 0.6 * 0.5f64.sqrt()), 0.0);
}

// =================================================================== MASK

/// Area and mean transmission of a rasterized 540 nm mirror vs its exact
/// geometry, on grids whose pixel does and does not divide 540 nm, at a
/// sub-pixel position.
#[test]
fn mirror_raster_area_is_exact_on_any_grid() {
    for (n, p) in [(64usize, 33.75), (128, 13.0), (256, 7.0), (64, 61.3)] {
        let g = GridConfig::new(n, p).unwrap();
        let rects = [(13.7, -5.1, MIRROR_NM, MIRROR_NM)];
        let r = rect_mask(&rects).rasterize(&g);
        let area: f64 = r.iter().map(|v| v.re).sum::<f64>() * p * p;
        let imag: f64 = r.iter().map(|v| v.im.abs()).sum();
        let over = r.iter().any(|v| v.re < -1e-15 || v.re > 1.0 + 1e-15);
        println!("pixel {p} nm: area {area:.9} nm^2 (exact {})", MIRROR_NM * MIRROR_NM);
        assert!((area / (MIRROR_NM * MIRROR_NM) - 1.0).abs() < 1e-12);
        assert!(imag == 0.0 && !over);
    }
}

/// Edge placement: the coverage of each edge pixel equals its overlap
/// with the rectangle, and a pixel-aligned 540 nm mirror covers exactly
/// 540/p whole pixels (no off-by-one), symmetric about its centre.
#[test]
fn mirror_raster_edges_and_widths() {
    let g = GridConfig::new(64, 33.75).unwrap(); // 16 px per mirror
    let l = g.field_size_nm();
    let r = rect_mask(&[(0.0, 0.0, MIRROR_NM, MIRROR_NM)]).rasterize(&g);
    let row: Vec<f64> = r.row(32).iter().map(|v| v.re).collect();
    let ones = row.iter().filter(|&&v| (v - 1.0).abs() < 1e-15).count();
    let partial = row.iter().filter(|&&v| v > 1e-15 && v < 1.0 - 1e-15).count();
    assert_eq!((ones, partial), (16, 0));
    for j in 0..32 {
        assert_eq!(row[j], row[63 - j]);
    }
    // Sub-pixel edge: mirror centred at x = 10 nm: left edge at -260 nm.
    let r = rect_mask(&[(10.0, 0.0, MIRROR_NM, MIRROR_NM)]).rasterize(&g);
    for (j, v) in r.row(32).iter().enumerate() {
        let a = -l / 2.0 + j as f64 * g.pixel_nm;
        let b = a + g.pixel_nm;
        let overlap = (b.min(280.0) - a.max(-260.0)).max(0.0) / g.pixel_nm;
        assert!((v.re - overlap).abs() < 1e-12, "pixel {j}: {} vs {overlap}", v.re);
    }
}

/// Closed forms of the DMD line gratings: the 1-mirror (pitch 1080) and
/// 2-mirror (pitch 2160) 50 % gratings have orders only at q/P, |c(1)| = 1/pi,
/// |c(q)| = |sinc(pi q/2)|/2, even orders zero.
#[test]
fn dmd_line_gratings_first_order_at_one_over_pitch() {
    let fft = Fft2D::new();
    for (p, n) in [(2.0 * MIRROR_NM, 64usize), (4.0 * MIRROR_NM, 128)] {
        let mask = Mask {
            dark_field: true,
            ..Mask::line_space(p / 2.0, p).unwrap()
        };
        let g = mask.commensurate_grid(n, 30.0).unwrap();
        let periods = (g.field_size_nm() / p).round() as i64;
        assert_eq!(mask.spectrum_method(&g), SpectrumMethod::Analytic);
        let s = mask.spectrum(&g, &fft);
        let n2 = (n * n) as f64;
        for ((ky, kx), v) in s.indexed_iter() {
            let (my, mx) = (order(ky, n), order(kx, n));
            let expect = if my != 0 || mx % periods != 0 {
                0.0
            } else {
                let q = mx / periods;
                if q == 0 {
                    0.5
                } else {
                    (0.5 * sinc(PI * q as f64 * 0.5)).abs()
                }
            };
            assert!((v.norm() / n2 - expect).abs() < 1e-12, "P {p}: m ({my},{mx}): {} vs {expect}", v.norm() / n2);
        }
        let first = s[[0, periods as usize]].norm() / n2;
        println!("pitch {p}: field {} nm = {periods} periods; first order at k = {periods} (f = {:.6e}/nm = 1/P {:.6e}), |c1| = {first:.12} (1/pi {:.12})", g.field_size_nm(), periods as f64 / g.field_size_nm(), 1.0 / p, 1.0 / PI);
        assert!((first - 1.0 / PI).abs() < 1e-12);
    }
}

/// A DMD pattern as a list of touching 540 nm square Rects (one per on
/// mirror, no gaps, every other column on) has the same spectrum as the
/// LineSpace grating it draws.
#[test]
fn dmd_rect_list_equals_line_space_grating() {
    let fft = Fft2D::new();
    let g = GridConfig::new(128, 16.0 * MIRROR_NM / 128.0).unwrap(); // 16 x 16 mirrors
    let bits: Vec<Vec<bool>> = (0..16).map(|_| (0..16).map(|j| j % 2 == 0).collect()).collect();
    let rects = dmd_rects(&bits, 0.0);
    let m = rect_mask(&rects);
    // on columns j even: centres at (j - 7.5) * 540 -> -4050, -2970, ...
    let ls = Mask {
        dark_field: true,
        ..Mask::line_space_with(MIRROR_NM, 2.0 * MIRROR_NM, LineOrientation::Vertical, -7.5 * MIRROR_NM).unwrap()
    };
    let (a, b) = (m.spectrum(&g, &fft), ls.spectrum(&g, &fft));
    let scale = b[[0, 0]].norm();
    let err = a.iter().zip(b.iter()).map(|(x, y)| (x - y).norm()).fold(0.0, f64::max) / scale;
    println!("{} rects, method {:?}; max |S_rects - S_linespace| / S(0) = {err:.2e}", rects.len(), m.spectrum_method(&g));
    assert!(err < 1e-9);
}

/// A DMD bitmap with gaps between mirrors, as a Rect list, against the
/// exact closed form summed rect by rect, inside the imaging band
/// |f| <= (1 + 2) NA / lambda. Covers both evaluation paths the mask takes:
/// small lists (analytic) and lists over the cost budget (raster fallback).
#[test]
fn dmd_bitmap_with_gaps_matches_closed_form_in_imaging_band() {
    let fft = Fft2D::new();
    let lambda = 400.0;
    // (mirrors per side, grid size, gap nm): pixel 540*k/n.
    let cases = [(8usize, 128usize, 36.0), (16, 256, 36.0), (32, 256, 36.0), (32, 256, 0.0), (32, 512, 36.0), (32, 512, 0.0), (32, 1024, 36.0)];
    let mut worst_all: Vec<(String, f64)> = Vec::new();
    for (k, n, gap) in cases {
        let g = GridConfig::new(n, k as f64 * MIRROR_NM / n as f64).unwrap();
        let bits = bitmap(k, k, 7 + k as u64);
        let rects = dmd_rects(&bits, gap);
        let m = rect_mask(&rects);
        let method = m.spectrum_method(&g);
        let s = m.spectrum(&g, &fft);
        let mmax = (3.0 * NA / lambda * g.field_size_nm()).ceil() as i64;
        let reference = rect_sum_spectrum(&rects, &g, mmax);
        let dc = reference
            .iter()
            .find(|(k, _)| *k == (0, 0))
            .unwrap()
            .1
            .norm();
        let worst = reference
            .iter()
            .map(|((ky, kx), v)| (s[[*ky, *kx]] - v).norm())
            .fold(0.0, f64::max)
            / dc;
        let aligned = ((MIRROR_NM - gap) / g.pixel_nm).fract().abs() < 1e-9 && (gap / 2.0 / g.pixel_nm).fract().abs() < 1e-9;
        println!(
            "{k}x{k} mirrors ({} on), gap {gap} nm, pixel {:.4} nm (edges pixel-aligned: {aligned}): method {method:?}, max error in band |m| <= {mmax} = {worst:.2e} of DC",
            rects.len(),
            g.pixel_nm
        );
        if method == SpectrumMethod::Analytic || aligned {
            worst_all.push((format!("{k}x{k} gap {gap} n {n} {method:?}"), worst));
        }
    }
    for (label, e) in &worst_all {
        assert!(*e < 1e-9, "{label}: {e:.2e}");
    }
}

/// Gaps between mirrors as a lattice: RectArray(w = h = 540 - g, pitch 1080
/// x 540) for 1-mirror lines; closed form c(qx, qy) = product of sinc terms.
#[test]
fn dmd_gapped_line_lattice_closed_form() {
    let gap = 36.0;
    let a = MIRROR_NM - gap;
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::RectArray {
            w: a,
            h: a,
            pitch_x: 2.0 * MIRROR_NM,
            pitch_y: MIRROR_NM,
            offset_x: 0.0,
            offset_y: 0.0,
        }],
        dark_field: true,
    };
    let g = mask.commensurate_grid(64, 40.0).unwrap();
    let n = 64;
    let s = mask.spectrum(&g, &Fft2D::new());
    let l = g.field_size_nm();
    let (px, py) = ((l / (2.0 * MIRROR_NM)).round() as i64, (l / MIRROR_NM).round() as i64);
    let mut worst: f64 = 0.0;
    for ((ky, kx), v) in s.indexed_iter() {
        let (my, mx) = (order(ky, n), order(kx, n));
        let expect = if mx % px != 0 || my % py != 0 {
            0.0
        } else {
            let (qx, qy) = (mx / px, my / py);
            (a / (2.0 * MIRROR_NM) * sinc(PI * qx as f64 * a / (2.0 * MIRROR_NM)))
                * (a / MIRROR_NM * sinc(PI * qy as f64 * a / MIRROR_NM))
        };
        worst = worst.max((v.norm() / (n * n) as f64 - expect.abs()).abs());
    }
    println!("RectArray gap {gap}: field {l} nm, max |S|/N^2 error {worst:.2e}, DC {:.6} (closed {:.6})", s[[0, 0]].re / 4096.0, a * a / (2.0 * MIRROR_NM * MIRROR_NM));
    assert!(worst < 1e-12);
}

/// Analytic and FFT paths agree for a DMD pattern: FFT(raster) times the
/// pixel transfer function equals the analytic spectrum when the mirror
/// edges sit on pixel boundaries; otherwise the error falls with the pixel.
#[test]
fn analytic_and_fft_spectra_agree_for_dmd_pattern() {
    let fft = Fft2D::new();
    let bits = bitmap(8, 8, 3);
    let lambda = 400.0;
    for (gap, n) in [(0.0, 128usize), (36.0, 128), (36.0, 512)] {
        let g = GridConfig::new(n, 8.0 * MIRROR_NM / n as f64).unwrap();
        let rects = dmd_rects(&bits, gap);
        let m = rect_mask(&rects);
        let exact = m.spectrum(&g, &fft);
        let mut raw = m.rasterize(&g);
        fft.forward(&mut raw);
        let mut tr = raw.clone();
        for ((ky, kx), v) in tr.indexed_iter_mut() {
            *v *= sinc(PI * order(kx, n) as f64 / n as f64) * sinc(PI * order(ky, n) as f64 / n as f64);
        }
        let mmax = (3.0 * NA / lambda * g.field_size_nm()).ceil() as i64;
        let dc = exact[[0, 0]].norm();
        let (mut e_tr, mut e_raw) = (0.0f64, 0.0f64);
        for ((ky, kx), v) in exact.indexed_iter() {
            if order(ky, n).abs() > mmax || order(kx, n).abs() > mmax {
                continue;
            }
            e_tr = e_tr.max((tr[[ky, kx]] - v).norm() / dc);
            e_raw = e_raw.max((raw[[ky, kx]] - v).norm() / dc);
        }
        println!("gap {gap}, pixel {:.4}: in band |m|<={mmax}: FFT*transfer err {e_tr:.2e}, plain FFT(raster) err {e_raw:.2e} (of DC)", g.pixel_nm);
        if gap == 0.0 {
            assert!(e_tr < 1e-12);
        }
    }
}

/// Wafer scale: every mask length is a wafer length. A 1080 nm grating
/// cuts off at the wafer-side lambda/(NA(1+sigma)) with sigma ~ 0 and
/// images with sigma 0.6 (lambda/(NA 1.6) = 1012.5 nm): nothing divides
/// by the 10x (or 4x) reduction.
#[test]
fn mask_dimensions_are_wafer_scale() {
    let lambda = 405.0;
    let p = 2.0 * MIRROR_NM;
    let g = GridConfig::new(64, 2.0 * p / 64.0).unwrap();
    let (coh, _) = engine_row(0.01, lambda, p / 2.0, p, 0.0, &g);
    let (part, _) = engine_row(0.6, lambda, p / 2.0, p, 0.0, &g);
    println!("1080 nm pitch: contrast sigma 0.01 {:.2e} (coherent cutoff lambda/NA = 1620 nm), sigma 0.6 {:.4}", contrast(&coh), contrast(&part));
    assert!(contrast(&coh) < 1e-9 && contrast(&part) > 0.01);
    let mut o = optics();
    o.reduction = 10.0;
    let mask = Mask { dark_field: true, ..Mask::line_space(p / 2.0, p).unwrap() };
    let a = AerialImageEngine::new(&led(0.6, lambda), &optics(), g.clone(), 64).unwrap().compute(&mask, 0.0).data;
    let b = AerialImageEngine::new(&led(0.6, lambda), &o, g.clone(), 64).unwrap().compute(&mask, 0.0).data;
    assert_eq!(a, b, "scalar image independent of the reduction ratio");
}

/// Input handling: a mirror with zero or NaN size is skipped silently by
/// rasterize/spectrum and by the engine; only `Mask::validate` reports it.
#[test]
fn defect_invalid_mirror_is_reported_by_the_imaging_path() {
    let g = GridConfig::new(64, 33.75).unwrap();
    let bad = rect_mask(&[(0.0, 0.0, 0.0, MIRROR_NM), (600.0, 0.0, f64::NAN, MIRROR_NM)]);
    assert!(bad.validate().is_err());
    let s = bad.spectrum(&g, &Fft2D::new());
    let dark = s.iter().all(|v| v.norm() == 0.0);
    let img = AerialImageEngine::new(&led(0.6, 405.0), &optics(), g.clone(), 16).unwrap().compute(&bad, 0.0);
    println!("invalid mirrors: spectrum all zero {dark}; engine image max {:.3e}", img.data.iter().cloned().fold(0.0, f64::max));
    assert!(!dark, "engine imaged an all-dark mask without reporting the invalid features");
}

/// Field wrap: geometry outside [-L/2, L/2) is clipped, not wrapped
/// (mask.rs:18-20). A mirror straddling the field edge keeps only its
/// inside part.
#[test]
fn geometry_outside_the_field_is_clipped_not_wrapped() {
    let g = GridConfig::new(64, 33.75).unwrap(); // L = 2160
    let r = rect_mask(&[(1080.0, 0.0, MIRROR_NM, MIRROR_NM)]).rasterize(&g);
    let area: f64 = r.iter().map(|v| v.re).sum::<f64>() * 33.75 * 33.75;
    let left_col: f64 = r.column(0).iter().map(|v| v.re).sum();
    println!("mirror centred on the field edge: area {area} (half {}), left column sum {left_col}", MIRROR_NM * MIRROR_NM / 2.0);
    assert!((area - MIRROR_NM * MIRROR_NM / 2.0).abs() < 1e-6 && left_col == 0.0);
}

/// The capability-matrix row (docs/capability-matrix.md:77) says the
/// raster fallback is used "only for self-intersecting or overlapping
/// polygons". Checked: a plain list of non-overlapping mirror Rects.
#[test]
fn defect_raster_fallback_only_for_polygons() {
    // 64 x 64 mirror field (34.56 um) on a 256 grid (pixel 135 nm).
    let g = GridConfig::new(256, 64.0 * MIRROR_NM / 256.0).unwrap();
    let mut methods = Vec::new();
    for count in [60usize, 200, 1000, 1012, 1013, 1024, 1025, 2000] {
        let rects: Vec<(f64, f64, f64, f64)> = (0..count)
            .map(|i| {
                let (r, c) = (i / 64, i % 64);
                ((c as f64 - 31.5) * MIRROR_NM, (r as f64 - 31.5) * MIRROR_NM, 500.0, 500.0)
            })
            .collect();
        let m = rect_mask(&rects);
        let meth = m.spectrum_method(&g);
        println!("{count} mirror rects on a 256 grid: {meth:?}");
        methods.push((count, meth));
    }
    assert!(methods.iter().all(|(_, m)| *m == SpectrumMethod::Analytic), "{methods:?}");
}

// ============================================================ added round 2

/// Doc claim (mask.rs:62-64, docs/masks.md "Exact spectrum"): the raster
/// path leaves an error "of first order in p/L ... about 0.4 % of DC at the
/// second order for 4 nm pixels on a 256 nm field". The doc names no mask;
/// measured on the crate's own fixture rect (41.7 x 60.1 nm at (3.3, -5.2)),
/// FFT(raster) x pixel transfer vs the analytic spectrum.
#[test]
fn raster_path_error_claim_measured() {
    let fft = Fft2D::new();
    let m = rect_mask(&[(3.3, -5.2, 41.7, 60.1)]);
    for n in [64usize, 128, 256, 512] {
        let g = GridConfig::new(n, 256.0 / n as f64).unwrap();
        let exact = m.spectrum(&g, &fft);
        let mut r = m.rasterize(&g);
        fft.forward(&mut r);
        for ((ky, kx), v) in r.indexed_iter_mut() {
            *v *= sinc(PI * order(kx, n) as f64 / n as f64) * sinc(PI * order(ky, n) as f64 / n as f64);
        }
        let dc = exact[[0, 0]].norm();
        let at = |my: i64, mx: i64| {
            let ky = if my < 0 { (n as i64 + my) as usize } else { my as usize };
            let kx = if mx < 0 { (n as i64 + mx) as usize } else { mx as usize };
            (r[[ky, kx]] - exact[[ky, kx]]).norm() / dc
        };
        let mut worst2: f64 = 0.0;
        for my in -2..=2i64 {
            for mx in -2..=2i64 {
                worst2 = worst2.max(at(my, mx));
            }
        }
        println!(
            "pixel {:.3} nm: raster-path error / DC at (0,2) {:.2e}, (2,0) {:.2e}, (2,2) {:.2e}, max over |m|<=2 {:.2e}",
            g.pixel_nm,
            at(0, 2),
            at(2, 0),
            at(2, 2),
            worst2
        );
    }
}

/// aerial.rs:2136-2137 says the raster entry point and the spectrum path
/// "may differ only by edge sampling". Checked on a pixel-aligned DMD
/// grating (16 px per mirror, no edge sampling at all), sigma 1.
#[test]
fn defect_raster_entry_point_equals_compute_for_pixel_aligned_dmd() {
    let g = GridConfig::new(64, 2160.0 / 64.0).unwrap();
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::LineSpace {
            cd: MIRROR_NM,
            pitch: 2.0 * MIRROR_NM,
            orientation: LineOrientation::Vertical,
            offset: 0.0, // edges at +-270 nm = 8 px from the centre boundary
        }],
        dark_field: true,
    };
    let settings = ImagingSettings { max_kernels: 512, ..ImagingSettings::default() };
    let engine = AerialImageEngine::with_settings(&led(1.0, 405.0), &optics(), g.clone(), settings).unwrap();
    let a = engine.compute(&mask, 0.0).data;
    let raster = mask.rasterize(&g);
    let aligned = raster.iter().all(|v| v.re == 0.0 || v.re == 1.0);
    let b = engine.compute_from_transmittance(&raster, 0.0).data;
    let diff = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    let (ca, cb) = (contrast(&a.row(0).to_vec()), contrast(&b.row(0).to_vec()));
    // The same raster with the pixel transfer function applied first.
    let n = g.size;
    let mut spec = raster.clone();
    Fft2D::new().forward(&mut spec);
    for ((ky, kx), v) in spec.indexed_iter_mut() {
        *v *= sinc(PI * order(kx, n) as f64 / n as f64) * sinc(PI * order(ky, n) as f64 / n as f64);
    }
    let c = engine.compute_from_spectrum(&spec, 0.0).data;
    let diff_tr = a.iter().zip(c.iter()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    println!("pixel-aligned raster (all 0/1: {aligned}): max |I_compute - I_raster| {diff:.2e}; contrast {ca:.5} vs {cb:.5}; with pixel transfer applied: max diff {diff_tr:.2e}");
    assert!(diff_tr < 1e-12);
    assert!(aligned);
    assert!(diff < 1e-9, "max image difference {diff:.2e}");
}

/// line_label: "the heritage line this source sits on (within 0.5 nm)".
/// A 405 nm LED is reported as the mercury h-line in derived quantities.
#[test]
fn led_at_405_nm_is_labelled_mercury_h_line() {
    assert_eq!(led(0.5, 405.0).line_label(), Some("Hg h-line (NIST air wavelength 404.6563 nm)"));
    assert_eq!(led(0.5, 400.0).line_label(), None);
    assert_eq!(led(0.5, 410.0).line_label(), None);
}

#[test]
fn annular_fill_is_the_ring_between_its_radii() {
    let s = VuvSource {
        illumination: IlluminationShape::Annular { sigma_inner: 0.5, sigma_outer: 0.9 },
        ..led(1.0, 405.0)
    };
    for (r, lit) in [(0.0, 0.0), (0.46, 0.0), (0.499, 0.0), (0.5, 1.0), (0.7, 1.0), (0.9, 1.0), (0.901, 0.0)] {
        assert_eq!(s.intensity_at(r, 0.0), lit, "rho {r}");
        assert_eq!(s.intensity_at(0.0, -r), lit, "rho {r}");
    }
    let kind: SourceKind = s.into();
    assert_eq!(kind.sigma_outer(), Some(0.9));
}

/// Quadrupole pole = disk (radius sigma_radius about sigma_center on an
/// axis) cut to a wedge of full angle opening_angle_deg about that axis.
#[test]
fn quadrupole_opening_angle_is_the_full_pole_width() {
    let s = VuvSource {
        illumination: IlluminationShape::Quadrupole {
            sigma_center: 0.6,
            sigma_radius: 0.25,
            opening_angle_deg: 30.0,
        },
        ..led(1.0, 405.0)
    };
    let at = |deg: f64| s.intensity_at(0.6 * deg.to_radians().cos(), 0.6 * deg.to_radians().sin());
    // 20 deg: inside the disk (distance 2 * 0.6 * sin 10 deg = 0.208) but outside +-15 deg.
    assert_eq!((at(0.0), at(10.0), at(14.9), at(20.0), at(-20.0), at(110.0)), (1.0, 1.0, 1.0, 0.0, 0.0, 0.0));
}

#[test]
fn validate_rejects_bad_mirror_sizes() {
    for (w, h) in [(0.0, 540.0), (-540.0, 540.0), (f64::NAN, 540.0), (540.0, 0.0), (540.0, f64::INFINITY)] {
        assert!(rect_mask(&[(0.0, 0.0, w, h)]).validate().is_err(), "w {w} h {h}");
    }
    assert!(rect_mask(&[(0.0, 0.0, 540.0, 540.0)]).validate().is_ok());
}

/// A monochromatic line (FWHM 0) left at several spectral samples.
/// Claim checked: spectral weights are finite and sum to 1 (as they do for
/// SincSquared, source.rs:2058-2060), and compute_polychromatic gives a
/// finite image.
#[test]
fn defect_zero_bandwidth_line_gives_finite_weights() {
    let mut bad = Vec::new();
    for shape in [SpectralShape::Gaussian, SpectralShape::Lorentzian, SpectralShape::SincSquared] {
        let src = led_spectrum(0.0, 5, shape.clone());
        let w = src.spectral_weights();
        let finite = w.iter().all(|p| p.1.is_finite());
        println!("{shape:?}, FWHM 0, 5 samples: weights {:?}", w.iter().map(|p| p.1).collect::<Vec<_>>());
        if !finite {
            bad.push(format!("{shape:?}"));
        }
    }
    let src = led_spectrum(0.0, 5, SpectralShape::Gaussian);
    let g = GridConfig::new(64, 2160.0 / 64.0).unwrap();
    let mask = Mask { dark_field: true, ..Mask::line_space(MIRROR_NM, 2.0 * MIRROR_NM).unwrap() };
    let engine = AerialImageEngine::new(&src, &optics(), g, 32).unwrap();
    let poly = engine.compute_polychromatic(&mask, 0.0, &src, &optics());
    let nan_pixels = poly.data.iter().filter(|v| !v.is_finite()).count();
    let mono = engine.compute_multiwavelength(&mask, 0.0).unwrap();
    println!(
        "compute_polychromatic: {nan_pixels} of {} pixels non-finite; engine spectral samples {:?}; compute_multiwavelength finite: {}",
        poly.data.len(),
        engine.spectral_samples(),
        mono.data.iter().all(|v| v.is_finite())
    );
    assert!(bad.is_empty() && nan_pixels == 0, "NaN weights for {bad:?}; {nan_pixels} NaN pixels");
}

/// evaluate_multiline_weights: "each line contributes proportionally to its
/// relative intensity regardless of its per-line sample sum" (source.rs:1376-1377),
/// checked with a tabulated shape, where per-line sample sums differ.
#[test]
fn multiline_tabulated_lines_keep_relative_intensity() {
    use highuvlith_core::source::{evaluate_multiline_weights, SpectralLine};
    let xs: Vec<f64> = (0..=200).map(|i| 400.0 + 0.1 * i as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|x| 1.0 + (x - 400.0)).collect(); // rising ramp
    let shape = SpectralShape::Tabulated { wavelengths_nm: xs, intensities: ys };
    let lines = vec![
        SpectralLine { center_nm: 403.0, fwhm_pm: 400.0, relative_intensity: 1.0 },
        SpectralLine { center_nm: 417.0, fwhm_pm: 400.0, relative_intensity: 1.0 },
    ];
    let w = evaluate_multiline_weights(&lines, 5, &shape);
    let a: f64 = w.iter().filter(|p| p.0 < 410.0).map(|p| p.1).sum();
    let b: f64 = w.iter().filter(|p| p.0 > 410.0).map(|p| p.1).sum();
    println!("tabulated multiline: line weights {a:.6} / {b:.6}");
    assert!((a - 0.5).abs() < 1e-12 && (b - 0.5).abs() < 1e-12);
}

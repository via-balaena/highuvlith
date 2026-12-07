//! A line's spectral weights integrate its shape (Tentzhen audit of fork
//! main 32aaf58, finding C3).
//!
//! Before: a line's n samples were evenly spaced over ±2.5 FWHM, each
//! weighted by the shape there, and the spectrum they made came out narrow
//! at few samples: a Gaussian line's rms width −99.9 % at 3 samples,
//! −52.9 % at 5, −6.2 % at 7, −0.2 % at 9. Now they are the n-node
//! Gaussian quadrature of the shape over that window, so every moment of
//! degree up to 2n − 1 is the line's (to 1e-12 here, at n = 2 to 12).
//!
//! The reference moments are integrated here by composite Gauss–Legendre
//! (`common::gauss_legendre`, sharing no code with the crate). Lines sit
//! at 13.5 nm with a 200 pm FWHM, where half an ulp of λ is 1.8e-15 of the
//! 0.5 nm half window, so `(λ − λ0)/half-window` is known well within the
//! tests' 1e-12.

mod common;

use std::f64::consts::PI;

use common::gauss_legendre;
use highuvlith_core::source::{
    evaluate_multiline_weights, IlluminationShape, SpectralLine, SpectralShape, VuvSource,
    SINC2_FWHM_X,
};

const CENTRE: f64 = 13.5;
const FWHM_PM: f64 = 200.0;
/// The half window, 2.5 FWHM, in nm.
const HALF: f64 = 2.5 * FWHM_PM * 1e-3;

fn sigma_nm(fwhm_pm: f64) -> f64 {
    fwhm_pm * 1e-3 / (2.0 * (2.0 * 2f64.ln()).sqrt())
}

/// A source with this line, normalized weights.
fn weights(shape: &SpectralShape, n: usize) -> Vec<(f64, f64)> {
    VuvSource {
        wavelength_nm: CENTRE,
        bandwidth_pm: FWHM_PM,
        spectral_samples: n,
        spectral_shape: shape.clone(),
        pulse_energy_mj: 1.0,
        rep_rate_hz: 1.0,
        illumination: IlluminationShape::Conventional { sigma: 0.5 },
    }
    .spectral_weights()
}

/// The line shape at offset `dw` (nm), written out from the shapes' doc
/// (Lorentzian γ = FWHM/2, Gaussian σ = FWHM/(2√(2 ln 2)), sinc² of
/// π·0.8859·dw/FWHM, a table read linearly).
fn shape_at(shape: &SpectralShape, dw: f64) -> f64 {
    let fwhm = FWHM_PM * 1e-3;
    match shape {
        SpectralShape::Lorentzian => {
            let g = fwhm / 2.0;
            g * g / (dw * dw + g * g)
        }
        SpectralShape::Gaussian => (-dw * dw / (2.0 * sigma_nm(FWHM_PM).powi(2))).exp(),
        SpectralShape::SincSquared => {
            let u = PI * SINC2_FWHM_X * dw / fwhm;
            if u == 0.0 {
                1.0
            } else {
                (u.sin() / u).powi(2)
            }
        }
        SpectralShape::Tabulated {
            wavelengths_nm,
            intensities,
        } => {
            let x = CENTRE + dw;
            let j = wavelengths_nm
                .windows(2)
                .position(|p| x >= p[0] && x <= p[1])
                .expect("the tests' tables cover the window");
            let t = (x - wavelengths_nm[j]) / (wavelengths_nm[j + 1] - wavelengths_nm[j]);
            intensities[j] + t * (intensities[j + 1] - intensities[j])
        }
    }
}

/// `∫ f(t)·shape dt / ∫ shape dt` over the window, `t = dw / HALF`, by
/// 16-point Gauss–Legendre on 4000 equal panels split at `cuts` too.
fn window_mean(shape: &SpectralShape, cuts: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    let gl = gauss_legendre(16);
    let mut edges: Vec<f64> = (0..=4000).map(|i| -1.0 + i as f64 / 2000.0).collect();
    edges.extend(cuts.iter().copied().filter(|c| c.abs() < 1.0));
    edges.sort_by(f64::total_cmp);
    edges.dedup();
    let (mut num, mut den) = (0.0, 0.0);
    for p in edges.windows(2) {
        let (a, b) = (p[0], p[1]);
        for &(x, w) in &gl {
            let t = 0.5 * (b - a) * x + 0.5 * (a + b);
            let v = 0.5 * (b - a) * w * shape_at(shape, HALF * t);
            num += v * f(t);
            den += v;
        }
    }
    num / den
}

/// `Σ w·f(t)` over normalized weights, `t = (λ − λ0) / HALF`.
fn rule_mean(w: &[(f64, f64)], f: impl Fn(f64) -> f64) -> f64 {
    w.iter().map(|&(l, p)| p * f((l - CENTRE) / HALF)).sum()
}

fn rms_nm(w: &[(f64, f64)]) -> f64 {
    let mean: f64 = w.iter().map(|(l, p)| l * p).sum();
    w.iter()
        .map(|(l, p)| p * (l - mean).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// An LED-like table over the window: a steeper short-wavelength side.
fn led_table() -> SpectralShape {
    SpectralShape::Tabulated {
        wavelengths_nm: vec![13.0, 13.3, 13.42, 13.5, 13.55, 13.7, 14.0],
        intensities: vec![0.0, 0.05, 0.6, 1.0, 0.85, 0.3, 0.02],
    }
}

fn cuts_of(shape: &SpectralShape) -> Vec<f64> {
    match shape {
        SpectralShape::Tabulated { wavelengths_nm, .. } => {
            wavelengths_nm.iter().map(|w| (w - CENTRE) / HALF).collect()
        }
        _ => Vec::new(),
    }
}

#[test]
fn three_samples_of_a_gaussian_line_are_gauss_hermite() {
    // A symmetric line's 3-node rule from its moments μ2, μ4 over the
    // window: nodes 0 and ±√(μ4/μ2), weights μ2²/(2μ4) beside 1 − μ2²/μ4.
    let shape = SpectralShape::Gaussian;
    let w = weights(&shape, 3);
    let m2 = window_mean(&shape, &[], |t| t * t);
    let m4 = window_mean(&shape, &[], |t| t.powi(4));
    let x = HALF * (m4 / m2).sqrt();
    let side = m2 * m2 / (2.0 * m4);
    for ((l, p), (node, q)) in w
        .iter()
        .zip([(-x, side), (0.0, 1.0 - 2.0 * side), (x, side)])
    {
        assert!(
            ((l - CENTRE) - node).abs() < 1e-14,
            "{l} vs {}",
            CENTRE + node
        );
        assert!((p - q).abs() < 1e-13, "{p} vs {q}");
    }
    // That is Gauss–Hermite's 0, ±√3·σ and 1/6, 2/3, 1/6, which the
    // ±2.5 FWHM = ±5.9σ window shifts by about 1e-6.
    let s = sigma_nm(FWHM_PM);
    assert!((x / (3f64.sqrt() * s) - 1.0).abs() < 2e-6, "{}", x / s);
    assert!((side - 1.0 / 6.0).abs() < 2e-6, "{side}");
    assert!((x / (3f64.sqrt() * s) - 1.0).abs() > 1e-7);
}

#[test]
fn every_moment_to_degree_2n_minus_1_is_the_line_s() {
    for shape in [
        SpectralShape::Gaussian,
        SpectralShape::Lorentzian,
        SpectralShape::SincSquared,
        led_table(),
    ] {
        let cuts = cuts_of(&shape);
        for n in 2..=12 {
            let w = weights(&shape, n);
            assert_eq!(w.len(), n);
            assert!((w.iter().map(|p| p.1).sum::<f64>() - 1.0).abs() < 1e-14);
            for k in 0..2 * n as i32 {
                let got = rule_mean(&w, |t| t.powi(k));
                let want = window_mean(&shape, &cuts, |t| t.powi(k));
                assert!(
                    (got - want).abs() < 1e-12,
                    "{shape:?} n {n} t^{k}: {got} vs {want}"
                );
            }
            // A moment of degree 2n is not held: the rule is no wider.
            let got = rule_mean(&w, |t| t.powi(2 * n as i32));
            let want = window_mean(&shape, &cuts, |t| t.powi(2 * n as i32));
            assert!(got < want, "{shape:?} n {n}: t^{} {got} vs {want}", 2 * n);
        }
    }
    // The audit's numbers: the old even point samples of a Gaussian line
    // against its rms width over the window, at 3, 5, 7 and 9 samples.
    let shape = SpectralShape::Gaussian;
    let true_rms = HALF * window_mean(&shape, &[], |t| t * t).sqrt();
    for (n, audit_pct) in [(3, -99.86), (5, -52.90), (7, -6.21), (9, -0.20)] {
        let step = 2.0 * HALF / (n - 1) as f64;
        let mut old: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let dw = -HALF + i as f64 * step;
                (CENTRE + dw, shape_at(&shape, dw))
            })
            .collect();
        let total: f64 = old.iter().map(|p| p.1).sum();
        old.iter_mut().for_each(|p| p.1 /= total);
        let old_pct = 100.0 * (rms_nm(&old) / true_rms - 1.0);
        assert!((old_pct - audit_pct).abs() < 0.01, "n {n}: {old_pct}");
        let new = rms_nm(&weights(&shape, n)) / true_rms - 1.0;
        assert!(new.abs() < 1e-11, "n {n}: {new}");
    }
}

#[test]
fn many_samples_stay_stable() {
    // Chebyshev moments T_k (bounded by 1) to degree 2n − 1, nodes inside
    // the window and ascending, weights positive.
    let cheb = |k: usize, t: f64| (k as f64 * t.clamp(-1.0, 1.0).acos()).cos();
    for shape in [
        SpectralShape::Gaussian,
        SpectralShape::Lorentzian,
        SpectralShape::SincSquared,
    ] {
        for n in [51, 101, 201] {
            let w = weights(&shape, n);
            assert!(w.windows(2).all(|p| p[0].0 < p[1].0), "{shape:?} n {n}");
            assert!(w.iter().all(|&(l, p)| p > 0.0 && (l - CENTRE).abs() < HALF));
            for k in (0..2 * n).step_by(7).chain([2 * n - 1]) {
                let got = rule_mean(&w, |t| cheb(k, t));
                let want = window_mean(&shape, &[], |t| cheb(k, t));
                assert!(
                    (got - want).abs() < 1e-12,
                    "{shape:?} n {n} T_{k}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn one_sample_is_the_centre_and_a_zero_width_line_keeps_its_old_samples() {
    // One sample is the centre wavelength, whatever the shape.
    assert_eq!(weights(&led_table(), 1), vec![(CENTRE, 1.0)]);
    assert_eq!(weights(&SpectralShape::Gaussian, 1), vec![(CENTRE, 1.0)]);
    // The DMD projector preset is monochromatic.
    assert_eq!(
        VuvSource::dmd_projector(400.0).unwrap().spectral_weights(),
        vec![(400.0, 1.0)]
    );
    // A FWHM of 0 (not refused yet: finding C5) keeps the old samples,
    // every one at the centre: equal shares for a sinc² line, and NaN for
    // a Gaussian one, whose σ is 0 (finding C5's NaN, not fixed here).
    let mut zero = VuvSource::dmd_projector(400.0).unwrap();
    zero.spectral_samples = 4;
    zero.bandwidth_pm = 0.0;
    zero.spectral_shape = SpectralShape::SincSquared;
    let w = zero.spectral_weights();
    assert_eq!(w.len(), 4);
    assert!(w.iter().all(|&(l, p)| l == 400.0 && p == 0.25), "{w:?}");
    zero.spectral_shape = SpectralShape::Gaussian;
    let w = zero.spectral_weights();
    assert!(w.iter().all(|&(l, p)| l == 400.0 && p.is_nan()), "{w:?}");
}

#[test]
fn each_line_of_a_comb_keeps_its_share_and_its_width() {
    let lines = [
        SpectralLine {
            center_nm: CENTRE,
            fwhm_pm: FWHM_PM,
            relative_intensity: 1.0,
        },
        SpectralLine {
            center_nm: 14.5,
            fwhm_pm: 100.0,
            relative_intensity: 3.0,
        },
    ];
    let w = evaluate_multiline_weights(&lines, 5, &SpectralShape::Gaussian);
    assert_eq!(w.len(), 10);
    let (a, b) = w.split_at(5);
    let share = |s: &[(f64, f64)]| s.iter().map(|p| p.1).sum::<f64>();
    assert!((share(a) - 0.25).abs() < 1e-14 && (share(b) - 0.75).abs() < 1e-14);
    let norm = |s: &[(f64, f64)]| {
        let t = share(s);
        s.iter().map(|&(l, p)| (l, p / t)).collect::<Vec<_>>()
    };
    // Each line's rms width is its σ, trimmed by the window by under 1e-6.
    for (part, fwhm) in [(norm(a), FWHM_PM), (norm(b), 100.0)] {
        let r = rms_nm(&part) / sigma_nm(fwhm) - 1.0;
        assert!(r.abs() < 1e-6, "{fwhm}: {r}");
    }
}

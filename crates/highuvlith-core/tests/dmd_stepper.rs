//! A maskless DMD stepper as a preset: a 10× objective of NA 0.25
//! (`ProjectionOptics::dmd_stepper`) filled by a DMD projector's light cone
//! (`VuvSource::dmd_projector`, σ = `DMD_PROJECTOR_SIGMA` ≈ 11.76 from Toronto
//! Hacker Fab's f/1.7 estimate), held to closed forms and to the figures
//! Toronto Hacker Fab's design gives for the same optics:
//! uofthackerfab/lithography-stepper-3d-cad at 631a33b3, `docs/optics.md`
//! (git blob 2a5c7e6c9197) and its line figure
//! `docs/img/optics_sim_2_lines.png` (blob 94c47c35d584), both read
//! 2026-12-06.
//!
//! Toronto's model is a perfect lens that adds intensities, the σ → ∞ limit,
//! at 400 nm "from the LED part number"; its figures come from its
//! `optics/simulate.py` (blob 1266cf69c7f7), whose method one test
//! re-implements. Every figure here is a simulation:
//! nothing was built or exposed. Masks are at wafer scale, one mirror a
//! 0.54 µm square, as Toronto gives it.

mod common;

use std::f64::consts::PI;

use common::{gauss_legendre, hopkins_disk_image, sinc};
use highuvlith_core::aerial::AerialImageEngine;
use highuvlith_core::error::LithographyError;
use highuvlith_core::incoherent::IncoherentImager;
use highuvlith_core::mask::{LineOrientation, Mask, MaskFeature, MaskType};
use highuvlith_core::math::fft2d::Fft2D;
use highuvlith_core::optics::{Apodization, ProjectionOptics};
use highuvlith_core::source::{
    IlluminationShape, LithographySource, VuvSource, DMD_PROJECTOR_F_NUMBER, DMD_PROJECTOR_SIGMA,
};
use highuvlith_core::types::{Complex64, GridConfig};
use ndarray::Array2;

const MIRROR_NM: f64 = 540.0;
/// Toronto's 400 nm, and the 410 nm Hacker Fab's paper gives the same LED
/// part (L1F3-U400200012000) as: "a 410nm Lumiled near-UV LED"
/// (arXiv 2510.15082v2).
const LAMBDAS: [f64; 2] = [400.0, 410.0];
/// Toronto's line contrasts for lines of 1 to 4 mirrors, from its figure's
/// panel titles ("Contrast 20%", "70%", "83%", "86%"); the text gives the
/// first two.
const TORONTO_CONTRAST: [f64; 4] = [0.20, 0.70, 0.83, 0.86];
/// This file's contrasts of five lines as in Toronto's pattern but
/// infinitely long, at 400 nm, the centre line's peak over the space beside
/// it (`five_lines_contrasts`).
const FIVE_LINES_400: [f64; 4] = [0.2027, 0.7006, 0.8233, 0.8532];

/// The incoherent transfer function of a clear circular pupil, `ν` in units
/// of its cutoff `2·NA/λ`.
fn mtf(nu: f64) -> f64 {
    if nu >= 1.0 {
        0.0
    } else {
        2.0 / PI * (nu.acos() - nu * (1.0 - nu * nu).sqrt())
    }
}

/// Incoherent image of an infinite grating of clear lines of `k` mirrors
/// with equal spaces, a line centred at x = 0, in focus: its Fourier series
/// `I(x) = 1/2 + Σ_{q odd > 0} 2·c_q·MTF(q/p)·cos(2πqx/p)` with
/// `c_q = sin(πq/2)/(πq)` (the even orders vanish).
fn grating_image(k: usize, lambda: f64, na: f64, x: f64) -> f64 {
    let p = 2.0 * k as f64 * MIRROR_NM;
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

/// Its Michelson contrast, (max − min)/(max + min) over a period sampled at
/// 20 000 points. Lines of 4 mirrors peak off their centre, so this is not
/// the contrast between the line's and the space's centres.
fn grating_contrast(k: usize, lambda: f64, na: f64) -> f64 {
    let p = 2.0 * k as f64 * MIRROR_NM;
    let n = 20_000;
    let v: Vec<f64> = (0..n)
        .map(|i| grating_image(k, lambda, na, p * i as f64 / n as f64))
        .collect();
    let hi = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lo = v.iter().cloned().fold(f64::INFINITY, f64::min);
    michelson(hi, lo)
}

/// The largest gap between the imager's image of one period (`one_period`)
/// and the grating's Fourier series at its pixel centres.
fn gap_to_fourier_series(row: &[f64], k: usize, lambda: f64, na: f64) -> f64 {
    let p = 2.0 * k as f64 * MIRROR_NM;
    let dx = p / row.len() as f64;
    row.iter()
        .enumerate()
        .map(|(j, v)| {
            let x = -p / 2.0 + (j as f64 + 0.5) * dx - dx / 2.0;
            (v - grating_image(k, lambda, na, x)).abs()
        })
        .fold(0.0, f64::max)
}

/// One period of that grating on a 32-pixel grid, the line centred on a
/// pixel centre, and the indices of the pixels at the line's and the
/// space's centres.
fn one_period(k: usize) -> (GridConfig, Mask, usize, usize) {
    let w = k as f64 * MIRROR_NM;
    let p = 2.0 * w;
    let grid = GridConfig::new(32, p / 32.0).unwrap();
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::LineSpace {
            cd: w,
            pitch: p,
            orientation: LineOrientation::Vertical,
            offset: grid.pixel_nm / 2.0,
        }],
        dark_field: true,
    };
    (grid, mask, 16, 0)
}

fn imager(lambda: f64, optics: &ProjectionOptics, grid: GridConfig) -> IncoherentImager {
    IncoherentImager::new(&VuvSource::dmd_projector(lambda).unwrap(), optics, grid).unwrap()
}

/// The image along x through the field's centre row.
fn centre_row(img: &highuvlith_core::types::Grid2D<f64>) -> Vec<f64> {
    img.data.row(img.data.nrows() / 2).to_vec()
}

fn michelson(hi: f64, lo: f64) -> f64 {
    (hi - lo) / (hi + lo)
}

/// Incoherent image of five clear lines of width `w` with spaces `w`,
/// centred on x = 0, in a dark field, in focus, by the 1-D transfer
/// integral `I(x) = 2∫₀^{f_c} MTF(f/f_c)·T(f)·cos(2πfx) df` with
/// `T(f) = w·sinc(πfw)·Σ_j cos(2πf·c_j)` (the pattern is symmetric) and
/// `f_c = 2·NA/λ`, by Gauss–Legendre on 2000 panels. Independent of the
/// imager's grid: no field, no periodic copies.
fn five_lines_reference(xs: &[f64], w: f64, lambda: f64, na: f64) -> Vec<f64> {
    let fc = 2.0 * na / lambda;
    let centres: Vec<f64> = (-2..=2).map(|j| 2.0 * w * j as f64).collect();
    let gl = gauss_legendre(16);
    let panels = 2000;
    let h = fc / panels as f64;
    let mut nodes = Vec::with_capacity(panels * gl.len());
    for i in 0..panels {
        let a = i as f64 * h;
        for &(z, wt) in &gl {
            let f = a + 0.5 * h * (z + 1.0);
            let u = PI * f * w;
            let sinc = if u == 0.0 { 1.0 } else { u.sin() / u };
            let t = w
                * sinc
                * centres
                    .iter()
                    .map(|c| (2.0 * PI * f * c).cos())
                    .sum::<f64>();
            nodes.push((f, 0.5 * h * wt * 2.0 * mtf(f / fc) * t));
        }
    }
    xs.iter()
        .map(|&x| {
            nodes
                .iter()
                .map(|&(f, v)| v * (2.0 * PI * f * x).cos())
                .sum()
        })
        .collect()
}

/// Contrast of the five-line image two ways: the centre line's peak over
/// the minimum of the space beside it, and the brightest line over the
/// darkest of the four spaces between lines.
fn five_lines_contrasts(k: usize, lambda: f64, na: f64) -> (f64, f64) {
    let w = k as f64 * MIRROR_NM;
    let n = 201;
    let sample = |a: f64, b: f64| -> Vec<f64> {
        (0..n)
            .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
            .collect()
    };
    let line = |c: f64| {
        five_lines_reference(&sample(c - w / 2.0, c + w / 2.0), w, lambda, na)
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let space = |c: f64| {
        five_lines_reference(&sample(c - w / 2.0, c + w / 2.0), w, lambda, na)
            .into_iter()
            .fold(f64::INFINITY, f64::min)
    };
    let centre = michelson(line(0.0), space(w));
    let peaks: Vec<f64> = (-2..=2).map(|j| line(2.0 * w * j as f64)).collect();
    let dips: Vec<f64> = [-1.5, -0.5, 0.5, 1.5]
        .iter()
        .map(|j| space(2.0 * w * j))
        .collect();
    let hi = peaks.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lo = dips.iter().cloned().fold(f64::INFINITY, f64::min);
    (centre, michelson(hi, lo))
}

/// The preset is the objective and the cone it names: NA 0.25, 10×, a
/// clear pupil with no flare and no chromatic term, filled by a uniform disk
/// of σ = 10/(2·1.7·0.25) at the wavelength given, with one spectral sample.
/// A uniform fill of that σ sends 1/σ² ≈ 0.72 % of its light through the
/// objective; Toronto's estimate, "Approximately 0.7 % [E]", comes from the
/// same cone by the same formula (its `optics/layout.py`).
#[test]
fn the_preset_is_the_objective_and_the_projector_cone() {
    let o = ProjectionOptics::dmd_stepper();
    assert_eq!((o.na, o.reduction), (0.25, 10.0));
    assert_eq!((o.flare_fraction, o.axial_chromatic_nm_per_pm), (0.0, 0.0));
    assert!(o.zernike_coefficients.is_empty() && !o.paraxial_defocus);
    assert!(matches!(o.apodization, Apodization::Uniform));
    assert_eq!(o.immersion_index, 1.0);

    assert_eq!(DMD_PROJECTOR_F_NUMBER, 1.7);
    let sigma = 10.0 / (2.0 * 1.7 * 0.25);
    assert!((DMD_PROJECTOR_SIGMA - sigma).abs() < 1e-12);
    let share = 1.0 / (sigma * sigma);
    println!("σ {DMD_PROJECTOR_SIGMA:.4}, 1/σ² = {:.3} %", 100.0 * share);
    assert_eq!((1000.0 * share).round(), 7.0, "1/σ² rounds to 0.7 %");
    assert_eq!((10000.0 * share).round(), 72.0, "1/σ² is 0.72 %");

    for lambda in [400.0, 405.0, 410.0] {
        let s = VuvSource::dmd_projector(lambda).unwrap();
        assert_eq!(s.wavelength_nm(), lambda);
        assert_eq!(s.spectral_weights(), vec![(lambda, 1.0)]);
        assert!(s.is_cw());
        assert!(matches!(
            s.illumination,
            IlluminationShape::Conventional { sigma } if sigma == DMD_PROJECTOR_SIGMA
        ));
        assert_eq!(s.intensity_at(11.7, 0.0), 1.0);
        assert_eq!(s.intensity_at(0.0, -11.7), 1.0);
        assert_eq!(s.intensity_at(11.8, 0.0), 0.0);
    }
    for bad in [0.0, -400.0, f64::NAN, f64::INFINITY] {
        assert!(VuvSource::dmd_projector(bad).is_err(), "λ {bad} accepted");
    }
}

/// Toronto's closed forms: the Airy disc's radius 0.61·λ/NA = 0.98 µm at
/// 400 nm, "larger than one mirror (0.54 µm)", and the depth of focus
/// ±λ/(2·NA²) = ±3.2 µm. At 410 nm: 1.0004 µm and ±3.28 µm.
#[test]
fn resolution_and_depth_of_focus_are_the_closed_forms() {
    let o = ProjectionOptics::dmd_stepper();
    for (lambda, radius, dof) in [(400.0, 976.0, 3200.0), (410.0, 1000.4, 3280.0)] {
        assert!((o.rayleigh_resolution(lambda) - radius).abs() < 1e-9);
        assert!((o.rayleigh_dof(lambda) - dof).abs() < 1e-9);
        assert!(o.rayleigh_resolution(lambda) > MIRROR_NM);
    }
    assert_eq!((o.rayleigh_resolution(400.0) / 10.0).round() / 100.0, 0.98);
    assert_eq!((o.rayleigh_dof(400.0) / 100.0).round() / 10.0, 3.2);
}

/// Lines of 1 to 4 mirrors with equal spaces, in the incoherent limit, at
/// 400 and 410 nm. The imager's image of one period is the grating's
/// Fourier series to 1e-12. Against Toronto's 20, 70, 83 and 86 % (400 nm),
/// the infinite grating's contrasts are between 0.6 and 1.8 points below.
/// Five lines in a dark field, as in Toronto's figure but infinitely long,
/// taken at the centre line, are within 0.8 points of each and closer than
/// the grating for all four. Toronto's lines are 40 mirrors long, and its
/// method on them is `torontos_figure_is_its_method_on_lines_40_mirrors_long`.
#[test]
fn mirror_lines_against_torontos_figure() {
    let o = ProjectionOptics::dmd_stepper();
    for lambda in LAMBDAS {
        for k in 1..=4 {
            let infinite = grating_contrast(k, lambda, 0.25);
            let (grid, mask, _, _) = one_period(k);
            let row = centre_row(&imager(lambda, &o, grid).compute(&mask, 0.0).unwrap());
            let gap = gap_to_fourier_series(&row, k, lambda, 0.25);
            assert!(gap < 1e-12, "imager vs Fourier series {gap:.2e}");
            let (centre, pattern) = five_lines_contrasts(k, lambda, 0.25);
            let toronto = TORONTO_CONTRAST[k - 1];
            println!(
                "λ {lambda}, {k} mirror(s): infinite {infinite:.4}, five lines {centre:.4} (centre) {pattern:.4} (pattern), Toronto {toronto:.2}"
            );
            if lambda == 400.0 {
                assert!((centre - FIVE_LINES_400[k - 1]).abs() < 1e-4, "{centre}");
                assert!((centre - toronto).abs() < 0.008, "{centre} vs {toronto}");
                assert!((centre - toronto).abs() < (infinite - toronto).abs());
                let below = toronto - infinite;
                assert!(
                    below > 0.006 && below < 0.018,
                    "infinite grating {below} below"
                );
            }
        }
    }
}

/// The five-line reference is the imager's image of the same rectangles,
/// for lines of 1 to 4 mirrors: on a 69.12 µm field within 5e-4 for 1 and
/// 2 mirrors and 1e-3 for 3 and 4, and the gap falls more than threefold
/// when the field doubles from 34.56 µm (the reference has no field and no
/// periodic copies).
#[test]
fn five_lines_reference_is_the_imagers_image() {
    let o = ProjectionOptics::dmd_stepper();
    for k in 1..=4usize {
        let w = k as f64 * MIRROR_NM;
        let gaps: Vec<f64> = [256usize, 512]
            .iter()
            .map(|&n| five_lines_gap(&o, w, GridConfig::new(n, 135.0).unwrap()))
            .collect();
        println!(
            "{k} mirror(s): max |imager − reference| {:.2e} (34.56 µm field), {:.2e} (69.12 µm)",
            gaps[0], gaps[1]
        );
        let bound = if k <= 2 { 5e-4 } else { 1e-3 };
        assert!(gaps[1] < bound && gaps[0] > 3.0 * gaps[1], "{gaps:?}");
    }
}

/// The largest gap between the imager's image of the five lines on `grid`
/// and the reference, along the field's centre row.
fn five_lines_gap(o: &ProjectionOptics, w: f64, grid: GridConfig) -> f64 {
    let field = grid.size as f64 * grid.pixel_nm;
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: (-2..=2)
            .map(|j| MaskFeature::Rect {
                x: 2.0 * w * j as f64 + grid.pixel_nm / 2.0,
                y: 0.0,
                w,
                h: field,
            })
            .collect(),
        dark_field: true,
    };
    let img = imager(400.0, o, grid.clone()).compute(&mask, 0.0).unwrap();
    assert!((img.x_min_nm + field / 2.0).abs() < 1e-9);
    let xs: Vec<f64> = (0..grid.size)
        .map(|j| -field / 2.0 + (j as f64 + 0.5) * grid.pixel_nm - grid.pixel_nm / 2.0)
        .collect();
    let reference = five_lines_reference(&xs, w, 400.0, 0.25);
    centre_row(&img)
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// Through focus, Toronto: "At 6 µm of error, lines of 2 mirrors have less
/// than half of their contrast", and "At 10 µm, the bright and the dark
/// lines change places". The imager keeps 0.322 of their contrast at 6 µm
/// (400 nm; 0.336 at 410 nm), and at 10 µm the line's centre is darker than
/// the space's.
#[test]
fn defocus_halves_two_mirror_lines_by_six_micrometres_and_reverses_them_by_ten() {
    let o = ProjectionOptics::dmd_stepper();
    let (grid, mask, line_px, space_px) = one_period(2);
    for lambda in LAMBDAS {
        let im = imager(lambda, &o, grid.clone());
        let at = |z: f64| {
            let row = centre_row(&im.compute(&mask, z).unwrap());
            (row[line_px], row[space_px])
        };
        let (l0, s0) = at(0.0);
        let (l6, s6) = at(6000.0);
        let (l10, s10) = at(10_000.0);
        let ratio = michelson(l6, s6) / michelson(l0, s0);
        println!(
            "λ {lambda}: 2-mirror lines, contrast at 6 µm / in focus {ratio:.5}; at 10 µm line {l10:.4}, space {s10:.4}"
        );
        assert!(l0 > s0 && l6 > s6);
        assert!(ratio > 0.0 && ratio < 0.5, "{ratio}");
        let expect = if lambda == 400.0 { 0.3219 } else { 0.3361 };
        assert!((ratio - expect).abs() < 1e-4, "{ratio}");
        assert!(l10 < s10, "not reversed at 10 µm");
    }
}

/// Toronto: "Small squares print too small, or not at all. The square of 1
/// mirror is absent", with the resist "exposed where the light is more
/// than half of full brightness". The imager's field is periodic: here one
/// square per 8.64 µm period (256 pixels of 33.75 nm). A square of 1
/// mirror peaks at 0.30 of the clear field (0.29 at 410 nm); squares of 2
/// and 3 mirrors pass half (0.72 and 0.84 at 400 nm). The neighbours 8.64 µm
/// away add under 0.001 to the 3-mirror square's peak at 400 nm: at a
/// 34.56 µm period it peaks at 0.8348, 0.83 to two places.
#[test]
fn a_square_of_one_mirror_stays_below_half_brightness() {
    let o = ProjectionOptics::dmd_stepper();
    let grid = GridConfig::new(256, 33.75).unwrap();
    for lambda in LAMBDAS {
        let im = imager(lambda, &o, grid.clone());
        for k in 1..=3 {
            let side = k as f64 * MIRROR_NM;
            let mask = Mask {
                mask_type: MaskType::Binary,
                features: vec![MaskFeature::Rect {
                    x: grid.pixel_nm / 2.0,
                    y: grid.pixel_nm / 2.0,
                    w: side,
                    h: side,
                }],
                dark_field: true,
            };
            let img = im.compute(&mask, 0.0).unwrap();
            let peak = img.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            println!("λ {lambda}: square of {k}×{k} mirrors, peak {peak:.6}");
            if k == 1 {
                assert!(peak < 0.5, "a 1-mirror square prints: {peak}");
            } else {
                assert!(peak > 0.5, "a {k}-mirror square does not print: {peak}");
            }
            let expect = match (lambda == 400.0, k) {
                (true, 1) => 0.2977,
                (true, 2) => 0.7166,
                (true, _) => 0.8357,
                (false, 1) => 0.2859,
                (false, 2) => 0.7031,
                (false, _) => 0.8338,
            };
            assert!((peak - expect).abs() < 1e-4, "{peak}");
        }
    }
    // Four times the period: the field's periodic copies 8.64 µm apart add
    // 5e-4 to 1e-3 to the 3-mirror peak over copies 34.56 µm apart.
    let wide = GridConfig::new(1024, 33.75).unwrap();
    let square = |g: &GridConfig| Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::Rect {
            x: g.pixel_nm / 2.0,
            y: g.pixel_nm / 2.0,
            w: 3.0 * MIRROR_NM,
            h: 3.0 * MIRROR_NM,
        }],
        dark_field: true,
    };
    let peak = |g: &GridConfig| {
        let img = imager(400.0, &o, g.clone())
            .compute(&square(g), 0.0)
            .unwrap();
        img.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    };
    let (near, far) = (peak(&grid), peak(&wide));
    println!("3-mirror square at 400 nm: period 8.64 µm {near:.6}, 34.56 µm {far:.6}");
    assert!(near - far > 5e-4 && near - far < 1e-3, "{near} {far}");
    assert!((far - 0.8348).abs() < 5e-5, "{far}");
}

/// The projector's cone, σ ≈ 11.76, against the incoherent limit Toronto
/// models: the exact Hopkins image of the uniform disk (`common`) for lines
/// of 1 to 4 mirrors. The contrast between the line's and the space's
/// centres is 0.001 to 0.007 above the limit's (0.0050 and 0.0061 for 1 and
/// 2 mirrors at 400 nm), and no pixel differs by 0.013. That holds for a
/// uniform fill of Toronto's estimated cone; neither is measured.
#[test]
fn the_projector_cone_is_near_the_incoherent_limit() {
    let o = ProjectionOptics::dmd_stepper();
    for lambda in LAMBDAS {
        for k in 1..=4 {
            let w = k as f64 * MIRROR_NM;
            let p = 2.0 * w;
            let (grid, mask, line_px, space_px) = one_period(k);
            let x0 = grid.pixel_nm / 2.0;
            let xs: Vec<f64> = (0..32)
                .map(|j| -p / 2.0 + (j as f64 + 0.5) * grid.pixel_nm)
                .collect();
            let limit = centre_row(&imager(lambda, &o, grid).compute(&mask, 0.0).unwrap());
            let disk = hopkins_disk_image(&xs, w, p, x0, lambda, 0.25, DMD_PROJECTOR_SIGMA);
            let gap = disk
                .iter()
                .zip(&limit)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            let c_disk = michelson(disk[line_px], disk[space_px]);
            let c_limit = michelson(limit[line_px], limit[space_px]);
            println!(
                "λ {lambda}, {k} mirror(s): σ {DMD_PROJECTOR_SIGMA:.2} contrast {c_disk:.4}, limit {c_limit:.4}, Δ {:+.6}, max |ΔI| {gap:.2e}",
                c_disk - c_limit
            );
            assert!(c_disk - c_limit > 0.001 && c_disk - c_limit < 0.007);
            if lambda == 400.0 && k <= 2 {
                let expect = [0.0050, 0.0061][k - 1];
                assert!((c_disk - c_limit - expect).abs() < 1e-4);
            }
            assert!(gap < 0.013, "{gap}");
        }
    }
}

/// The Hopkins engine's kernel matrix for this fill is past its 1 GiB
/// memory limit on a 4.32 µm field (64 px of 67.5 nm) at 400 nm: 3559
/// frequency samples where 243 fit. It refuses, and the error names the
/// incoherent imager.
#[test]
fn the_engine_refuses_the_projector_cone_on_a_4_um_field() {
    let source = VuvSource::dmd_projector(400.0).unwrap();
    let grid = GridConfig::new(64, 67.5).unwrap();
    match AerialImageEngine::new(&source, &ProjectionOptics::dmd_stepper(), grid, 48) {
        Err(e @ LithographyError::PupilSamplingTooDense { samples, max }) => {
            println!("{e}");
            assert_eq!((samples, max), (3559, 243));
            assert!(e.to_string().contains("IncoherentImager"), "{e}");
        }
        Err(e) => panic!("expected PupilSamplingTooDense, got {e}"),
        Ok(_) => panic!("expected PupilSamplingTooDense, got an engine"),
    }
}

/// The what-if of an objective of NA 0.4 in the same stepper, at 410 nm, in
/// the incoherent limit: 0.61·λ/NA = 625 nm, the depth of focus
/// (0.25/0.4)² = 0.39 of NA 0.25's, and lines of 1 mirror at contrast
/// 0.534 (against 0.174 at NA 0.25) and of 2 mirrors at 0.817 (0.673).
#[test]
fn an_objective_of_na_0_4() {
    let mut o = ProjectionOptics::dmd_stepper();
    o.na = 0.4;
    let base = ProjectionOptics::dmd_stepper();
    assert!((o.rayleigh_resolution(410.0) - 625.25).abs() < 1e-9);
    assert!((o.rayleigh_dof(410.0) / base.rayleigh_dof(410.0) - 0.390625).abs() < 1e-12);
    for k in [1usize, 2] {
        let wide = grating_contrast(k, 410.0, 0.4);
        let (grid, mask, _, _) = one_period(k);
        let row = centre_row(&imager(410.0, &o, grid).compute(&mask, 0.0).unwrap());
        assert!(gap_to_fourier_series(&row, k, 410.0, 0.4) < 1e-12);
        let narrow = grating_contrast(k, 410.0, 0.25);
        println!("{k} mirror(s) at 410 nm: NA 0.4 contrast {wide:.4}, NA 0.25 {narrow:.4}");
        let (w_expect, n_expect) = [(0.5339, 0.1739), (0.8169, 0.6729)][k - 1];
        assert!((wide - w_expect).abs() < 1e-4 && (narrow - n_expect).abs() < 1e-4);
    }
}

/// Toronto's grid for its figure: 1024² samples of 67.5 nm, 8 per mirror.
const TORONTO_N: usize = 1024;
const TORONTO_DX: f64 = MIRROR_NM / 8.0;

/// The contrast window Toronto's code uses: the centre row's samples within
/// 1.5 line widths of the pattern's centre, `(max − min)/(max + min)`.
fn torontos_window_contrast(row: &[f64], k: usize) -> f64 {
    let half = k * 8 * 3 / 2;
    let c = &row[TORONTO_N / 2 - half..TORONTO_N / 2 + half];
    let hi = c.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lo = c.iter().cloned().fold(f64::INFINITY, f64::min);
    michelson(hi, lo)
}

/// Toronto's method for its figure, written here from reading its
/// `optics/simulate.py` at 631a33b3 (git blob 1266cf69c7f7), not copied:
/// the point image is `|IFFT(pupil)|²` of a sharp circle `λ²|f|² ≤ NA²`
/// sampled on the grid's frequencies, normalized to sum 1; the pattern, five
/// lit lines of `k` mirrors with equal spaces, 40 mirrors long, 8 samples
/// per mirror, centred on the grid, is convolved with it by FFT; then
/// `torontos_window_contrast`.
///
/// Two switches put in what the imager does differently: `exact_otf`
/// multiplies by the lens's transfer function `MTF(|f|/(2·NA/λ))` in place
/// of the sampled point image's spectrum, and `exact_mask` multiplies the
/// raster's spectrum by `sinc(πm/N)` on each axis, which makes it the
/// rectangles' exact spectrum (`mask.rs`, "pixel transfer").
fn torontos_method(k: usize, exact_otf: bool, exact_mask: bool) -> f64 {
    let (n, fft) = (TORONTO_N, Fft2D::new());
    let order = |i: usize| {
        if i < n / 2 {
            i as f64
        } else {
            i as f64 - n as f64
        }
    };
    let freq = |i: usize| order(i) / (n as f64 * TORONTO_DX);
    let mut psf = Array2::from_shape_fn((n, n), |(r, c)| {
        let s2 = 400.0f64.powi(2) * (freq(r).powi(2) + freq(c).powi(2));
        Complex64::new(if s2 <= 0.25f64.powi(2) { 1.0 } else { 0.0 }, 0.0)
    });
    fft.inverse(&mut psf);
    let total: f64 = psf.iter().map(|v| v.norm_sqr()).sum();
    let mut psf = psf.mapv(|v| Complex64::new(v.norm_sqr() / total, 0.0));
    let (rows, cols) = (40 * 8, 9 * k * 8);
    let (r0, c0) = ((n - rows) / 2, (n - cols) / 2);
    let mut pattern = Array2::from_shape_fn((n, n), |(r, c)| {
        let lit = (r0..r0 + rows).contains(&r)
            && (c0..c0 + cols).contains(&c)
            && ((c - c0) / 8 / k).is_multiple_of(2);
        Complex64::new(if lit { 1.0 } else { 0.0 }, 0.0)
    });
    fft.forward(&mut psf);
    if exact_otf {
        let cutoff = 2.0 * 0.25 / 400.0;
        psf = Array2::from_shape_fn((n, n), |(r, c)| {
            Complex64::new(mtf(freq(r).hypot(freq(c)) / cutoff), 0.0)
        });
    }
    fft.forward(&mut pattern);
    if exact_mask {
        pattern = Array2::from_shape_fn((n, n), |(r, c)| {
            pattern[[r, c]] * sinc(PI * order(r) / n as f64) * sinc(PI * order(c) / n as f64)
        });
    }
    pattern.zip_mut_with(&psf, |a, b| *a *= *b);
    fft.inverse(&mut pattern);
    let row: Vec<f64> = pattern.row(n / 2).iter().map(|v| v.re).collect();
    torontos_window_contrast(&row, k)
}

/// Toronto's figure is its method on its pattern, whose lines are 40
/// mirrors long: re-implemented here, the method gives 0.2013, 0.6999,
/// 0.8251 and 0.8558, which round to the figure's 20, 70, 83 and 86 % (the
/// 83 is 1e-4 from rounding to 82). The imager's image of the same
/// pattern, taken the same way, is within 0.003 of it, and rounds to the
/// same percents. The same five lines at full length (the field's height)
/// give 0.003 to 0.004 less for 3 and 4 mirrors. The method samples the
/// pupil on the grid's frequencies and takes the raster's spectrum; with
/// the lens's exact transfer function and the rectangles' exact spectrum in
/// their place (`torontos_method`'s two switches), it gives the imager's
/// contrasts to 1e-12, and with either alone it misses them by more than
/// 1e-5.
#[test]
fn torontos_figure_is_its_method_on_lines_40_mirrors_long() {
    let o = ProjectionOptics::dmd_stepper();
    let grid = GridConfig::new(TORONTO_N, TORONTO_DX).unwrap();
    let im = imager(400.0, &o, grid.clone());
    let field = TORONTO_N as f64 * TORONTO_DX;
    for k in 1..=4usize {
        let w = k as f64 * MIRROR_NM;
        let toronto = TORONTO_CONTRAST[k - 1];
        let method = torontos_method(k, false, false);
        let both = torontos_method(k, true, true);
        let (otf_only, mask_only) = (
            torontos_method(k, true, false),
            torontos_method(k, false, true),
        );
        let windowed = |h: f64| {
            let mask = Mask {
                mask_type: MaskType::Binary,
                features: (-2..=2)
                    .map(|j| MaskFeature::Rect {
                        x: 2.0 * w * j as f64,
                        y: 0.0,
                        w,
                        h,
                    })
                    .collect(),
                dark_field: true,
            };
            let img = im.compute(&mask, 0.0).unwrap();
            torontos_window_contrast(img.data.row(TORONTO_N / 2).as_slice().unwrap(), k)
        };
        let short = windowed(40.0 * MIRROR_NM);
        let long = windowed(field);
        println!(
            "{k} mirror(s): Toronto's method {method:.6}, imager {short:.6} (40 mirrors long), {long:.6} (full length), figure {toronto:.2}"
        );
        println!(
            "{k} mirror(s): method with the exact OTF {otf_only:.8}, with the exact mask spectrum {mask_only:.8}, with both {both:.8}; imager {short:.8}; |both - imager| {:.2e}",
            (both - short).abs()
        );
        assert!((method - [0.2013, 0.6999, 0.8251, 0.8558][k - 1]).abs() < 1e-4);
        assert_eq!(
            (100.0 * method).round(),
            (100.0 * toronto).round(),
            "{method}"
        );
        assert_eq!(
            (100.0 * short).round(),
            (100.0 * toronto).round(),
            "{short}"
        );
        assert!((short - method).abs() < 0.003, "{short} vs {method}");
        let apart = [0.0022, 0.0012, 0.0000, 0.0005][k - 1];
        assert!(
            ((short - method).abs() - apart).abs() < 1e-4,
            "{short} vs {method}"
        );
        assert!((both - short).abs() < 1e-12, "{both} vs {short}");
        assert!(
            (otf_only - short).abs() > 1e-5 && (mask_only - short).abs() > 1e-5,
            "{otf_only}, {mask_only} vs {short}"
        );
        if k >= 3 {
            let shorter = [0.003, 0.004][k - 3];
            assert!((short - long - shorter).abs() < 5e-4, "{short} vs {long}");
        }
    }
}

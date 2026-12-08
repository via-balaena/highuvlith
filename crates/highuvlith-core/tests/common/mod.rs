//! References shared by the overfilled-pupil, stepper and source-sampling
//! tests, written out here so they share no code with the crate: the exact
//! Hopkins image of a line grating under a uniform disk of any σ, from the
//! areas where the disk and two shifted pupils overlap.

#![allow(dead_code)]

use std::f64::consts::PI;

use highuvlith_core::mask::{LineOrientation, Mask, MaskFeature, MaskType};
use highuvlith_core::types::{Complex64, GridConfig};

pub fn sinc(u: f64) -> f64 {
    if u == 0.0 {
        1.0
    } else {
        u.sin() / u
    }
}

/// Fourier coefficient of a clear line `w` wide centred at `x0` on pitch `p`.
pub fn grating_coeff(q: i64, w: f64, p: f64, x0: f64) -> Complex64 {
    Complex64::from_polar(
        w / p * sinc(PI * q as f64 * w / p),
        -2.0 * PI * q as f64 * x0 / p,
    )
}

/// Gauss–Legendre nodes/weights on [−1, 1] (Newton on the Legendre
/// recurrence), written out here so the reference shares no code with the
/// crate.
pub fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, z);
                for k in 2..=n {
                    let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
                let step = p1 / dp;
                z -= step;
                if step.abs() < 1e-15 {
                    break;
                }
            }
            (z, 2.0 / ((1.0 - z * z) * dp * dp))
        })
        .collect()
}

/// Area of the intersection of disks centred on the x axis, `(centre, radius)`:
/// `∫ 2·min_i √(r_i² − (x − c_i)²) dx`, split where two boundaries cross so
/// each piece has one smooth boundary, and mapped by `x = m + h·sin t` so
/// the square-root ends are smooth too.
pub fn axis_disks_overlap(disks: &[(f64, f64)]) -> f64 {
    let lo = disks
        .iter()
        .map(|&(c, r)| c - r)
        .fold(f64::NEG_INFINITY, f64::max);
    let hi = disks
        .iter()
        .map(|&(c, r)| c + r)
        .fold(f64::INFINITY, f64::min);
    if hi <= lo {
        return 0.0;
    }
    let mut cuts = vec![lo, hi];
    for (i, &(ci, ri)) in disks.iter().enumerate() {
        for &(cj, rj) in &disks[i + 1..] {
            if ci != cj {
                let x = (ri * ri - rj * rj + cj * cj - ci * ci) / (2.0 * (cj - ci));
                if x > lo && x < hi {
                    cuts.push(x);
                }
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    let height = |x: f64| {
        disks
            .iter()
            .map(|&(c, r)| (r * r - (x - c) * (x - c)).max(0.0).sqrt())
            .fold(f64::INFINITY, f64::min)
    };
    let gl = gauss_legendre(64);
    cuts.windows(2)
        .map(|w| {
            let (m, h) = (0.5 * (w[0] + w[1]), 0.5 * (w[1] - w[0]));
            gl.iter()
                .map(|&(z, wt)| {
                    let t = 0.5 * PI * z;
                    wt * 0.5 * PI * 2.0 * height(m + h * t.sin()) * h * t.cos()
                })
                .sum::<f64>()
        })
        .sum()
}

/// Exact Hopkins image of that grating under a uniform disk of radius
/// `sigma` (σ units), clear circular pupil, in focus, relative to the
/// clear field: `Σ_{a,b} c_a c_b* T(a,b) e^{2πi(a−b)x/p}` with
/// `T(a,b) = area(disk σ ∩ pupil at −a·g ∩ pupil at −b·g) / area(disk σ ∩
/// pupil)`, `g = λ/(p·NA)` the order spacing in σ units; the clear field
/// `area(disk σ ∩ pupil)` is `π·min(σ, 1)²`.
pub fn hopkins_disk_image(
    xs: &[f64],
    w: f64,
    p: f64,
    x0: f64,
    lambda: f64,
    na: f64,
    sigma: f64,
) -> Vec<f64> {
    let g = lambda / (p * na);
    let clear_field = PI * sigma.min(1.0).powi(2);
    let amax = ((sigma + 1.0) / g).floor() as i64;
    let mut terms: Vec<(i64, Complex64)> = Vec::new();
    for a in -amax..=amax {
        for b in -amax..=amax {
            if ((a - b) as f64 * g).abs() >= 2.0 {
                continue;
            }
            let t =
                axis_disks_overlap(&[(0.0, sigma), (-(a as f64) * g, 1.0), (-(b as f64) * g, 1.0)])
                    / clear_field;
            if t > 0.0 {
                terms.push((
                    a - b,
                    grating_coeff(a, w, p, x0) * grating_coeff(b, w, p, x0).conj() * t,
                ));
            }
        }
    }
    xs.iter()
        .map(|&x| {
            terms
                .iter()
                .map(|&(m, v)| (v * Complex64::from_polar(1.0, 2.0 * PI * m as f64 * x / p)).re)
                .sum()
        })
        .collect()
}

/// One period of the 1:1 grating of clear lines `w` wide on pitch `p`, on 32
/// pixels, a line centred on a pixel centre: (grid, line centre, pixel
/// centres, mask).
pub fn one_period(w: f64, p: f64) -> (GridConfig, f64, Vec<f64>, Mask) {
    let grid = GridConfig::new(32, p / 32.0).unwrap();
    let x0 = grid.pixel_nm / 2.0;
    let xs = (0..32)
        .map(|j| -p / 2.0 + (j as f64 + 0.5) * grid.pixel_nm)
        .collect();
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
    (grid, x0, xs, mask)
}

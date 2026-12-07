//! Aerial images in the incoherent limit: a pupil the illumination overfills.
//!
//! When the illumination's cone is much wider than the cone the objective
//! accepts (σ ≫ 1), the partially coherent (Hopkins) image tends to the
//! incoherent one: the mask's *intensity* transmittance blurred by the
//! optics' intensity point-spread function. In the frequency domain:
//!
//! ```text
//!   I(x) = Σ_g T(g) · H(g; z, λ) · e^{2πi g·x}
//!   H(g) = ∫ P(ρ + g/f_c) P*(ρ) d²ρ  /  ∫ |P(ρ)|² d²ρ          f_c = NA/λ
//! ```
//!
//! `T` is the spectrum of `|t|²`, the mask's intensity transmittance, and
//! `H` the optical transfer function (OTF): the pupil's autocorrelation,
//! normalized so `H(0) = 1` (a clear mask images to 1). The Hopkins TCC of
//! a uniform disk of radius σ is `TCC(0, 0)·H(f − f')` for every pair of
//! mask frequencies with `|f|, |f'| ≤ (σ − 1)·NA/λ`, so as σ → ∞ the image
//! tends to this one. At any finite σ the Hopkins image still cuts off the
//! mask orders beyond `(1 + σ)·NA/λ`, which this image does not;
//! `tests/overfilled_source_sampling.rs` shows the approach for the DMD line
//! gratings.
//!
//! The source contributes its wavelength and spectrum only. Its pupil fill
//! is not used: the model is the limit of a uniform fill as σ → ∞.
//!
//! # How H is computed
//!
//! Per focus plane and wavelength, by Gauss–Legendre quadrature over the
//! lens where the pupil and its shifted copy overlap. The lens is split at
//! its chord into two halves, each mapped onto a rectangle so its curved
//! edge is a coordinate line. The order per axis doubles from 16 until two
//! orders agree to 1e-10 everywhere on the support, or up to 256. The last
//! change is reported as [`OtfDiagnostics::quadrature_change`]: an estimate
//! of the error, not a bound.
//!
//! The rule does not split the lens at edges inside the pupil's rim. For
//! the Schwarzschild objective's centrally obscured pupil (ε 0.25 and 0.3)
//! the order reaches 256 without converging, `H` is within 1e-3 of the
//! annulus's closed form, and the reported change was below the true error
//! at one of the 18 frequencies tested (`tests/incoherent_imaging.rs`).
//!
//! # Model status
//!
//! - Scalar, thin mask, periodic simulation field, pixel-centre samples
//!   (the same grid conventions as [`crate::aerial`]).
//! - [`IncoherentImager::compute`] takes masks whose transmittance is 0 or 1
//!   everywhere (binary masks, gray rectangles of transmittance 0 or 1), for
//!   which `|t|² = t`, so [`Mask::spectrum`] is `T`. Other masks
//!   (attenuated phase shift, gray levels) are refused. Pass their intensity
//!   map to [`IncoherentImager::compute_from_intensity`] instead.
//! - [`IncoherentImager::compute_from_intensity`] takes a map of pixel
//!   intensity transmittances, read as piecewise constant over each pixel
//!   (the pixel transfer function is applied, as [`crate::mask::Mask::spectrum`]
//!   does). Incoherent imaging is linear in intensity, so the time average
//!   of binary DMD frames (PWM gray levels) images exactly as the averaged
//!   map.
//! - The image is relative intensity (a clear mask images to 1). No flare
//!   is added, whatever the optics' `flare_fraction`: stray light is not
//!   part of this model.
//! - `H` is exact only out to the grid Nyquist frequency: frequencies
//!   `|g| < 2·NA/λ` beyond it are not representable, and
//!   [`OtfDiagnostics::support_exceeds_nyquist`] says so (pixels must be
//!   at most `λ / (4·NA)`).
//!
//! # Reference
//!
//! - J. W. Goodman, *Introduction to Fourier Optics*, 3rd ed. (2005),
//!   ch. 6, "Frequency analysis of optical imaging systems".

use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

use ndarray::Array2;

use crate::compute::parallel::map_range;
use crate::error::{LithographyError, Result};
use crate::mask::{apply_pixel_transfer, Mask, MaskFeature};
use crate::math::fft2d::Fft2D;
use crate::optics::OpticalSystem;
use crate::source::LithographySource;
use crate::types::{Complex64, Grid2D, GridConfig};

/// First Gauss–Legendre order per axis.
const FIRST_ORDER: usize = 16;
/// Largest Gauss–Legendre order per axis.
const MAX_ORDER: usize = 256;
/// Two successive orders agreeing to this (in OTF units, `H(0) = 1`) stop
/// the doubling.
const ORDER_TOLERANCE: f64 = 1e-10;
/// Focus planes × wavelengths whose OTF is kept.
const CACHE_CAPACITY: usize = 32;

/// Accuracy bookkeeping of one OTF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OtfDiagnostics {
    /// Grid frequencies where `H` is computed: `|g| < 2·NA/λ`, the Nyquist
    /// row and column excluded (`H` is zero at every other one).
    pub num_frequencies: usize,
    /// Gauss–Legendre order per axis of the accepted values.
    pub quadrature_order: usize,
    /// Largest change of `H` from half that order: an error estimate, not a
    /// bound.
    pub quadrature_change: f64,
    /// `2·NA/λ` exceeds the grid Nyquist frequency: part of the band the
    /// optics pass is not representable on this grid.
    pub support_exceeds_nyquist: bool,
    /// Mean `|P|²` over the unit pupil, `∫|P|² d²ρ / π` (1 for a clear,
    /// unapodized pupil).
    pub pupil_transmission: f64,
}

/// The OTF of one focus plane and wavelength on the grid's frequencies.
#[derive(Debug)]
struct Otf {
    /// Flat row-major indices `i·n + j`.
    support: Vec<usize>,
    /// `H` at `support`.
    values: Vec<Complex64>,
    diagnostics: OtfDiagnostics,
}

/// Gauss–Legendre nodes and weights on `[-1, 1]`.
#[derive(Debug, Clone)]
pub(crate) struct GaussLegendre {
    pub(crate) x: Vec<f64>,
    pub(crate) w: Vec<f64>,
}

impl GaussLegendre {
    /// Nodes by Newton's method on the Legendre recurrence.
    pub(crate) fn new(n: usize) -> Self {
        let mut x = vec![0.0; n];
        let mut w = vec![0.0; n];
        for i in 0..n {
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
                if step.abs() <= 1e-15 {
                    break;
                }
            }
            x[i] = z;
            w[i] = 2.0 / ((1.0 - z * z) * dp * dp);
        }
        Self { x, w }
    }
}

/// `∫ P(ρ + δ) P*(ρ) d²ρ` over the lens `|ρ| ≤ 1`, `|ρ + δ| ≤ 1`, for
/// `δ = (dx, dy)`, `|δ| < 2`.
///
/// With `ρ = u·e + v·e⊥` (`e` along `δ`, `d = |δ|`), the lens is
/// `u ∈ [−1, 1 − d]`. Where `u ≤ −d/2` the unit circle bounds it:
/// `u = −cos θ`, `v = t·sin θ`; where `u ≥ −d/2` the shifted circle does:
/// `u = cos θ − d`, `v = t·sin θ`; both with `θ ∈ [0, acos(d/2)]`,
/// `t ∈ [−1, 1]` and `du dv = sin²θ dθ dt`.
fn overlap(
    p: &(dyn Fn(f64, f64) -> Complex64 + Sync),
    dx: f64,
    dy: f64,
    gl: &GaussLegendre,
) -> Complex64 {
    let d = dx.hypot(dy);
    let (ex, ey) = if d > 0.0 {
        (dx / d, dy / d)
    } else {
        (1.0, 0.0)
    };
    let half = 0.5 * (0.5 * d).acos();
    let mut acc = Complex64::new(0.0, 0.0);
    for (&xi, &wi) in gl.x.iter().zip(&gl.w) {
        let (s, c) = (half * (xi + 1.0)).sin_cos();
        let mut inner = Complex64::new(0.0, 0.0);
        for (&tj, &wj) in gl.x.iter().zip(&gl.w) {
            let v = tj * s;
            for u in [-c, c - d] {
                let (rx, ry) = (u * ex - v * ey, u * ey + v * ex);
                inner += wj * p(rx + dx, ry + dy) * p(rx, ry).conj();
            }
        }
        acc += wi * s * s * inner;
    }
    acc * half
}

/// `H` at each normalized shift (`δ = g / f_c`), with the order doubled
/// until two agree to [`ORDER_TOLERANCE`]. Returns the values, the order
/// and the last change, and `∫|P|²`.
fn transfer_values(
    p: &(dyn Fn(f64, f64) -> Complex64 + Sync),
    deltas: &[(f64, f64)],
) -> Result<(Vec<Complex64>, usize, f64, f64)> {
    let evaluate = |order: usize| -> Result<(Vec<Complex64>, f64)> {
        let gl = GaussLegendre::new(order);
        let power = overlap(p, 0.0, 0.0, &gl).re;
        if !(power.is_finite() && power > 0.0) {
            return Err(LithographyError::InvalidParameter {
                name: "pupil",
                value: power,
                reason: "the pupil transmits no light (integral of |P|^2 is not positive)",
            });
        }
        let values = map_range(deltas.len(), |k| {
            overlap(p, deltas[k].0, deltas[k].1, &gl) / power
        });
        Ok((values, power))
    };
    let mut order = FIRST_ORDER;
    let (mut prev, _) = evaluate(order)?;
    loop {
        let next_order = 2 * order;
        let (next, power) = evaluate(next_order)?;
        let change = prev
            .iter()
            .zip(&next)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        if change <= ORDER_TOLERANCE || next_order >= MAX_ORDER {
            return Ok((next, next_order, change, power));
        }
        prev = next;
        order = next_order;
    }
}

/// Signed FFT index → frequency multiple (`k` or `k − n`).
fn signed_index(k: usize, n: usize) -> f64 {
    if k < n / 2 {
        k as f64
    } else {
        k as f64 - n as f64
    }
}

/// True when every value the mask's transmittance takes is exactly 0 or 1,
/// so that `|t|² = t`.
fn intensity_binary(mask: &Mask) -> bool {
    let unit_or_zero =
        |v: Complex64| v == Complex64::new(0.0, 0.0) || v == Complex64::new(1.0, 0.0);
    unit_or_zero(mask.background_transmittance())
        && unit_or_zero(mask.feature_transmittance())
        && mask.features.iter().all(|f| match f {
            MaskFeature::GrayRect { transmittance, .. } => {
                *transmittance == 0.0 || *transmittance == 1.0
            }
            _ => true,
        })
}

type CacheKey = (u64, u64);

/// Images in the incoherent limit; see the module documentation.
pub struct IncoherentImager {
    grid: GridConfig,
    wavelength_nm: f64,
    optics: Box<dyn OpticalSystem>,
    spectral: Vec<(f64, f64)>,
    fft: Fft2D,
    cache: Mutex<Vec<(CacheKey, Arc<Otf>)>>,
}

impl std::fmt::Debug for IncoherentImager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IncoherentImager")
            .field("grid", &self.grid)
            .field("wavelength_nm", &self.wavelength_nm)
            .field("na", &self.optics.na())
            .field("spectral", &self.spectral)
            .finish_non_exhaustive()
    }
}

impl IncoherentImager {
    /// An imager for `optics` on `grid` at the source's wavelength and
    /// spectrum (its pupil fill is not used).
    ///
    /// # Errors
    /// A grid that is not a power of two of at least 2 pixels or whose pixel
    /// is not positive and finite; a wavelength that is not positive and
    /// finite; an NA that is not positive or not below the image-space
    /// index; an optics cutoff that is not positive and finite; a pupil that
    /// is non-zero beyond its cutoff (the quadrature assumes `P = 0` for
    /// `|ρ| > 1`).
    pub fn new(
        source: &(impl LithographySource + ?Sized),
        optics: &(impl OpticalSystem + ?Sized),
        grid: GridConfig,
    ) -> Result<Self> {
        if grid.size < 2
            || !grid.size.is_power_of_two()
            || !(grid.pixel_nm.is_finite() && grid.pixel_nm > 0.0)
        {
            return Err(LithographyError::InvalidParameter {
                name: "grid",
                value: grid.pixel_nm,
                reason: "grid needs a power-of-two size >= 2 and a positive finite pixel_nm",
            });
        }
        let wavelength_nm = source.wavelength_nm();
        if !(wavelength_nm.is_finite() && wavelength_nm > 0.0) {
            return Err(LithographyError::InvalidParameter {
                name: "wavelength_nm",
                value: wavelength_nm,
                reason: "must be positive and finite",
            });
        }
        let optics = optics.clone_box();
        let (na, medium) = (optics.na(), optics.immersion_index());
        if !(medium.is_finite() && medium >= 1.0 && na > 0.0 && na < medium) {
            return Err(LithographyError::InvalidParameter {
                name: "numerical_aperture",
                value: na,
                reason: "must be positive and below the image-space (immersion) index",
            });
        }
        let mut spectral: Vec<(f64, f64)> = source
            .spectral_weights()
            .into_iter()
            .filter(|(wl, w)| wl.is_finite() && *wl > 0.0 && w.is_finite() && *w > 0.0)
            .collect();
        let total: f64 = spectral.iter().map(|(_, w)| w).sum();
        if spectral.is_empty() || !(total.is_finite() && total > 0.0) {
            spectral = vec![(wavelength_nm, 1.0)];
        } else {
            spectral.iter_mut().for_each(|(_, w)| *w /= total);
        }
        let imager = Self {
            grid,
            wavelength_nm,
            optics,
            spectral,
            fft: Fft2D::new(),
            cache: Mutex::new(Vec::new()),
        };
        imager.check_pupil(wavelength_nm)?;
        Ok(imager)
    }

    /// Refuse optics whose pupil is not zero just beyond its cutoff.
    fn check_pupil(&self, wavelength_nm: f64) -> Result<()> {
        let cutoff = self.optics.cutoff_frequency(wavelength_nm);
        if !(cutoff.is_finite() && cutoff > 0.0) {
            return Err(LithographyError::InvalidParameter {
                name: "cutoff_frequency",
                value: cutoff,
                reason: "optics cutoff NA/lambda must be positive and finite",
            });
        }
        self.optics.prepare(wavelength_nm)?;
        for k in 0..64 {
            let a = 2.0 * PI * k as f64 / 64.0;
            for r in [1.0 + 1e-9, 1.01, 1.5] {
                if self
                    .optics
                    .pupil_function(r * a.cos(), r * a.sin(), 0.0, wavelength_nm)
                    .norm()
                    != 0.0
                {
                    return Err(LithographyError::InvalidParameter {
                        name: "pupil",
                        value: r,
                        reason: "the pupil is non-zero beyond its cutoff (|rho| > 1); \
                                 the OTF quadrature covers |rho| <= 1 only",
                    });
                }
            }
        }
        Ok(())
    }

    /// The OTF at (defocus, wavelength): cached, or computed.
    fn otf(&self, defocus_nm: f64, wavelength_nm: f64) -> Result<Arc<Otf>> {
        if !(defocus_nm.is_finite() && wavelength_nm.is_finite() && wavelength_nm > 0.0) {
            return Err(LithographyError::InvalidParameter {
                name: "defocus_nm",
                value: defocus_nm,
                reason: "defocus and wavelength must be finite (wavelength positive)",
            });
        }
        let key = (defocus_nm.to_bits(), wavelength_nm.to_bits());
        if let Some((_, otf)) = self.lock().iter().find(|(k, _)| *k == key) {
            return Ok(Arc::clone(otf));
        }
        let otf = Arc::new(self.build_otf(defocus_nm, wavelength_nm)?);
        let mut cache = self.lock();
        if CACHE_CAPACITY > 0 {
            if cache.len() >= CACHE_CAPACITY {
                cache.remove(0);
            }
            cache.push((key, Arc::clone(&otf)));
        }
        Ok(otf)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<(CacheKey, Arc<Otf>)>> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn build_otf(&self, defocus_nm: f64, wavelength_nm: f64) -> Result<Otf> {
        if wavelength_nm != self.wavelength_nm {
            self.check_pupil(wavelength_nm)?;
        }
        let n = self.grid.size;
        let df = self.grid.freq_step();
        let cutoff = self.optics.cutoff_frequency(wavelength_nm);
        let reach = 2.0 * cutoff / df;
        let half = (n / 2) as f64;
        let support_exceeds_nyquist = reach > half;

        // Half of the support (ky > 0, or ky = 0 and kx >= 0); the rest is
        // its conjugate, since H(−g) = H(g)*.
        let mut half_plane: Vec<(usize, usize)> = Vec::new();
        for i in 0..n {
            let ky = signed_index(i, n);
            for j in 0..n {
                let kx = signed_index(j, n);
                let nyquist = kx == -half || ky == -half;
                let upper = ky > 0.0 || (ky == 0.0 && kx >= 0.0);
                if upper && !nyquist && kx.hypot(ky) < reach {
                    half_plane.push((i, j));
                }
            }
        }
        let deltas: Vec<(f64, f64)> = half_plane
            .iter()
            .map(|&(i, j)| {
                (
                    signed_index(j, n) * df / cutoff,
                    signed_index(i, n) * df / cutoff,
                )
            })
            .collect();
        let optics = self.optics.as_ref();
        let pupil = |x: f64, y: f64| optics.pupil_function(x, y, defocus_nm, wavelength_nm);
        let (values, order, change, power) = transfer_values(&pupil, &deltas)?;

        let mut support = Vec::with_capacity(2 * values.len());
        let mut full = Vec::with_capacity(2 * values.len());
        for (&(i, j), &h) in half_plane.iter().zip(&values) {
            support.push(i * n + j);
            full.push(h);
            let (mi, mj) = ((n - i) % n, (n - j) % n);
            if (mi, mj) != (i, j) {
                support.push(mi * n + mj);
                full.push(h.conj());
            }
        }
        // The zero frequency is H(0) = 1 by construction; set it exactly.
        if let Some(t0) = support.iter().position(|&idx| idx == 0) {
            full[t0] = Complex64::new(1.0, 0.0);
        }
        let diagnostics = OtfDiagnostics {
            num_frequencies: support.len(),
            quadrature_order: order,
            quadrature_change: change,
            support_exceeds_nyquist,
            pupil_transmission: power / PI,
        };
        Ok(Otf {
            support,
            values: full,
            diagnostics,
        })
    }

    /// `Σ_g T(g)·H(g)·e^{2πi g·x}` at the pixel centres (the inverse FFT's
    /// 1/N² cancels the N² of a clear mask's spectrum).
    fn image(&self, spectrum: &Array2<Complex64>, otf: &Otf) -> Array2<f64> {
        let n = self.grid.size;
        let mut buf = Array2::<Complex64>::zeros((n, n));
        {
            let b = buf.as_slice_mut().expect("fresh array is contiguous");
            let s = spectrum.as_slice().expect("spectrum is contiguous");
            for (&idx, &h) in otf.support.iter().zip(&otf.values) {
                b[idx] = s[idx] * h;
            }
        }
        self.fft.inverse(&mut buf);
        buf.mapv(|v| v.re)
    }

    fn wrap(&self, data: Array2<f64>) -> Grid2D<f64> {
        let half = self.grid.field_size_nm() / 2.0;
        Grid2D {
            data,
            x_min_nm: -half,
            x_max_nm: half,
            y_min_nm: -half,
            y_max_nm: half,
        }
    }

    /// Spectrum of a mask whose transmittance is 0 or 1 everywhere.
    fn mask_spectrum(&self, mask: &Mask) -> Result<Array2<Complex64>> {
        mask.validate()?;
        if !intensity_binary(mask) {
            return Err(LithographyError::InvalidParameter {
                name: "mask",
                value: f64::NAN,
                reason: "the incoherent imager takes masks whose transmittance is 0 or 1 \
                         everywhere; pass the intensity map of any other mask to \
                         compute_from_intensity",
            });
        }
        Ok(mask.spectrum(&self.grid, &self.fft))
    }

    /// Spectrum of a pixel intensity map, read as piecewise constant.
    fn intensity_spectrum(&self, intensity: &Array2<f64>) -> Result<Array2<Complex64>> {
        let n = self.grid.size;
        if intensity.dim() != (n, n) {
            return Err(LithographyError::DimensionMismatch {
                expected: format!("{n}x{n} (the imager's grid)"),
                got: format!("{}x{}", intensity.dim().0, intensity.dim().1),
            });
        }
        if let Some(bad) = intensity.iter().find(|v| !(v.is_finite() && **v >= 0.0)) {
            return Err(LithographyError::InvalidParameter {
                name: "intensity",
                value: *bad,
                reason: "every pixel's intensity transmittance must be finite and >= 0",
            });
        }
        let mut spectrum = self
            .fft
            .forward_real(&intensity.as_standard_layout().to_owned());
        apply_pixel_transfer(&mut spectrum);
        Ok(spectrum)
    }

    /// Image of `mask` at focus plane `defocus_nm` and the centre wavelength.
    ///
    /// # Errors
    /// The mask fails [`Mask::validate`], or its transmittance is not 0 or 1
    /// everywhere (see the module documentation).
    pub fn compute(&self, mask: &Mask, defocus_nm: f64) -> Result<Grid2D<f64>> {
        let spectrum = self.mask_spectrum(mask)?;
        let otf = self.otf(defocus_nm, self.wavelength_nm)?;
        Ok(self.wrap(self.image(&spectrum, &otf)))
    }

    /// Image of a map of pixel intensity transmittances (`n × n`, the
    /// imager's grid, each value finite and ≥ 0), read as constant over
    /// each pixel.
    pub fn compute_from_intensity(
        &self,
        intensity: &Array2<f64>,
        defocus_nm: f64,
    ) -> Result<Grid2D<f64>> {
        let spectrum = self.intensity_spectrum(intensity)?;
        let otf = self.otf(defocus_nm, self.wavelength_nm)?;
        Ok(self.wrap(self.image(&spectrum, &otf)))
    }

    /// Images of `mask` at each focus plane.
    pub fn compute_through_focus(
        &self,
        mask: &Mask,
        defocus_nm: &[f64],
    ) -> Result<Vec<Grid2D<f64>>> {
        let spectrum = self.mask_spectrum(mask)?;
        defocus_nm
            .iter()
            .map(|&z| {
                let otf = self.otf(z, self.wavelength_nm)?;
                Ok(self.wrap(self.image(&spectrum, &otf)))
            })
            .collect()
    }

    /// The source's spectrum: `Σ_i w_i T_i I_i / Σ_i w_i T_i`, with `I_i`
    /// the image at wavelength `λ_i` (OTF with cutoff `NA/λ_i`) and focus
    /// plane `defocus_nm + optics.chromatic_defocus(λ_i − λ_0)`, relative to
    /// its own clear field, and `T_i` the pupil's transmission there
    /// ([`OtfDiagnostics::pupil_transmission`]). The engine's spectral sum
    /// is `Σ_i w_i I_i / Σ_i w_i I_clear,i` in absolute intensities
    /// ([`crate::aerial::AerialImageEngine::compute_multiwavelength`]); under
    /// a fill that covers the pupil, `I_clear,i` is proportional to `T_i`.
    pub fn compute_multiwavelength(&self, mask: &Mask, defocus_nm: f64) -> Result<Grid2D<f64>> {
        let spectrum = self.mask_spectrum(mask)?;
        let n = self.grid.size;
        let mut total = Array2::<f64>::zeros((n, n));
        let mut clear = 0.0;
        for &(wl, weight) in &self.spectral {
            let delta_pm = (wl - self.wavelength_nm) * 1000.0;
            let z = defocus_nm + self.optics.chromatic_defocus(delta_pm);
            let otf = self.otf(z, wl)?;
            let w = weight * otf.diagnostics.pupil_transmission;
            total.scaled_add(w, &self.image(&spectrum, &otf));
            clear += w;
        }
        total.mapv_inplace(|v| v / clear);
        Ok(self.wrap(total))
    }

    /// `H` at one frequency `(fx, fy)` (cycles/nm, wafer side), computed by
    /// the same adaptive quadrature, with its diagnostics' order and change.
    /// `H = 0` from `|f| ≥ 2·NA/λ` on.
    pub fn transfer_function(
        &self,
        fx_per_nm: f64,
        fy_per_nm: f64,
        defocus_nm: f64,
        wavelength_nm: f64,
    ) -> Result<(Complex64, usize, f64)> {
        if !(fx_per_nm.is_finite() && fy_per_nm.is_finite()) {
            return Err(LithographyError::InvalidParameter {
                name: "frequency",
                value: fx_per_nm,
                reason: "must be finite",
            });
        }
        if !defocus_nm.is_finite() {
            return Err(LithographyError::InvalidParameter {
                name: "defocus_nm",
                value: defocus_nm,
                reason: "must be finite",
            });
        }
        if wavelength_nm != self.wavelength_nm {
            self.check_pupil(wavelength_nm)?;
        }
        let cutoff = self.optics.cutoff_frequency(wavelength_nm);
        let (dx, dy) = (fx_per_nm / cutoff, fy_per_nm / cutoff);
        if dx.hypot(dy) >= 2.0 {
            return Ok((Complex64::new(0.0, 0.0), 0, 0.0));
        }
        let optics = self.optics.as_ref();
        let pupil = |x: f64, y: f64| optics.pupil_function(x, y, defocus_nm, wavelength_nm);
        let (values, order, change, _) = transfer_values(&pupil, &[(dx, dy)])?;
        Ok((values[0], order, change))
    }

    /// Diagnostics of the OTF at (defocus, wavelength).
    pub fn otf_diagnostics(&self, defocus_nm: f64, wavelength_nm: f64) -> Result<OtfDiagnostics> {
        Ok(self.otf(defocus_nm, wavelength_nm)?.diagnostics)
    }

    /// The simulation grid.
    pub fn grid(&self) -> &GridConfig {
        &self.grid
    }

    /// Centre wavelength (nm).
    pub fn wavelength_nm(&self) -> f64 {
        self.wavelength_nm
    }

    /// Normalized spectral samples `(λ, w)`, as used by
    /// [`Self::compute_multiwavelength`].
    pub fn spectral_samples(&self) -> &[(f64, f64)] {
        &self.spectral
    }

    /// `2·f_c` (1/nm), `f_c = optics.cutoff_frequency(λ)` at the centre
    /// wavelength or spectral sample where it is largest (`2·NA/λ` at the
    /// shortest, for a projection lens): the OTF's support, outside which
    /// every image this imager computes has no Fourier terms. For
    /// [`crate::metrics::image_extremes`].
    pub fn intensity_cutoff_per_nm(&self) -> f64 {
        self.spectral
            .iter()
            .map(|&(w, _)| w)
            .chain(std::iter::once(self.wavelength_nm))
            .map(|w| 2.0 * self.optics.cutoff_frequency(w))
            .fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gauss–Legendre of order n integrates polynomials of degree 2n − 1
    /// exactly: ∫ x^k dx over [−1, 1] = 2/(k + 1) for even k, 0 for odd.
    #[test]
    fn gauss_legendre_is_exact_to_degree_2n_minus_1() {
        for n in [1usize, 2, 5, 16, 32, 64, 128, 256] {
            let gl = GaussLegendre::new(n);
            let weight_sum: f64 = gl.w.iter().sum();
            assert!(
                (weight_sum - 2.0).abs() < 1e-13,
                "n {n}: weights sum {weight_sum}"
            );
            for k in 0..(2 * n).min(40) {
                let got: f64 =
                    gl.x.iter()
                        .zip(&gl.w)
                        .map(|(x, w)| w * x.powi(k as i32))
                        .sum();
                let want = if k % 2 == 0 {
                    2.0 / (k as f64 + 1.0)
                } else {
                    0.0
                };
                assert!((got - want).abs() < 1e-13, "n {n}, x^{k}: {got} vs {want}");
            }
        }
    }

    /// The lens integral of P = 1 is the lens area,
    /// 2·acos(d/2) − d·√(1 − d²/4), for every shift and direction.
    #[test]
    fn overlap_of_a_clear_pupil_is_the_lens_area() {
        let clear = |x: f64, y: f64| {
            if x * x + y * y <= 1.0 {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            }
        };
        let gl = GaussLegendre::new(32);
        for d in [0.0, 0.3, 0.74, 1.0, 1.5, 1.99] {
            for angle in [0.0f64, 0.4, 1.3, 2.9] {
                let got = overlap(&clear, d * angle.cos(), d * angle.sin(), &gl);
                let want = 2.0 * (0.5 * d).acos() - d * (1.0 - 0.25 * d * d).sqrt();
                assert!(
                    (got.re - want).abs() < 1e-13 && got.im == 0.0,
                    "d {d}: {got} vs {want}"
                );
            }
        }
    }

    /// Masks the imager takes and refuses.
    #[test]
    fn intensity_binary_masks() {
        use crate::mask::MaskType;
        let rect = MaskFeature::Rect {
            x: 0.0,
            y: 0.0,
            w: 100.0,
            h: 100.0,
        };
        let gray = |t: f64| MaskFeature::GrayRect {
            x: 0.0,
            y: 0.0,
            w: 100.0,
            h: 100.0,
            transmittance: t,
        };
        let mask = |mask_type: MaskType, features: Vec<MaskFeature>, dark_field: bool| Mask {
            mask_type,
            features,
            dark_field,
        };
        assert!(intensity_binary(&mask(
            MaskType::Binary,
            vec![rect.clone()],
            true
        )));
        assert!(intensity_binary(&mask(
            MaskType::Binary,
            vec![rect.clone()],
            false
        )));
        assert!(intensity_binary(&mask(
            MaskType::Binary,
            vec![gray(1.0), gray(0.0)],
            true
        )));
        assert!(!intensity_binary(&mask(
            MaskType::Binary,
            vec![gray(0.5)],
            true
        )));
        let att = MaskType::AttenuatedPSM {
            transmission: 0.06,
            phase_deg: 180.0,
        };
        assert!(!intensity_binary(&mask(
            att.clone(),
            vec![rect.clone()],
            false
        )));
        assert!(!intensity_binary(&mask(att, vec![rect], true)));
    }
}

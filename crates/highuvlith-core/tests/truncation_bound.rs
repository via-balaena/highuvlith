//! The truncation bound a dense solver's kernel set reports
//! (`KernelDiagnostics::truncation_error_bound`, proof in
//! `docs/pipeline.md`, "Truncation bound"): no pixel of an image from a
//! truncated kernel set differs from the image with every kernel kept by
//! more than the largest eigenvalue left out, for any mask whose
//! transmission is at most 1 in magnitude.
//!
//! The setting is the DMD stepper (`ProjectionOptics::dmd_stepper`: NA 0.25,
//! no flare), 400 nm, disk fills σ 0.5, 1 and 1.9, mirrors 540 nm on the
//! wafer, 33.75 nm pixels (16 to a mirror).

use highuvlith_core::aerial::{
    AerialImageEngine, DecompositionMethod, DefocusModel, ImageNormalization, ImagingModel,
    ImagingSettings,
};
use highuvlith_core::mask::{Mask, MaskFeature, MaskType};
use highuvlith_core::math::fft2d::Fft2D;
use highuvlith_core::optics::vector::VectorSettings;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::LithographySource;
use highuvlith_core::types::{Complex64, GridConfig};
use ndarray::Array2;

const WL: f64 = 400.0;
const MIRROR: f64 = 540.0;
const PX: f64 = 33.75;

/// A uniform disk fill of radius `sigma`, at one wavelength.
struct Disk(f64);

impl LithographySource for Disk {
    fn wavelength_nm(&self) -> f64 {
        WL
    }
    fn bandwidth_pm(&self) -> f64 {
        0.0
    }
    fn intensity_at(&self, x: f64, y: f64) -> f64 {
        if x.hypot(y) <= self.0 {
            1.0
        } else {
            0.0
        }
    }
    fn spectral_weights(&self) -> Vec<(f64, f64)> {
        vec![(WL, 1.0)]
    }
}

fn grid(n: usize) -> GridConfig {
    GridConfig {
        size: n,
        pixel_nm: PX,
    }
}

/// Every kernel, no accuracy request.
fn all_kernels() -> ImagingSettings {
    ImagingSettings {
        max_kernels: 100_000,
        max_truncation_error: None,
        kernel_energy_fraction: 1.0,
        ..ImagingSettings::default()
    }
}

/// At most `k` kernels.
fn count(k: usize) -> ImagingSettings {
    ImagingSettings {
        max_kernels: k,
        max_truncation_error: None,
        ..all_kernels()
    }
}

fn engine(
    sigma: f64,
    optics: &ProjectionOptics,
    n: usize,
    settings: ImagingSettings,
) -> AerialImageEngine {
    AerialImageEngine::with_settings(&Disk(sigma), optics, grid(n), settings).unwrap()
}

/// Mirrors switched on at random (a seeded LCG), each a clear 540 nm square
/// on a dark field.
fn random_mirrors(n: usize, seed: u64) -> Mask {
    let l = n as f64 * PX;
    let m = (l / MIRROR).round() as usize;
    let mut s = seed;
    let mut features = Vec::new();
    for i in 0..m {
        for j in 0..m {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if (s >> 33) & 1 == 1 {
                features.push(MaskFeature::Rect {
                    x: -l / 2.0 + (j as f64 + 0.5) * MIRROR,
                    y: -l / 2.0 + (i as f64 + 0.5) * MIRROR,
                    w: MIRROR,
                    h: MIRROR,
                });
            }
        }
    }
    Mask {
        mask_type: MaskType::Binary,
        dark_field: true,
        features,
    }
}

/// Lines one mirror wide, one mirror apart, across the field, of a given
/// mask type.
fn lines(n: usize, mask_type: MaskType) -> Mask {
    let l = n as f64 * PX;
    let m = (l / (2.0 * MIRROR)).round() as usize;
    Mask {
        mask_type,
        dark_field: true,
        features: (0..m)
            .map(|j| MaskFeature::Rect {
                x: -l / 2.0 + (2 * j) as f64 * MIRROR + MIRROR / 2.0,
                y: 0.0,
                w: MIRROR,
                h: l,
            })
            .collect(),
    }
}

fn masks(n: usize) -> Vec<(String, Mask)> {
    let mut out: Vec<(String, Mask)> = (1..=3)
        .map(|seed| (format!("random mirrors {seed}"), random_mirrors(n, seed)))
        .collect();
    out.push(("binary lines".into(), lines(n, MaskType::Binary)));
    out.push((
        "6 % attenuated lines".into(),
        lines(
            n,
            MaskType::AttenuatedPSM {
                transmission: 0.06,
                phase_deg: 180.0,
            },
        ),
    ));
    out
}

/// `Σ_f |M(f)|² / N⁴` over the grid: the squared norm the proof bounds by 1
/// for a transmission of magnitude at most 1.
fn spectrum_norm_sq(spectrum: &Array2<Complex64>) -> f64 {
    let n4 = (spectrum.len() as f64).powi(2);
    spectrum.iter().map(|v| v.norm_sqr()).sum::<f64>() / n4
}

fn max_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The bound holds: on random mirror patterns and on binary and 6 %
/// attenuated lines, truncated at 8, 24 and 48 kernels, in focus and 1.6 µm
/// out, every pixel is within the reported bound of the every-kernel image.
#[test]
fn the_bound_holds_for_any_mask_at_the_stepper() {
    let optics = ProjectionOptics::dmd_stepper();
    let fft = Fft2D::new();
    let n = 128;
    let mut checked = 0;
    let mut loosest: f64 = 0.0;
    let mut tightest = f64::INFINITY;
    for sigma in [0.5, 1.0, 1.9] {
        let all = engine(sigma, &optics, n, all_kernels());
        for k in [8, 24, 48] {
            let cut = engine(sigma, &optics, n, count(k));
            for z in [0.0, 1600.0] {
                let d = cut.kernel_diagnostics(z, WL).unwrap();
                assert_ne!(d.method, DecompositionMethod::Randomized);
                let bound = d.truncation_error_bound.expect("a dense set has a bound");
                for (name, mask) in masks(n) {
                    let spectrum = mask.spectrum(&grid(n), &fft);
                    let norm = spectrum_norm_sq(&spectrum);
                    assert!(norm <= 1.0 + 1e-12, "{name}: |m|² = {norm} > 1");
                    let err = max_diff(&cut.compute(&mask, z).data, &all.compute(&mask, z).data);
                    assert!(
                        err <= bound * (1.0 + 1e-9) + 1e-12,
                        "σ {sigma}, {k} kernels, z {z}, {name}: error {err:e} > bound {bound:e}"
                    );
                    if err > 0.0 {
                        loosest = loosest.max(bound / err);
                        tightest = tightest.min(bound / err);
                    }
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 3 * 3 * 2 * 5);
    eprintln!("{checked} images within the bound; bound / error {tightest:.6} .. {loosest:.6}");
    // docs/pipeline.md quotes this range ("2.4 to 175 times").
    assert!((tightest - 2.37).abs() < 0.005, "tightest {tightest}");
    assert!((loosest - 174.9).abs() < 0.05, "loosest {loosest}");
}

/// Among spectra of unit norm, the class the proof covers, the bound cannot
/// be lowered: a spectrum equal to the first eigenvector left out (scaled
/// so `Σ_f |M|²/N⁴ = 1`) puts exactly the bound into the pixel at the
/// origin, which the truncated set images dark. That spectrum's
/// transmission is above 1 in magnitude somewhere, in every case here, so
/// it is not a mask of |t| ≤ 1, and how close such a mask comes to the
/// bound is unknown. On both dense solvers: the TCC's own (disk fills, more
/// source points than mask frequencies) and the Gram matrix's (a 3 × 3
/// sampling of a σ 0.5 disk, which keeps 5 points, fewer than the 9
/// frequencies); the random mirror patterns stay within the bound on the
/// second as they do on the first.
#[test]
fn the_bound_is_attained_by_the_first_eigenvector_left_out() {
    let optics = ProjectionOptics::dmd_stepper();
    let n = 64;
    let n2 = (n * n) as f64;
    let sampled = |points: Option<usize>, s: ImagingSettings| ImagingSettings {
        source_points_per_axis: points,
        ..s
    };
    let mut methods = Vec::new();
    for (sigma, points, counts) in [
        (0.5, None, &[4, 8, 12][..]),
        (1.0, None, &[4, 8, 12]),
        (1.9, None, &[4, 8, 12]),
        (0.5, Some(3), &[2, 4]),
    ] {
        let all = engine(sigma, &optics, n, sampled(points, all_kernels()));
        for z in [0.0, 1600.0] {
            let every = all.kernels(z);
            for &k in counts {
                let cut = engine(sigma, &optics, n, sampled(points, count(k)));
                let d = cut.kernel_diagnostics(z, WL).unwrap();
                methods.push(d.method);
                let kept = d.num_kernels;
                assert!(kept < every.kernels.len());
                let u = &every.kernels[kept];
                let spectrum = u.mapv(|v| v.conj() * n2);
                assert!((spectrum_norm_sq(&spectrum) - 1.0).abs() < 1e-12);
                let mut t = spectrum.clone();
                Fft2D::new().inverse(&mut t);
                let peak = t.iter().map(|v| v.norm()).fold(0.0, f64::max);
                assert!(
                    peak > 1.0,
                    "σ {sigma}, z {z}, {kept} kernels: largest |t| {peak}"
                );
                let full = all.compute_from_spectrum(&spectrum, z).data[[0, 0]];
                let truncated = cut.compute_from_spectrum(&spectrum, z).data[[0, 0]];
                let bound = d.truncation_error_bound.unwrap();
                assert!(
                    truncated.abs() < 1e-12 * every.eigenvalues[0],
                    "σ {sigma}, z {z}, {kept} kernels: truncated image {truncated:e}"
                );
                assert!(
                    (full - truncated - bound).abs() <= 1e-9 * bound,
                    "σ {sigma}, z {z}, {kept} kernels: error {:e} vs bound {bound:e}",
                    full - truncated
                );
                assert_eq!(bound, every.eigenvalues[kept]);
                for (name, mask) in masks(n) {
                    let err = max_diff(&cut.compute(&mask, z).data, &all.compute(&mask, z).data);
                    assert!(
                        err <= bound * (1.0 + 1e-9) + 1e-12,
                        "σ {sigma}, z {z}, {kept} kernels, {name}: {err:e} > {bound:e}"
                    );
                }
            }
        }
    }
    assert!(methods.contains(&DecompositionMethod::DenseTcc));
    assert!(methods.contains(&DecompositionMethod::DenseGram));
}

/// With every kernel kept, the only eigenvalues left out are those counted
/// as zero (below 1e-12 of the largest). A σ 0.1 disk on 64 pixels reaches
/// 9 frequencies and has fewer kernels than that, so eigenvalues counted as
/// zero are left out there.
#[test]
fn every_kernel_kept_leaves_a_bound_of_rounding() {
    let optics = ProjectionOptics::dmd_stepper();
    let small = engine(0.1, &optics, 64, all_kernels());
    let d = small.kernel_diagnostics(0.0, WL).unwrap();
    assert_eq!(d.num_frequencies, 9);
    assert!(
        d.num_kernels < d.num_frequencies,
        "{} kernels",
        d.num_kernels
    );
    for (n, sigma) in [(64, 0.1), (64, 0.5), (128, 1.0), (128, 1.9)] {
        let e = engine(sigma, &optics, n, all_kernels());
        let d = e.kernel_diagnostics(0.0, WL).unwrap();
        let largest = e.kernels(0.0).eigenvalues[0];
        let bound = d.truncation_error_bound.unwrap();
        assert!(
            (0.0..=1e-12 * largest).contains(&bound),
            "n {n}, σ {sigma}: bound {bound:e} with every kernel kept (largest {largest:e})"
        );
    }
}

/// The bound is in the image's units: relative images divide it by the
/// clear field, absolute ones do not, and it holds in both.
#[test]
fn the_bound_is_in_the_image_units() {
    let optics = ProjectionOptics::dmd_stepper();
    let n = 128;
    let mask = random_mirrors(n, 1);
    let absolute = |s: ImagingSettings| ImagingSettings {
        normalization: ImageNormalization::Absolute,
        ..s
    };
    let rel = engine(1.0, &optics, n, count(24));
    let abs = engine(1.0, &optics, n, absolute(count(24)));
    let abs_all = engine(1.0, &optics, n, absolute(all_kernels()));
    let d_rel = rel.kernel_diagnostics(0.0, WL).unwrap();
    let d_abs = abs.kernel_diagnostics(0.0, WL).unwrap();
    assert!(d_rel.normalized && !d_abs.normalized);
    let (b_rel, b_abs) = (
        d_rel.truncation_error_bound.unwrap(),
        d_abs.truncation_error_bound.unwrap(),
    );
    let clear = abs.clear_field_intensity(0.0);
    assert!((b_abs - b_rel * clear).abs() <= 1e-12 * b_abs);
    let err = max_diff(
        &abs.compute(&mask, 0.0).data,
        &abs_all.compute(&mask, 0.0).data,
    );
    assert!(err <= b_abs * (1.0 + 1e-9));
}

/// Flare averages the image and scales it by 1 − φ, so for φ in [0, 1] it
/// widens neither the bound nor the difference itself: with 5 % flare
/// (σ 1.9, 24 kernels) the bound is the one without flare, and each mask's
/// largest difference from the every-kernel image is at most its largest
/// difference without flare.
#[test]
fn flare_does_not_widen_the_bound() {
    let plain = ProjectionOptics::dmd_stepper();
    let mut optics = plain.clone();
    optics.flare_fraction = 0.05;
    let n = 128;
    let cut = engine(1.9, &optics, n, count(24));
    let all = engine(1.9, &optics, n, all_kernels());
    let cut_plain = engine(1.9, &plain, n, count(24));
    let all_plain = engine(1.9, &plain, n, all_kernels());
    let bound_of = |e: &AerialImageEngine| {
        e.kernel_diagnostics(0.0, WL)
            .unwrap()
            .truncation_error_bound
            .unwrap()
    };
    let bound = bound_of(&cut);
    assert_eq!(bound, bound_of(&cut_plain));
    for (name, mask) in masks(n) {
        let err = max_diff(&cut.compute(&mask, 0.0).data, &all.compute(&mask, 0.0).data);
        let err_plain = max_diff(
            &cut_plain.compute(&mask, 0.0).data,
            &all_plain.compute(&mask, 0.0).data,
        );
        assert!(err <= bound * (1.0 + 1e-9), "{name}: {err:e} > {bound:e}");
        assert!(
            err <= err_plain * (1.0 + 1e-9) + 1e-15,
            "{name}: {err:e} with flare > {err_plain:e} without"
        );
    }
}

/// `DefocusModel::KernelPhase` builds every focus plane from the in-focus
/// set by a phase of unit magnitude, so its sets carry the in-focus bound,
/// and images from them stay within it of the every-kernel image of the
/// same model.
#[test]
fn kernel_phase_sets_carry_the_in_focus_bound() {
    let optics = ProjectionOptics::dmd_stepper();
    let n = 128;
    let phase = |s: ImagingSettings| ImagingSettings {
        defocus_model: DefocusModel::KernelPhase,
        ..s
    };
    let cut = engine(1.0, &optics, n, phase(count(24)));
    let all = engine(1.0, &optics, n, phase(all_kernels()));
    let b0 = cut
        .kernel_diagnostics(0.0, WL)
        .unwrap()
        .truncation_error_bound;
    let b1 = cut
        .kernel_diagnostics(1600.0, WL)
        .unwrap()
        .truncation_error_bound;
    assert!(b0.is_some());
    assert_eq!(b0, b1);
    let mask = random_mirrors(n, 2);
    let err = max_diff(
        &cut.compute(&mask, 1600.0).data,
        &all.compute(&mask, 1600.0).data,
    );
    assert!(err <= b1.unwrap() * (1.0 + 1e-9));
}

/// Vector imaging sums the same quadratic form over field columns, so the
/// bound holds there too (unpolarized, σ 1, 64 px, 12 kernels).
#[test]
fn the_bound_holds_in_vector_imaging() {
    let optics = ProjectionOptics::dmd_stepper();
    let n = 64;
    let vector = |s: ImagingSettings| ImagingSettings {
        imaging_model: ImagingModel::Vector(VectorSettings::default()),
        ..s
    };
    let cut = engine(1.0, &optics, n, vector(count(12)));
    let all = engine(1.0, &optics, n, vector(all_kernels()));
    let d = cut.kernel_diagnostics(0.0, WL).unwrap();
    let bound = d.truncation_error_bound.unwrap();
    assert!(bound > 0.0);
    for (name, mask) in masks(n) {
        let err = max_diff(&cut.compute(&mask, 0.0).data, &all.compute(&mask, 0.0).data);
        assert!(
            err <= bound * (1.0 + 1e-9) + 1e-12,
            "{name}: {err:e} > {bound:e}"
        );
    }
}

//! Which eigensolver makes a kernel set, and what that does to its kernels.
//!
//! Every set a dense Hermitian eigensolver takes (the TCC over the mask
//! frequencies the source reaches, or the Gram matrix of the columns, at
//! most 1536 across) goes to one, whose eigenpairs are exact to rounding,
//! whether the set is asked for by an accuracy target or by a fixed count.
//! Past the limit a fixed count goes to randomized subspace iteration
//! (three power iterations), whose kernels are approximations; anything
//! else is refused there (`tests/accuracy_target.rs`).
//!
//! The case is the one the fork's imaging-path audit of 2026-12-06 found
//! the randomized solver's kernels breaking mirror symmetry in (finding
//! A3): the DMD stepper (`ProjectionOptics::dmd_stepper`: NA 0.25, no
//! flare), 400 nm, a uniform disk, four rectangles of whole mirrors on a
//! dark field and their mirror image, 48 kernels, 135 nm pixels. Source and
//! pupil are both symmetric under x → −x, so the image of the mirrored mask
//! is the mirrored image; any difference comes from the kernels. The fields
//! are kept small, to keep the builds affordable in the test profile.

use highuvlith_core::aerial::{AerialImageEngine, DecompositionMethod, ImagingSettings};
use highuvlith_core::mask::{Mask, MaskFeature, MaskType};
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::LithographySource;
use highuvlith_core::types::GridConfig;

const WL: f64 = 400.0;
const PX: f64 = 135.0;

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

/// Four rectangles of whole 540 nm mirrors on a dark field, none of them
/// symmetric about x = 0; `mirror` reflects them through x = 0.
fn rectangles(mirror: bool) -> Mask {
    let s = if mirror { -1.0 } else { 1.0 };
    let r = |x: f64, y: f64, w: f64, h: f64| MaskFeature::Rect { x: s * x, y, w, h };
    Mask {
        mask_type: MaskType::Binary,
        dark_field: true,
        features: vec![
            r(-1350.0, 270.0, 540.0, 2700.0),
            r(-270.0, -540.0, 1620.0, 540.0),
            r(810.0, 810.0, 540.0, 540.0),
            r(1620.0, -1080.0, 1080.0, 1080.0),
        ],
    }
}

/// 48 kernels of a disk of `sigma` on an `n`-pixel field.
fn forty_eight(sigma: f64, n: usize) -> AerialImageEngine {
    let settings = ImagingSettings {
        max_kernels: 48,
        max_truncation_error: None,
        ..ImagingSettings::default()
    };
    AerialImageEngine::with_settings(
        &Disk(sigma),
        &ProjectionOptics::dmd_stepper(),
        GridConfig {
            size: n,
            pixel_nm: PX,
        },
        settings,
    )
    .unwrap()
}

/// The largest difference between the image of the mirrored rectangles and
/// the mirrored image of the rectangles, relative to the image's peak.
/// Pixel j's centre mirrors to pixel n − 1 − j's.
fn mirror_asymmetry(engine: &AerialImageEngine) -> f64 {
    let a = engine.compute(&rectangles(false), 0.0).data;
    let b = engine.compute(&rectangles(true), 0.0).data;
    let n = a.ncols();
    let peak = a.iter().cloned().fold(0.0, f64::max);
    let mut worst: f64 = 0.0;
    for i in 0..a.nrows() {
        for j in 0..n {
            worst = worst.max((a[[i, j]] - b[[i, n - 1 - j]]).abs());
        }
    }
    worst / peak
}

/// σ 1.9 on a 6.48 µm field (437 mask frequencies, 7680 source points): a
/// count of 48 is made by the dense solver, with a truncation bound, and
/// images the mirrored rectangles to the mirrored image, to rounding.
/// Before 2026-12-08 a count went to the randomized solver here, and the
/// two images differed by 2.05e-3 of the peak.
/// Where both dense problems fit, the solver of the smaller one makes the
/// set, as the rule chose before 2026-12-08 counted the frequencies the
/// source reaches: the TCC when the support's disk holds no more mask
/// frequencies than there are columns, else the Gram matrix. A σ 0.5 disk
/// on a 2.16 µm field, a count of 8: with the default sampling (13
/// frequencies, 656 source points) the TCC's; sampled 3 × 3, which keeps 5
/// points, the Gram matrix's (9 frequencies).
#[test]
fn where_both_fit_the_smaller_problem_is_solved() {
    let made = |points: Option<usize>| {
        let settings = ImagingSettings {
            max_kernels: 8,
            max_truncation_error: None,
            source_points_per_axis: points,
            ..ImagingSettings::default()
        };
        let grid = GridConfig {
            size: 16,
            pixel_nm: PX,
        };
        let engine = AerialImageEngine::with_settings(
            &Disk(0.5),
            &ProjectionOptics::dmd_stepper(),
            grid,
            settings,
        )
        .unwrap();
        let d = engine.kernel_diagnostics(0.0, WL).unwrap();
        (d.method, d.num_frequencies, d.num_columns)
    };
    assert_eq!(made(None), (DecompositionMethod::DenseTcc, 13, 656));
    assert_eq!(made(Some(3)), (DecompositionMethod::DenseGram, 9, 5));
}

#[test]
fn a_count_within_the_dense_limit_images_a_mirrored_mask_to_the_mirrored_image() {
    let engine = forty_eight(1.9, 48);
    let d = engine.kernel_diagnostics(0.0, WL).unwrap();
    assert_eq!(
        (d.method, d.num_frequencies, d.num_columns, d.num_kernels),
        (DecompositionMethod::DenseTcc, 437, 7680, 48)
    );
    assert!(d.truncation_error_bound.is_some());
    let asymmetry = mirror_asymmetry(&engine);
    println!("6.48 µm field, 48 kernels: mirror asymmetry {asymmetry:.2e} of the peak");
    assert!(asymmetry < 1e-12, "{asymmetry:e}");
}

/// σ 1 on a 19.44 µm field (1861 mask frequencies, 2248 source points,
/// both past 1536): a count of 48 is made by the randomized solver, whose
/// eigenvalues are approximations, so it reports no truncation bound, and
/// the images of the mirrored rectangles differ by 1.1e-4 of the peak, the
/// figure `docs/pipeline.md` quotes.
#[test]
fn past_the_dense_limit_a_count_is_approximate() {
    let engine = forty_eight(1.0, 144);
    let d = engine.kernel_diagnostics(0.0, WL).unwrap();
    assert_eq!(
        (d.method, d.num_frequencies, d.num_columns, d.num_kernels),
        (DecompositionMethod::Randomized, 1861, 2248, 48)
    );
    assert_eq!(d.truncation_error_bound, None);
    let asymmetry = mirror_asymmetry(&engine);
    println!("19.44 µm field, 48 kernels: mirror asymmetry {asymmetry:.2e} of the peak");
    assert!((1.05e-4..1.25e-4).contains(&asymmetry), "{asymmetry:e}");
}

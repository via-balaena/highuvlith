//! The default kernel set stops at a stated error
//! (`ImagingSettings::max_truncation_error`, default 1e-3): it keeps the
//! fewest leading kernels whose truncation bound — a bound on how far any
//! pixel can differ from the image with every kernel kept — is at most the
//! target. A fixed count is still available, but not together with an
//! accuracy request, and past the dense solver's limit only a count is
//! made.
//!
//! The setting is the DMD stepper (`ProjectionOptics::dmd_stepper`: NA 0.25,
//! no flare), 400 nm, disk fills σ 0.5, 1 and 1.9, 540 nm mirrors on the
//! wafer, 33.75 nm pixels.

use highuvlith_core::aerial::{
    AerialImageEngine, DecompositionMethod, ImageNormalization, ImagingSettings,
    DEFAULT_MAX_TRUNCATION_ERROR,
};
use highuvlith_core::error::LithographyError;
use highuvlith_core::mask::{Mask, MaskFeature, MaskType};
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::LithographySource;
use highuvlith_core::types::GridConfig;
use ndarray::Array2;

const WL: f64 = 400.0;
const MIRROR: f64 = 540.0;
const PX: f64 = 33.75;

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

/// Two poles of radius `r` at ±`c` on the x axis (σ units).
struct Dipole(f64, f64);

impl LithographySource for Dipole {
    fn wavelength_nm(&self) -> f64 {
        WL
    }
    fn bandwidth_pm(&self) -> f64 {
        0.0
    }
    fn intensity_at(&self, x: f64, y: f64) -> f64 {
        let (c, r) = (self.0, self.1);
        if (x - c).hypot(y) <= r || (x + c).hypot(y) <= r {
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

fn every_kernel() -> ImagingSettings {
    ImagingSettings {
        max_truncation_error: None,
        ..ImagingSettings::default()
    }
}

fn build(
    sigma: f64,
    n: usize,
    settings: ImagingSettings,
) -> Result<AerialImageEngine, LithographyError> {
    AerialImageEngine::with_settings(
        &Disk(sigma),
        &ProjectionOptics::dmd_stepper(),
        grid(n),
        settings,
    )
}

/// Mirrors switched on at random (a seeded LCG), clear squares on a dark
/// field `l` nm wide (`n` pixels of `_pixel` nm).
fn random_mirrors_on(_n: usize, _pixel: f64, l: f64, seed: u64) -> Mask {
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

fn max_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The fewest leading kernels whose first one left out is at most `t`,
/// never splitting a pair of equal eigenvalues (relative 1e-6), from the
/// every-kernel set's eigenvalues.
fn fewest_for(eigenvalues: &[f64], t: f64) -> usize {
    let mut k = eigenvalues.iter().take_while(|&&v| v > t).count();
    let same = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.abs().max(b.abs());
    while k > 0 && k < eigenvalues.len() && same(eigenvalues[k - 1], eigenvalues[k]) {
        k += 1;
    }
    k.max(1)
}

/// The default meets its target, with the fewest kernels that do: at σ
/// 0.5, 1 and 1.9 on 2.16 and 4.32 µm fields of 33.75 nm pixels, in focus
/// and 1.6 µm out, and on the audit's 8.64 µm field (64 pixels of 135 nm,
/// where the σ 1.9 fill reaches 769 mask frequencies) in focus, the
/// reported bound is at most 1e-3, the kernel count is the fewest the
/// every-kernel eigenvalues allow, and random mirror patterns image within
/// the bound of the every-kernel image.
#[test]
fn the_default_meets_its_target_with_the_fewest_kernels() {
    let t = DEFAULT_MAX_TRUNCATION_ERROR;
    assert_eq!(t, 1e-3);
    assert_eq!(ImagingSettings::default().max_truncation_error, Some(t));
    assert_eq!(ImagingSettings::default().max_kernels, usize::MAX);
    let fine = |n: usize| grid(n);
    let coarse = GridConfig {
        size: 64,
        pixel_nm: 135.0,
    };
    let cases = [
        (fine(64), 0.5, &[0.0, 1600.0][..]),
        (fine(64), 1.9, &[0.0, 1600.0]),
        (fine(128), 1.0, &[0.0, 1600.0]),
        (fine(128), 1.9, &[0.0, 1600.0]),
        (coarse, 1.9, &[0.0]),
    ];
    let mut truncated = 0;
    for (g, sigma, focus) in cases {
        let n = g.size;
        let make = |s: ImagingSettings| {
            AerialImageEngine::with_settings(
                &Disk(sigma),
                &ProjectionOptics::dmd_stepper(),
                g.clone(),
                s,
            )
            .unwrap()
        };
        let default = make(ImagingSettings::default());
        let all = make(every_kernel());
        let field = g.field_size_nm() / 1000.0;
        for &z in focus {
            let d = default.kernel_diagnostics(z, WL).unwrap();
            let bound = d.truncation_error_bound.expect("a dense solver made it");
            assert!(bound <= t, "{field} µm, σ {sigma}, z {z}: bound {bound:e}");
            if g.pixel_nm == 135.0 {
                assert_eq!(d.num_frequencies, 769);
            }
            let every = all.kernels(z);
            assert_eq!(
                d.num_kernels,
                fewest_for(&every.eigenvalues, t),
                "{field} µm, σ {sigma}, z {z}: not the fewest kernels"
            );
            if d.num_kernels < every.eigenvalues.len() {
                truncated += 1;
            }
            let l = g.field_size_nm();
            let mask = random_mirrors_on(n, g.pixel_nm, l, 3);
            let err = max_diff(&default.compute(&mask, z).data, &all.compute(&mask, z).data);
            assert!(
                err <= bound * (1.0 + 1e-9) + 1e-12,
                "{field} µm, σ {sigma}, z {z}: {err:e}"
            );
            eprintln!(
                "{field} µm, σ {sigma}, z {z}: {} of {} kernels, bound {bound:.2e}, error {err:.2e}",
                d.num_kernels,
                every.eigenvalues.len()
            );
        }
    }
    // The target cut some sets short of every kernel, so the count check
    // above is not only "every kernel".
    assert!(truncated >= 2, "{truncated}");
}

/// The target is in the image's units. At σ 1.9 on a 4.32 µm field the
/// absolute clear field is within 0.01 of 1/σ² (asserted), so a target
/// read in absolute units keeps fewer kernels than the same number read
/// relative to the clear field; each count is the fewest its own units
/// allow. The target is the every-kernel set's eigenvalue a quarter of the
/// way down, so it does not fall in a gap of the spectrum (2e-4 did: both
/// units kept 185 kernels).
#[test]
fn the_target_is_in_the_image_units() {
    let with = |normalization: ImageNormalization, target: Option<f64>| {
        build(
            1.9,
            128,
            ImagingSettings {
                normalization,
                max_truncation_error: target,
                ..ImagingSettings::default()
            },
        )
        .unwrap()
    };
    let all_abs = with(ImageNormalization::Absolute, None);
    let eig_abs = all_abs.kernels(0.0).eigenvalues.clone();
    let t = eig_abs[eig_abs.len() / 4];
    let clear = all_abs.clear_field_intensity(0.0);
    assert!(
        (clear - 1.0 / (1.9 * 1.9)).abs() < 0.01,
        "clear field {clear}"
    );
    let abs = with(ImageNormalization::Absolute, Some(t));
    let rel = with(ImageNormalization::ClearField, Some(t));
    let (d_abs, d_rel) = (
        abs.kernel_diagnostics(0.0, WL).unwrap(),
        rel.kernel_diagnostics(0.0, WL).unwrap(),
    );
    assert!(!d_abs.normalized && d_rel.normalized);
    assert_eq!(d_abs.num_kernels, fewest_for(&eig_abs, t));
    assert_eq!(d_rel.num_kernels, fewest_for(&eig_abs, t * clear));
    assert!(d_abs.truncation_error_bound.unwrap() <= t);
    assert!(d_rel.truncation_error_bound.unwrap() <= t);
    assert!(
        d_abs.num_kernels < d_rel.num_kernels,
        "{} vs {}",
        d_abs.num_kernels,
        d_rel.num_kernels
    );
}

/// A fixed count given with an accuracy request is refused (it could stop
/// the set short of the request at a focus plane built after construction,
/// where no error can be returned); either alone is accepted, and a trace
/// fraction asked without a count is met (the audit's A7 case: σ 0.5, 1 and
/// 1.9 on an 8.64 µm field of 135 nm pixels, 0.99 of the trace).
#[test]
fn a_count_and_an_accuracy_request_are_not_given_together() {
    let refused = |s: ImagingSettings| match build(1.0, 64, s) {
        Err(LithographyError::InvalidParameter { name, value, .. }) => (name, value),
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    };
    assert_eq!(
        refused(ImagingSettings {
            max_kernels: 48,
            ..ImagingSettings::default()
        }),
        ("max_kernels", 48.0)
    );
    assert_eq!(
        refused(ImagingSettings {
            max_kernels: 48,
            kernel_energy_fraction: 0.99,
            max_truncation_error: None,
            ..ImagingSettings::default()
        }),
        ("max_kernels", 48.0)
    );
    // Either alone.
    assert!(build(
        1.0,
        64,
        ImagingSettings {
            max_kernels: 48,
            max_truncation_error: None,
            ..ImagingSettings::default()
        }
    )
    .is_ok());
    let coarse = GridConfig {
        size: 64,
        pixel_nm: 135.0,
    };
    for sigma in [0.5, 1.0, 1.9] {
        let e = AerialImageEngine::with_settings(
            &Disk(sigma),
            &ProjectionOptics::dmd_stepper(),
            coarse.clone(),
            ImagingSettings {
                kernel_energy_fraction: 0.99,
                max_truncation_error: None,
                ..ImagingSettings::default()
            },
        )
        .unwrap();
        let captured = e.captured_energy_fraction();
        assert!(captured >= 0.99, "σ {sigma}: captured {captured}");
    }
}

/// `AerialImageEngine::new` is a fixed count with no target, and reports
/// the count's bound.
#[test]
fn new_keeps_a_fixed_count() {
    let e = AerialImageEngine::new(&Disk(1.9), &ProjectionOptics::dmd_stepper(), grid(128), 16)
        .unwrap();
    assert_eq!(e.settings().max_kernels, 16);
    assert_eq!(e.settings().max_truncation_error, None);
    let d = e.kernel_diagnostics(0.0, WL).unwrap();
    assert!(d.num_kernels <= 16);
    assert!(d.truncation_error_bound.unwrap() > DEFAULT_MAX_TRUNCATION_ERROR);
}

/// Past the dense limit only a fixed count is made. σ 1.9 on a 17.28 µm
/// field reaches 3069 mask frequencies over 7680 source points, both past
/// 1536, so the default target, a trace fraction alone and every kernel
/// with no count are each refused, naming the smaller dense problem and the
/// ways out; a fixed count there is made by the randomized solver with no
/// truncation bound, as the refusal says.
#[test]
fn past_the_dense_solver_only_a_count_is_made() {
    let fraction_alone = ImagingSettings {
        kernel_energy_fraction: 0.99,
        max_truncation_error: None,
        ..ImagingSettings::default()
    };
    for settings in [ImagingSettings::default(), fraction_alone, every_kernel()] {
        match build(1.9, 512, settings) {
            Err(LithographyError::AccuracyRequestTooLarge { dimension, max }) => {
                assert_eq!((dimension, max), (3069, 1536));
            }
            other => panic!(
                "expected AccuracyRequestTooLarge, got {:?}",
                other.map(|_| ())
            ),
        }
    }
    assert_eq!(
        LithographyError::AccuracyRequestTooLarge {
            dimension: 3069,
            max: 1536
        }
        .to_string(),
        "an accuracy request (max_truncation_error, kernel_energy_fraction below 1, or every \
         kernel with no max_kernels) needs a dense eigensolve of 3069 x 3069, past the dense \
         solver's limit of 1536. Use a smaller field (the mask frequencies grow with its area), \
         image a fill much wider than the pupil with IncoherentImager, or give a fixed kernel \
         count (max_truncation_error None and max_kernels n), which the randomized solver \
         makes here: approximate, with no truncation bound"
    );
    let e =
        AerialImageEngine::new(&Disk(1.9), &ProjectionOptics::dmd_stepper(), grid(512), 8).unwrap();
    assert_eq!(e.num_kernels(), 8);
    let d = e.kernel_diagnostics(0.0, WL).unwrap();
    assert_eq!(
        (d.method, d.truncation_error_bound),
        (DecompositionMethod::Randomized, None)
    );
    assert_eq!((d.num_frequencies, d.num_columns), (3085, 7680));
}

/// The limit is on the problem a dense solver solves, not on the mask
/// frequencies the support's disk holds. A dipole of poles of radius 0.4
/// at σ ±1.5, sampled 200 points across, on a 13.92 µm field (96 pixels of
/// 145 nm): the disk of radius (1 + σ_max)·NA/λ holds more than 1536
/// frequencies (counted here), over 2788 columns, but the poles steer only
/// 928 of them into the pupil, so the default is made by the dense TCC
/// solver over those 928 and meets its target.
#[test]
fn a_sparse_fill_is_sized_by_the_frequencies_it_reaches() {
    let (n, px) = (96, 145.0);
    let g = GridConfig {
        size: n,
        pixel_nm: px,
    };
    let e = AerialImageEngine::with_settings(
        &Dipole(1.5, 0.4),
        &ProjectionOptics::dmd_stepper(),
        g,
        ImagingSettings {
            source_points_per_axis: Some(200),
            ..ImagingSettings::default()
        },
    )
    .unwrap();
    let d = e.kernel_diagnostics(0.0, WL).unwrap();
    // The disk's frequencies, and those some source point steers into the
    // pupil (|f + s| < NA/λ), counted from the sampled points.
    let cutoff = 0.25 / WL;
    let df = 1.0 / (n as f64 * px);
    let points = e.source_points();
    let sigma_max = points.iter().map(|p| p.sx.hypot(p.sy)).fold(0.0, f64::max);
    let r2 = (cutoff * (1.0 + sigma_max) / df).powi(2) * (1.0 + 1e-12);
    let signed = |k: usize| {
        if k <= n / 2 {
            k as f64
        } else {
            k as f64 - n as f64
        }
    };
    let (mut in_disk, mut reached) = (0, 0);
    for i in 0..n {
        for j in 0..n {
            let (kx, ky) = (signed(j), signed(i));
            if kx * kx + ky * ky > r2 {
                continue;
            }
            in_disk += 1;
            let (fx, fy) = (kx * df / cutoff, ky * df / cutoff);
            if points
                .iter()
                .any(|p| (fx + p.sx).hypot(fy + p.sy) < 1.0 - 1e-9)
            {
                reached += 1;
            }
        }
    }
    assert!(in_disk > 1536, "{in_disk}");
    assert_eq!(
        (d.method, d.num_frequencies, d.num_columns),
        (DecompositionMethod::DenseTcc, reached, 2788)
    );
    assert_eq!(reached, 928);
    let bound = d.truncation_error_bound.expect("a dense solver made it");
    assert!(bound <= DEFAULT_MAX_TRUNCATION_ERROR, "{bound:e}");
}

/// The other side of the limit: a σ 1.9 disk sampled 21 points across (349
/// inside it) on a 12.96 µm field (96 pixels of 135 nm) has 1741 mask
/// frequencies, past 1536, and is made by the dense solver of the Gram
/// matrix of its 349 columns. A target there is met in the image's units,
/// relative to a clear field of 0.28 (asserted below 0.3), with the fewest
/// kernels; the target is the every-kernel set's eigenvalue a quarter of
/// the way down, so the set is cut short.
#[test]
fn the_gram_side_takes_a_problem_of_few_columns() {
    let g = GridConfig {
        size: 96,
        pixel_nm: 135.0,
    };
    let sampled = |s: ImagingSettings| ImagingSettings {
        source_points_per_axis: Some(21),
        ..s
    };
    let make = |s: ImagingSettings| {
        AerialImageEngine::with_settings(
            &Disk(1.9),
            &ProjectionOptics::dmd_stepper(),
            g.clone(),
            sampled(s),
        )
        .unwrap()
    };
    let all = make(every_kernel());
    let every = all.kernels(0.0).eigenvalues.clone();
    let t = every[every.len() / 4];
    let e = make(ImagingSettings {
        max_truncation_error: Some(t),
        ..ImagingSettings::default()
    });
    let d = e.kernel_diagnostics(0.0, WL).unwrap();
    assert_eq!(
        (d.method, d.num_frequencies, d.num_columns),
        (DecompositionMethod::DenseGram, 1741, 349)
    );
    assert!(d.normalized && e.clear_field_intensity(0.0) < 0.3);
    assert_eq!(d.num_kernels, fewest_for(&every, t));
    assert!(d.num_kernels < every.len());
    assert!(d.truncation_error_bound.unwrap() <= t);
}

/// The target must be positive and finite.
#[test]
fn the_target_must_be_positive_and_finite() {
    for t in [0.0, -1e-3, f64::NAN, f64::INFINITY] {
        match build(
            0.5,
            64,
            ImagingSettings {
                max_truncation_error: Some(t),
                ..ImagingSettings::default()
            },
        ) {
            Err(LithographyError::InvalidParameter { name, .. }) => {
                assert_eq!(name, "max_truncation_error")
            }
            other => panic!("{t}: expected a refusal, got {:?}", other.map(|_| ())),
        }
    }
}

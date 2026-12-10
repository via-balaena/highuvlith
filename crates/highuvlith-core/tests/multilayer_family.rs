//! `MultilayerFamily`: the three bilayer families by name, and the period search that starts from
//! each family's mean index decrement.
//!
//! The first two tests are the Python package's `test_la_b_mirror_near_boron_edge` and
//! `test_la_b4c_period_tuning` (tests/python/test_liga.py), which called
//! `tune_multilayer_period`. The second also refused an unknown family name (`"w_si"`), which
//! this enum cannot name. The CLI takes the family as text and refuses that name:
//! `test_multilayer_flag_errors` in crates/highuvlith-cli/src/commands/materials.rs.

use highuvlith_core::materials::multilayer::{
    bragg_period_nm, tune_period_nm, MultilayerFamily, MultilayerMirror,
};
use highuvlith_core::types::Polarization;

const TE: Polarization = Polarization::TE;
const FAMILIES: [MultilayerFamily; 3] = [
    MultilayerFamily::MoSi,
    MultilayerFamily::LaB4C,
    MultilayerFamily::LaB,
];

#[test]
fn la_b_tuned_to_6_65_nm_sits_just_longward_of_the_boron_edge() {
    // Ideal La/B tuned to 6.65 nm (just longward of the 188 eV boron K edge):
    // ~80 %, dark at 6.5 nm where boron absorbs.
    let d = MultilayerFamily::LaB
        .tune_period_nm(6.65, 200, 0.4, 0.0, TE)
        .unwrap();
    assert!((d - 3.329).abs() <= 0.003, "period {d}");
    let m = MultilayerMirror::la_b(200, d, 0.4).unwrap();
    let (lam, r) = m.peak(0.0, TE, 6.55, 6.75).unwrap();
    assert!((lam - 6.65).abs() <= 1e-3, "peak at {lam}");
    assert!(0.75 < r && r < 0.85, "peak reflectance {r}");
    assert!(m.reflectance(6.5, 0.0, TE).unwrap() < 0.05);
}

#[test]
fn la_b4c_tuned_to_6_7_nm() {
    let d = MultilayerFamily::LaB4C
        .tune_period_nm(6.7, 200, 0.4, 0.0, TE)
        .unwrap();
    assert!(3.33 < d && d < 3.42, "period {d}");
    let m = MultilayerMirror::la_b4c(200, d, 0.4).unwrap();
    let (lam, r) = m.peak(0.0, TE, 6.6, 6.8).unwrap();
    assert!((lam - 6.7).abs() <= 1e-3, "peak at {lam}");
    assert!(0.6 < r && r < 0.72, "peak reflectance {r}");
}

#[test]
fn each_family_builds_its_own_mirror() {
    let built = [
        MultilayerMirror::mo_si(40, 6.9, 0.4).unwrap(),
        MultilayerMirror::la_b4c(40, 6.9, 0.4).unwrap(),
        MultilayerMirror::la_b(40, 6.9, 0.4).unwrap(),
    ];
    for (family, mirror) in FAMILIES.iter().zip(&built) {
        let named = family.mirror(40, 6.9, 0.4).unwrap();
        for lam in [6.7, 13.5] {
            assert_eq!(
                named.reflectance(lam, 0.0, TE).unwrap(),
                mirror.reflectance(lam, 0.0, TE).unwrap(),
                "{family:?} at {lam} nm"
            );
        }
    }
}

#[test]
fn the_search_starts_from_the_family_s_mean_delta() {
    // The search starts from the refraction-corrected Bragg period at the family's mean delta.
    for (family, delta) in FAMILIES.iter().zip([0.031, 0.007, 0.004]) {
        assert_eq!(family.mean_delta(), delta, "{family:?}");
        let target = if *family == MultilayerFamily::MoSi {
            13.5
        } else {
            6.7
        };
        let angle = 6f64.to_radians();
        let start = bragg_period_nm(target, angle, delta, 1);
        let by_hand =
            tune_period_nm(|d| family.mirror(40, d, 0.4), target, angle, TE, start).unwrap();
        let by_family = family.tune_period_nm(target, 40, 0.4, angle, TE).unwrap();
        assert_eq!(by_family, by_hand, "{family:?}");
    }
}

#[test]
fn the_search_uses_the_heavy_fraction_and_polarization_it_is_given() {
    // The docs pass 0.4 and TE everywhere, so these two arguments are checked here.
    let angle = 10f64.to_radians();
    for family in FAMILIES {
        let target = if family == MultilayerFamily::MoSi {
            13.5
        } else {
            6.7
        };
        let start = bragg_period_nm(target, angle, family.mean_delta(), 1);
        for (gamma, pol) in [(0.3, Polarization::TM), (0.45, Polarization::Unpolarized)] {
            let by_hand =
                tune_period_nm(|d| family.mirror(40, d, gamma), target, angle, pol, start).unwrap();
            let by_family = family
                .tune_period_nm(target, 40, gamma, angle, pol)
                .unwrap();
            assert_eq!(by_family, by_hand, "{family:?}, gamma {gamma}, {pol:?}");
        }
    }
}

#[test]
fn a_mirror_tuned_off_normal_peaks_at_the_target_there() {
    // Mo/Si at 6 degrees, the chief ray of a 0.33 NA, 4x EUV scanner's mask.
    let angle = 6f64.to_radians();
    let d = MultilayerFamily::MoSi
        .tune_period_nm(13.5, 40, 0.4, angle, TE)
        .unwrap();
    let normal = MultilayerFamily::MoSi
        .tune_period_nm(13.5, 40, 0.4, 0.0, TE)
        .unwrap();
    assert!(d > normal, "tilted {d} against normal {normal}");
    let m = MultilayerMirror::mo_si(40, d, 0.4).unwrap();
    let (lam, _) = m.peak(angle, TE, 12.15, 14.85).unwrap();
    assert!((lam - 13.5).abs() <= 1e-3, "peak at {lam}");
}

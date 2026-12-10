//! Ported from the Python package's tests/python/test_optim.py: the tests whose Rust counterpart
//! was weaker or checked something else.
//!
//! Each test makes the core calls the Python binding (`crates/highuvlith-py/src/py_optim.rs`)
//! makes for the Python test, with the binding's defaults written out and cited by file and
//! line. Each Python `api.optimize_ilt` / `api.fragment_opc` call builds its own engine
//! (`build_engine`, py_optim.rs:48-87), and so does each call here.

use std::f64::consts::PI;

use ndarray::Array2;

use highuvlith_core::aerial::{AerialImageEngine, ImagingSettings};
use highuvlith_core::double_patterning::{self, SpacerTone};
use highuvlith_core::ilt::{
    self, ContactShape, ILTConfig, IltCost, IltGradient, IltInit, IltOptimizer, IltTermination,
};
use highuvlith_core::mask::{Mask, MaskFeature, MaskType};
use highuvlith_core::opc::{self, FragmentKind, FragmentOpcConfig, ProcessCondition};
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::{SourceKind, VuvSource};
use highuvlith_core::types::{Complex64, GridConfig};

/// The `f2` fixture, `huv.SourceConfig.f2_laser(0.6)`: SourceKind::Vuv(VuvSource::f2_laser)
/// (py_config.rs:87-92).
fn f2() -> SourceKind {
    SourceKind::Vuv(VuvSource::f2_laser(0.6).unwrap())
}

/// The `na075` fixture, `huv.OpticsConfig(numerical_aperture=0.75)`: reduction 4.0 and
/// flare_fraction 0.02 are the binding's defaults (py_config.rs:1585), written over
/// ProjectionOptics::new (py_config.rs:1605-1613).
fn na075() -> ProjectionOptics {
    ProjectionOptics {
        na: 0.75,
        reduction: 4.0,
        flare_fraction: 0.02,
        ..ProjectionOptics::new(0.75).unwrap()
    }
}

/// The `grid512` fixture, `huv.GridConfig(size=64, pixel_nm=8.0)` (py_config.rs:2650-2655).
fn grid512() -> GridConfig {
    GridConfig::new(64, 8.0).unwrap()
}

/// The `grid768` fixture, `huv.GridConfig(size=64, pixel_nm=12.0)`.
fn grid768() -> GridConfig {
    GridConfig::new(64, 12.0).unwrap()
}

/// `build_engine` with no `illumination` override (py_optim.rs:48-87): a fixed count of
/// `max_kernels` and no truncation target, every other setting the default
/// (py_optim.rs:68-75), built with AerialImageEngine::with_settings on the source as given.
fn build_engine(grid: &GridConfig, max_kernels: usize) -> AerialImageEngine {
    let settings = ImagingSettings {
        max_kernels,
        max_truncation_error: None,
        ..ImagingSettings::default()
    };
    AerialImageEngine::with_settings(&f2(), &na075(), grid.clone(), settings).unwrap()
}

/// `api.contact_target(size, pitch, count, grid)`: the Python layer passes the pitch for both
/// axes, the count for both axes and shape "round" (api.py:1054-1076), and the binding calls
/// ilt::create_target_contact_array (py_optim.rs:314-348).
fn contact_target(size_nm: f64, pitch_nm: f64, count: usize, grid: &GridConfig) -> Array2<f64> {
    ilt::create_target_contact_array(
        size_nm,
        pitch_nm,
        pitch_nm,
        count,
        count,
        ContactShape::Round,
        grid,
    )
}

/// The ILTConfig `optimize_ilt` builds (py_optim.rs:441-463) with the binding's defaults
/// (py_optim.rs:358-365) for every keyword these tests leave out: optimizer "cg",
/// learning_rate 0.5, tv_weight 0.01, binarization_weight 0, binarization_after 0,
/// min_feature_nm 0, sigmoid_steepness 4, conditions None (nominal only, py_optim.rs:98),
/// absorber_transmission 0 at absorber_phase_deg 180, init "target", convergence_tol 1e-4.
fn ilt_config(
    target: Array2<f64>,
    cost: IltCost,
    gradient: IltGradient,
    max_iterations: usize,
    snapshot_every: usize,
) -> ILTConfig {
    ILTConfig {
        target,
        learning_rate: 0.5,
        regularization: 0.01,
        max_iterations,
        convergence_tol: 1e-4,
        min_feature_nm: 0.0,
        gradient,
        optimizer: IltOptimizer::ConjugateGradient,
        cost,
        conditions: vec![ProcessCondition::nominal()],
        sigmoid_steepness: 4.0,
        binarization_weight: 0.0,
        binarization_after: 0,
        absorber: Complex64::from_polar(0.0_f64.sqrt(), 180.0_f64.to_radians()),
        init: IltInit::Target,
        snapshot_every,
        ..Default::default()
    }
}

#[test]
fn test_ilt_contact_array_adjoint_beats_proxy() {
    // Python: tests/python/test_optim.py::test_ilt_contact_array_adjoint_beats_proxy
    let grid = grid512();
    let target = contact_target(90.0, 180.0, 2, &grid);
    assert_eq!(target.dim(), (64, 64));
    // Area-averaged round holes: total area = 4 * pi * 45^2 within 1 %.
    let area = 4.0 * PI * 45.0_f64.powi(2);
    assert!(
        (target.sum() * 64.0 - area).abs() < 0.01 * area,
        "target area {} vs {area}",
        target.sum() * 64.0
    );
    // common = dict(cost="resist", threshold=0.25, steepness=50.0, max_iterations=20,
    // max_kernels=8)
    let cost = IltCost::ResistContour {
        threshold: 0.25,
        steepness: 50.0,
    };
    let adj = ilt::optimize_ilt(
        &build_engine(&grid, 8),
        &ilt_config(target.clone(), cost, IltGradient::Adjoint, 20, 0),
    )
    .unwrap();
    let prox = ilt::optimize_ilt(
        &build_engine(&grid, 8),
        &ilt_config(target.clone(), cost, IltGradient::LocalProxy, 20, 0),
    )
    .unwrap();
    let hist = &adj.cost_history;
    assert_eq!(hist.len(), adj.iterations + 1);
    // np.all(np.diff(hist) <= 0.0): cost must decrease monotonically.
    for (i, w) in hist.windows(2).enumerate() {
        assert!(w[1] - w[0] <= 0.0, "cost rose at {i}: {} -> {}", w[0], w[1]);
    }
    assert!(
        adj.final_cost < 0.5 * prox.final_cost,
        "adjoint {} vs proxy {}",
        adj.final_cost,
        prox.final_cost
    );
    assert!(
        adj.pattern_error < prox.pattern_error,
        "pattern error adjoint {} vs proxy {}",
        adj.pattern_error,
        prox.pattern_error
    );
    // adj.mask is the continuous mask_transmittance (py_optim.rs:183-187).
    assert_eq!(adj.mask_transmittance.dim(), (64, 64));
    // 0 < mask.min() and mask.max() < 1, every pixel (a NaN fails, as in numpy).
    assert!(
        adj.mask_transmittance.iter().all(|&m| 0.0 < m && m < 1.0),
        "mask leaves (0, 1)"
    );
    // termination in {"converged", "max_iterations", "line_search_failed"}: the binding's
    // names of the three IltTermination variants (py_optim.rs:240-246).
    assert!(matches!(
        adj.termination,
        IltTermination::Converged
            | IltTermination::MaxIterations
            | IltTermination::LineSearchFailed
    ));
}

#[test]
fn test_ilt_snapshots_and_validation() {
    // Python: tests/python/test_optim.py::test_ilt_snapshots_and_validation
    let grid = grid512();
    let target = contact_target(100.0, 200.0, 2, &grid);
    // api.optimize_ilt(f2, na075, grid512, target, max_iterations=4, snapshot_every=2,
    // max_kernels=8): cost "image" and gradient "adjoint" are the binding's defaults.
    let r = ilt::optimize_ilt(
        &build_engine(&grid, 8),
        &ilt_config(target, IltCost::ImageFidelity, IltGradient::Adjoint, 4, 2),
    )
    .unwrap();
    let its: Vec<usize> = r.snapshots.iter().map(|s| s.0).collect();
    assert_eq!(its, vec![0, 2, 4]);
    // api.optimize_ilt(f2, na075, grid512, np.zeros((8, 8))): the Python layer raises the
    // ValueError before the binding (api.py:1096-1100). Here the same call reaches the core,
    // with the binding's defaults (py_optim.rs:358-365): max_kernels 16, cost "image",
    // max_iterations 50, no snapshots; the core refuses the target too.
    let refused = ilt::optimize_ilt(
        &build_engine(&grid, 16),
        &ilt_config(
            Array2::zeros((8, 8)),
            IltCost::ImageFidelity,
            IltGradient::Adjoint,
            50,
            0,
        ),
    );
    assert!(refused.is_err());
    // cost="nonsense" is refused by the binding's string parsing (py_optim.rs:396-407); the
    // core's IltCost is an enum with no such value, so nothing is ported for it.
}

#[test]
fn test_fragment_opc_line_end_converges() {
    // Python: tests/python/test_optim.py::test_fragment_opc_line_end_converges
    let grid = grid768();
    // huv.MaskConfig.from_features([(0.0, 0.0, 110.0, 500.0)]): an (x, y, w, h) rectangle
    // (py_config.rs:2095-2098), dark_field False and mask_type "binary" by default
    // (py_config.rs:2214), validated (py_config.rs:2239-2245).
    let mask = Mask {
        mask_type: MaskType::Binary,
        features: vec![MaskFeature::Rect {
            x: 0.0,
            y: 0.0,
            w: 110.0,
            h: 500.0,
        }],
        dark_field: false,
    };
    mask.validate().unwrap();
    // api.fragment_opc(f2, na075, mask, grid768, 0.35, max_kernels=12): the binding takes
    // FragmentOpcConfig::for_engine and sets bias_grid_nm 0, correct_corners false and the
    // nominal condition, its defaults (py_optim.rs:620-625, 657-687).
    let engine = build_engine(&grid, 12);
    let mut config = FragmentOpcConfig::for_engine(&engine, 0.35);
    config.bias_grid_nm = 0.0;
    config.correct_corners = false;
    config.conditions = vec![ProcessCondition::nominal()];
    let r = opc::fragment_opc(&mask, &engine, &config).unwrap();
    assert!(r.converged);
    // epe_rms_history[0] > 5 * final_epe_rms_nm (py_optim.rs:520-523, 534-536).
    assert!(
        r.history[0].epe_rms_nm > 5.0 * r.final_stats.epe_rms_nm,
        "rms EPE {} -> {}",
        r.history[0].epe_rms_nm,
        r.final_stats.epe_rms_nm
    );
    let line_end_biases: Vec<f64> = r
        .fragments
        .iter()
        .filter(|f| f.kind == FragmentKind::LineEnd)
        .map(|f| f.bias_nm)
        .collect();
    assert_eq!(line_end_biases.len(), 2);
    // Line ends are extended to fight pull-back. Converged value (121 x 121
    // source grid, 64 kernels): 10.1 nm; the default adaptive source sampling
    // gives 9.9 nm (10.2 nm with the pre-WP-A3 grid), so the bound sits below
    // the source-discretization scatter.
    assert!(
        line_end_biases.iter().all(|&b| b > 9.0),
        "line-end biases {line_end_biases:?}"
    );
    assert_eq!(r.polygons.len(), 1);
    assert!(r.polygons[0].len() >= 4);
}

/// `np.testing.assert_allclose(actual, desired)` at its defaults (rtol 1e-7, atol 0): the
/// same length, and `|a − d| ≤ 1e-7·|d|` element by element.
fn assert_allclose_default(actual: &[f64], desired: &[f64]) {
    assert_eq!(actual.len(), desired.len(), "{actual:?} vs {desired:?}");
    for (a, d) in actual.iter().zip(desired) {
        assert!((a - d).abs() <= 1e-7 * d.abs(), "{actual:?} vs {desired:?}");
    }
}

#[test]
fn test_sadp_and_saqp_geometry() {
    // Python: tests/python/test_optim.py::test_sadp_and_saqp_geometry
    // api.sadp(P, W, t) and api.saqp(P, W, t1, t2) pass tone "spacer_is_line" by default
    // (api.py:1246-1266) to the binding, which parses it to SpacerTone::SpacerIsLine
    // (py_optim.rs:1111-1119) and calls double_patterning::sadp / saqp
    // (py_optim.rs:1122-1158). The getters return the result's fields
    // (py_optim.rs:1051-1080).
    let r = double_patterning::sadp(128.0, 32.0, 32.0, SpacerTone::SpacerIsLine).unwrap();
    assert_eq!(r.nominal_pitch_nm, 64.0);
    assert_allclose_default(&r.pitches_nm, &[64.0, 64.0]);
    assert!(r.pitch_walk_nm.abs() < 1e-12);
    let walked = double_patterning::sadp(128.0, 34.0, 32.0, SpacerTone::SpacerIsLine).unwrap();
    // 2W + 2t − P
    assert!((walked.pitch_walk_nm - 4.0).abs() < 1e-12);
    let q = double_patterning::saqp(128.0, 48.0, 16.0, 16.0, SpacerTone::SpacerIsLine).unwrap();
    assert_allclose_default(&q.line_cds_nm, &[16.0; 4]);
    assert_allclose_default(&q.spaces_nm, &[16.0; 4]);
    // api.sadp(..., tone="spacer_is_dielectric"): SpacerTone::SpacerIsDielectric
    // (py_optim.rs:1114).
    let sid = double_patterning::sadp(128.0, 36.0, 30.0, SpacerTone::SpacerIsDielectric).unwrap();
    // sorted(sid.line_cds_nm) == pytest.approx([32.0, 36.0]): the same length, each within
    // max(1e-6·|e|, 1e-12).
    let mut cds = sid.line_cds_nm.clone();
    cds.sort_by(f64::total_cmp);
    assert_eq!(cds.len(), 2, "{cds:?}");
    for (got, want) in cds.iter().zip([32.0, 36.0]) {
        assert!(
            (got - want).abs() <= (1e-6 * want).max(1e-12),
            "{cds:?} vs [32, 36]"
        );
    }
    // Spacers merge: P − W = 60 ≤ 2t = 64. The core error is the binding's ValueError
    // (py_optim.rs:1136).
    assert!(double_patterning::sadp(128.0, 68.0, 32.0, SpacerTone::SpacerIsLine).is_err());
    // Left out: api.sadp(..., tone="bogus") raising ValueError, the binding's own tone parse
    // (py_optim.rs:1111-1119).
}

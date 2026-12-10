//! Ported from the Python package's tests/python/test_vector.py: the tests whose Rust counterpart
//! was weaker or checked something else.
//!
//! Each test makes the core calls the PyO3 binding (`crates/highuvlith-py/src/py_vector.rs`) makes
//! for the Python test, with every default the binding supplies spelled out and its file:line
//! cited. What only the binding checks (a keyword string it parses, an argument range it checks
//! before core is called, the numpy/Python type of what it returns) is left out and said so in
//! the test.

use approx::assert_abs_diff_eq;
use highuvlith_core::optics::vector::{
    columns_per_source_point, field_columns, FilmInterface, FresnelCoefficients,
    IlluminationPolarization, VectorSettings,
};
use highuvlith_core::types::Complex64;

/// `numpy.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol)` on complex values:
/// `|actual − desired| ≤ atol + rtol·|desired|` with `|·|` the complex modulus (numpy's own rule;
/// its rtol default is 1e-7).
fn assert_allclose_complex(actual: &[Complex64], desired: &[Complex64], rtol: f64, atol: f64) {
    assert_eq!(actual.len(), desired.len());
    for (a, d) in actual.iter().zip(desired) {
        assert_abs_diff_eq!((a - d).norm(), 0.0, epsilon = atol + rtol * d.norm());
    }
}

/// `vector_pupil_field(settings, na, px, py)`: the binding's defaults sx = sy = 0.0
/// (py_vector.rs:212), its NA check (py_vector.rs:197-205, :222), and `field_columns` with a unit
/// scalar pupil into `columns_per_source_point` values (py_vector.rs:223-234), shaped
/// `(cols / 3, 3)` (py_vector.rs:235). Returns the shape and the values in row order.
fn vector_pupil_field(
    settings: &VectorSettings,
    na: f64,
    px: f64,
    py: f64,
) -> ((usize, usize), Vec<Complex64>) {
    let (sx, sy) = (0.0, 0.0);
    assert!(na.is_finite() && na > 0.0);
    let cols = columns_per_source_point(settings);
    let mut out = vec![Complex64::new(0.0, 0.0); cols];
    field_columns(
        Complex64::new(1.0, 0.0),
        px,
        py,
        sx,
        sy,
        na,
        settings,
        &mut out,
    );
    assert_eq!(cols % 3, 0);
    ((cols / 3, 3), out)
}

#[test]
fn test_settings_reject_bad_parameters() {
    // Python: tests/python/test_vector.py::test_settings_reject_bad_parameters
    // Parametrized in Python (6 cases); one loop here over the cases core can hold.
    //
    // The binding refuses these at construction with its own checks (py_vector.rs:84-118);
    // core refuses them in VectorSettings::validate(na), which the engine calls with the optics'
    // NA. Python gives no NA: validate is called at NA 0.9, at which the binding's defaults
    // validate (asserted first, so each refusal is the bad field's).
    //
    // Not ported: {"polarization": "circular"} is refused by the binding's keyword parser
    // (parse_polarization, py_vector.rs:22-35); core's IlluminationPolarization has no such
    // state to construct.
    //
    // Changed input: {"angle_deg": nan} keeps the binding's default polarization "unpolarized",
    // whose angle the binding refuses (py_vector.rs:84-88) but never stores (py_vector.rs:25);
    // a core unpolarized state has no angle, so the case here is the linear state at a NaN
    // angle.
    let na = 0.9;
    // VectorSettings(): the binding's defaults polarization "unpolarized", image_index 1.0,
    // obliquity true, reduction 4.0, film_n None (py_vector.rs:66-74, :115-123).
    let defaults = VectorSettings {
        polarization: IlluminationPolarization::Unpolarized,
        image_index: 1.0,
        obliquity: true,
        reduction: 4.0,
        film: None,
    };
    assert!(defaults.validate(na).is_ok());
    let cases = [
        // {"image_index": 0.0}
        VectorSettings {
            image_index: 0.0,
            ..defaults.clone()
        },
        // {"reduction": -1.0}
        VectorSettings {
            reduction: -1.0,
            ..defaults.clone()
        },
        // {"film_n": 1.7, "film_k": -0.1}
        VectorSettings {
            film: Some(FilmInterface { n: 1.7, k: -0.1 }),
            ..defaults.clone()
        },
        // {"film_n": 0.0}, with the binding's default film_k 0.0 (py_vector.rs:73)
        VectorSettings {
            film: Some(FilmInterface { n: 0.0, k: 0.0 }),
            ..defaults.clone()
        },
        // {"angle_deg": nan}, on the linear state (see above)
        VectorSettings {
            polarization: IlluminationPolarization::Linear {
                angle_deg: f64::NAN,
            },
            ..defaults.clone()
        },
    ];
    for case in &cases {
        assert!(case.validate(na).is_err(), "{case:?} was accepted");
    }
}

#[test]
fn test_field_on_axis_is_the_jones_vector() {
    // Python: tests/python/test_vector.py::test_field_on_axis_is_the_jones_vector
    // Not ported: `e.dtype == np.complex128` is the numpy array the binding returns; core
    // fills Complex64 by type.
    // VectorSettings("linear", angle_deg=30.0, obliquity=False): the binding's defaults
    // image_index 1.0, reduction 4.0, film_n None (py_vector.rs:66-74, :115-123).
    let linear = VectorSettings {
        polarization: IlluminationPolarization::Linear { angle_deg: 30.0 },
        image_index: 1.0,
        obliquity: false,
        reduction: 4.0,
        film: None,
    };
    let (shape, e) = vector_pupil_field(&linear, 0.9, 0.0, 0.0);
    assert_eq!(shape, (1, 3));
    let a = 30.0_f64.to_radians();
    let c = |re: f64| Complex64::new(re, 0.0);
    // np.testing.assert_allclose(e[0], [cos a, sin a, 0], atol=1e-15): rtol is numpy's 1e-7.
    assert_allclose_complex(&e[0..3], &[c(a.cos()), c(a.sin()), c(0.0)], 1e-7, 1e-15);
    // VectorSettings(): the binding's defaults (py_vector.rs:66-74, :115-123).
    let unpolarized = VectorSettings {
        polarization: IlluminationPolarization::Unpolarized,
        image_index: 1.0,
        obliquity: true,
        reduction: 4.0,
        film: None,
    };
    let (shape, un) = vector_pupil_field(&unpolarized, 0.9, 0.0, 0.0);
    // assert_allclose against a (2, 3) list checks the shape too.
    assert_eq!(shape, (2, 3));
    let h = 2.0_f64.powf(-0.5);
    assert_allclose_complex(
        &un,
        &[c(h), c(0.0), c(0.0), c(0.0), c(h), c(0.0)],
        1e-7,
        1e-15,
    );
}

#[test]
fn test_fresnel_coefficients() {
    // Python: tests/python/test_vector.py::test_fresnel_coefficients
    // Not ported: `isinstance(f["t_p"], complex)` is the Python type the binding returns
    // (py_vector.rs:326-330), and `fresnel_coefficients(1.0, 1.7, 0.0, 1.0)` raising ValueError
    // is the binding's own range check on sin_theta1 (py_vector.rs:319-323); core's
    // FresnelCoefficients::new has no error path.
    // fresnel_coefficients(n1, n2_real, n2_imag, sin_theta1): FresnelCoefficients::new(n1,
    // n2_real + i·n2_imag, sin_theta1) and the dict of its fields and reflectances/transmittances
    // (py_vector.rs:324-336). pytest.approx(x, abs=t) is |actual − x| ≤ t (complex modulus).
    let f = FresnelCoefficients::new(1.0, Complex64::new(1.7, 0.0), 0.0);
    assert_abs_diff_eq!((f.t_s - 2.0 / 2.7).norm(), 0.0, epsilon = 1e-15);
    let g = FresnelCoefficients::new(1.0, Complex64::new(1.7, 0.03), 0.6);
    assert_abs_diff_eq!(
        (g.t_s - Complex64::new(0.6691571505173691, -0.008974562862638537)).norm(),
        0.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        g.reflectance_s() + g.transmittance_s(),
        1.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        g.reflectance_p() + g.transmittance_p(),
        1.0,
        epsilon = 1e-12
    );
    let brewster = FresnelCoefficients::new(1.0, Complex64::new(1.7, 0.0), 1.7_f64.atan().sin());
    assert!(brewster.r_p.norm() < 1e-12, "{}", brewster.r_p.norm());
    assert_abs_diff_eq!(brewster.transmittance_p(), 1.0, epsilon = 1e-12);
}

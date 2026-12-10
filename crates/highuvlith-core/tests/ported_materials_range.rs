//! Ported from the Python package's tests/python/test_materials_range.py: the tests whose Rust counterpart was weaker or checked something else.
//!
//! The Python calls went through `highuvlith.refractive_index`, which is the binding's
//! `refractive_index` (crates/highuvlith-py/src/py_xray.rs:733-744): a fresh
//! `MaterialsDatabase::new()` and `refractive_index(material, wavelength_nm)`, its error turned
//! into a `ValueError` carrying the core error's `to_string()` (py_xray.rs:27-29, `value_err`).
//! The message text these tests check is therefore the core error's `Display`.

use approx::assert_abs_diff_eq;
use highuvlith_core::materials::database::MaterialsDatabase;
use highuvlith_core::types::Complex64;

#[test]
fn out_of_range_raises_value_error_naming_alternative() {
    // Python: tests/python/test_materials_range.py::test_out_of_range_raises_value_error_naming_alternative
    // Parametrized in Python over five (name, wavelength, needle) cases; one loop here.
    let db = MaterialsDatabase::new();
    for (name, wavelength, needle) in [
        ("Si", 80.0, "henke:Si"),  // gap between the Henke and VUV ranges
        ("CaF2", 13.5, "Mo_euv"),  // no Henke table for F
        ("Si_euv", 157.0, "'Si'"), // Henke entry outside 0.0413-41.3 nm
        ("VUV_resist", 193.0, "125-158"),
        ("SiO2", 157.63, "165-2000"), // fused silica absorbs below ~165 nm
    ] {
        let msg = db
            .refractive_index(name, wavelength)
            .expect_err("an out-of-range lookup must fail")
            .to_string();
        assert!(
            msg.starts_with(&format!("{name}: wavelength")),
            "{name} at {wavelength}: {msg}"
        );
        assert!(
            msg.contains("outside its data range"),
            "{name} at {wavelength}: {msg}"
        );
        assert!(msg.contains(needle), "{name} at {wavelength}: {msg}");
    }
}

#[test]
fn in_range_callers_unchanged() {
    // Python: tests/python/test_materials_range.py::test_in_range_callers_unchanged
    // Node values and the F2-line end hold (1 nm) are returned as before.
    let db = MaterialsDatabase::new();
    assert_eq!(
        db.refractive_index("Cr", 157.0).unwrap(),
        Complex64::new(1.06, 2.05)
    );
    assert_eq!(
        db.refractive_index("VUV_resist", 157.63).unwrap(),
        Complex64::new(1.65, 0.015)
    );
    let caf2 = db.refractive_index("CaF2", 157.63).unwrap();
    // pytest.approx(1.55702, abs=1e-5): |re - 1.55702| <= 1e-5.
    assert_abs_diff_eq!(caf2.re, 1.55702, epsilon = 1e-5);
    assert_eq!(caf2.im, 0.0);
}

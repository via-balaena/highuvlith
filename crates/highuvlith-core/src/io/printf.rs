//! Numbers written as C's `printf` writes them with `%.*g` and `%.*e` (ISO C, "The fprintf
//! function"), which Python's `format` follows for the `g` and `e` types.
//!
//! Rust's `{:e}` writes `1.5e-5` and has no form that chooses between fixed and exponent
//! notation. [`G`] and [`E`] write `1.5e-05`, and [`G`] chooses as `%g` does, so a value prints
//! with the same text in Rust as in C or Python:
//!
//! ```
//! use highuvlith_core::io::printf::{E, G};
//!
//! assert_eq!(format!("{}", G(1234.5678, 4)), "1235");
//! assert_eq!(format!("{}", G(0.000_015, 3)), "1.5e-05");
//! assert_eq!(format!("{}", E(250.0, 2)), "2.50e+02");
//! assert_eq!(format!("{:9}|", G(0.0729, 3)), "   0.0729|"); // right-aligned, as a number
//! assert_eq!(format!("{:<9}|", G(0.0729, 3)), "0.0729   |");
//! ```
//!
//! A width right-aligns, as it does for a number, unless the format says otherwise; the fill
//! character and alignment flags apply as they do to a string. Nothing else in the format is
//! read: a `+`, `0` or `#` flag or a precision there leaves the text as it is, where Python's
//! `+`, `0` (with a width) and `#` change it. The precision goes in the second field.

use std::fmt;

/// `value` with `precision` significant digits, as `%.{precision}g` writes it: in exponent
/// form if its exponent is below -4 or not below the precision, otherwise in fixed form, with
/// trailing zeros removed in both. A precision of 0 is taken as 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct G(pub f64, pub usize);

/// `value` with `precision` digits after the point and a signed exponent of at least two
/// digits, as `%.{precision}e` writes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct E(pub f64, pub usize);

/// Rust's `{:.p$e}` of `value` as (mantissa, exponent), for a finite `value`.
fn rust_exponent_form(value: f64, precision: usize) -> (String, i32) {
    let text = format!("{value:.precision$e}");
    let (mantissa, exponent) = text
        .split_once('e')
        .expect("Rust's {:e} writes an exponent");
    let exponent = exponent
        .parse()
        .expect("Rust's {:e} writes a decimal exponent");
    (mantissa.to_string(), exponent)
}

/// `inf`, `-inf` or `nan`, as Python writes them, for a value that is not finite.
fn not_finite(value: f64) -> Option<&'static str> {
    if value.is_nan() {
        Some("nan")
    } else if value == f64::INFINITY {
        Some("inf")
    } else if value == f64::NEG_INFINITY {
        Some("-inf")
    } else {
        None
    }
}

fn with_exponent(mantissa: &str, exponent: i32) -> String {
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
}

/// `digits` without the zeros at the end of its fraction, and without the point if no digit
/// follows it.
fn trim_fraction(digits: &str) -> &str {
    if digits.contains('.') {
        digits.trim_end_matches('0').trim_end_matches('.')
    } else {
        digits
    }
}

impl E {
    fn text(self) -> String {
        let E(value, precision) = self;
        if let Some(text) = not_finite(value) {
            return text.to_string();
        }
        let (mantissa, exponent) = rust_exponent_form(value, precision);
        with_exponent(&mantissa, exponent)
    }
}

impl G {
    fn text(self) -> String {
        let G(value, precision) = self;
        if let Some(text) = not_finite(value) {
            return text.to_string();
        }
        let precision = precision.max(1);
        // The exponent is the one the value has once rounded to `precision` digits.
        let (mantissa, exponent) = rust_exponent_form(value, precision - 1);
        if exponent < -4 || exponent >= precision as i32 {
            with_exponent(trim_fraction(&mantissa), exponent)
        } else {
            let decimals = (precision as i32 - 1 - exponent) as usize;
            trim_fraction(&format!("{value:.decimals$}")).to_string()
        }
    }
}

/// Writes `text` under the formatter's width, fill and alignment, right-aligned by default.
fn pad(f: &mut fmt::Formatter<'_>, text: &str) -> fmt::Result {
    let width = f.width().unwrap_or(0);
    let length = text.chars().count();
    if length >= width {
        return f.write_str(text);
    }
    let gap = width - length;
    let (before, after) = match f.align() {
        Some(fmt::Alignment::Left) => (0, gap),
        Some(fmt::Alignment::Center) => (gap / 2, gap - gap / 2),
        Some(fmt::Alignment::Right) | None => (gap, 0),
    };
    let fill = f.fill();
    for _ in 0..before {
        write!(f, "{fill}")?;
    }
    f.write_str(text)?;
    for _ in 0..after {
        write!(f, "{fill}")?;
    }
    Ok(())
}

impl fmt::Display for G {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        pad(f, &self.text())
    }
}

impl fmt::Display for E {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        pad(f, &self.text())
    }
}

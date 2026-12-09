//! The canonical run — 65 nm lines on a 180 nm pitch, F₂ 157.63 nm, NA 0.75, σ 0.7, the run
//! `examples/sim.toml` describes — gives the same numbers through each way in: the engine's
//! one-call run (`simulate::LineSpace`), a live `highuvlith simulate`, the transcript recorded
//! on `docs/cli.md`, and the Rust row of the Rosetta table on `docs/reference/index.md`. Every
//! printed number must equal the engine's to the digits printed: within one unit in its last
//! place.
//!
//! The Rust side of tests/docs/test_rosetta.py, which compares the Python package's run.

use std::path::{Path, PathBuf};
use std::process::Command;

use highuvlith_core::simulate::{LineSpace, LineSpaceResult};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn canonical() -> LineSpaceResult {
    LineSpace::new(65.0, 180.0)
        .simulate()
        .expect("the canonical run")
}

/// The number printed right after `label` (spaces skipped), as printed.
fn printed_after<'a>(text: &'a str, label: &str) -> Option<&'a str> {
    let rest = text[text.find(label)? + label.len()..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .unwrap_or(rest.len());
    (end > 0).then(|| &rest[..end])
}

/// `printed` equals `value` to the digits printed: within one unit in its last place (and a
/// hair more for the subtraction's own rounding).
fn agrees(printed: &str, value: f64) -> bool {
    let decimals = printed.split_once('.').map_or(0, |(_, d)| d.len());
    let unit = 10f64.powi(-(decimals as i32));
    let number: f64 = printed.parse().expect("a printed number");
    (number - value).abs() <= unit * (1.0 + 1e-9)
}

/// The CLI's contrast, printed CD and NILS in `text` agree with the canonical run.
fn cli_text_agrees(text: &str, from: &str) {
    let run = canonical();
    let expected = [
        ("Contrast:", run.contrast),
        (
            "Printed CD (dark feature at I = 0.3000):",
            run.cd_nm.expect("the canonical line prints"),
        ),
        ("NILS:", run.nils.expect("the canonical line prints")),
    ];
    for (label, value) in expected {
        let printed = printed_after(text, label)
            .unwrap_or_else(|| panic!("{from}: no number after {label:?}\n{text}"));
        assert!(
            agrees(printed, value),
            "{from}: {label} {printed}, the engine's run {value}"
        );
    }
}

#[test]
fn a_live_cli_run_prints_the_engine_s_numbers() {
    let dir = std::env::temp_dir().join(format!("highuvlith-rosetta-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_highuvlith"))
        .args(["simulate", "--config"])
        .arg(root().join("examples/sim.toml"))
        .arg("--output")
        .arg(dir.join("canonical.png"))
        .output()
        .expect("start highuvlith");
    let _ = std::fs::remove_dir_all(&dir);
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "highuvlith simulate failed:\n{text}");
    cli_text_agrees(&text, "highuvlith simulate --config examples/sim.toml");
}

#[test]
fn the_recorded_cli_transcript_prints_the_engine_s_numbers() {
    let page = std::fs::read_to_string(root().join("docs/cli.md")).expect("read docs/cli.md");
    cli_text_agrees(&page, "docs/cli.md");
}

#[test]
fn the_rosetta_table_s_rust_row_quotes_the_engine_s_numbers() {
    let page = std::fs::read_to_string(root().join("docs/reference/index.md"))
        .expect("read docs/reference/index.md");
    let (start, end) = (
        page.find("<!-- rosetta:start -->")
            .expect("the Rosetta block opens"),
        page.find("<!-- rosetta:end -->")
            .expect("the Rosetta block closes"),
    );
    let row = page[start..end]
        .lines()
        .find(|line| line.starts_with("| Rust |"))
        .expect("a Rust row in the Rosetta table");
    // | Front end | The same run | Where the numbers appear | Contrast | Printed CD | NILS |
    let cells: Vec<&str> = row.split('|').map(str::trim).collect();
    let run = canonical();
    assert!(
        agrees(cells[4], run.contrast),
        "contrast {} vs {}",
        cells[4],
        run.contrast
    );
    // The example the row points to prints no CD; the CLI transcript's is checked above.
    assert_eq!(cells[5], "—", "the Rust row's CD");
    assert!(
        agrees(cells[6], run.nils.unwrap()),
        "NILS {} vs {:?}",
        cells[6],
        run.nils
    );
}

#[test]
fn numbers_agree_to_the_digits_printed() {
    assert_eq!(
        printed_after("  Contrast:  0.4545 (between", "Contrast:"),
        Some("0.4545")
    );
    assert_eq!(printed_after("NILS: n/a", "NILS:"), None);
    assert!(agrees("0.4545", 0.454530) && agrees("0.4545", 0.4546) && !agrees("0.4545", 0.4547));
    assert!(agrees("41.20", 41.2008) && !agrees("41.2", 41.32));
    assert!(agrees("349", 349.6) && !agrees("349", 350.2));
}

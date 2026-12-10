//! Where each test of the Python package checks its computation now that the package's tests
//! are counted for its removal.
//!
//! `python_tests_accounted.tsv`, beside this file, has one row for each test function in
//! `tests/python/` as it stood at fork commit d4cfc6e: what kind of check it makes, how a Rust
//! test or a verified documentation example holds it, and which. The columns:
//!
//! - `python_test`: `<file>::<Class>::<function>` under `tests/python/` (no class for a
//!   module-level test);
//! - `cases`: how many cases pytest runs it as (its parametrization);
//! - `kind`: `logic` (a computation the Rust code does), `python-only` (the test checks code only
//!   the Python package or the binding has: `api.py`, `mnsl.py`, `io`, `viz`, or a computation of
//!   the binding's own; core may do the computation under it) or `plumbing` (the binding itself:
//!   conversions, Python errors, stubs);
//! - `how`: `same` (Rust holders assert each of its assertions that is not the binding's own, on
//!   the same core calls with equal arguments or arguments measured to give the same asserted
//!   value, with the same or tighter tolerances; `approx`'s `max_relative = r` is counted as
//!   pytest's `rel = r`), `ported` (a Rust test written from it, which names it), `weaker` or
//!   `related` (the Rust holders check less, or something else), `none` (no Rust holder); for the
//!   last three the note says where the code it checks goes;
//! - `holders`: `;`-separated, each `<path>::<test fn>` or `<page>:<line>`, the line of a
//!   verified example's ```rust fence;
//! - `note`.
//!
//! These tests keep parts of the record true: every holder names, by its text, a `#[test]` fn
//! that is not ignored (or an entry of a macro that makes tests, or a verified example's fence);
//! every ported test names the Python test it was written from; the cases add up to pytest's
//! count; and the record lists exactly the test functions in `tests/python/`. They read text: a
//! holder disguised from rustc (in a comment, a string, a `cfg`'d-out module) passes them, and
//! that the holders run was checked once, with `cargo test -- --list`, in the review of fork PR
//! #10, not here. They do not check the grades, the notes or each row's cases. Step 2f, which
//! deletes `tests/python/`, has to change the last check, which fails without the directory.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

const HEADER: &str = "python_test\tcases\tkind\thow\tholders\tnote";
const KINDS: [&str; 3] = ["logic", "python-only", "plumbing"];
const HOWS: [&str; 5] = ["same", "ported", "weaker", "related", "none"];

/// pytest's count of the cases it ran in `tests/python/` at d4cfc6e (fork main's CI run
/// 48472034386: "375 passed").
const PYTEST_CASES: usize = 375;

struct Row {
    line: usize,
    python_test: String,
    cases: usize,
    kind: String,
    how: String,
    holders: Vec<String>,
    note: String,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn rows() -> Vec<Row> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/python_tests_accounted.tsv");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some(HEADER), "the record's header");
    lines
        .enumerate()
        .map(|(i, line)| {
            let line_no = i + 2;
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(
                f.len(),
                6,
                "line {line_no}: 6 tab-separated fields: {line:?}"
            );
            Row {
                line: line_no,
                python_test: f[0].to_string(),
                cases: f[1]
                    .parse()
                    .unwrap_or_else(|_| panic!("line {line_no}: cases {:?}", f[1])),
                kind: f[2].to_string(),
                how: f[3].to_string(),
                holders: f[4]
                    .split(';')
                    .filter(|h| !h.is_empty())
                    .map(str::to_string)
                    .collect(),
                note: f[5].to_string(),
            }
        })
        .collect()
}

/// The test functions of `tests/python/test_*.py`, as `<file>::<Class>::<fn>` or `<file>::<fn>`.
fn python_tests(dir: &Path) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for entry in fs::read_dir(dir).expect("tests/python") {
        let path = entry.expect("a directory entry").path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if !(name.starts_with("test_") && name.ends_with(".py")) {
            continue;
        }
        let mut class: Option<String> = None;
        for line in fs::read_to_string(&path).expect("a test file").lines() {
            let indented = line.starts_with(' ') || line.starts_with('\t');
            let code = line.trim_start();
            if !indented && !code.is_empty() && !code.starts_with('#') && !code.starts_with('@') {
                class = code
                    .strip_prefix("class ")
                    .map(|rest| rest.split(['(', ':']).next().unwrap().trim().to_string());
            }
            if let Some(rest) = code.strip_prefix("def test_") {
                let func = format!("test_{}", rest.split('(').next().unwrap().trim());
                let id = match (&class, indented) {
                    (Some(c), true) => format!("{name}::{c}::{func}"),
                    _ => format!("{name}::{func}"),
                };
                assert!(found.insert(id.clone()), "{id} defined twice");
            }
        }
    }
    found
}

/// The line index of the holder's test function `name` in `lines`, checked by its text to be a
/// test: `#[test]` among the attributes above it and no `#[ignore]`, or a line `name => ...`,
/// an entry of a macro that makes tests (any such line passes).
fn test_fn_line(lines: &[&str], name: &str, holder: &str) -> usize {
    let as_fn = |l: &str| {
        let t = l.trim_start();
        let t = t.strip_prefix("pub ").unwrap_or(t);
        t.strip_prefix("fn ")
            .and_then(|rest| rest.strip_prefix(name))
            .is_some_and(|rest| rest.starts_with('(') || rest.starts_with('<'))
    };
    if let Some(i) = lines.iter().position(|l| as_fn(l)) {
        let mut j = i;
        let mut attributes = Vec::new();
        while j > 0 && lines[j - 1].trim_start().starts_with("#[") {
            j -= 1;
            attributes.push(lines[j].trim());
        }
        assert!(
            attributes.contains(&"#[test]"),
            "{holder}: fn {name} is not a #[test]"
        );
        assert!(
            !attributes.iter().any(|a| a.starts_with("#[ignore")),
            "{holder}: fn {name} is ignored, so it holds nothing"
        );
        return i;
    }
    let entry = format!("{name} =>");
    lines
        .iter()
        .position(|l| l.trim_start().starts_with(&entry))
        .unwrap_or_else(|| panic!("{holder}: no test fn or test-macro entry named {name}"))
}

#[test]
fn every_row_is_well_formed() {
    let rows = rows();
    let mut seen = BTreeSet::new();
    for r in &rows {
        let at = format!("line {} ({})", r.line, r.python_test);
        assert!(seen.insert(&r.python_test), "{at}: listed twice");
        assert!(
            r.python_test.starts_with("test_") && r.python_test.contains(".py::"),
            "{at}"
        );
        assert!(r.cases >= 1, "{at}: cases");
        assert!(KINDS.contains(&r.kind.as_str()), "{at}: kind {:?}", r.kind);
        assert!(HOWS.contains(&r.how.as_str()), "{at}: how {:?}", r.how);
        match r.how.as_str() {
            "none" => {
                assert!(r.holders.is_empty(), "{at}: `none` names no holder");
                assert!(!r.note.is_empty(), "{at}: `none` says why");
            }
            "weaker" | "related" => {
                assert!(!r.holders.is_empty(), "{at}: names its holders");
                assert!(!r.note.is_empty(), "{at}: says why that is left");
            }
            _ => assert!(!r.holders.is_empty(), "{at}: names its holders"),
        }
    }
    assert_eq!(
        rows.iter().map(|r| r.cases).sum::<usize>(),
        PYTEST_CASES,
        "the record's cases add up to pytest's count"
    );
}

#[test]
fn every_holder_names_a_test_that_is_not_ignored() {
    let root = root();
    let mut checked = 0;
    for r in rows() {
        for holder in &r.holders {
            let at = format!("line {} ({}): {holder}", r.line, r.python_test);
            if let Some((path, name)) = holder.split_once("::") {
                assert!(path.ends_with(".rs"), "{at}: a test holder is a .rs path");
                let text =
                    fs::read_to_string(root.join(path)).unwrap_or_else(|e| panic!("{at}: {e}"));
                let lines: Vec<&str> = text.lines().collect();
                test_fn_line(&lines, name, &at);
            } else {
                let (page, line) = holder.rsplit_once(':').unwrap_or_else(|| panic!("{at}"));
                let line: usize = line.parse().unwrap_or_else(|_| panic!("{at}: line"));
                let text =
                    fs::read_to_string(root.join(page)).unwrap_or_else(|e| panic!("{at}: {e}"));
                let lines: Vec<&str> = text.lines().collect();
                assert!(
                    line >= 2 && line <= lines.len(),
                    "{at}: past the page's end"
                );
                assert_eq!(
                    lines[line - 1].trim(),
                    "```rust",
                    "{at}: not a ```rust fence"
                );
                assert_eq!(
                    lines[line - 2].trim(),
                    "<!-- verify-example -->",
                    "{at}: the example is not marked verify-example"
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn every_ported_test_names_the_python_test_it_was_written_from() {
    let root = root();
    for r in rows().iter().filter(|r| r.how == "ported") {
        let comment = format!("// Python: tests/python/{}", r.python_test);
        let named = r.holders.iter().any(|holder| {
            let Some((path, name)) = holder.split_once("::") else {
                return false;
            };
            let text = fs::read_to_string(root.join(path)).unwrap_or_default();
            let lines: Vec<&str> = text.lines().collect();
            let i = test_fn_line(&lines, name, holder);
            lines[i + 1..]
                .iter()
                .find(|l| !l.trim().is_empty())
                .is_some_and(|l| l.trim() == comment)
        });
        assert!(
            named,
            "line {}: no holder of {} opens with `{comment}`",
            r.line, r.python_test
        );
    }
}

#[test]
fn the_record_lists_every_python_test_and_no_other() {
    let dir = root().join("tests/python");
    let recorded: BTreeSet<String> = rows().into_iter().map(|r| r.python_test).collect();
    let present = python_tests(&dir);
    let missing: Vec<_> = present.difference(&recorded).collect();
    let extra: Vec<_> = recorded.difference(&present).collect();
    assert!(
        missing.is_empty(),
        "Python tests the record lacks: {missing:?}"
    );
    assert!(extra.is_empty(), "rows for no Python test: {extra:?}");
}

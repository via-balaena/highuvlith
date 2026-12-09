//! The documentation's fenced code blocks, and the output each records after it.
//!
//! One parser for both users: `build.rs` compiles every Rust block marked
//! `<!-- verify-example -->` into this crate's program, and `tests/doc_examples.rs` runs each
//! and compares what it prints with the output its page records. The rules are those
//! `tests/docs/test_site_examples.py` applies to Python blocks:
//!
//! - every fenced block of the language in `docs/**/*.md` and `README.md` is classified by an
//!   HTML comment on the line directly above its opening fence: `<!-- verify-example -->` runs
//!   it, `<!-- example-skip: <reason> -->` does not;
//! - a block's recorded output is a ```` ```text ```` fence after it, inside a
//!   `??? success "Output"` admonition or bare (optionally after an `Output:` line);
//! - printed text must match it, with every number within 0.02 or 3 % of the recorded one.
//!
//! While a page holds a Python example and its Rust port, the Rust block sits directly above
//! the Python one and the output after them is shared: a Rust block followed directly by a
//! classified Python block at its indentation skips that block before looking for the output.

use std::path::{Path, PathBuf};

/// How a block is classified by the line directly above its opening fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `<!-- verify-example -->`: run, and its recorded output checked.
    Verify,
    /// `<!-- example-skip: <reason> -->`: not run.
    Skip,
    /// Neither: a test fails until it is classified.
    Unclassified,
}

/// One fenced code block of a documentation file.
#[derive(Clone, Debug)]
pub struct Block {
    /// The file, relative to the repository root, with `/` separators.
    pub path: String,
    /// 1-based line of the opening fence.
    pub line: usize,
    /// 0-based index of the closing fence's line (the file's line count if it is unclosed).
    pub end: usize,
    /// The opening fence's indentation.
    pub indent: String,
    pub kind: Kind,
    /// The code, without the fence's indentation and dedented, ending in a newline.
    pub code: String,
}

impl Block {
    /// `path:line`, the name the program, the test and the Python twin check use.
    pub fn id(&self) -> String {
        format!("{}:{}", self.path, self.line)
    }
}

/// A block's recorded output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    /// The text between the ```` ```text ```` fence and its closing fence, without their
    /// indentation and without trailing whitespace.
    pub text: String,
}

/// `docs/**/*.md` in sorted order, then `README.md`.
pub fn doc_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_markdown(&root.join("docs"), &mut files);
    files.sort();
    files.push(root.join("README.md"));
    files
}

fn collect_markdown(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_markdown(&path, out);
        } else if path.extension().is_some_and(|e| e == "md") {
            out.push(path);
        }
    }
}

/// The text of a page. A page that is not UTF-8 stops the caller, rather than lose its
/// examples.
pub fn read_page(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {} as UTF-8: {e}", path.display()))
}

/// `path` relative to `root`, with `/` separators.
pub fn relative(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// The indentation of `line` if it opens a fence of `lang` (```` ```lang ````, nothing after).
fn fence_indent<'a>(line: &'a str, lang: &str) -> Option<&'a str> {
    let rest = line.trim_start_matches([' ', '\t']);
    let indent = &line[..line.len() - rest.len()];
    let after = rest.strip_prefix("```")?.strip_prefix(lang)?;
    after.trim().is_empty().then_some(indent)
}

/// `<!-- word ... -->` alone on a line: the comment's text, trimmed.
fn comment(line: &str) -> Option<&str> {
    let inner = line
        .trim_start_matches([' ', '\t'])
        .strip_prefix("<!--")?
        .trim_end()
        .strip_suffix("-->")?;
    Some(inner.trim())
}

fn classify(line: &str) -> Kind {
    match comment(line) {
        Some("verify-example") => Kind::Verify,
        Some(c)
            if c.strip_prefix("example-skip:")
                .is_some_and(|r| !r.trim().is_empty()) =>
        {
            Kind::Skip
        }
        _ => Kind::Unclassified,
    }
}

/// Leading whitespace of `line`.
fn leading(line: &str) -> &str {
    &line[..line.len() - line.trim_start_matches([' ', '\t']).len()]
}

/// Remove the whitespace every non-blank line starts with (Python's `textwrap.dedent`).
fn dedent(lines: &[&str]) -> String {
    let common = lines
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| leading(l))
        .reduce(|a, b| {
            let n = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
            &a[..n]
        })
        .unwrap_or("");
    lines
        .iter()
        .map(|l| {
            if l.trim().is_empty() {
                ""
            } else {
                &l[common.len()..]
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Every fenced block of `lang` in `text`, the contents of the file `path`.
pub fn extract(path: &str, text: &str, lang: &str) -> Vec<Block> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let Some(indent) = fence_indent(lines[i], lang) else {
            i += 1;
            continue;
        };
        let close = format!("{indent}```");
        let mut j = i + 1;
        while j < lines.len() && lines[j].trim_end() != close {
            j += 1;
        }
        let kind = if i > 0 {
            classify(lines[i - 1])
        } else {
            Kind::Unclassified
        };
        let body: Vec<&str> = lines[i + 1..j]
            .iter()
            .map(|l| {
                l.strip_prefix(indent)
                    .unwrap_or_else(|| l.trim_start_matches([' ', '\t']))
            })
            .collect();
        blocks.push(Block {
            path: path.to_string(),
            line: i + 1,
            end: j,
            indent: indent.to_string(),
            kind,
            code: dedent(&body) + "\n",
        });
        i = j + 1;
    }
    blocks
}

fn skip_blank(lines: &[&str], mut k: usize) -> usize {
    while k < lines.len() && lines[k].trim().is_empty() {
        k += 1;
    }
    k
}

/// Past the Python twin that shares `block`'s output, if one follows it.
fn skip_twin(lines: &[&str], k: usize, block: &Block) -> usize {
    // A classified Python block at the same indentation, directly after the Rust one.
    if k + 1 < lines.len()
        && classify(lines[k]) != Kind::Unclassified
        && leading(lines[k]) == block.indent
        && fence_indent(lines[k + 1], "python") == Some(block.indent.as_str())
    {
        let close = format!("{}```", block.indent);
        let mut j = k + 2;
        while j < lines.len() && lines[j].trim_end() != close {
            j += 1;
        }
        return skip_blank(lines, j + 1);
    }
    k
}

/// The output recorded after `block` in `lines`, the lines of its file.
pub fn find_output(lines: &[&str], block: &Block) -> Option<Output> {
    let mut k = skip_blank(lines, block.end + 1);
    k = skip_blank(lines, skip_twin(lines, k, block));
    let line = *lines.get(k)?;
    let at = leading(line);
    if at != block.indent {
        return None;
    }
    let indent = if line[at.len()..].trim_end() == "??? success \"Output\""
        || line[at.len()..].trim_end() == "???+ success \"Output\""
    {
        k = skip_blank(lines, k + 1);
        format!("{at}    ")
    } else {
        // An `Output:` or `Output (note):` line before a bare fence (`LEADIN_RE`).
        let rest = &line[at.len()..];
        let leadin = rest.strip_prefix("Output").is_some_and(|after| {
            !after.starts_with(|c: char| c.is_alphanumeric() || c == '_')
                && !after.contains('`')
                && after.trim_end().ends_with(':')
        });
        if leadin {
            k = skip_blank(lines, k + 1);
        }
        at.to_string()
    };
    if lines.get(k)?.trim_end() != format!("{indent}```text") {
        return None;
    }
    let close = format!("{indent}```");
    let mut j = k + 1;
    while j < lines.len() && lines[j].trim_end() != close {
        j += 1;
    }
    let body: Vec<&str> = lines[k + 1..j]
        .iter()
        .map(|l| {
            l.strip_prefix(indent.as_str())
                .unwrap_or_else(|| l.trim_start())
        })
        .collect();
    Some(Output {
        text: body.join("\n").trim_end().to_string(),
    })
}

/// Printed numbers may differ from the recorded ones by this much (absolute, relative) before
/// the page must be regenerated: `test_site_examples.py`'s `ABS_TOL, REL_TOL`.
pub const ABS_TOL: f64 = 0.02;
pub const REL_TOL: f64 = 0.03;

/// The numbers in `s`, as `test_site_examples.py`'s `NUM_RE` finds them
/// (`[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?`), each with its byte range.
pub fn numbers(s: &str) -> Vec<(std::ops::Range<usize>, f64)> {
    let b = s.as_bytes();
    let digits = |mut p: usize| {
        while p < b.len() && b[p].is_ascii_digit() {
            p += 1;
        }
        p
    };
    let mut found = Vec::new();
    let mut p = 0;
    while p < b.len() {
        let start = p;
        let mut q = p;
        if b[q] == b'+' || b[q] == b'-' {
            q += 1;
        }
        let mantissa_end = if q < b.len() && b[q].is_ascii_digit() {
            let mut e = digits(q);
            if e < b.len() && b[e] == b'.' {
                e = digits(e + 1);
            }
            Some(e)
        } else if q + 1 < b.len() && b[q] == b'.' && b[q + 1].is_ascii_digit() {
            Some(digits(q + 1))
        } else {
            None
        };
        let Some(mut e) = mantissa_end else {
            p += s[p..].chars().next().map_or(1, char::len_utf8);
            continue;
        };
        if e < b.len() && (b[e] == b'e' || b[e] == b'E') {
            let mut x = e + 1;
            if x < b.len() && (b[x] == b'+' || b[x] == b'-') {
                x += 1;
            }
            if x < b.len() && b[x].is_ascii_digit() {
                e = digits(x);
            }
        }
        let value = s[start..e].parse::<f64>().unwrap_or(f64::NAN);
        found.push((start..e, value));
        p = e;
    }
    found
}

/// `s` with runs of whitespace made single spaces and every number made `#`.
pub fn skeleton(s: &str) -> String {
    let joined = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    let mut last = 0;
    for (range, _) in numbers(&joined) {
        out.push_str(&joined[last..range.start]);
        out.push('#');
        last = range.end;
    }
    out.push_str(&joined[last..]);
    out
}

/// The same text line by line, with every printed number within [`ABS_TOL`] or [`REL_TOL`] of
/// the recorded one: `test_site_examples.py`'s `outputs_match`.
pub fn outputs_match(expected: &str, actual: &str) -> bool {
    let exp: Vec<&str> = expected.trim().lines().collect();
    let act: Vec<&str> = actual.trim().lines().collect();
    exp.len() == act.len()
        && exp.iter().zip(&act).all(|(e, a)| {
            skeleton(e) == skeleton(a)
                && numbers(e)
                    .iter()
                    .zip(numbers(a))
                    .all(|((_, x), (_, y))| (x - y).abs() <= ABS_TOL.max(REL_TOL * x.abs()))
        })
}

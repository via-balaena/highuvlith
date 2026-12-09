//! End-to-end: every `examples/*.toml` runs through the `highuvlith` binary
//! (the subcommand is chosen by the config's tables: `[deep]` → `deep`,
//! `[optimize]` → `optimize`, otherwise `simulate`), plus the commands that
//! `docs/cli.md` documents without a config (`sources`, `materials`) and the
//! config-driven `sweep` / `throughput`.
//!
//! Every example runs with its own settings except `volumetric.toml`, whose
//! 128² × 32 level-set volume takes ~90 s in a debug build: the test runs a
//! copy with a 32² × 8 volume (same field, same physics keys).

use std::path::{Path, PathBuf};
use std::process::Command;

fn examples_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

fn scratch_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("highuvlith-cli-examples-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run the binary; panic with its stderr unless it succeeds. Returns (stdout, stderr).
fn run(args: &[&str]) -> (String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_highuvlith"))
        .args(args)
        .output()
        .expect("failed to start highuvlith");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        out.status.success(),
        "highuvlith {} failed:\n{stderr}",
        args.join(" ")
    );
    (stdout, stderr)
}

/// The subcommand an example is meant for.
fn subcommand(text: &str) -> &'static str {
    let has = |table: &str| text.lines().any(|l| l.trim() == format!("[{table}]"));
    if has("deep") {
        "deep"
    } else if has("optimize") {
        "optimize"
    } else {
        "simulate"
    }
}

/// Reduced-size copies for the examples too slow for a debug test build.
fn test_copy(name: &str, text: &str) -> Option<String> {
    if name != "volumetric.toml" {
        return None;
    }
    let mut doc: toml::Table = text.parse().unwrap();
    let grid = doc["grid"].as_table_mut().unwrap();
    // 32 × 18.75 nm = 600 nm: the example's field (two 300 nm pitches).
    grid.insert("size".into(), toml::Value::Integer(32));
    grid.insert("pixel_nm".into(), toml::Value::Float(18.75));
    doc["deep"]
        .as_table_mut()
        .unwrap()
        .insert("nz".into(), toml::Value::Integer(8));
    Some(toml::to_string(&doc).unwrap())
}

fn run_example(name: &str) {
    let path = examples_dir().join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
    let cmd = subcommand(&text);
    let dir = scratch_dir();
    let config = match test_copy(name, &text) {
        Some(reduced) => {
            let p = dir.join(name);
            std::fs::write(&p, reduced).unwrap();
            p
        }
        None => path,
    };
    let json_path = dir.join(name.replace(".toml", ".json"));
    let (_, stderr) = run(&[
        cmd,
        "--config",
        config.to_str().unwrap(),
        "--output",
        json_path.to_str().unwrap(),
    ]);
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap())
            .unwrap_or_else(|e| panic!("{name}: output is not JSON: {e}"));
    assert!(json.is_object(), "{name}: JSON output is not an object");
    if cmd == "simulate" {
        // Bright-field sanity: no dark-field warning, and the image is
        // normalized to the clear field (a mostly blocked zero order shows up
        // as I_max far above the coherent-ringing ~1.3 of a 1:1 grating).
        assert!(!stderr.contains("dark-field"), "{name}:\n{stderr}");
        assert_eq!(json["dark_field_imaging"], false, "{name}");
        let i_max = json["i_max"].as_f64().unwrap();
        assert!(i_max < 1.5, "{name}: I_max {i_max} (zero order blocked?)");
        // What the kept kernels image a clear mask to: reported in the JSON
        // and on stderr, in (0, 1].
        let captured = json["captured_clear_field"].as_f64().unwrap();
        assert!(
            captured > 0.0 && captured <= 1.0 + 1e-9,
            "{name}: captured clear field {captured}"
        );
        assert!(
            stderr.contains(&format!("a clear mask images to {captured:.4}")),
            "{name}:\n{stderr}"
        );
        // The truncation bound, a bound on how far any pixel can differ from
        // the every-kernel image: in the JSON and on stderr, or null where
        // the randomized solver made the set (no example's set;
        // simulate_says_when_a_set_has_no_bound makes one).
        match json["truncation_error_bound"].as_f64() {
            Some(bound) => {
                assert!(bound >= 0.0, "{name}: bound {bound}");
                assert!(
                    stderr.contains(&format!("every pixel is within {bound:.3e} of the image")),
                    "{name}:\n{stderr}"
                );
            }
            None => {
                assert!(json["truncation_error_bound"].is_null(), "{name}");
                assert!(
                    stderr.contains("no bound on the truncation error"),
                    "{name}:\n{stderr}"
                );
            }
        }
        // Contrast between the pixels where the grid holds the image: that of
        // the extremes reported, above the pixels' own (by 8.5e-6 at the
        // least among the examples run here, sim_entangled's), and printed
        // beside it.
        let contrast = json["contrast"].as_f64().unwrap();
        let at_pixels = json["contrast_of_pixels"].as_f64().unwrap();
        if json["contrast_between_pixels"].as_bool().unwrap() {
            assert!(json["contrast_pixels_only_reason"].is_null(), "{name}");
            let i_min = json["i_min"].as_f64().unwrap();
            assert!(
                (contrast - (i_max - i_min) / (i_max + i_min)).abs() < 1e-12,
                "{name}: {contrast}"
            );
            assert!(
                contrast > at_pixels + 1e-6,
                "{name}: {contrast} vs {at_pixels}"
            );
            assert!(
                stderr.contains(&format!(
                    "Contrast:  {contrast:.4} (between the pixels; at the pixels {at_pixels:.4})"
                )),
                "{name}:\n{stderr}"
            );
        } else {
            assert_eq!(contrast, at_pixels, "{name}");
            let why = json["contrast_pixels_only_reason"].as_str().unwrap();
            assert!(
                stderr.contains(&format!("(at the pixels only: {why}, so the image")),
                "{name}:\n{stderr}"
            );
        }
    }
}

macro_rules! example_tests {
    ($($test:ident => $file:literal,)*) => {
        $(
            #[test]
            fn $test() {
                run_example($file);
            }
        )*
        const EXAMPLES: &[&str] = &[$($file),*];
    };
}

example_tests! {
    grayscale => "grayscale.toml",
    interference => "interference.toml",
    liga => "liga.toml",
    optimize_ilt => "optimize_ilt.toml",
    optimize_opc => "optimize_opc.toml",
    optimize_sadp => "optimize_sadp.toml",
    optimize_sraf => "optimize_sraf.toml",
    sim => "sim.toml",
    sim_arf => "sim_arf.toml",
    sim_betatron => "sim_betatron.toml",
    sim_dpp => "sim_dpp.toml",
    sim_entangled => "sim_entangled.toml",
    sim_hg_gline => "sim_hg_gline.toml",
    sim_hg_iline => "sim_hg_iline.toml",
    sim_hhg => "sim_hhg.toml",
    sim_ics => "sim_ics.toml",
    sim_krf => "sim_krf.toml",
    sim_lpa_fel => "sim_lpa_fel.toml",
    sim_lpp_gd => "sim_lpp_gd.toml",
    sim_lpp_sn => "sim_lpp_sn.toml",
    sim_smith_purcell => "sim_smith_purcell.toml",
    sim_ssmb => "sim_ssmb.toml",
    sim_sxrl => "sim_sxrl.toml",
    sim_synchrotron => "sim_synchrotron.toml",
    sim_xfel => "sim_xfel.toml",
    sim_xfel_cw_sc => "sim_xfel_cw_sc.toml",
    sim_xfel_erl => "sim_xfel_erl.toml",
    sim_xray_tube => "sim_xray_tube.toml",
    talbot => "talbot.toml",
    volumetric => "volumetric.toml",
}

/// A new example file must be added to the list above.
#[test]
fn every_example_is_covered() {
    let mut on_disk: Vec<String> = std::fs::read_dir(examples_dir())
        .unwrap()
        .filter_map(|e| {
            let name = e.unwrap().file_name().to_string_lossy().to_string();
            name.ends_with(".toml").then_some(name)
        })
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = EXAMPLES.iter().map(|s| s.to_string()).collect();
    listed.sort();
    assert_eq!(on_disk, listed);
}

#[test]
fn sweep_writes_bossung_and_ed_window() {
    let dir = scratch_dir();
    let out = dir.join("sweep.json");
    let config = examples_dir().join("sim.toml");
    run(&[
        "sweep",
        "--config",
        config.to_str().unwrap(),
        "--focus-range",
        "-100,100,3",
        "--dose-range",
        "25,35,3",
        "--output",
        out.to_str().unwrap(),
    ]);
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert!(json.is_object());
}

/// The sweep `docs/cli.md` shows: over ±150 nm the line is in spec from end
/// to end, so the depth of focus at size is printed "≥ 300.0 nm" with a line
/// saying to widen the scan, while the DOF@5 %EL rectangle ends inside it.
/// Over ±300 nm the same interval (at −200 nm no swept dose prints) has
/// no "≥".
#[test]
fn sweep_marks_a_depth_of_focus_the_scan_cut_short() {
    let dir = scratch_dir();
    let config = examples_dir().join("sim_arf.toml");
    let sweep = |range: &str, name: &str| {
        let out = dir.join(name);
        run(&[
            "sweep",
            "--config",
            config.to_str().unwrap(),
            "--focus-range",
            range,
            "--dose-range",
            "20,40,5",
            "--output",
            out.to_str().unwrap(),
        ])
        .1
    };
    let cut = sweep("-150,150,7", "cut.json");
    assert!(cut.contains("  DOF (at size):  ≥ 300.0 nm\n"), "{cut}");
    assert!(
        cut.contains("  DOF @ 5% EL:    258.4 nm (focus -128.1…130.3 nm"),
        "{cut}"
    );
    assert!(
        cut.contains("  ≥: in spec at an end of the focus scan (-150.0…150.0 nm)"),
        "{cut}"
    );
    let wide = sweep("-300,300,13", "wide.json");
    assert!(wide.contains("  DOF (at size):  300.0 nm\n"), "{wide}");
    assert!(!wide.contains('≥'), "{wide}");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("wide.json")).unwrap()).unwrap();
    let at_200: Vec<&serde_json::Value> = json["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["focus_nm"].as_f64() == Some(-200.0))
        .collect();
    assert_eq!(at_200.len(), 5);
    assert!(at_200.iter().all(|r| r["cd_nm"].is_null()), "{at_200:?}");
}

#[test]
fn simulate_says_why_its_contrast_is_the_pixels() {
    // The examples whose contrast is the pixels' (liga, sim_betatron,
    // sim_xray_tube) have a `[deep]` table, so `run_example` runs them
    // through `deep` and never checks this. This runs `simulate` on sim.toml
    // with a 45 nm pixel, coarser than the limit the reason gives.
    let dir = scratch_dir();
    let text = std::fs::read_to_string(examples_dir().join("sim.toml")).unwrap();
    let mut doc: toml::Table = text.parse().unwrap();
    let grid = doc["grid"].as_table_mut().unwrap();
    grid.insert("size".into(), toml::Value::Integer(16));
    grid.insert("pixel_nm".into(), toml::Value::Float(45.0));
    let config = dir.join("coarse.toml");
    std::fs::write(&config, toml::to_string(&doc).unwrap()).unwrap();
    let out = dir.join("coarse.json");
    let (_, stderr) = run(&[
        "simulate",
        "--config",
        config.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]);
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(json["contrast_between_pixels"], false, "{json}");
    assert_eq!(json["contrast"], json["contrast_of_pixels"], "{json}");
    let why = json["contrast_pixels_only_reason"].as_str().unwrap();
    let limit: f64 = why
        .strip_prefix("the pixel is not under 1/(2·band) = ")
        .and_then(|t| t.strip_suffix(" nm"))
        .unwrap_or_else(|| panic!("{why}"))
        .parse()
        .unwrap();
    assert!(limit < 45.0, "{why}");
    assert!(
        stderr.contains(&format!(
            "(at the pixels only: {why}, so the image between them is not known)"
        )),
        "{stderr}"
    );
}

#[test]
fn simulate_says_when_a_set_has_no_bound() {
    // No example reaches the randomized solver, so `run_example` never
    // checks its line. This runs `simulate` on sim.toml with a fixed count
    // of 8 on a 3.6 µm field sampled 48 source points across: more points
    // than the dense limit of 1536 (the run prints how many), and more mask
    // frequencies, so the randomized solver makes the set and it has no
    // bound.
    let dir = scratch_dir();
    let text = std::fs::read_to_string(examples_dir().join("sim.toml")).unwrap();
    let mut doc: toml::Table = text.parse().unwrap();
    let grid = doc["grid"].as_table_mut().unwrap();
    grid.insert("size".into(), toml::Value::Integer(64));
    grid.insert("pixel_nm".into(), toml::Value::Float(56.25));
    let mut imaging = toml::Table::new();
    imaging.insert("max_kernels".into(), toml::Value::Integer(8));
    imaging.insert("source_points_per_axis".into(), toml::Value::Integer(48));
    doc.insert("imaging".into(), toml::Value::Table(imaging));
    let config = dir.join("no-bound.toml");
    std::fs::write(&config, toml::to_string(&doc).unwrap()).unwrap();
    let out = dir.join("no-bound.json");
    let (_, stderr) = run(&[
        "simulate",
        "--config",
        config.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]);
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert!(json["truncation_error_bound"].is_null(), "{json}");
    assert_eq!(json["num_kernels"], 8, "{json}");
    let points: usize = stderr
        .lines()
        .find_map(|l| l.strip_prefix("Engine:  8 SOCS kernels ("))
        .and_then(|l| l.split(", ").nth(1))
        .and_then(|l| l.strip_suffix(" source points"))
        .unwrap_or_else(|| panic!("{stderr}"))
        .parse()
        .unwrap();
    assert!(points > 1536, "{points} source points");
    assert!(
        stderr.contains(
            "Kernels: no bound on the truncation error (the randomized eigensolver made this set)"
        ),
        "{stderr}"
    );
    assert!(!stderr.contains("every pixel is within"), "{stderr}");
}

#[test]
fn simulate_and_sweep_note_unread_subcommand_tables() {
    let dir = scratch_dir();
    let text = std::fs::read_to_string(examples_dir().join("sim.toml")).unwrap();
    let config = dir.join("sim_with_throughput.toml");
    std::fs::write(
        &config,
        format!("{text}\n[throughput]\npreset = \"refractive\"\n"),
    )
    .unwrap();
    let (_, stderr) = run(&["simulate", "--config", config.to_str().unwrap()]);
    assert!(
        stderr.contains("note: [throughput] is not read by simulate (ignored"),
        "{stderr}"
    );
    let (_, stderr) = run(&[
        "sweep",
        "--config",
        config.to_str().unwrap(),
        "--focus-range",
        "0,0,1",
    ]);
    assert!(
        stderr.contains("note: [throughput] is not read by sweep"),
        "{stderr}"
    );
    let (_, stderr) = run(&[
        "simulate",
        "--config",
        examples_dir().join("sim.toml").to_str().unwrap(),
    ]);
    assert!(!stderr.contains("is not read by"), "{stderr}");
}

#[test]
fn throughput_json() {
    let config = examples_dir().join("sim_lpp_sn.toml");
    let (stdout, _) = run(&["throughput", "--config", config.to_str().unwrap(), "--json"]);
    let json: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(json.is_object());
}

#[test]
fn sources_and_materials_commands() {
    let (stdout, _) = run(&["sources", "--json"]);
    let json: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(json.as_array().is_some_and(|a| a.len() >= 40));
    run(&["sources"]);
    run(&["sources", "--family", "xray_tube"]);
    run(&["materials"]);
    run(&["materials", "--name", "CaF2", "--wavelength", "157.63"]);
    let (stdout, _) = run(&["materials", "--multilayer", "mo_si", "--json"]);
    let json: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(json.is_object());
}

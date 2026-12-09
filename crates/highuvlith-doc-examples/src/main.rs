//! The documentation's Rust examples as one program.
//!
//! `highuvlith-doc-examples <path:line>` runs the example whose fence opens on that line, and
//! `highuvlith-doc-examples --list` prints every example's `path:line`, and
//! `highuvlith-doc-examples --source <path:line>` the code that example was compiled from. An
//! example that returns an error exits 1 with the error on stderr; one that panics exits 101.

use std::process::ExitCode;

include!(concat!(env!("OUT_DIR"), "/examples.rs"));

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [flag] if flag == "--list" => {
            for (id, _) in EXAMPLES {
                println!("{id}");
            }
            ExitCode::SUCCESS
        }
        [flag, id] if flag == "--source" => match SOURCES.iter().find(|(name, _)| name == id) {
            Some((_, code)) => {
                print!("{code}");
                ExitCode::SUCCESS
            }
            None => {
                eprintln!("no Rust example opens on {id}; --list prints them");
                ExitCode::from(2)
            }
        },
        [id] => match EXAMPLES.iter().find(|(name, _)| name == id) {
            Some((_, example)) => match example() {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("{id}: {e}");
                    ExitCode::FAILURE
                }
            },
            None => {
                eprintln!("no Rust example opens on {id}; --list prints them");
                ExitCode::from(2)
            }
        },
        _ => {
            eprintln!("usage: highuvlith-doc-examples <path:line> | --source <path:line> | --list");
            ExitCode::from(2)
        }
    }
}

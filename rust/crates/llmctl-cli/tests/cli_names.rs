//! The permanent and compatibility names expose the same native CLI.
//! These checks need no daemon, socket listener, SSH, or installed executable.

use std::process::{Command, Output};

const BINARIES: [&str; 2] = [
    env!("CARGO_BIN_EXE_llmctl"),
    env!("CARGO_BIN_EXE_llmctl-next"),
];

fn run(binary: &str, args: &[&str]) -> Output {
    let empty_path = tempfile::tempdir().expect("empty executable search path");
    Command::new(binary)
        .args(args)
        // Neither name may depend on finding its counterpart or a shim.
        .env("PATH", empty_path.path())
        .output()
        .expect("run native CLI")
}

#[test]
fn both_native_names_report_the_permanent_name_and_version() {
    for binary in BINARIES {
        let output = run(binary, &["--version"]);
        assert!(output.status.success(), "{binary}: {output:?}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            format!("llmctl {}\n", env!("CARGO_PKG_VERSION"))
        );
        assert!(output.stderr.is_empty(), "{binary}: {output:?}");
    }
}

#[test]
fn both_native_names_show_canonical_help_and_data_directory_guidance() {
    for binary in BINARIES {
        let output = run(binary, &["--help"]);
        assert!(output.status.success(), "{binary}: {output:?}");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("Usage: llmctl "), "{text}");
        assert!(text.contains("$LLMCTL_DATA_DIR"), "{text}");
        assert!(text.contains("$LLMCTL_NEXT_DATA_DIR"), "{text}");
        assert!(text.contains("~/.local/state/llmctl/agent"), "{text}");
        assert!(text.contains("existing legacy state is reused"), "{text}");
        assert!(!text.contains("llmctl-next"), "{text}");

        let output = run(binary, &["lanes", "swap", "--help"]);
        assert!(output.status.success(), "{binary}: {output:?}");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("Usage: llmctl lanes swap "), "{text}");
        assert!(!text.contains("llmctl-next"), "{text}");
    }
}

#[test]
fn both_native_names_preserve_parse_errors_with_canonical_usage() {
    for binary in BINARIES {
        let output = run(binary, &["not-a-command"]);
        assert_eq!(output.status.code(), Some(2), "{binary}: {output:?}");
        assert!(output.stdout.is_empty());
        let text = String::from_utf8_lossy(&output.stderr);
        assert!(text.contains("Usage: llmctl "), "{text}");
        assert!(!text.contains("llmctl-next"), "{text}");
    }
}

#[test]
fn both_native_names_preserve_missing_daemon_failure_and_canonical_advice() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("missing.sock");
    for binary in BINARIES {
        let output = run(binary, &["--socket", socket.to_str().unwrap(), "status"]);
        assert_eq!(output.status.code(), Some(3), "{binary}: {output:?}");
        assert!(output.stdout.is_empty());
        let text = String::from_utf8_lossy(&output.stderr);
        assert!(text.contains("start one with `llmctl daemon`"), "{text}");
        assert!(!text.contains("llmctl-next daemon"), "{text}");
        assert!(!socket.exists(), "the CLI must not start a fallback daemon");
    }
}

#[test]
fn help_lists_serve_and_unserve() {
    for binary in BINARIES {
        let output = run(binary, &["--help"]);
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("  serve ") && text.contains("  unserve "), "{text}");
        let output = run(binary, &["serve", "--help"]);
        assert!(output.status.success(), "{binary}: {output:?}");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("Usage: llmctl serve [OPTIONS] <MODEL>") && text.contains("--dry-run"), "{text}");
    }
}

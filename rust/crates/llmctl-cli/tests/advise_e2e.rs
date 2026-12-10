//! `advise --json` end to end: samples injected into a temp agent's journal
//! and a lease that names nothing come back as findings, and the advisor
//! leaves the operation journal and intents untouched.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

struct Agent {
    child: Child,
    _dir: tempfile::TempDir,
    root: PathBuf,
    socket: PathBuf,
}

impl Drop for Agent {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start(lease: &std::path::Path, root: PathBuf, dir: tempfile::TempDir) -> Agent {
    let socket = root.join("control.sock");
    // No inventory.json: the agent writes its fake-engine sample inventory.
    let child = Command::new(env!("CARGO_BIN_EXE_llmctl-next"))
        .arg("--socket").arg(&socket).arg("--data-dir").arg(&root).arg("daemon")
        .env("LLMCTL_NEXT_LANE_LEASE", lease)
        .stdout(Stdio::null()).stderr(Stdio::null()).spawn().expect("spawn daemon");
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while std::os::unix::net::UnixStream::connect(&socket).is_err() {
        assert!(std::time::Instant::now() < deadline, "daemon did not come up");
        std::thread::sleep(Duration::from_millis(50));
    }
    Agent { child, _dir: dir, root, socket }
}

fn json(a: &Agent, args: &[&str]) -> serde_json::Value {
    let out = Command::new(env!("CARGO_BIN_EXE_llmctl-next"))
        .arg("--socket").arg(&a.socket).args(args).output().expect("run llmctl-next");
    let (o, e) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "{args:?}: {o}{e}");
    serde_json::from_str(&o).unwrap_or_else(|err| panic!("{args:?}: {err}: {o}"))
}

#[test]
fn advise_reports_injected_evidence_and_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let now = chrono::Utc::now();
    let lease = root.join("lane-lease.json");
    std::fs::write(
        &lease,
        serde_json::json!({"holder": "longjob", "pid": std::process::id(), "unit": "", "lanes": [],
                           "updated": now.timestamp() as f64})
        .to_string(),
    )
    .unwrap();
    let a = start(&lease, root, dir);

    // Ten ticks of an under-driven engine on the sample workload `big`
    // (gpus 0,1): 108 tok/s, one running request in 3 of 10, KV 5%, 317 W.
    // The socket answers before the journal is open: one served request first.
    let before_ops = json(&a, &["ops", "--json"]);
    let db = rusqlite::Connection::open(a.root.join("ops.sqlite3")).unwrap();
    db.busy_timeout(Duration::from_secs(5)).unwrap();
    for i in 0..10i64 {
        let ts = (now - chrono::Duration::seconds(60 * (10 - i)))
            .to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
        let engine = serde_json::json!({
            "running": if i % 4 == 0 { 1.0 } else { 0.0 }, "waiting": 0.0, "kv_usage": 0.05,
            "gen_tokens": 1.0e6 + 6480.0 * i as f64, "e2e_count": 6.0 * i as f64, "gpus": [0, 1],
            "kv_pool_tokens": 347430.0, "kv_max_concurrency": 2.65
        });
        let card = |idx: u32| serde_json::json!({"index": idx, "power_w": 158.5, "util_pct": 99.0,
                                                  "mem_used_mib": 31000.0, "mem_total_mib": 32607.0});
        let host = serde_json::json!({"gpus": [card(0), card(1)], "ram_available_kib": 100u64 << 20,
                                      "ram_total_kib": 128u64 << 20});
        for (w, p) in [("big", engine), ("", host)] {
            db.execute("INSERT INTO samples(ts, workload, payload) VALUES(?1, ?2, ?3)",
                rusqlite::params![ts, w, p.to_string()]).unwrap();
        }
    }
    drop(db);

    let report = json(&a, &["advise", "--json", "--window", "30m"]);
    assert_eq!(report["window_secs"], 1800);
    assert_eq!(report["samples"], 20);
    let findings = report["findings"].as_array().unwrap();
    let ids: Vec<&str> = findings.iter().map(|f| f["id"].as_str().unwrap()).collect();
    assert_eq!(ids[0], "lease_names_nothing", "{report:#}");
    for id in ["under_driven", "vram_overreserved", "util_misleading", "energy"] {
        assert!(ids.contains(&id), "{id} missing: {report:#}");
    }
    let ud = findings.iter().find(|f| f["id"] == "under_driven").unwrap();
    assert_eq!(ud["workload"], "big");
    assert!(ud["evidence"][0].as_str().unwrap().starts_with("108 gen tok/s"), "{ud:#}");
    assert!(ud["suggestion"].as_str().unwrap().starts_with("outside llmctl:"));
    let lease_f = &findings[0];
    assert_eq!(lease_f["severity"], "critical");
    assert!(lease_f["evidence"][0].as_str().unwrap().contains("held by longjob"), "{lease_f:#}");

    let text = Command::new(env!("CARGO_BIN_EXE_llmctl-next"))
        .arg("--socket").arg(&a.socket).args(["advise", "--window", "30m"]).output().unwrap();
    let text = String::from_utf8_lossy(&text.stdout);
    assert!(text.contains("recommend only, nothing was changed") && text.contains("[CRITICAL]"), "{text}");
    assert!(text.contains("  → outside llmctl: the lease producer (longjob"), "{text}");

    // A window that ends before the samples sees none of them (the lease stays).
    let short = json(&a, &["advise", "--json", "--window", "60"]);
    assert_eq!(short["samples"], 0, "{short:#}");

    // Recommend only: no operation was admitted.
    assert_eq!(json(&a, &["ops", "--json"]), before_ops);
}

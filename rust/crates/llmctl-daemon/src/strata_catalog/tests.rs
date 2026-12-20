use super::*;
use llmctl_core::{ExecCommand, HostId, LaunchDefinition};
use serde_json::json;
use tempfile::tempdir;

fn model(path: &Path, arch: &str, tensors: u64) {
    let mut bytes = Vec::from(*b"GGUF");
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(tensors.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(20u64.to_le_bytes());
    bytes.extend(b"general.architecture");
    bytes.extend(8u32.to_le_bytes());
    bytes.extend((arch.len() as u64).to_le_bytes());
    bytes.extend(arch.as_bytes());
    fs::write(path, bytes).unwrap();
}

#[test]
fn settings_services_and_weights_join_by_path_even_before_first_run() {
    let tmp = tempdir().unwrap();
    let data = tmp.path().join("library");
    let models = data.join("models");
    let install = tmp.path().join("installer");
    fs::create_dir_all(&models).unwrap();
    fs::create_dir(&install).unwrap();
    for name in ["atomic", "unsloth", "never-run", "mmproj"] {
        model(&models.join(format!("{name}.gguf")), "qwen4exp", 23);
    }
    model(
        &models.join("incomplete-00001-of-00002.gguf"),
        "deepseek41",
        3,
    );
    model(&models.join("split-00001-of-00002.gguf"), "qwen4exp", 0);
    model(&models.join("split-00002-of-00002.gguf"), "qwen4exp", 35);
    model(&models.join("llama.gguf"), "llama", 9);
    for (name, file) in [
        ("first", "atomic"),
        ("second", "unsloth"),
        ("retuned", "unsloth"),
    ] {
        fs::write(install.join(format!("{name}.json")), json!({
            "model_name": "shared-id", "exe":"strata", "cwd":models, "args":["--native", format!("{file}.gguf")]
        }).to_string()).unwrap();
    }
    let mut inv = crate::app::sample_inventory(&HostId::new("workstation").unwrap());
    let w = &mut inv.workloads[0];
    w.engine_kind = EngineKind::Strata;
    let launch = LaunchDefinition {
        working_directory: Some(display(&install)),
        exec_start: vec![ExecCommand {
            path: "strata".into(),
            argv: vec!["strata".into(), "--config=second.json".into()],
            ignore_errors: false,
        }],
        ..Default::default()
    };
    w.ownership = Ownership::Managed {
        definition: Box::new(launch),
        digest: String::new(),
        adopted_at: chrono::Utc::now(),
        provenance: vec![],
        service_file: None,
        version: None,
        definition_schema: 2,
        pending_apply: None,
    };
    let mut sources = Sources::default();
    sources.settings(Settings {
        installs: vec![install],
        data_dir: Some(data),
    });
    sources.inventory(&inv);
    let rows = variants(sources);
    assert_eq!(rows.len(), 4);
    let find = |suffix: &str| rows.iter().find(|r| r.weights.ends_with(suffix)).unwrap();
    assert!(find("atomic.gguf").workloads.is_empty());
    assert_eq!(find("unsloth.gguf").workloads, ["coder"]);
    assert_eq!(find("unsloth.gguf").configs.len(), 2);
    assert_eq!(
        rows.iter()
            .filter(|r| r.served_name.as_deref() == Some("shared-id"))
            .count(),
        2
    );
    assert!(find("never-run.gguf").configs.is_empty());
    assert!(find("split-00001-of-00002.gguf").configs.is_empty());
}

#[test]
fn pack_references_do_not_turn_the_same_weights_into_a_setup_candidate() {
    let tmp = tempdir().unwrap();
    let library = tmp.path().join("models");
    let pack = library.join("pack");
    fs::create_dir_all(&pack).unwrap();
    let weights = library.join("maya.gguf");
    model(&weights, "glm5-next", 16);
    fs::write(
        pack.join("ds4.txt"),
        format!("model_dir {}\n", library.display()),
    )
    .unwrap();
    fs::write(
        pack.join("tensors.txt"),
        "file 0 maya.gguf\nt tensor info\n",
    )
    .unwrap();
    let cfg = tmp.path().join("lane.json");
    fs::write(
        &cfg,
        json!({"model_name":"flash","exe":"strata","args":["--pack",pack]}).to_string(),
    )
    .unwrap();
    let load = || {
        let mut sources = Sources::default();
        sources.library(tmp.path());
        sources.configs.entry(cfg.clone()).or_default();
        variants(sources)
    };
    let rows = load();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].weights, display(&weights));
    assert_eq!(rows[0].configs.len(), 1);
    fs::write(
        pack.join("tensors.txt"),
        "file 0 maya.gguf\nfile 1 missing.gguf\n",
    )
    .unwrap();
    let rows = load();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].configs.is_empty());
}

#[test]
fn a_config_named_by_a_variable_is_found_beside_the_environment_file_and_basalt_adds_no_folder() {
    let tmp = tempdir().unwrap();
    let (install, services, other) = (tmp.path().join("strata"), tmp.path().join("services"), tmp.path().join("other"));
    let models = install.join("models");
    for d in [&models, &services, &other] {
        fs::create_dir_all(d).unwrap();
    }
    model(&models.join("flash.gguf"), "qwen4exp", 23);
    for dir in [&services, &other] {
        fs::write(dir.join("lane.json"), json!({
            "model_name": "flash", "exe": "strata", "cwd": models, "args": ["--native", "flash.gguf"]
        }).to_string()).unwrap();
    }
    let managed = |cwd: &Path, argv: &[&str], env: Option<&Path>| Ownership::Managed {
        definition: Box::new(LaunchDefinition {
            working_directory: Some(display(cwd)),
            exec_start: vec![ExecCommand { path: argv[0].into(), argv: argv.iter().map(|s| s.to_string()).collect(), ignore_errors: false }],
            environment_files: env.into_iter().map(|p| llmctl_core::EnvFileRef {
                path: display(p), optional: false, content_digest: String::new(),
            }).collect(),
            ..Default::default()
        }),
        digest: String::new(),
        adopted_at: chrono::Utc::now(),
        provenance: vec![],
        service_file: None,
        version: None,
        definition_schema: 2,
        pending_apply: None,
    };
    let mut inv = crate::app::sample_inventory(&HostId::new("workstation").unwrap());
    let mut basalt = inv.workloads[0].clone();
    inv.workloads[0].engine_kind = EngineKind::Strata;
    inv.workloads[0].ownership =
        managed(&install, &["python", "serve/server.py", "--config", "${STRATA_CONFIG}"], Some(&services.join("strata.env")));
    basalt.engine_kind = EngineKind::Basalt;
    let other_cfg = display(&other.join("basalt.json"));
    basalt.ownership = managed(&install, &["basalt", "serve", "--config", &other_cfg], None);
    inv.workloads.push(basalt);
    let mut sources = Sources::default();
    sources.inventory(&inv);
    let rows = variants(sources);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].configs, [display(&canonical(&services.join("lane.json")))]);
}

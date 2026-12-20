//! `llmctl models`: one list of every model on the fleet and in the cloud,
//! with where each is deployed and which gateway routes reach it. Reads only:
//! each agent's status, model lists, catalog and model ids, and the gateway
//! config. Nothing is stored and no agent endpoint is new.

use std::collections::BTreeMap;

use llmctl_client::inventory::{build, Deployment, Model, Route, CLOUD};
use llmctl_client::resolve::HostSnapshot;
use llmctl_client::ControlClient;
use llmctl_core::catalog::CatalogModel;
use llmctl_tui::gateway;

use super::{connect, enroll, Cli, CliError};
use crate::serve_cmd::snapshot;

#[derive(clap::Args, Clone)]
#[command(args_conflicts_with_subcommands = true)]
pub struct ModelsArgs {
    /// Keep the models with this text in any name: the model, a host, a
    /// service, an engine, a state or a route (`qwen`, `m5`, `cloud`, `lane`).
    pub query: Option<String>,
    /// Only what serves or is loaded now.
    #[arg(long)]
    pub serving: bool,
    #[arg(long)]
    pub json: bool,
    #[command(subcommand)]
    pub command: Option<ModelsCommand>,
}

#[derive(clap::Subcommand, Clone)]
pub enum ModelsCommand {
    /// One model: each deployment with its state, the command that starts
    /// it, and the gateway routes that reach it.
    Show {
        /// The model, or any of its names: an engine id, a lane or a route.
        name: String,
        #[arg(long)]
        json: bool,
    },
}

type HostAnswer = Result<(HostSnapshot, Vec<CatalogModel>), String>;

/// One host's models: what `serve` reads, plus the catalog records.
async fn ask(client: ControlClient, host: Option<String>) -> HostAnswer {
    let read = async {
        let snap = snapshot(&client, host.as_deref(), None).await?;
        // An agent without a catalog has no records.
        let rows = client.catalog_models(false).await.map(|c| c.models).unwrap_or_default();
        Ok::<_, llmctl_client::ClientError>((snap, rows))
    };
    // A host with many lanes makes several bounded reads; bound the whole ask too.
    let limit = super::remote_status_timeout() * 3;
    match tokio::time::timeout(limit, read).await {
        Ok(r) => r.map_err(|e| e.to_string()),
        Err(_) => Err(format!("no answer within {} s", limit.as_secs())),
    }
}

/// This host (or `--host`), then every enrolled host, asked at once.
async fn ask_hosts(cli: &Cli) -> Vec<(String, HostAnswer)> {
    let mut tasks = Vec::new();
    match connect(cli) {
        Ok(client) => tasks.push((cli.host.clone().unwrap_or_else(|| "this host".into()), tokio::spawn(ask(client, cli.host.clone())))),
        Err(e) => return vec![(cli.host.clone().unwrap_or_else(|| "this host".into()), Err(e.to_string()))],
    }
    if cli.host.is_none() {
        for h in enroll::load_hosts().hosts {
            tasks.push((h.name.clone(), tokio::spawn(ask(ControlClient::connect_bridge(&h.ssh_alias), Some(h.name)))));
        }
    }
    let mut out = Vec::new();
    for (host, task) in tasks {
        out.push((host, task.await.unwrap_or_else(|e| Err(format!("the ask failed: {e}")))));
    }
    out
}

pub(crate) async fn cmd_models(cli: &Cli, args: ModelsArgs) -> Result<u8, CliError> {
    let answers = ask_hosts(cli).await;
    let mut snapshots = Vec::new();
    let mut weights = BTreeMap::new();
    let mut not_asked = Vec::new();
    let mut local_name = None;
    for (i, (host, answer)) in answers.into_iter().enumerate() {
        match answer {
            Ok((snap, rows)) => {
                // The first ask is the local agent, unless --host sent it elsewhere.
                if i == 0 && cli.host.is_none() {
                    local_name = Some(snap.host.clone());
                }
                weights.insert(snap.host.clone(), rows);
                snapshots.push(snap);
            }
            Err(why) => not_asked.push((host, why)),
        }
    }
    // Only this host's own answer names it; with --host every command needs the flag.
    let local = local_name.as_deref().unwrap_or("");
    let notes: Vec<String> = snapshots.iter().flat_map(|s| s.notes.iter().map(move |n| format!("{}: {n}", s.host))).collect();
    let config = gateway::config_text();
    let gateway_host = if local.is_empty() { "workstation" } else { local };
    let routes: Vec<Route> = config.as_ref().map(|(_, t)| gateway::inventory_routes(t, gateway_host)).unwrap_or_default();
    let models = build(&snapshots, &weights, &routes, local);
    if snapshots.is_empty() && routes.is_empty() {
        for (host, why) in &not_asked {
            eprintln!("not asked: {host} ({why})");
        }
        eprintln!("error: no agent answered and no gateway config was found");
        return Ok(3);
    }
    let hosts: Vec<&str> = snapshots.iter().map(|s| s.host.as_str()).collect();
    let source = Source {
        hosts,
        not_asked: &not_asked,
        notes: &notes,
        config: config.as_ref().map(|(p, _)| p.display().to_string()),
        routes: &routes,
        // Nothing but this host was asked: say where the fleet list is.
        alone: cli.host.is_none() && enroll::load_hosts().hosts.is_empty() && config.is_none(),
    };
    match args.command {
        Some(ModelsCommand::Show { name, json }) => Ok(show(&models, &name, json, &source)),
        None => {
            let query = args.query.map(|q| q.to_lowercase());
            let serving = |state: &str| matches!(state, "Serving" | "Loaded");
            // --serving keeps the deployments in memory now, and the models that have one.
            let narrowed: Vec<Model> = models
                .iter()
                .filter(|m| query.as_deref().is_none_or(|q| m.matches(q)))
                .filter(|m| !args.serving || serving(&m.state))
                .map(|m| Model {
                    deployments: m.deployments.iter().filter(|d| !args.serving || serving(&d.state)).cloned().collect(),
                    ..m.clone()
                })
                .collect();
            let kept: Vec<&Model> = narrowed.iter().collect();
            if args.json {
                println!("{}", serde_json::to_string_pretty(&source.json(&kept)).unwrap());
            } else {
                list(&kept, &source);
            }
            Ok(0)
        }
    }
}

/// Where the inventory came from, so a missing host or config is said, not hidden.
struct Source<'a> {
    hosts: Vec<&'a str>,
    not_asked: &'a [(String, String)],
    /// Reads that one host answered only in part, or with records older than their file.
    notes: &'a [String],
    config: Option<String>,
    routes: &'a [Route],
    alone: bool,
}

impl Source<'_> {
    fn json(&self, models: &[&Model]) -> serde_json::Value {
        let named: Vec<&Route> =
            self.routes.iter().filter(|r| models.iter().any(|m| m.routes().contains(&r.name.as_str()))).collect();
        serde_json::json!({
            "models": models,
            "routes": named,
            "hosts": self.hosts,
            "not_asked": self.not_asked.iter().map(|(h, why)| serde_json::json!({"host": h, "why": why})).collect::<Vec<_>>(),
            "notes": self.notes,
            "gateway_config": self.config,
        })
    }

    fn footer(&self) {
        for (host, why) in self.not_asked {
            println!("not asked: {host} ({why})");
        }
        for note in self.notes {
            println!("note: {note}");
        }
        if self.alone {
            println!("this host only: it has no enrolled hosts. The whole fleet: run `llmctl models` on the workstation");
        }
        match &self.config {
            Some(path) => println!("routes: {} from {path}", self.routes.len()),
            None => println!("routes: none (no gateway config on this host; the workstation has it)"),
        }
    }
}

fn place(d: &Deployment) -> String {
    format!("{}/{}{}", d.host, d.service, if d.remote { " (cloud)" } else { "" })
}

/// The first `keep` items, then `+N`.
fn some(items: &[String], keep: usize) -> String {
    match items.len() {
        0 => "-".into(),
        n if n <= keep => items.join(", "),
        n => format!("{} +{}", items[..keep].join(", "), n - keep),
    }
}

fn list(models: &[&Model], source: &Source<'_>) {
    let width = models.iter().map(|m| m.name.len()).max().unwrap_or(5).clamp(5, 44);
    println!("{:<width$}  {:<12}  {:<44}  ROUTES", "MODEL", "STATE", "WHERE");
    for m in models {
        let places: Vec<String> = m.deployments.iter().map(place).collect();
        let routes: Vec<String> = m.routes().into_iter().map(String::from).collect();
        println!("{:<width$}  {:<12}  {:<44}  {}", m.name, m.state, some(&places, 2), some(&routes, 3));
    }
    let deployments: usize = models.iter().map(|m| m.deployments.len()).sum();
    println!(
        "{} models · {deployments} deployments · hosts: {}",
        models.len(),
        if source.hosts.is_empty() { "none".to_string() } else { source.hosts.join(", ") }
    );
    source.footer();
    println!("one model: llmctl models show NAME");
}

fn show(models: &[Model], name: &str, json: bool, source: &Source<'_>) -> u8 {
    // Every model the name means: a route can carry the name of another model.
    let found: Vec<&Model> = models.iter().filter(|m| m.is_named(name)).collect();
    if found.is_empty() {
        eprintln!("error: no model, engine id or route {name:?}; `llmctl models {name}` searches by part of a name");
        for (host, why) in source.not_asked {
            eprintln!("not asked: {host} ({why})");
        }
        return 5;
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&source.json(&found)).unwrap());
        return 0;
    }
    for m in found {
        println!("{}  ({})", m.name, if m.declared { "model id" } else { "the engine's name; no model id declared" });
        for d in &m.deployments {
            let variant = d.variant.as_ref().map(|v| format!(" · variant {v}")).unwrap_or_default();
            let size = d.size_bytes.map(|b| format!(" · {:.1} GiB", b as f64 / 1073741824.0)).unwrap_or_default();
            println!("  {} · {} · {}{variant} · {}{size}", place(d), d.engine, d.kind, d.state);
            println!("      engine id  {}", d.id);
            match (&d.serve, d.kind.as_str()) {
                (Some(line), _) => println!("      start      {line}"),
                (None, "weights") => println!("      start      not servable now: a catalog record; its service is stopped or does not list it (`llmctl model scan` checks the weights)"),
                (None, CLOUD) => {}
                (None, _) => println!("      start      not through llmctl: only the gateway names it here"),
            }
            if let (Some(port), true) = (d.port, d.serve.is_some()) {
                println!("      direct     port {port} on {}, model {}", d.host, d.id);
            }
            for r in &d.routes {
                let note = source.routes.iter().find(|x| x.name == *r).and_then(|x| x.note.as_deref());
                println!("      route      {r}{}", note.map(|n| format!("  ({n})")).unwrap_or_default());
            }
        }
        // The route of the deployment in the best state: it answers without a load.
        if let Some(route) = m.deployments.iter().find_map(|d| d.routes.first()) {
            println!("  use through the gateway ({}): send \"model\": \"{route}\"", gateway::GATEWAY);
        }
    }
    source.footer();
    0
}

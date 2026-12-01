"""Cross-repository acceptance test. Run with the llm-router checkout's Python.

LLMCTL_ROUTER_CHECKOUT=/path/to/llm-router python3 fleet_switch_e2e.py
Requires tmux and a debug build of llmctl-next. Only the upstream generation
and the service manager are fakes. No installed services or models are used.
"""

import asyncio
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

sys.path.insert(0, os.environ["LLMCTL_ROUTER_CHECKOUT"])
from llm_router import proxy
from llm_router.app import create_app
from llm_router.idle import IdleRevert

from tests.conftest import make_config

BIN = Path(__file__).resolve().parents[1] / "target/debug/llmctl-next"


def until(check, label):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {label}")


def write_inventory(root: Path, ports: dict[str, int]) -> None:
    """Write the fake workstation inventory using reserved loopback ports."""
    gpu = {"host": "workstation", "index": 0}
    second_gpu = {"host": "workstation", "index": 1}
    vendor_gpu = {"host": "workstation", "index": 2}
    sibling_gpu = {"host": "workstation", "index": 3}
    cards = {
        "flash": [gpu, second_gpu],
        "side": [second_gpu],
        "vendor": [vendor_gpu],
        "replacement": [vendor_gpu],
        "vendor-side": [sibling_gpu],
    }
    workloads = []
    for name, model in [
        ("old", "Old/Chat"),
        ("flash", "Flash/Next"),
        ("lite", "Flash/Lite"),
        ("side", "Side/Model"),
        ("vendor", "ModelService"),
        ("replacement", "Replacement/Chat"),
        ("vendor-side", "SideService"),
    ]:
        unit = f"fake-{name}.service"
        workloads.append(
            dict(
                name=name,
                model=model,
                engine="fake",
                engine_kind=(
                    "ollama"
                    if name.startswith("vendor")
                    else "strata"
                    if name == "flash"
                    else "legacy"
                ),
                port=ports[name],
                readiness_timeout_secs=1 if name == "replacement" else 5,
                gpus=cards.get(name, [gpu]),
                unit={"scope": "user", "name": unit},
                authority={"kind": "systemd_unit", "scope": "user", "unit": unit},
            )
        )
    (root / "inventory.json").write_text(
        json.dumps(
            {
                "inventory": dict(
                    host="workstation",
                    platform="linux",
                    gpus=[gpu, second_gpu, vendor_gpu, sibling_gpu],
                    workloads=workloads,
                    revision=1,
                )
            }
        )
    )


def listener(stack: ExitStack) -> socket.socket:
    """Reserve an ephemeral loopback port for a fixture server."""
    sock = stack.enter_context(socket.socket())
    sock.bind(("127.0.0.1", 0))
    return sock


def serve(stack: ExitStack, app: FastAPI, sockets: list[socket.socket]) -> None:
    """Start an ASGI fixture server and register its shutdown."""
    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
    thread.start()

    def stop():
        server.should_exit = True
        thread.join(5)

    stack.callback(stop)
    until(lambda: server.started, "fixture HTTP server")


def scenario(root: Path, stack: ExitStack) -> None:
    """Exercise fleet workflows against the temporary agent and router."""
    release = threading.Event()
    captured = threading.Event()
    counters = threading.Event()
    counters.set()
    names = ("old", "side", "flash", "lite", "vendor", "replacement", "vendor-side")
    upstream_sockets = {name: listener(stack) for name in names}
    ports = {name: sock.getsockname()[1] for name, sock in upstream_sockets.items()}
    upstream_names = {port: name for name, port in ports.items()}
    write_inventory(root, ports)
    world_file = root / "world.json"
    upstream = FastAPI()

    def url(name: str) -> str:
        return f"http://127.0.0.1:{ports[name]}"

    @upstream.get("/api/version")
    @upstream.get("/api/tags")
    @upstream.get("/api/ps")
    async def ollama_inventory(request: Request) -> JSONResponse:
        """Report the fixture engine's actual loaded IDs through the Ollama read API."""
        name = upstream_names[request.scope["server"][1]]
        unit = json.loads(world_file.read_text())["units"].get(f"user/fake-{name}.service", {})
        if not name.startswith("vendor") or not unit.get("active"):
            return JSONResponse({"error": "service offline"}, status_code=503)
        if request.url.path == "/api/version":
            return JSONResponse({"version": "fixture"})
        return JSONResponse({"models": [{"name": model} for model in unit["loaded"]]})

    @upstream.post("/v1/completions")
    async def infer(request: Request) -> JSONResponse:
        name = upstream_names[request.scope["server"][1]]
        unit = json.loads(world_file.read_text())["units"].get(f"user/fake-{name}.service", {})
        model_id = (await request.json())["model"]
        ready_at = unit.get("ready_at")
        if (
            not unit.get("active")
            or not ready_at
            or datetime.fromisoformat(ready_at) > datetime.now(UTC)
        ):
            return JSONResponse({"error": "service offline or loading"}, status_code=503)
        available = unit["loaded"] if name.startswith("vendor") else [unit["model"]]
        if model_id not in available:
            return JSONResponse({"error": "model unavailable"}, status_code=404)
        return JSONResponse({"model": model_id, "host": "workstation", "service": name})

    serve(stack, upstream, list(upstream_sockets.values()))
    direct = stack.enter_context(httpx.Client(timeout=3, trust_env=False))

    def inference(name: str, model_id: str) -> httpx.Response:
        return direct.post(f"{url(name)}/v1/completions", json={"model": model_id})

    config = make_config(root)
    model, other = config.backends
    config = config.model_copy(
        update={
            "backends": (
                model.model_copy(update={"upstream": url("old")}),
                other.model_copy(update={"upstream": url("side")}),
                other.model_copy(
                    update={
                        "name": "vendor-route",
                        "aliases": ("vendor-route",),
                        "served_model": "model-a",
                        "upstream": url("vendor"),
                    }
                ),
                other.model_copy(
                    update={
                        "name": "vendor-side-route",
                        "aliases": ("vendor-side-route",),
                        "served_model": "side-model",
                        "upstream": url("vendor-side"),
                    }
                ),
            )
        }
    )

    class Backend:
        async def running(self):
            return {"loaded": []}

        async def ensure_active(self, backend):
            return SimpleNamespace(switched=False, upstream=backend.upstream)

    async def forward(client, backend, path, body):
        if body.get("stream"):

            async def chunks():
                name = upstream_names[int(backend.upstream.rsplit(":", 1)[1])]
                first = await asyncio.to_thread(
                    inference, name, backend.served_model if name == "vendor" else "Old/Chat"
                )
                assert first.is_success, first.text
                yield b"started\n"
                captured.set()
                while not release.is_set():
                    await asyncio.sleep(0.01)
                last = await asyncio.to_thread(
                    inference, name, backend.served_model if name == "vendor" else "Old/Chat"
                )
                if last.is_success:
                    yield b"finished\n"

            return StreamingResponse(chunks())
        if backend.name.startswith("vendor-"):
            name = upstream_names[int(backend.upstream.rsplit(":", 1)[1])]
            response = await asyncio.to_thread(inference, name, backend.served_model)
            return JSONResponse(response.json(), status_code=response.status_code)
        return JSONResponse({"model": backend.name})

    stack.enter_context(patch.object(proxy, "forward", forward))
    stack.enter_context(
        patch.dict(
            os.environ, {"ROUTER_API_KEY": "fixture", "LLMCTL_NEXT_DRAIN_DIR": str(root / "drains")}
        )
    )
    app = create_app(config)
    app.state.switcher = Backend()
    idle = IdleRevert(config, app.state.switcher)
    app.state.idle = idle
    app.state.client = None
    original_counts = idle.in_flight
    stack.enter_context(
        patch.object(idle, "in_flight", lambda: original_counts() if counters.is_set() else None)
    )
    router_socket = listener(stack)
    port = router_socket.getsockname()[1]
    serve(stack, app, [router_socket])
    stack.callback(release.set)
    router = stack.enter_context(
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}",
            headers={"authorization": "Bearer fixture"},
            timeout=10,
            trust_env=False,
        )
    )
    control = root / "control.sock"
    env = dict(
        os.environ,
        HOME=str(root),
        XDG_CONFIG_HOME=str(root / "config"),
        LLMCTL_NEXT_ROUTER=str(port),
        LLMCTL_NEXT_INFLIGHT_WAIT_MS="100",
        LLMCTL_OP_LOCK="off",
        LLMCTL_NEXT_DRAIN_DIR=str(root / "drains"),
    )
    proc = subprocess.Popen(
        [BIN, "--data-dir", root, "daemon", "--host-id", "workstation"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    def stop_daemon():
        proc.terminate()
        proc.wait(5)

    stack.callback(stop_daemon)
    until(control.exists, "fixture daemon")
    agent = stack.enter_context(
        httpx.Client(transport=httpx.HTTPTransport(uds=str(control)), base_url="http://local")
    )

    def post(path, data):
        response = agent.post(path, json=data)
        assert response.is_success, response.text
        return response.json()

    def switch(name, force=False):
        plan = post("/v1/plans", {"kind": "run", "workload": name})
        req = dict(
            protocol=1,
            kind="run",
            workload=name,
            idempotency_key=str(uuid4()),
            expected_revision=plan["revision"],
            expected_stop_targets=plan["stop_targets"],
            force=force,
        )
        return post(
            "/v1/switches",
            dict(
                admission=req,
                expected_model=plan["plan"]["expected_model"],
                outgoing=plan["switch"]["outgoing"],
            ),
        )["operation"]

    def terminal(op):
        def get():
            row = agent.get("/v1/operations/" + op["id"]).json()
            return (
                row
                if row["status"] in ("succeeded", "failed", "needs_attention", "canceled")
                else None
            )

        return until(get, op["id"])

    assert terminal(switch("old"))["result"]["verified_model"] == "Old/Chat"
    tmux = ["tmux", "-f", "/dev/null", "-S", str(root / "tmux")]

    def tm(*args):
        return subprocess.check_output([*tmux, *args], text=True, env=env)

    tui_command = "exec " + shlex.join([str(BIN), "--data-dir", str(root), "tui"])
    tm(
        "new-session",
        "-d",
        "-s",
        "fleet",
        "-x",
        "80",
        "-y",
        "25",
        tui_command,
    )
    stack.callback(subprocess.run, [*tmux, "kill-server"], stderr=subprocess.DEVNULL)

    def screen():
        return tm("capture-pane", "-p", "-t", "fleet")

    def see(text):
        try:
            until(lambda: text in screen(), text)
        except AssertionError:
            print(screen(), file=sys.stderr)
            raise

    def keys(*seq):
        tm("send-keys", "-t", "fleet", *seq)

    see("Serving models by host")
    see("Old/Chat · verified ready")
    keys("d")
    see("Unspecified engine")
    keys("Enter")
    see("Old/Chat")
    initial_ops = agent.get("/v1/operations").json()["operations"]
    keys("s")
    see("stop old on workstation")
    see("Models going offline: Old/Chat")
    keys("Escape")
    assert agent.get("/v1/operations").json()["operations"] == initial_ops

    assert terminal(switch("vendor"))["status"] == "succeeded"
    world = json.loads(world_file.read_text())
    world["units"]["user/fake-vendor.service"]["loaded"] = ["model-a", "model-b"]
    world_file.write_text(json.dumps(world))
    # A whole-service switch includes both served IDs. A preview that misses
    # one of them must be refreshed before the agent touches either service.
    replacement = post("/v1/plans", {"kind": "run", "workload": "replacement"})
    assert replacement["switch"]["outgoing"] == {"vendor": ["model-a", "model-b"]}
    before = agent.get("/v1/operations").json()["operations"]
    stale = agent.post(
        "/v1/switches",
        json={
            "admission": dict(
                protocol=1,
                kind="run",
                workload="replacement",
                idempotency_key=str(uuid4()),
                expected_revision=replacement["revision"],
                expected_stop_targets=replacement["stop_targets"],
                force=True,
            ),
            "expected_model": replacement["plan"]["expected_model"],
            "outgoing": {"vendor": ["model-a"]},
        },
    )
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "stale_plan", stale.text
    assert agent.get("/v1/operations").json()["operations"] == before

    # The service stays active while draining. A changed second model makes
    # the confirmed list stale even though the stop target is identical.
    counters.clear()
    try:
        pending = switch("replacement")
        world["units"]["user/fake-vendor.service"]["loaded"] = ["model-a", "model-c"]
        world_file.write_text(json.dumps(world))
    finally:
        counters.set()
    failed = terminal(pending)
    assert failed["status"] == "failed" and "plan changed" in failed["result"]["error"], failed
    assert failed["result"]["usable"] == ["Old/Chat", "model-a", "model-c"], failed
    assert all(phase["status"] == "pending" for phase in failed["phases"]), failed
    world["units"]["user/fake-vendor.service"]["loaded"] = ["model-a", "model-b"]
    world_file.write_text(json.dumps(world))
    print("PASS whole-service switch preview, stale admission, drain recheck and fresh usable IDs")
    plan = post("/v1/plans", {"kind": "stop", "workload": "vendor"})
    assert plan["stop_targets"] == ["vendor"] and plan["stop_models"] == ["model-a", "model-b"]
    keys("Escape")
    see("Enter show models")
    for _ in range(5):
        if "Hosts · workstation / Ollama " in screen():
            break
        keys("Down")
        time.sleep(0.1)
    see("Hosts · workstation / Ollama ")
    keys("Enter")
    see("workstation / Ollama · Models")
    keys("s")
    for width, height in [(80, 25), (132, 42), (80, 25)]:
        tm("resize-window", "-t", "fleet", "-x", str(width), "-y", str(height))
        see("Models going offline: model-a, model-b")
    keys("Escape")
    assert all(o["kind"] != "stop" for o in agent.get("/v1/operations").json()["operations"])
    keys("s")
    see("Models going offline: model-a, model-b")
    keys("y")
    stop = until(
        lambda: next(
            (o for o in agent.get("/v1/operations").json()["operations"] if o["kind"] == "stop"),
            None,
        ),
        "standalone stop",
    )
    assert stop["workload"] == "vendor" and terminal(stop)["status"] == "succeeded"
    assert agent.get("/v1/status").json()["workloads"][0]["served_model"] == "Old/Chat"
    keys("Escape", "Escape")
    print("PASS grouped service stop, loaded IDs, compact/wide preview, cancellation and admission")

    keys("w", "/", "F", "l", "a", "s", "h", "Enter")
    see("Flash/Lite")
    see("Flash/Next")
    keys("Down", "Enter")
    see("Choose a host for Flash/Next")
    keys("l")
    see("flash")
    keys("w", "Enter")
    for field in (
        "Going offline",
        "Starting on",
        "The router sees no active requests.",
        "Until verified ready",
        "Wait and switch",
    ):
        see(field)

    def request(name, stream=False):
        return router.post("/v1/completions", json={"model": name, "stream": stream})

    responses = []

    def begin_stream(route="qwen"):
        release.clear()
        captured.clear()
        worker = threading.Thread(
            target=lambda: responses.append(request(route, True)), daemon=True
        )
        worker.start()
        assert captured.wait(3)
        return worker

    stream = begin_stream()
    counters.clear()
    keys("y")
    see("Draining")
    see("requests: unknown")
    time.sleep(0.35)  # Longer than the legacy admission budget configured above.
    rejected = request("qwen")
    assert rejected.status_code == 503 and int(rejected.headers["Retry-After"]) > 0
    assert request("llama").status_code == 200
    counters.set()
    see("requests: 1")
    assert agent.get("/v1/status").json()["workloads"][0]["served_model"] == "Old/Chat"
    release.set()
    stream.join(3)
    assert responses[-1].text == "started\nfinished\n"
    see("Verified at endpoint on workstation: Flash/Next")
    see("Routed requests finished draining")
    assert inference("flash", "Flash/Next").json()["model"] == "Flash/Next"
    assert inference("old", "Old/Chat").status_code == 503
    ops = agent.get("/v1/operations").json()["operations"]
    assert len([o for o in ops if o["workload"] == "flash"]) == 1
    assert request("qwen").status_code == 200
    keys("Escape")
    tm("resize-window", "-t", "fleet", "-x", "132", "-y", "42")
    keys("g")
    see("GPUs / memory")
    print("PASS search, variant, host, logs, compact preview, drain, retry and exact switch")
    assert terminal(switch("old"))["status"] == "succeeded"
    # Override the pending operation, once with a stream still held and once
    # racing its completion. The late override may legitimately see terminal.
    keys("w")
    for race in (False, True):
        stream = begin_stream()
        if race:
            op = switch("flash")
        else:
            see("service flash · Stopped")
            prior_ids = {o["id"] for o in agent.get("/v1/operations").json()["operations"]}
            keys("Down", "Enter")
            see("Wait and switch")
            keys("y")
            see("Draining on workstation · active routed requests: 1")
            op = next(
                o
                for o in agent.get("/v1/operations").json()["operations"]
                if o["workload"] == "flash" and o["id"] not in prior_ids
            )
            keys("I")
            see("Verified at endpoint on workstation: Flash/Next")
            keys("Escape")
        if race:
            release.set()
            response = agent.post("/v1/operations/" + op["id"] + "/interrupt-switch")
            assert response.is_success or response.status_code == 409, response.text
        assert terminal(op)["result"]["verified_model"] == "Flash/Next"
        release.set()
        stream.join(3)
        assert terminal(switch("old"))["status"] == "succeeded"
    print("PASS explicit interrupt and final-request race")
    plan = post("/v1/plans", {"kind": "run", "workload": "flash"})
    assert plan["switch"]["recent_seconds"], plan
    assert terminal(switch("side"))["result"]["verified_model"] == "Side/Model"
    plan = post("/v1/plans", {"kind": "run", "workload": "flash"})
    assert plan["switch"]["outgoing"] == {"old": ["Old/Chat"], "side": ["Side/Model"]}, plan
    counters.clear()
    pending = switch("flash")
    assert request("qwen").status_code == 503 and request("llama").status_code == 503
    post("/v1/operations/" + pending["id"] + "/cancel", {})
    assert terminal(pending)["status"] == "canceled"
    until(lambda: request("qwen").status_code == 200, "gate release after cancellation")
    counters.set()
    assert terminal(switch("flash"))["status"] == "succeeded"
    assert terminal(switch("old"))["status"] == "succeeded"
    print("PASS multiple outgoing models, cancellation, gate release and measured ETA")
    tm("resize-window", "-t", "fleet", "-x", "80", "-y", "25")
    for rollback_fails in (False, True):
        rules = [dict(unit="user/fake-flash.service", kind="start", mode="before")]
        if rollback_fails:
            rules.append(dict(unit="user/fake-old.service", kind="start", mode="before"))
        (root / "faults.json").write_text(json.dumps({"fail_effects": rules}))
        see("service flash · Stopped")
        keys("Down", "Enter")
        see("Wait and switch")
        keys("I")  # The separate immediate action in the preview.
        see(
            "Still usable on workstation (endpoint check)"
            + (": none verified" if rollback_fails else "")
        )
        if not rollback_fails:
            see("old · Old/Chat")
        see("Why it failed")
        keys("Escape")
        row = next(
            o for o in agent.get("/v1/operations").json()["operations"] if o["workload"] == "flash"
        )
        assert row["status"] == ("needs_attention" if rollback_fails else "failed"), row
        assert row["result"]["usable"] == ([] if rollback_fails else ["Old/Chat"]), row
        assert row["result"]["error"]
    print("PASS start failure, successful rollback, failed rollback and fresh usable models")
    post("/v1/operations/" + row["id"] + "/acknowledge", {})
    (root / "faults.json").write_text(json.dumps({"serve_wrong_model": True}))
    wrong = terminal(switch("flash"))
    assert (
        "Flash/Next!wrong" in wrong["result"]["error"]
        and "expected Flash/Next" in wrong["result"]["error"]
    ), wrong
    print("PASS exact-model mismatch")

    # Run the daily task from the same service and endpoint state each time.
    faults = root / "faults.json"
    faults.write_text("{}")
    assert terminal(switch("vendor-side"))["status"] == "succeeded"
    old_models = ("model-a", "model-b")

    def running_on(service, model, available=True):
        response = inference(service, model)
        if available:
            assert response.is_success, response.text
            assert response.json() == {"host": "workstation", "service": service, "model": model}
        else:
            assert response.status_code in (404, 503), response.text

    def starting_state():
        faults.write_text("{}")
        assert terminal(switch("vendor"))["status"] == "succeeded"
        units = json.loads(world_file.read_text())
        units["units"]["user/fake-vendor.service"]["loaded"] = list(old_models)
        units["units"]["user/fake-vendor-side.service"]["loaded"] = ["side-model"]
        world_file.write_text(json.dumps(units))
        for model in old_models:
            running_on("vendor", model)
        running_on("vendor-side", "side-model")
        running_on("replacement", "Replacement/Chat", available=False)
        return units["units"]["user/fake-vendor-side.service"]["pid"]

    def sibling_still_running(pid):
        running_on("vendor-side", "side-model")
        assert request("vendor-side-route").status_code == 200
        assert (
            json.loads(world_file.read_text())["units"]["user/fake-vendor-side.service"]["pid"]
            == pid
        )

    def operations():
        return agent.get("/v1/operations").json()["operations"]

    def new_operation(before, kind, workload):
        prior = {op["id"] for op in before}
        seen = until(lambda: [op for op in operations() if op["id"] not in prior], workload)
        assert [(op["kind"], op["workload"]) for op in seen] == [(kind, workload)], seen
        return seen[0]

    def stop_preview():
        keys("s")
        see("Stop service vendor on workstation")
        see("Models going offline: model-a, model-b")
        see("Expected to stay available")
        see("vendor-side · side-model")
        see("no automatic rollback")
        see("Untracked traffic may be cut")

    sibling_pid = starting_state()
    keys("d")
    until(lambda: "Hosts" in screen(), "Hosts screen")
    if "workstation / Ollama · Models" not in screen():
        see("Enter show models")
        for _ in range(8):
            if "Hosts · workstation / Ollama " in screen():
                break
            keys("Down")
            time.sleep(0.1)
        see("Hosts · workstation / Ollama ")
        keys("Enter")
    see("workstation / Ollama · Models")
    before = operations()
    keys("h", "r")
    see("model-a · loaded · vendor")
    see("model-b · loaded · vendor")
    see("side-model · loaded · vendor-side")
    keys("/", *"model-a", "Enter", "Enter")
    see("workstation · service vendor · Loaded · Inspect")
    keys("Enter")
    see("Model information · read only")
    keys("y", "I", "s", "T")
    see("Model information · read only")
    assert operations() == before
    keys("Escape")
    see("Enter inspect model")
    keys("d")
    stop_preview()
    keys("Escape")
    see("Stop canceled. No operation was sent.")
    assert operations() == before
    for model in old_models:
        running_on("vendor", model)
    sibling_still_running(sibling_pid)
    stop_preview()
    changed = json.loads(world_file.read_text())
    changed["units"]["user/fake-vendor.service"]["loaded"] = ["model-a", "model-c"]
    world_file.write_text(json.dumps(changed))
    keys("y")
    see("REFUSED: the plan changed")
    see("Models going offline: model-a, model-c")
    assert operations() == before
    keys("Escape")
    changed["units"]["user/fake-vendor.service"]["loaded"] = list(old_models)
    world_file.write_text(json.dumps(changed))
    stop_preview()
    keys("y")
    stop = terminal(new_operation(before, "stop", "vendor"))
    assert stop["status"] == "succeeded", stop
    assert stop["result"]["stopped"] == {"vendor": list(old_models)}
    see("Result · stop vendor on workstation")
    see("vendor · model-a, model-b")
    see("vendor-side · side-model")
    for model in old_models:
        running_on("vendor", model, available=False)
    sibling_still_running(sibling_pid)
    keys("Escape", "Escape")
    print("PASS 80x25 Stop and Cancel, stale confirmation, exact inference and same-engine sibling")

    for fail_readiness in (False, True):
        sibling_pid = starting_state()
        before = operations()
        stream = begin_stream("vendor-route")
        # The fixture changed outside the TUI. Start each operator session
        # after the reset so its first inventory reflects this scenario.
        tm("respawn-pane", "-k", "-t", "fleet", tui_command)
        see("model-a · loaded · vendor")
        if not fail_readiness:
            see("model-b · loaded · vendor")
            keys("Home")
            see("→ model-a · loaded · vendor")
            keys("Down")
            see("→ model-b · loaded · vendor")
            keys("Enter")
            see("Model information · read only")
            see("│model-b ")
            see("Host  workstation")
            see("Service  vendor")
            see("State  Loaded")
            keys("Escape")
            see("→ model-b · loaded · vendor")
            assert operations() == before and stream.is_alive()
        keys("w", "/", "R", "e", "p", "l", "a", "c", "e", "m", "e", "n", "t", "Enter")
        see("Replacement/Chat")
        keys("Enter")
        see("Choose a host for Replacement/Chat")
        keys("Enter")
        see("Starting on workstation: Replacement/Chat")
        see("vendor · model-a, model-b")
        see("The router sees 1 active request.")
        see("Wait lets requests through the router finish before switching.")
        see("The router cannot see requests sent straight to the service.")
        see("Even with Wait, those direct requests can be interrupted.")
        see("vendor-side · side-model")
        see("agent attempts rollback")
        dimensions = tm("display-message", "-p", "-t", "fleet", "#{pane_width}x#{pane_height}")
        assert dimensions.strip() == "80x25"
        assert "record intent" not in screen() and "Enter preview" not in screen()
        keys("d")
        see("Execution details")
        see("STOP TARGETS")
        keys("d")
        see("Expected to stay available")
        if not fail_readiness:
            keys("Escape")
            see("Switch canceled. No operation was sent.")
            assert operations() == before and stream.is_alive()
            assert request("vendor-route").is_success
            sibling_still_running(sibling_pid)
            keys("Enter")
            see("The router sees 1 active request.")
        if fail_readiness:
            # The target times out after 1s. The rollback gets 5s to start
            # the old service, so the same delay only fails the target.
            faults.write_text('{"readiness_delay_ms": 2500}')
        keys("y")
        see("Draining on workstation · active routed requests: 1")
        sibling_still_running(sibling_pid)
        for model in old_models:
            running_on("vendor", model)
        assert request("vendor-route").status_code == 503
        release.set()
        stream.join(3)
        assert not stream.is_alive() and responses[-1].text == "started\nfinished\n"
        result = terminal(new_operation(before, "run", "replacement"))
        assert result["result"]["request_outcome"] == "drained", result
        assert result["result"]["stopped"] == {"vendor": list(old_models)}, result
        assert result["result"]["ready_services"]["vendor-side"] == ["side-model"], result
        see("Result · run replacement on workstation")
        see("Routed requests finished draining")
        see("vendor-side · side-model")
        sibling_still_running(sibling_pid)
        if fail_readiness:
            assert result["status"] == "failed", result
            phase = result["phases"][result["result"]["failed_phase"]]
            assert phase["label"] == "wait for replacement readiness", phase
            assert result["recovery"]["outcome"] == "restored", result
            # Restarting this fake vendor restores its service, with no
            # models loaded. The result must reflect that endpoint state.
            assert result["result"]["ready_services"]["vendor"] == [], result
            see("Rollback completed")
            see("Readiness unverified on workstation: Replacement/Chat")
            see("vendor (no loaded models reported)")
            running_on("replacement", "Replacement/Chat", available=False)
        else:
            assert result["status"] == "succeeded", result
            assert result["result"]["verified_model"] == "Replacement/Chat", result
            see("Verified at endpoint on workstation: Replacement/Chat")
            running_on("replacement", "Replacement/Chat")
        for model in old_models:
            running_on("vendor", model, available=False)
        keys("Escape")
    print("PASS exact 80x25 replacement, readiness timeout, original stream and endpoint results")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="fleet-e2e-") as tmp, ExitStack() as stack:
        scenario(Path(tmp), stack)

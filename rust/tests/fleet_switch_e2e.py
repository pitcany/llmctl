"""Cross-repository acceptance test. Run with the llm-router checkout's Python.

LLMCTL_ROUTER_CHECKOUT=/path/to/llm-router python fleet_switch_e2e.py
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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
import uvicorn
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


def write_inventory(root):
    gpu = {"host": "workstation", "index": 0}
    second_gpu = {"host": "workstation", "index": 1}
    vendor_gpu = {"host": "workstation", "index": 2}
    cards = {
        "flash": [gpu, second_gpu],
        "side": [second_gpu],
        "vendor": [vendor_gpu],
        "replacement": [vendor_gpu],
    }
    workloads = []
    for name, model, port in [
        ("old", "Old/Chat", 8100),
        ("flash", "Flash/Next", 8102),
        ("lite", "Flash/Lite", 8103),
        ("side", "Side/Model", 8101),
        ("vendor", "ModelService", 8104),
        ("replacement", "Replacement/Chat", 8105),
    ]:
        unit = f"fake-{name}.service"
        workloads.append(
            dict(
                name=name,
                model=model,
                engine="fake",
                engine_kind={"vendor": "ollama", "flash": "strata"}.get(name, "legacy"),
                port=port,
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
                    gpus=[gpu, second_gpu, vendor_gpu],
                    workloads=workloads,
                    revision=1,
                )
            }
        )
    )


def scenario(root, stack):
    write_inventory(root)
    release = threading.Event()
    captured = threading.Event()
    counters = threading.Event()
    counters.set()
    config = make_config(root)
    model, other = config.backends
    config = config.model_copy(
        update={
            "backends": (
                model.model_copy(update={"upstream": "http://127.0.0.1:8100"}),
                other.model_copy(update={"upstream": "http://127.0.0.1:8101"}),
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
                yield b"started\n"
                captured.set()
                while not release.is_set():
                    await asyncio.sleep(0.01)
                yield b"finished\n"

            return StreamingResponse(chunks())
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
    listener = stack.enter_context(socket.socket())
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()

    def stop_router():
        release.set()
        server.should_exit = True
        thread.join(5)

    stack.callback(stop_router)
    until(lambda: server.started, "fixture router")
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

    tm(
        "new-session",
        "-d",
        "-s",
        "fleet",
        "-x",
        "80",
        "-y",
        "25",
        "exec " + shlex.join([str(BIN), "--data-dir", str(root), "tui"]),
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
    world_file = root / "world.json"
    world = json.loads(world_file.read_text())
    world["units"]["user/fake-vendor.service"]["loaded"] = ["model-a", "model-b"]
    world_file.write_text(json.dumps(world))
    # A whole-service switch includes both served IDs. A preview that misses
    # one of them must be refreshed before the agent touches either service.
    replacement = post("/v1/plans", {"kind": "run", "workload": "replacement"})
    assert replacement["switch"]["outgoing"] == {"vendor": ["model-a", "model-b"]}
    before = agent.get("/v1/operations").json()["operations"]
    stale = agent.post("/v1/switches", json={
        "admission": dict(protocol=1, kind="run", workload="replacement",
                          idempotency_key=str(uuid4()), expected_revision=replacement["revision"],
                          expected_stop_targets=replacement["stop_targets"], force=True),
        "expected_model": replacement["plan"]["expected_model"],
        "outgoing": {"vendor": ["model-a"]},
    })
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
    stop = until(lambda: next((o for o in agent.get("/v1/operations").json()["operations"]
                               if o["kind"] == "stop"), None), "standalone stop")
    assert stop["workload"] == "vendor" and terminal(stop)["status"] == "succeeded"
    assert agent.get("/v1/status").json()["workloads"][0]["served_model"] == "Old/Chat"
    keys("Escape", "Escape")
    print("PASS grouped service stop, all loaded models, compact/wide preview, cancel and exact admission")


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
        "Active requests",
        "Until verified ready",
        "Wait and switch",
    ):
        see(field)

    def request(name, stream=False):
        return router.post("/v1/completions", json={"model": name, "stream": stream})

    responses = []

    def begin_stream():
        release.clear()
        captured.clear()
        worker = threading.Thread(
            target=lambda: responses.append(request("qwen", True)), daemon=True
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
    ops = agent.get("/v1/operations").json()["operations"]
    assert len([o for o in ops if o["workload"] == "flash"]) == 1
    assert request("qwen").status_code == 200
    keys("Escape")
    tm("resize-window", "-t", "fleet", "-x", "132", "-y", "42")
    keys("g")
    see("GPUs / memory")
    print(
        "PASS terminal search, variant, host, logs, compact preview, unknown count, drain, retry, unrelated route, verified switch"
    )
    assert terminal(switch("old"))["status"] == "succeeded"
    # Override the pending operation, once with a stream still held and once
    # racing its completion. The late override may legitimately see terminal.
    keys("w")
    for race in (False, True):
        stream = begin_stream()
        if race:
            op = switch("flash")
        else:
            keys("Enter")
            see("Wait and switch")
            keys("y")
            see("Draining on workstation · active routed requests: 1")
            op = next(
                o
                for o in agent.get("/v1/operations").json()["operations"]
                if o["workload"] == "flash" and o["status"] == "admitted"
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
        keys("Enter")
        see("Wait and switch")
        keys("I")  # The separate immediate action in the preview.
        see("Still usable on workstation: " + ("none verified" if rollback_fails else "Old/Chat"))
        see("Why the switch failed")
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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="fleet-e2e-") as tmp, ExitStack() as stack:
        scenario(Path(tmp), stack)

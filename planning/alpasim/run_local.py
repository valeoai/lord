#!/usr/bin/env python
"""Run an AlpaSim wizard output directory without containers.

    python run_local.py <log_dir>

The wizard (``wizard.run_method=NONE``) writes ``<log_dir>/docker-compose.yaml``. This script replays it on the
host: the container mount points in each service's command are rewritten to the host paths of its volumes and the
service runs as a plain process of the current environment. The servers start first, the runtime runs in the
foreground and everything stops when it exits. The driver must already be listening.

The runtime scores with AlpaSim's lateral-corridor-exit fix (eval_fix/), as every number of the paper.
"""
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

here = Path(__file__).resolve().parent
log_dir = Path(sys.argv[1]).resolve()
compose = yaml.safe_load((log_dir / "docker-compose.yaml").read_text())
txt_logs = log_dir / "txt-logs"
txt_logs.mkdir(exist_ok=True)


def host_command(svc: dict) -> str:
    cmd = svc["command"][-1]
    # longest container path first so /mnt/log_dir wins over /mnt
    mounts = sorted((v.split(":", 1)[::-1] for v in svc.get("volumes", [])), key=lambda m: -len(m[0]))
    for container, host in mounts:
        cmd = cmd.replace(container, host)
    # the generated configs the command points to hold container paths too
    for tok in cmd.replace("=", " ").split():
        cfg = Path(tok)
        if tok.endswith((".yaml", ".yml")) and cfg.is_file() and log_dir in cfg.resolve().parents:
            text = original = cfg.read_text()
            for container, host in mounts:
                text = text.replace(container, host)
            if text != original:
                cfg.write_text(text)
    # the environment already holds everything; `uv run` would try to re-sync it
    return cmd.replace("uv run ", "")


def wait_port(port: int, proc: subprocess.Popen, name: str, timeout: float = 900):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            sys.exit(f"{name} exited early (code {proc.returncode}); see {txt_logs}/{name}.log")
        with socket.socket() as s:
            if s.connect_ex(("localhost", port)) == 0:
                print(f"   {name} up on :{port} ({time.time() - start:.0f}s)", flush=True)
                return
        time.sleep(2)
    sys.exit(f"{name} did not open :{port} within {timeout:.0f}s")


def start(name: str, svc: dict) -> subprocess.Popen:
    cmd = host_command(svc)
    env = dict(os.environ)
    for e in svc.get("environment", []):
        k, v = e.split("=", 1)
        env[k] = v
    # The wizard asks for the gsplat kernels of the official renderer (TORCH_CUDA_ARCH_LIST "8.9;9.0+PTX"). A GPU
    # outside that list needs the host's own list: ALPASIM_KEEP_HOST_ARCH=1. torch's extension cache is not keyed
    # on the list, so each list gets its own directory.
    if os.environ.get("ALPASIM_KEEP_HOST_ARCH") == "1" and "TORCH_CUDA_ARCH_LIST" in os.environ:
        env["TORCH_CUDA_ARCH_LIST"] = os.environ["TORCH_CUDA_ARCH_LIST"]
    if "TORCH_CUDA_ARCH_LIST" in env:
        base = env.get("TORCH_EXTENSIONS_DIR", os.path.expanduser("~/.cache/torch_extensions"))
        slug = "".join(c if c.isalnum() else "_" for c in env["TORCH_CUDA_ARCH_LIST"])
        env["TORCH_EXTENSIONS_DIR"] = os.path.join(base, f"arch_{slug}")
    gpus = svc.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices", [{}])[0].get("device_ids")
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    if name.startswith("runtime"):  # eval_fix/sitecustomize.py serves the fixed scorer
        env["PYTHONPATH"] = str(here / "eval_fix") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print(f">> {name}: {cmd.splitlines()[-1]}", flush=True)
    log = open(txt_logs / f"{name}.log", "w")
    return subprocess.Popen(["bash", "-c", cmd], env=env, cwd=os.environ["ALPASIM_REPO"], stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)


procs = {}
try:
    servers = {n: s for n, s in compose["services"].items() if not n.startswith("runtime")}
    for name, svc in servers.items():
        procs[name] = start(name, svc)
    for name, svc in servers.items():
        wait_port(int(str(svc["ports"][0]).split(":")[0]), procs[name], name)
    (log_dir / ".servers_up").touch()  # run_rig.sh starts the other shards once the first renderer is built

    rc = 0
    for name, svc in compose["services"].items():
        if name.startswith("runtime"):
            p = procs[name] = start(name, svc)
            rc = rc or p.wait()
            print(f">> {name} exited with {p.returncode}", flush=True)
finally:
    for p in procs.values():
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
    time.sleep(3)
    for p in procs.values():
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)

summary = log_dir / "aggregate" / "results-summary.json"
print(f">> results: {summary if summary.exists() else 'none (see txt-logs/)'}")
sys.exit(rc)

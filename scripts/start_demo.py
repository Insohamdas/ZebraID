#!/usr/bin/env python3
"""
scripts/start_demo.py
Launches the complete ZebraID Federated Demo environment:
  - Coordinator Web UI at http://localhost:8000
  - Org A Shard at http://localhost:8001
  - Org B Shard at http://localhost:8002

Logs are written to .tmp/coordinator.log, .tmp/orga.log, .tmp/orgb.log.
PIDs are recorded in .tmp/demo_pids.json.
"""
import os, sys, time, json, subprocess, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = ROOT / ".tmp"
TMP_DIR.mkdir(exist_ok=True)
PID_FILE = TMP_DIR / "demo_pids.json"

PYTHON = sys.executable

def is_healthy(port: int) -> bool:
    try:
        url = f"http://127.0.0.1:{port}/health"
        req = urllib.request.Request(url, headers={"User-Agent": "ZebraID-Check/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except Exception:
        return False

def main():
    print("=" * 60)
    print("  Starting ZebraID Federated Demo Environment")
    print("=" * 60)

    # 1. Stop any existing processes first
    subprocess.run([PYTHON, str(ROOT / "scripts" / "stop_demo.py")], capture_output=True)
    time.sleep(1)

    pids = {}
    logs = {}

    # 2. Start Org A Shard (:8001)
    print("\n[1/3] Starting Org A Shard (:8001)...")
    log_a = open(TMP_DIR / "orga.log", "w")
    logs["OrgA"] = log_a
    env_a = dict(os.environ, ORG_ID="OrgA", PYTHONPATH=str(ROOT))
    p_a = subprocess.Popen(
        [PYTHON, "-m", "uvicorn", "zebraid.federation.org_service:create_app", "--factory", "--host", "127.0.0.1", "--port", "8001"],
        stdout=log_a,
        stderr=log_a,
        cwd=str(ROOT),
        env=env_a,
        start_new_session=True,
    )
    pids["OrgA"] = p_a.pid

    # 3. Start Org B Shard (:8002)
    print("[2/3] Starting Org B Shard (:8002)...")
    log_b = open(TMP_DIR / "orgb.log", "w")
    logs["OrgB"] = log_b
    env_b = dict(os.environ, ORG_ID="OrgB", PYTHONPATH=str(ROOT))
    p_b = subprocess.Popen(
        [PYTHON, "-m", "uvicorn", "zebraid.federation.org_service:create_app", "--factory", "--host", "127.0.0.1", "--port", "8002"],
        stdout=log_b,
        stderr=log_b,
        cwd=str(ROOT),
        env=env_b,
        start_new_session=True,
    )
    pids["OrgB"] = p_b.pid

    # 4. Start Coordinator (:8000)
    print("[3/3] Starting Coordinator UI (:8000)...")
    log_c = open(TMP_DIR / "coordinator.log", "w")
    logs["Coordinator"] = log_c
    env_c = dict(os.environ, PYTHONPATH=str(ROOT))
    p_c = subprocess.Popen(
        [PYTHON, "-m", "uvicorn", "demo.app:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=log_c,
        stderr=log_c,
        cwd=str(ROOT),
        env=env_c,
        start_new_session=True,
    )
    pids["Coordinator"] = p_c.pid

    # Save PIDs
    with open(PID_FILE, "w") as f:
        json.dump(pids, f, indent=2)

    # 5. Wait and verify health
    print("\nWaiting for services to become ready...")
    services = [
        ("Coordinator UI", "Coordinator", 8000),
        ("Org A Shard", "OrgA", 8001),
        ("Org B Shard", "OrgB", 8002),
    ]

    all_ok = True
    for label, key, port in services:
        ok = False
        for _ in range(25):
            if is_healthy(port):
                ok = True
                break
            time.sleep(0.8)
        if ok:
            print(f"  ✓ {label:16s} -> http://localhost:{port} (PID {pids[key]})")
        else:
            print(f"  ✗ {label:16s} -> http://localhost:{port} (Failed to respond)")
            all_ok = False

    print("\n" + "=" * 60)
    if all_ok:
        print("  🎉 All ZebraID services are UP and RUNNING!")
        print("  Open your browser to: http://localhost:8000")
        print("  To stop: python scripts/stop_demo.py")
    else:
        print("  ⚠️ Some services did not start. Check logs in .tmp/")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()

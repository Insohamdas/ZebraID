#!/usr/bin/env python3
"""
scripts/stop_demo.py
Cleanly stops any running ZebraID demo coordinator and org shard services.
"""
import os, sys, json, signal, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PID_FILE = ROOT / ".tmp" / "demo_pids.json"

def main():
    stopped = 0
    if PID_FILE.exists():
        try:
            with open(PID_FILE) as f:
                data = json.load(f)
            for name, pid in data.items():
                try:
                    os.kill(pid, signal.SIGTERM)
                    print(f"✓ Stopped {name} (PID {pid})")
                    stopped += 1
                except ProcessLookupError:
                    pass
                except Exception as e:
                    print(f"  Could not stop {name} (PID {pid}): {e}")
            PID_FILE.unlink(missing_ok=True)
        except Exception as e:
            print(f"Error reading {PID_FILE}: {e}")

    # Also check ports 8000, 8001, 8002 via lsof as a fallback
    for port in [8000, 8001, 8002]:
        try:
            res = subprocess.run(["lsof", "-ti", f":{port}"], capture_output=True, text=True)
            pids = [int(p.strip()) for p in res.stdout.strip().split() if p.strip()]
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGTERM)
                    print(f"✓ Cleaned up process on port {port} (PID {pid})")
                    stopped += 1
                except Exception:
                    pass
        except Exception:
            pass

    if stopped == 0:
        print("No running demo services found.")
    else:
        print(f"All demo services stopped ({stopped} processes terminated).")

if __name__ == "__main__":
    main()

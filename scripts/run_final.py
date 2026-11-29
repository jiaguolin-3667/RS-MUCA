"""Headless, browser-independent execution of train_final.ipynb ("Run All").

    nohup setsid .venv-final/bin/python scripts/run_final.py > outputs/final_logs/run_final.out 2>&1 &

* Executes every cell of train_final.ipynb in order with nbclient (no cell timeout) and writes
  train_final_executed.ipynb after EVERY cell, so cell outputs (training progress, metrics,
  tables, benchmarks) persist even if the run is interrupted.
* All stages in the notebook are resumable / idempotent: rerunning this script continues
  Teacher / Student training from latest.pt and skips finished stages.
* A PID lock (outputs/final_logs/pipeline.lock) prevents duplicate GPU jobs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "outputs" / "final_logs"
LOCK = LOGS / "pipeline.lock"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True


def acquire_lock() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    if LOCK.is_file():
        try:
            pid = int(LOCK.read_text().split()[0])
        except (ValueError, IndexError):
            pid = -1
        if pid > 0 and _alive(pid):
            sys.exit(f"Another final-model pipeline is running (PID {pid}, {LOCK}); refusing to start a duplicate.")
    LOCK.write_text(f"{os.getpid()} {dt.datetime.now().isoformat(timespec='seconds')}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notebook", default=str(ROOT / "train_final.ipynb"))
    ap.add_argument("--output", default=str(ROOT / "train_final_executed.ipynb"))
    args = ap.parse_args()
    acquire_lock()
    try:
        nb = nbformat.read(args.notebook, as_version=4)
        out = Path(args.output)
        client = NotebookClient(nb, timeout=None, kernel_name="python3", allow_errors=False,
                                resources={"metadata": {"path": str(ROOT)}})
        print(f"[{dt.datetime.now():%F %T}] executing {args.notebook} -> {out}", flush=True)
        with client.setup_kernel():
            for i, cell in enumerate(nb.cells):
                if cell.cell_type != "code":
                    continue
                first = (cell.source.splitlines() or [""])[0][:80]
                print(f"[{dt.datetime.now():%F %T}] cell {i}: {first}", flush=True)
                try:
                    client.execute_cell(cell, i)
                except CellExecutionError as e:
                    nbformat.write(nb, out)
                    print(f"[{dt.datetime.now():%F %T}] FAILED in cell {i}; outputs saved to {out}\n{e}", flush=True)
                    sys.exit(1)
                finally:
                    nbformat.write(nb, out)
        print(f"[{dt.datetime.now():%F %T}] finished; executed notebook: {out}", flush=True)
    finally:
        if LOCK.is_file() and LOCK.read_text().split()[0] == str(os.getpid()):
            LOCK.unlink()


if __name__ == "__main__":
    main()

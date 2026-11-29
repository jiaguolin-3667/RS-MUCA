"""Headless, browser-independent execution of train_final_v2.ipynb ("Run All") with automatic recovery.

    nohup setsid .venv-final/bin/python scripts/run_final_v2.py > outputs/final_v2_logs/run_final_v2.out 2>&1 &

* Executes every code cell of train_final_v2.ipynb in order with nbclient (no cell timeout) and writes
  train_final_v2_executed.ipynb after EVERY cell, so outputs persist even if the run is interrupted.
* Every notebook stage is resumable / idempotent (training resumes from latest.pt, finished stages are
  skipped). If a cell fails (e.g. a crashed data-loader worker or a killed kernel), the whole notebook is
  re-executed from the top up to --retries times, which resumes where it stopped. The failed attempt's
  executed notebook is kept as train_final_v2_executed.attemptN.ipynb. A failure of the dataset
  verification or readiness gate is NOT retried (it is not transient).
* A PID lock (outputs/final_v2_logs/pipeline.lock) prevents duplicate GPU jobs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, DeadKernelError

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "outputs" / "final_v2_logs"
LOCK = LOGS / "pipeline.lock"
FATAL_TAG = "V2_FATAL"      # printed by gate cells; such failures are never retried


def now() -> str:
    return f"{dt.datetime.now():%F %T}"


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
        if pid > 0 and pid != os.getpid() and _alive(pid):
            sys.exit(f"Another V2 pipeline is running (PID {pid}, {LOCK}); refusing to start a duplicate.")
    LOCK.write_text(f"{os.getpid()} {dt.datetime.now().isoformat(timespec='seconds')}\n")


def execute_once(nb_path: str, out: Path) -> tuple[bool, bool]:
    """Returns (success, fatal)."""
    nb = nbformat.read(nb_path, as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", allow_errors=False,
                            resources={"metadata": {"path": str(ROOT)}})
    print(f"[{now()}] executing {nb_path} -> {out}", flush=True)
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            first = (cell.source.splitlines() or [""])[0][:90]
            print(f"[{now()}] cell {i}: {first}", flush=True)
            try:
                client.execute_cell(cell, i)
            except (CellExecutionError, DeadKernelError) as e:
                nbformat.write(nb, out)
                msg = str(e)
                fatal = FATAL_TAG in msg or FATAL_TAG in "".join(
                    o.get("text", "") for o in cell.get("outputs", []) if o.get("output_type") == "stream")
                print(f"[{now()}] FAILED in cell {i} ({'fatal' if fatal else 'retryable'}); outputs saved to {out}\n"
                      f"{msg[-4000:]}", flush=True)
                return False, fatal
            finally:
                nbformat.write(nb, out)
    return True, False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notebook", default=str(ROOT / "train_final_v2.ipynb"))
    ap.add_argument("--output", default=str(ROOT / "train_final_v2_executed.ipynb"))
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry-wait", type=int, default=300, help="seconds between attempts")
    args = ap.parse_args()
    acquire_lock()
    out = Path(args.output)
    try:
        for attempt in range(args.retries + 1):
            ok, fatal = execute_once(args.notebook, out)
            if ok:
                print(f"[{now()}] finished; executed notebook: {out}", flush=True)
                return
            keep = out.with_name(f"{out.stem}.attempt{attempt + 1}{out.suffix}")
            shutil.copyfile(out, keep)
            if fatal or attempt == args.retries:
                print(f"[{now()}] giving up after attempt {attempt + 1} ({'fatal gate failure' if fatal else 'retries exhausted'}); "
                      f"see {keep}", flush=True)
                sys.exit(1)
            print(f"[{now()}] attempt {attempt + 1} failed; resuming in {args.retry_wait}s "
                  f"(attempt {attempt + 2}/{args.retries + 1})", flush=True)
            time.sleep(args.retry_wait)
    finally:
        if LOCK.is_file() and LOCK.read_text().split()[0] == str(os.getpid()):
            LOCK.unlink()


if __name__ == "__main__":
    main()

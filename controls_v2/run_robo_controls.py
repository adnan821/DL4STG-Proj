#!/usr/bin/env python3
"""Execute the DLSTG v2 control notebooks on Ubuntu. Launch with the project venv."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

STAGES = (
    "08_participant_spread", "09_g2_controls", "10_label_shuffle", "11_eog_only",
    "12_temporal_shuffle", "13_third_seed", "14_channel_readout",
)
DATASETS = ("ds005273", "ds006171")


def note(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def atomic_write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def execute(source, output):
    import nbformat
    from nbclient import NotebookClient

    class LoggedClient(NotebookClient):
        def process_message(self, msg, cell, cell_index):
            if msg["msg_type"] == "stream":
                print(msg["content"]["text"], end="", flush=True)
            elif msg["msg_type"] == "error":
                note(f"{msg['content']['ename']}: {msg['content']['evalue']}")
            return super().process_message(msg, cell, cell_index)

    nb = nbformat.read(source, as_version=4)
    # A private kernelspec binds the kernel to this exact venv even if the
    # workstation also has system-wide Jupyter and ROS kernels installed.
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "kernels" / "robo-eeg"
        spec.mkdir(parents=True)
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "robo EEG", "language": "python",
        }))
        os.environ["JUPYTER_PATH"] = os.pathsep.join(filter(None, [tmp, os.getenv("JUPYTER_PATH")]))
        client = LoggedClient(nb, kernel_name="robo-eeg", timeout=None, allow_errors=False)
        try:
            client.execute(cwd=str(source.parent))
        finally:
            atomic_write(output, nbformat.writes(nb).encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=(*DATASETS, "both"), default="both")
    p.add_argument("--core", action="store_true", help="Run stages 08–12 only")
    p.add_argument("--list", action="store_true", help="Validate paths and print the queue")
    args = p.parse_args()
    project = Path.home() / "Documents/DLSTG/proj"
    root = project / "controls_v2"
    datasets = DATASETS if args.dataset == "both" else (args.dataset,)
    stages = STAGES[:5] if args.core else STAGES
    queue = [(ds, stage, root / ds / "notebooks" / (stage + ".ipynb"))
             for stage in stages for ds in datasets]
    for ds, stage, source in queue:
        if not source.is_file():
            raise SystemExit(f"Missing notebook: {source}")
        if args.list:
            print(ds, stage)
    if args.list:
        return 0
    if Path(sys.prefix).resolve() != (project / ".venv").resolve():
        raise SystemExit(f"Launch with {project}/.venv/bin/python")
    import nbclient, nbformat, ipykernel, torch  # validate dependencies before starting
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in the project venv.")
    state = root / "batch_runs"
    state.mkdir(parents=True, exist_ok=True)
    failed = []
    with (state / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another controls queue is already running.")
        note(f"GPU: {torch.cuda.get_device_name(0)}. Queue contains {len(queue)} notebooks.")
        for ds, stage, source in queue:
            if stage.startswith("14_") and (ds, STAGES[1]) in failed:
                note(f"BLOCKED {ds}/{stage}: notebook 09 failed")
                failed.append((ds, stage))
                continue
            dest = state / ds / stage
            dest.mkdir(parents=True, exist_ok=True)
            result, marker = dest / "executed.ipynb", dest / "success.json"
            signature = digest(source.read_bytes())
            if result.is_file() and marker.is_file():
                saved = json.loads(marker.read_text())
                if saved == {"source": signature, "result": digest(result.read_bytes())}:
                    note(f"SKIP {ds}/{stage} (completed)")
                    continue
            marker.unlink(missing_ok=True)
            log = dest / "run.log"
            note(f"START {ds}/{stage} | {log}")
            with log.open("a") as stream:
                print(f"\n=== {time.ctime()} ===", file=stream, flush=True)
                proc = subprocess.run([sys.executable, "-u", __file__, "--worker",
                                       str(source), str(result)], stdout=stream,
                                      stderr=subprocess.STDOUT)
            if proc.returncode:
                failed.append((ds, stage))
                note(f"FAILED {ds}/{stage} | see {log}")
                continue
            atomic_write(marker, json.dumps({"source": signature, "result": digest(result.read_bytes())}).encode())
            note(f"DONE {ds}/{stage}")
    note(f"Queue finished. Failed or blocked: {failed or 'none'}")
    return int(bool(failed))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        try:
            execute(Path(sys.argv[2]), Path(sys.argv[3]))
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    else:
        sys.exit(main())

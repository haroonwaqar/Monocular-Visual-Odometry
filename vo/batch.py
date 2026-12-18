"""Resumable batch execution for the VO experiment runner."""
import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .degrade import KINDS
from .datasets import load_sequence
from .frontends import ALL_FRONTENDS


_RESULT_FIELDS = (
    "job_id", "dataset", "sequence", "frontend", "degradation", "level",
    "frames", "stride", "scale", "device", "status", "ate_rmse_m",
    "rpe_trans_rmse_m", "rpe_rot_rmse_deg", "mean_ms_per_frame",
    "mean_inliers", "tracking_started", "n_failed_frames", "first_lost_step", "path_length_m",
    "command", "error",
)


def _job_id(args, seq, frontend, degradation, level):
    root_id = hashlib.sha256(str(Path(args.root).resolve()).encode()).hexdigest()[:8]
    return (
        f"{args.dataset}_{root_id}_{seq}_{frontend}_{degradation}{level:g}"
        f"_f{args.max_frames}_s{args.stride}_{args.scale}_{args.device}_n{args.n_features}"
        f"_i{args.min_inliers}_l{args.lost_after}_r{args.rpe_delta:g}"
    )


def _write_table(path, rows):
    temporary_path = path.with_suffix(".csv.tmp")
    with temporary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    os.replace(temporary_path, path)


def _read_table(path):
    if not path.exists():
        return {}
    with path.open(newline="") as stream:
        return {row["job_id"]: row for row in csv.DictReader(stream)}


def _log_failure(path, job_id, command, message, output=""):
    with path.open("a") as stream:
        stream.write(f"\n[{job_id}]\n{shlex.join(command)}\n{message}\n")
        if output:
            stream.write(output)
            if not output.endswith("\n"):
                stream.write("\n")


def _command(args, seq, frontend, degradation, level, output_dir, project_root):
    return [
        sys.executable,
        str(project_root / "run_experiment.py"),
        "--dataset", args.dataset,
        "--root", str(Path(args.root).resolve()),
        "--seq", seq,
        "--frontend", frontend,
        "--stride", str(args.stride),
        "--max_frames", str(args.max_frames),
        "--degrade", degradation,
        "--level", str(level),
        "--scale", args.scale,
        "--n_features", str(args.n_features),
        "--min_inliers", str(args.min_inliers),
        "--lost_after", str(args.lost_after),
        "--device", args.device,
        "--rpe_delta", str(args.rpe_delta),
        "--out", str(output_dir),
    ]


def _summary_row(job_id, args, seq, frontend, degradation, level, command, summary):
    return {
        "job_id": job_id,
        "dataset": args.dataset,
        "sequence": seq,
        "frontend": frontend,
        "degradation": degradation,
        "level": level,
        "frames": summary["frames"],
        "stride": args.stride,
        "scale": args.scale,
        "device": args.device,
        "status": "complete",
        "ate_rmse_m": summary.get("ate_rmse_m", ""),
        "rpe_trans_rmse_m": summary.get("rpe_trans_rmse_m", ""),
        "rpe_rot_rmse_deg": summary.get("rpe_rot_rmse_deg", ""),
        "mean_ms_per_frame": summary.get("mean_ms_per_frame", ""),
        "mean_inliers": summary.get("mean_inliers", ""),
        "tracking_started": summary.get("tracking_started", ""),
        "n_failed_frames": summary.get("n_failed_frames", ""),
        "first_lost_step": summary.get("first_lost_step", ""),
        "path_length_m": summary.get("path_length_m", ""),
        "command": shlex.join(command),
        "error": "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["kitti", "4seasons"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--seqs", nargs="+", required=True)
    parser.add_argument("--frontends", nargs="+", choices=ALL_FRONTENDS, default=list(ALL_FRONTENDS))
    parser.add_argument("--degradations", nargs="+", choices=KINDS, default=["none"])
    parser.add_argument("--levels", nargs="+", type=float, default=[0.0])
    parser.add_argument("--max_frames", type=int, default=100)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--scale", choices=["gt", "unit"], default="gt")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--n_features", type=int, default=3000)
    parser.add_argument("--min_inliers", type=int, default=15)
    parser.add_argument("--lost_after", type=int, default=5)
    parser.add_argument("--rpe_delta", type=float, default=100.0)
    parser.add_argument("--out", default="results/batch")
    args = parser.parse_args()
    if args.max_frames < 1 or args.stride < 1:
        parser.error("--max_frames and --stride must be positive")
    if any(level < 0.0 or level > 1.0 for level in args.levels):
        parser.error("--levels must be between 0 and 1")
    if args.n_features < 1 or args.min_inliers < 1 or args.lost_after < 1:
        parser.error("feature and tracking limits must be positive")
    if args.rpe_delta <= 0.0:
        parser.error("--rpe_delta must be positive")

    project_root = Path(__file__).resolve().parent.parent
    results_dir = Path(args.out).resolve()
    runs_dir = results_dir / "runs"
    logs_dir = results_dir / "logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    table_path = results_dir / "results.csv"
    failures_path = results_dir / "failures.log"
    rows = _read_table(table_path)

    sequences = {}
    for seq in args.seqs:
        try:
            sequences[seq] = load_sequence(args.dataset, args.root, seq)
        except (FileNotFoundError, OSError, ValueError) as error:
            sequences[seq] = error

    cases = []
    for seq in args.seqs:
        for frontend in args.frontends:
            for degradation in args.degradations:
                levels = [0.0] if degradation == "none" else args.levels
                for level in levels:
                    cases.append((seq, frontend, degradation, level))

    for seq, frontend, degradation, level in cases:
        job_id = _job_id(args, seq, frontend, degradation, level)
        job_output = runs_dir / job_id
        command = _command(args, seq, frontend, degradation, level, job_output, project_root)
        run_name = f"{args.dataset}_{seq}_{frontend}_{degradation}{level:g}_s{args.stride}"
        summary_path = job_output / run_name / "summary.json"
        per_frame_path = summary_path.parent / "per_frame.csv"
        sequence = sequences[seq]

        if isinstance(sequence, Exception):
            message = f"sequence load failed: {type(sequence).__name__}: {sequence}"
            row = {
                "job_id": job_id, "dataset": args.dataset, "sequence": seq,
                "frontend": frontend, "degradation": degradation, "level": level,
                "frames": "", "stride": args.stride, "scale": args.scale,
                "device": args.device, "status": "failed", "command": shlex.join(command),
                "error": message,
            }
            _log_failure(failures_path, job_id, command, message)
            rows[job_id] = row
            _write_table(table_path, rows)
            print(f"{job_id}: {message}", file=sys.stderr)
            continue

        expected_frames = min(args.max_frames, (len(sequence) + args.stride - 1) // args.stride)
        if args.scale == "gt" and sequence.gt is None:
            message = "ground-truth poses are missing; refusing to run without the requested GT scale"
            row = {
                "job_id": job_id, "dataset": args.dataset, "sequence": seq,
                "frontend": frontend, "degradation": degradation, "level": level,
                "frames": "", "stride": args.stride, "scale": args.scale,
                "device": args.device, "status": "blocked", "command": shlex.join(command),
                "error": message,
            }
            _log_failure(failures_path, job_id, command, message)
            rows[job_id] = row
            _write_table(table_path, rows)
            print(f"{job_id}: {message}", file=sys.stderr)
            continue

        if summary_path.is_file() and per_frame_path.is_file():
            try:
                summary = json.loads(summary_path.read_text())
            except (OSError, json.JSONDecodeError):
                summary = {}
            if summary.get("frames") == expected_frames:
                rows[job_id] = _summary_row(
                    job_id, args, seq, frontend, degradation, level, command, summary
                )
                _write_table(table_path, rows)
                print(f"{job_id}: already complete; skipping")
                continue

        print(f"Running {job_id}")
        completed = subprocess.run(
            command, cwd=project_root, capture_output=True, text=True, check=False
        )
        log_path = logs_dir / f"{job_id}.log"
        log_path.write_text(completed.stdout + completed.stderr)
        if completed.returncode != 0:
            message = f"run_experiment.py exited with status {completed.returncode}"
            _log_failure(failures_path, job_id, command, message, completed.stdout + completed.stderr)
            row = {
                "job_id": job_id, "dataset": args.dataset, "sequence": seq,
                "frontend": frontend, "degradation": degradation, "level": level,
                "frames": "", "stride": args.stride, "scale": args.scale,
                "device": args.device, "status": "failed", "command": shlex.join(command),
                "error": message,
            }
        else:
            try:
                summary = json.loads(summary_path.read_text())
            except (OSError, json.JSONDecodeError) as error:
                message = f"could not read run summary: {type(error).__name__}: {error}"
                _log_failure(failures_path, job_id, command, message, completed.stdout + completed.stderr)
                row = {
                    "job_id": job_id, "dataset": args.dataset, "sequence": seq,
                    "frontend": frontend, "degradation": degradation, "level": level,
                    "frames": "", "stride": args.stride, "scale": args.scale,
                    "device": args.device, "status": "failed", "command": shlex.join(command),
                    "error": message,
                }
            else:
                if summary.get("frames") != expected_frames or not per_frame_path.is_file():
                    message = (
                        f"incomplete output: expected {expected_frames} frames and a per_frame.csv"
                    )
                    _log_failure(failures_path, job_id, command, message, completed.stdout + completed.stderr)
                    row = {
                        "job_id": job_id, "dataset": args.dataset, "sequence": seq,
                        "frontend": frontend, "degradation": degradation, "level": level,
                        "frames": summary.get("frames", ""), "stride": args.stride,
                        "scale": args.scale, "device": args.device, "status": "failed",
                        "command": shlex.join(command), "error": message,
                    }
                else:
                    row = _summary_row(
                        job_id, args, seq, frontend, degradation, level, command, summary
                    )
        rows[job_id] = row
        _write_table(table_path, rows)
        if row["status"] == "complete":
            print(f"{job_id}: complete")
        else:
            print(f"{job_id}: {row['status']} - {row['error']}", file=sys.stderr)

    print(f"Results table: {table_path}")
    print(f"Failure log: {failures_path}")


if __name__ == "__main__":
    main()

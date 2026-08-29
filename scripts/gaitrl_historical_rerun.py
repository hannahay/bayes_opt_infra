#!/usr/bin/env python3
"""Rerun GaitRL historical bayes-opt nights with correct per-night target amps."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import polars as pl

EXP = Path("/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/GaitRL")
REPORTED = Path(
    "/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/Bayes_Opt_reported_sessions.csv"
)
SKIP = Path(
    "/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/Bayes_Opt_sessions_to_skip.csv"
)
TEMPLATE = EXP / "adaptive_config_L_template.json"
CONFIG_OUT = EXP / "adaptive_config_L.json"
TARGET_AMPS = EXP / "current_target_amps.json"
PIPELINE = Path(__file__).resolve().parents[1] / "dags/main_bayes_opt_pipeline.py"
PYTHON = Path("/home/hannac/miniconda3/envs/RCS_SC_env/bin/python")

NIGHTS = [
    {
        "session": "Session1787293297677",
        "nrem_mA": 4.9,
        "wake_mA": 4.9,
        "skip_after": ["Session1787379161305", "Session1787810676042"],
    },
    {
        "session": "Session1787379161305",
        "nrem_mA": 2.5,
        "wake_mA": 4.9,
        "skip_after": ["Session1787810676042"],
    },
    {
        "session": "Session1787810676042",
        "nrem_mA": 4.0,
        "wake_mA": 4.9,
        "skip_after": [],
    },
]

BASE_SKIP_ROWS = [
    ("Session1787205755831", "GaitR", "Moved to baseline; raw_data.parquet missing at bayes_opt path (Aug 19 night)"),
    ("Session1787031913706", "GaitR", "Aug 17 - raw_data.parquet missing"),
    ("Session1787122106364", "GaitR", "Aug 18 - raw_data.parquet missing"),
]


def write_skip(session_ids: list[str]) -> None:
    lines = ["Session#,RCS#,Notes"]
    for sid, rcs, note in BASE_SKIP_ROWS:
        lines.append(f"{sid},{rcs},{note}")
    for sid in session_ids:
        lines.append(f"{sid},GaitR,GaitRL historical rerun queue")
    SKIP.write_text("\n".join(lines) + "\n")


def write_adaptive_config(nrem_mA: float, wake_mA: float) -> None:
    cfg = json.loads(TEMPLATE.read_text())
    program0 = cfg["Adaptive"]["Program0"]
    program0["State0AmpInMilliamps"] = nrem_mA
    program0["State1AmpInMilliamps"] = wake_mA
    CONFIG_OUT.write_text(json.dumps(cfg, indent=4) + "\n")


def write_target_amp(nrem_mA: float) -> None:
    TARGET_AMPS.write_text(json.dumps({"Left": nrem_mA}, indent=4) + "\n")


def reset_reported() -> None:
    df = pl.read_csv(REPORTED, infer_schema_length=10000, ignore_errors=True)
    sessions = {n["session"] for n in NIGHTS}
    out = df.filter(~((pl.col("RCS#") == "GaitR") & pl.col("Session#").is_in(list(sessions))))
    out.write_csv(REPORTED)


def reset_experiment() -> None:
    ax = EXP / "Bilateral_Delta_Optimization.json"
    if ax.exists():
        ax.unlink()
    trials = EXP / "trials"
    if trials.exists():
        import shutil
        shutil.rmtree(trials)
    subprocess.run(
        [str(PYTHON), str(EXP.parent.parent.parent / "home/hannac/Documents/code_refactor/bayes_opt_infra/src/experiment_tracker/initialize_experiment.py")],
        check=False,
    )


def run_pipeline() -> int:
    proc = subprocess.run([str(PYTHON), str(PIPELINE)], cwd=PIPELINE.parent.parent)
    return proc.returncode


def main() -> None:
    init_script = Path(__file__).resolve().parents[1] / "src/experiment_tracker/initialize_experiment.py"
    init_yaml = Path(__file__).resolve().parents[1] / "configs/GaitRL/GaitRL_sleep_aDBS_ax_init.yaml"

    print("Resetting reported sessions and Ax experiment...")
    reset_reported()
    ax = EXP / "Bilateral_Delta_Optimization.json"
    if ax.exists():
        ax.unlink()
    trials = EXP / "trials"
    if trials.exists():
        import shutil
        shutil.rmtree(trials)
    subprocess.run([str(PYTHON), str(init_script), str(init_yaml)], check=True)

    all_sessions = [n["session"] for n in NIGHTS]
    for i, night in enumerate(NIGHTS, 1):
        skip_sessions = [s for s in all_sessions if s != night["session"]]
        print(f"\n=== Step {i}: {night['session']} NREM={night['nrem_mA']} mA ===")
        write_adaptive_config(night["nrem_mA"], night["wake_mA"])
        write_target_amp(night["nrem_mA"])
        write_skip(skip_sessions)
        rc = run_pipeline()
        if rc != 0:
            print(f"Pipeline exited {rc} on step {i}")
            sys.exit(rc)

    write_skip([s for s in all_sessions if s != NIGHTS[-1]["session"]])
    # Final: only base skip rows remain (all nights processed)
    print("\nDone.")


if __name__ == "__main__":
    main()

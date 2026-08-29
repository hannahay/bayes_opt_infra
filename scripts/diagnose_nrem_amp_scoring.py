#!/usr/bin/env python3
"""Diagnose NREM State 0 scoring vs logged amp / trial target (debug session ad6946)."""
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_source.data_source_funcs import (
    forward_fill_adaptive_columns,
    select_nrem_ld0_fft_grid,
)

EXP = Path("/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/GaitRL")
NREM_LABEL = "State 0"


def main() -> None:
    for trial_dir in sorted(EXP.glob("trials/[0-9]*")):
        sessions_path = trial_dir / "sessions_info.parquet"
        target_path = trial_dir / "current_target_amps.json"
        if not sessions_path.exists() or not target_path.exists():
            continue
        target = json.load(open(target_path))["Left"]
        sessions = pl.read_parquet(sessions_path)
        report = sessions.filter(pl.col("Side") == "Left")["session_report_path"][0]
        filled = forward_fill_adaptive_columns(
            pl.read_parquet(str(Path(report) / "raw_data.parquet")).sort("localTime")
        )
        grid = select_nrem_ld0_fft_grid(filled, NREM_LABEL, target)
        ev = filled.filter(pl.col("Adaptive_CurrentAdaptiveState_original").is_not_null())
        print(
            f"{trial_dir.name}: target={target}mA "
            f"State0_logged={ev.filter(pl.col('Adaptive_CurrentAdaptiveState_original')==NREM_LABEL)['amp_mA_original'].unique().to_list()} "
            f"scored_fft_rows={grid.height}"
        )


if __name__ == "__main__":
    main()

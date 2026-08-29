#!/usr/bin/env python3
"""Regenerate GaitRL bayes-opt night plots in physical session order.

Folder index = chronological night (0, 1, 2), not Ax trial index.
Night 2 (Session ...305) is QC_FAILED but still gets plots for review.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from src.data_source.data_source_funcs import get_bilateral_rcs_data
from src.reporting import viz_funcs
from src.reporting.reporter_utils import log_plotting_result

EXP = Path("/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/GaitRL")
INCOMING = Path("/media/usb_data/hannac_backup/Sleep_aDBS/Sleep_aDBS_reported_sessions.csv")
TEMPLATE = EXP / "adaptive_config_L_template.json"
TRIALS_ROOT = EXP / "trials"

PLOT_KWARGS = {
    "nrem_state_base_path": "/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/{participant}/{device}/rcs_state_to_NREM_mapping.json",
    "current_target_amps_path": "/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/{participant}/current_target_amps.json",
    "baseline_running_stats_path": "/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/{participant}/{device}/rolling_avg_delta_power_for_each_baseline_night.parquet",
    "pattern_match_config_path": "/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/{participant}/{device}/correlation_threshold_and_window_length.json",
}

# Physical session order (not Ax trial index).
SESSIONS = [
    {
        "folder_index": 0,
        "session": "Session1787293297677",
        "nrem_mA": 4.9,
        "wake_mA": 4.9,
        "ax_trial": 0,
        "qc_status": "scored",
        "label": "Night 1 (Aug 20–21)",
    },
    {
        "folder_index": 1,
        "session": "Session1787379161305",
        "nrem_mA": 2.5,
        "wake_mA": 4.9,
        "ax_trial": None,
        "qc_status": "QC_FAILED",
        "label": "Night 2 (Aug 21–22)",
    },
    {
        "folder_index": 2,
        "session": "Session1787810676042",
        "nrem_mA": 4.0,
        "wake_mA": 4.9,
        "ax_trial": 1,
        "qc_status": "scored",
        "label": "Night 3 (Aug 26–27)",
    },
]


def write_configs(nrem_mA: float, wake_mA: float, out_dir: Path) -> None:
    cfg = json.loads(TEMPLATE.read_text())
    program0 = cfg["Adaptive"]["Program0"]
    program0["State0AmpInMilliamps"] = nrem_mA
    program0["State1AmpInMilliamps"] = wake_mA
    cfg_text = json.dumps(cfg, indent=4) + "\n"
    target_text = json.dumps({"Left": nrem_mA}, indent=4) + "\n"
    (EXP / "adaptive_config_L.json").write_text(cfg_text)
    (EXP / "current_target_amps.json").write_text(target_text)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adaptive_config_L.json").write_text(cfg_text)
    (out_dir / "current_target_amps.json").write_text(target_text)


def main() -> None:
    all_sessions = pl.read_csv(INCOMING, infer_schema_length=10000, ignore_errors=True)

    for night in SESSIONS:
        idx = night["folder_index"]
        session_id = night["session"]
        out_dir = TRIALS_ROOT / str(idx)
        print(f"\n=== trials/{idx}: {night['label']} {session_id} ===")
        write_configs(night["nrem_mA"], night["wake_mA"], out_dir)

        session_info = all_sessions.filter(pl.col("Session#") == session_id)
        if session_info.height == 0:
            print(f"  SKIP: {session_id} not in incoming sessions CSV")
            continue

        meta = {
            "session": session_id,
            "physical_night_index": idx,
            "ax_trial_index": night["ax_trial"],
            "qc_status": night["qc_status"],
            "nrem_target_mA": night["nrem_mA"],
            "wake_target_mA": night["wake_mA"],
            "label": night["label"],
        }
        (out_dir / "session_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

        try:
            data = get_bilateral_rcs_data(session_info)
        except Exception as exc:
            print(f"  ERROR loading data: {exc}")
            continue

        for side, df in data.items():
            fig1 = viz_funcs.plot_single_night_power_band(
                df,
                power_column="Power_Band5",
                title="Power Band 5 (CTX Delta Power)",
                max_x_axis=40000,
            )
            log_plotting_result(
                fig1, f"plot_single_night_power_band_{side}", ["local"], None, str(out_dir)
            )

            fig2 = viz_funcs.plot_adaptive_state_and_amplitude(
                df,
                session_info=session_info,
                title="Adaptive State and Amplitude Analysis",
                figsize=[12, 8],
                nrem_state_base_path=PLOT_KWARGS["nrem_state_base_path"],
            )
            log_plotting_result(
                fig2, f"plot_adaptive_state_and_amplitude_{side}", ["local"], None, str(out_dir)
            )

            fig3 = viz_funcs.plot_session_against_baseline_aggregate(
                df,
                session_info=session_info,
                **PLOT_KWARGS,
            )
            log_plotting_result(
                fig3,
                f"plot_session_against_baseline_aggregate_{side}",
                ["local"],
                None,
                str(out_dir),
            )

        print(f"  plots -> {out_dir}")

    print("\nDone. Folder index = physical night order; see session_metadata.json in each folder.")


if __name__ == "__main__":
    main()

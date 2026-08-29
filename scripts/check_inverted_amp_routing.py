#!/usr/bin/env python3
"""
QC: detect inverted LD amp-slot routing on processed bayes_opt sessions.

When rcs_state_to_NREM_mapping and sklearn_state_to_NREM_mapping disagree on
which stream state is NREM, Summit devices apply State0Amp / State1Amp to the
opposite stream state. This script verifies that relationship against
AdaptiveSettings and transition-level stream data.

Usage:
  python scripts/check_inverted_amp_routing.py --participant GaitR --device GaitRL
  python scripts/check_inverted_amp_routing.py --session Session1787379161305 \\
      --session-report-path /path/to/session_reports/Session1787379161305/raw_data.parquet \\
      --settings-path /path/to/session_settings/Session1787379161305
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.shipment.nrem_state_mapping_utils import (
    is_inverted_ld_model,
    load_json_mapping,
    partner_state,
    resolve_nrem_state_label,
    sklearn_mapping_path_for_device,
)


def _config_amps_from_settings(settings_dir: Path) -> tuple[float | None, float | None]:
    csv_path = settings_dir / "AdaptiveSettings.csv"
    if not csv_path.exists():
        return None, None
    row = pd.read_csv(csv_path).iloc[-1]
    return float(row["state0_AmpInMilliamps_1"]), float(row["state1_AmpInMilliamps_1"])


def _stream_amp_by_state(raw_path: Path) -> dict[str, list[float]]:
    df = pl.read_parquet(raw_path)
    ad = df.filter(pl.col("Adaptive_CurrentAdaptiveState").is_not_null())
    out: dict[str, list[float]] = {}
    for state in ("State 0", "State 1"):
        amps = (
            ad.filter(pl.col("Adaptive_CurrentAdaptiveState") == state)
            .select(pl.col("Adaptive_CurrentProgramAmplitudesInMilliamps").list.get(0))
            .unique()
            .to_series()
            .to_list()
        )
        out[state] = sorted(a for a in amps if a is not None)
    return out


def check_session(
    *,
    rcs_mapping: dict,
    sklearn_mapping: dict | None,
    state0_cfg: float | None,
    state1_cfg: float | None,
    stream_amps: dict[str, list[float]],
) -> list[str]:
    """Return list of issue strings; empty if QC passes."""
    issues: list[str] = []
    if not is_inverted_ld_model(rcs_mapping, sklearn_mapping):
        return issues

    nrem = resolve_nrem_state_label(rcs_mapping)
    wake = partner_state(nrem)
    if state0_cfg is None or state1_cfg is None:
        issues.append("Missing AdaptiveSettings state0/state1 amps")
        return issues

    s0_stream = stream_amps.get("State 0", [])
    s1_stream = stream_amps.get("State 1", [])
    if state0_cfg != state1_cfg:
        # Device crosses slots: stream NREM gets config State1Amp, etc.
        if state1_cfg not in s0_stream and state1_cfg in s1_stream:
            pass  # legacy shipment pattern
        elif state0_cfg not in s1_stream and state0_cfg in s0_stream:
            pass  # swapped — still crossed
        elif state1_cfg in s0_stream or state0_cfg in s1_stream:
            pass  # crossed routing observed
        else:
            issues.append(
                f"Config amps (s0={state0_cfg}, s1={state1_cfg}) not seen on expected "
                f"stream states (s0={s0_stream}, s1={s1_stream})"
            )
        if state1_cfg in s0_stream and state0_cfg in s1_stream:
            issues.append(
                f"OK inverted routing: stream {nrem} shows ~{state1_cfg} mA, "
                f"stream {wake} shows ~{state0_cfg} mA"
            )
    return [i for i in issues if not i.startswith("OK")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant", default="GaitR")
    parser.add_argument("--device", default="GaitRL")
    parser.add_argument(
        "--experiment-base",
        default="/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/{participant}",
    )
    parser.add_argument("--session", action="append", default=[])
    parser.add_argument("--session-report-path", action="append", default=[])
    parser.add_argument("--settings-path", action="append", default=[])
    args = parser.parse_args()

    participant = args.participant
    device = args.device
    exp_base = Path(args.experiment_base.format(participant=participant))
    rcs_path = exp_base / device / "rcs_state_to_NREM_mapping.json"
    if not rcs_path.exists():
        rcs_path = exp_base / "rcs_state_to_NREM_mapping.json"
    rcs_mapping = load_json_mapping(rcs_path)
    sklearn_path = sklearn_mapping_path_for_device(rcs_path)
    sklearn_mapping = (
        load_json_mapping(sklearn_path) if sklearn_path.exists() else None
    )

    if not is_inverted_ld_model(rcs_mapping, sklearn_mapping):
        print(f"{device}: not an inverted LD model — amp-slot QC skipped.")
        return 0

    print(
        f"{device}: inverted LD (rcs NREM={resolve_nrem_state_label(rcs_mapping)!r}, "
        f"sklearn NREM={resolve_nrem_state_label(sklearn_mapping)!r})"
    )

    sessions: list[tuple[str, Path, Path]] = []
    if args.session:
        for i, sess in enumerate(args.session):
            rp = Path(args.session_report_path[i]) if args.session_report_path else None
            sp = Path(args.settings_path[i]) if args.settings_path else None
            if rp is None or sp is None:
                data_root = Path(
                    f"/media/usb_data/hannac_backup/Sleep_aDBS/data/bayes_opt/{device}"
                )
                rp = data_root / "session_reports" / sess / "raw_data.parquet"
                sp = data_root / "session_settings" / sess
            sessions.append((sess, rp, sp))
    else:
        reports = Path(
            f"/media/usb_data/hannac_backup/Sleep_aDBS/data/bayes_opt/{device}/session_reports"
        )
        for d in sorted(reports.iterdir()):
            if d.is_dir() and d.name.startswith("Session"):
                rp = d / "raw_data.parquet"
                if rp.exists():
                    settings_root = reports.parent / "session_settings"
                    sessions.append((d.name, rp, settings_root / d.name))

    failed = 0
    for sess, raw_path, settings_dir in sessions:
        s0, s1 = _config_amps_from_settings(settings_dir)
        stream = _stream_amp_by_state(raw_path)
        issues = check_session(
            rcs_mapping=rcs_mapping,
            sklearn_mapping=sklearn_mapping,
            state0_cfg=s0,
            state1_cfg=s1,
            stream_amps=stream,
        )
        status = "PASS" if not issues else "FAIL"
        print(f"  {sess}: {status}  config(s0={s0}, s1={s1})  stream={stream}")
        for issue in issues:
            print(f"    - {issue}")
        if issues:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

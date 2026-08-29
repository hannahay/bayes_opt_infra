#!/usr/bin/env python3
"""Add new Left (NREM) amp values to the live GaitRL Ax search space."""
from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from ax.core.parameter import ChoiceParameter
from ax.service.ax_client import AxClient

EXP = Path("/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/GaitRL")
AX_PATH = EXP / "Bilateral_Delta_Optimization.json"


def expand_search_space(new_values: list[float]) -> None:
    if not AX_PATH.exists():
        raise SystemExit(f"Missing Ax experiment: {AX_PATH}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = AX_PATH.with_suffix(f".json.bak_before_expand_{stamp}")
    shutil.copy2(AX_PATH, backup)
    print(f"Backup: {backup}")

    client = AxClient.load_from_json_file(str(AX_PATH))
    exp = client.experiment
    param = exp.search_space.parameters["Left"]
    if not isinstance(param, ChoiceParameter):
        raise SystemExit(f"Expected ChoiceParameter, got {type(param)}")

    existing = set(float(v) for v in param.values)
    to_add = [v for v in new_values if v not in existing]
    if not to_add:
        print("No new values to add; search space unchanged:", sorted(existing))
        return

    updated = param.add_values(to_add)
    exp.search_space.update_parameter(updated)
    print(f"Added {to_add}; Left values now: {list(updated.values)}")

    client.save_to_json_file(filepath=str(AX_PATH))
    print(f"Saved: {AX_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "values",
        nargs="+",
        type=float,
        help="New Left mA values to add (e.g. 5.1)",
    )
    args = parser.parse_args()
    expand_search_space(args.values)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Rebuild GaitRL Ax experiment with correct trial arms:

  Ax trial 0: 4.9 mA (night 1) reward -1.09
  Ax trial 1: 4.0 mA (night 3) reward -3.06  [was wrongly logged as 2.5 mA]

Night 2 (2.5 mA, QC_FAILED) is not in Ax. Then fetch next suggestion + ship Dropbox.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl
import yaml
from ax.service.ax_client import AxClient, ObjectiveProperties

from src.shipment.shipment_funcs import ship_rcs_adaptive_configs_to_device

EXP = Path("/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/GaitRL")
AX_PATH = EXP / "Bilateral_Delta_Optimization.json"
INIT_YAML = Path(__file__).resolve().parents[1] / "configs/GaitRL/GaitRL_sleep_aDBS_ax_init.yaml"
PYTHON = Path("/home/hannac/miniconda3/envs/RCS_SC_env/bin/python")

COMPLETED_TRIALS = [
    {
        "Left": 4.9,
        "session": "Session1787293297677",
        "reward": -1.0944791805,
        "sem": 5.067576381769339e-05,
        "label": "night 1 / Ax trial 0",
    },
    {
        "Left": 4.0,
        "session": "Session1787810676042",
        "reward": -3.0596142292,
        "sem": 6.905000e-07,
        "label": "night 3 / Ax trial 1",
    },
]
METRIC = "bilaterally_weighted_average_NREM_delta_power"


def backup_ax_file() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = AX_PATH.with_suffix(f".json.bak_before_rebuild_{stamp}")
    if AX_PATH.exists():
        shutil.copy2(AX_PATH, backup)
    return backup


def create_fresh_experiment() -> AxClient:
    with open(INIT_YAML) as f:
        config = yaml.safe_load(f)
    client = AxClient(random_seed=config["experiment"].get("random_seed", 42))
    client.create_experiment(
        name=config["experiment"]["name"],
        parameters=config["parameters"],
        objectives={
            obj["name"]: ObjectiveProperties(minimize=obj.get("minimize", True))
            for obj in config["objectives"]
        },
        choose_generation_strategy_kwargs=config.get(
            "choose_generation_strategy_kwargs", {}
        ),
    )
    return client


def print_trials(client: AxClient) -> None:
    exp = client.experiment
    for i in range(exp.num_trials):
        t = exp.trials[i]
        arm = dict(t.arm.parameters) if t.arm else {}
        fd = t.fetch_data()
        mean = float(fd.df["mean"].iloc[0]) if not fd.df.empty else None
        print(f"  trial {i}: {t.status.name}  Left={arm.get('Left')}  reward={mean}")


def main() -> None:
    backup = backup_ax_file()
    print(f"Backup: {backup}")

    client = create_fresh_experiment()
    print("Fresh experiment created.")

    for spec in COMPLETED_TRIALS:
        _params, trial_idx = client.attach_trial(parameters={"Left": spec["Left"]})
        client.complete_trial(
            trial_index=trial_idx,
            raw_data={METRIC: (spec["reward"], spec["sem"])},
        )
        print(
            f"Attached+completed trial {trial_idx}: Left={spec['Left']} mA "
            f"({spec['label']}) reward={spec['reward']:.4f}"
        )

    print("\nCompleted trials:")
    print_trials(client)

    params, next_idx = client.get_next_trial()
    print(f"\nNext trial: index={next_idx} params={params}")

    client.save_to_json_file(filepath=str(AX_PATH))

    session_info = pl.DataFrame(
        {
            "RCS#": ["GaitR"],
            "Session#": [COMPLETED_TRIALS[-1]["session"]],
            "Device": ["GaitRL"],
            "Side": ["Left"],
        }
    )
    shipment_cfg = {
        "shipment_destination_path": "/media/dropbox_hdd/Starr Lab Dropbox/{participant}/sleep_aDBS_configs",
        "dropbox_participant_aliases": {"GaitR": "GaitRCS05"},
        "adaptive_config_templates": {
            "Left": "/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/{participant}/{device}/adaptive_config_L_template.json",
        },
        "parameter_field_in_template": "Adaptive.Program0.{NREMState}AmpInMilliamps",
        "nrem_state_on_device": "/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/{participant}/{device}/rcs_state_to_NREM_mapping.json",
    }
    shipped = ship_rcs_adaptive_configs_to_device(params, session_info, **shipment_cfg)
    print(f"Shipped to Dropbox: {shipped}")

    (EXP / "current_target_amps.json").write_text(
        json.dumps({"Left": float(params["Left"])}, indent=4) + "\n"
    )

    next_dir = EXP / "trials" / "next_ax_suggestion"
    next_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "ax_trial_index": next_idx,
        "parameters": params,
        "rebuilt_completed_trials": [
            {"Left": t["Left"], "session": t["session"], "reward": t["reward"]}
            for t in COMPLETED_TRIALS
        ],
        "note": "Ax experiment rebuilt; trial 1 correctly 4.0 mA for night 3",
    }
    (next_dir / "next_trial.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {next_dir / 'next_trial.json'}")
    print("\nDone.")


if __name__ == "__main__":
    main()

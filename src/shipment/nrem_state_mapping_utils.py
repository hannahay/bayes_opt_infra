"""Helpers for RC+S NREM state labels vs adaptive amp slot routing (QC/diagnostics).

GaitRL (inverted LD model): rcs_state_to_NREM_mapping says State 0 = NREM, but the
device applies State0Amp when the stream shows State 1 and State1Amp when the stream
shows State 0. Use check_inverted_amp_routing.py to verify on session data.

Shipment and reward code write/read State0Amp per rcs mapping (NREM = State 0).
Fixing crossed routing requires a device/config change (Option C), not swapping amp
slots in shipment.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import bidict
import polars as pl


def load_json_mapping(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def resolve_nrem_state_label(mapping: Dict[str, Any]) -> str:
    """Return stream label for NREM, e.g. 'State 0'."""
    if "NREM" in mapping:
        return mapping["NREM"]
    inverted = bidict.bidict(mapping).inv
    assert "NREM" in inverted, "NREM not found in state mapping"
    return inverted["NREM"]


def partner_state(state_label: str) -> str:
    """State 0 <-> State 1."""
    index = int(state_label.replace("State ", ""))
    return f"State {1 - index}"


def sklearn_mapping_path_for_device(
    rcs_mapping_path: Path,
    sklearn_mapping_path: Optional[str] = None,
) -> Path:
    if sklearn_mapping_path:
        return Path(sklearn_mapping_path)
    return rcs_mapping_path.parent / "sklearn_state_to_NREM_mapping.json"


def is_inverted_ld_model(
    rcs_mapping: Dict[str, Any],
    sklearn_mapping: Optional[Dict[str, Any]],
) -> bool:
    """True when RC+S NREM label differs from native sklearn NREM label."""
    if not sklearn_mapping:
        return False
    return resolve_nrem_state_label(rcs_mapping) != resolve_nrem_state_label(
        sklearn_mapping
    )


def resolve_nrem_amp_slot_state(
    rcs_mapping: Dict[str, Any],
    sklearn_mapping: Optional[Dict[str, Any]] = None,
) -> str:
    """
    State label used in Adaptive.Program0.State{N}AmpInMilliamps for bayes updates.

    When the LD model is inverted (rcs vs sklearn NREM labels disagree), write the
    target amplitude to the partner state's amp slot so the device delivers it
    during stream NREM (State 0 for GaitRL).
    """
    nrem_label = resolve_nrem_state_label(rcs_mapping)
    if is_inverted_ld_model(rcs_mapping, sklearn_mapping):
        amp_slot = partner_state(nrem_label)
        return amp_slot
    return nrem_label


def resolve_stream_state_for_target_amp(
    rcs_mapping: Dict[str, Any],
    sklearn_mapping: Optional[Dict[str, Any]],
    *,
    state0_amp: Optional[float],
    state1_amp: Optional[float],
    target_amp: float,
    tolerance: float = 0.05,
) -> str:
    """
    Stream Adaptive_CurrentAdaptiveState to pair with target_amp in reward QC/eval.

    For inverted models the device crosses config amp slots vs stream labels:
    - If target is in State0Amp (legacy shipment): stream State 1 carries target.
    - If target is in State1Amp (corrected shipment): stream State 0 carries target.
    """
    nrem_label = resolve_nrem_state_label(rcs_mapping)
    if not is_inverted_ld_model(rcs_mapping, sklearn_mapping):
        return nrem_label

    def _matches(value: Optional[float]) -> bool:
        if value is None:
            return False
        return abs(value - target_amp) <= tolerance

    if _matches(state0_amp):
        return partner_state(nrem_label)
    if _matches(state1_amp):
        return nrem_label
    # Fallback: corrected routing (partner amp slot)
    return nrem_label


def load_mappings_for_device(
    participant: str,
    device: str,
    rcs_mapping_path_template: str,
    sklearn_mapping_path_template: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Path, Optional[Path]]:
    rcs_path = Path(
        rcs_mapping_path_template.format(participant=participant, device=device)
    )
    rcs_mapping = load_json_mapping(rcs_path)
    sklearn_path = sklearn_mapping_path_for_device(
        rcs_path, sklearn_mapping_path_template
    )
    sklearn_mapping = None
    if sklearn_path.exists():
        sklearn_mapping = load_json_mapping(sklearn_path)
    return nrem_label


def infer_stream_state_at_target_amp_from_data(
    data: pl.DataFrame,
    target_amp: float,
    nrem_label: str,
    inverted: bool,
) -> str:
    """
    Pick stream state label where target_amp was delivered (for reward filtering).

    When inverted, legacy shipment put target in State0Amp (stream State 1); corrected
    shipment puts target in State1Amp (stream State 0 = NREM).
    """
    if not inverted:
        return nrem_label

    partner = partner_state(nrem_label)
    counts: Dict[str, int] = {}
    for state_label in (nrem_label, partner):
        counts[state_label] = data.filter(
            (pl.col("Adaptive_CurrentAdaptiveState") == state_label)
            & (
                pl.col("Adaptive_CurrentProgramAmplitudesInMilliamps").list.get(0)
                == target_amp
            )
        ).height
    if counts[nrem_label] > 0 and counts[nrem_label] >= counts[partner]:
        return nrem_label
    if counts[partner] > 0:
        return partner
    return nrem_label

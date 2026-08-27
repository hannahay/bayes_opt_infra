import polars as pl
import json
from pathlib import Path

# HostUnixTime is in milliseconds. Rows closer than this are treated as transient
# startup snapshots; the earlier row is dropped and QA uses the later one.
DETECTOR_SETTINGS_MIN_GAP_MS = 5 * 60 * 1000


def check_stim_settings(data: pl.DataFrame, expected_amplitude: float = 1.0) -> bool:
    """
    Check if stimulation settings match expected values.
    Returns True if check fails (bad data), False if passes.
    """
    actual_amplitude = data["stim_amplitude"].mean()
    return abs(actual_amplitude - expected_amplitude) > 0.1


def check_rcs_sense_settings(_: pl.DataFrame, sessions_df, **config) -> bool:
    """
    Check if RCS device settings match expected values.
    Returns True if check fails (bad data), False if passes.
    
    Parameters
    ----------
    _ : pl.DataFrame
        DataFrame containing device data
    sessions_df : pl.DataFrame
        DataFrame containing session information
    config : dict
        Configuration dictionary containing:
        - settings_qa_dict: dict of expected settings
        - session_settings_csv_template_path: str (path template with {key} and {session})
        
    Returns
    -------
    bool
        True if check fails (bad data), False if passes
    """
    # Get device_id and session from data

    for session in sessions_df.iter_rows(named=True):
        device_id = session["RCS#"] + session["Side"][0]
        session = session["Session#"]

        print(f"Checking RCS sense settings for {device_id} and session {session}")

        # Get session settings
        session_settings_csv_path = config["session_settings_csv_template_path"].format(
            device=device_id, 
            session=session
        )
        session_settings_df = pl.read_csv(session_settings_csv_path)
        
        # Convert to dictionary for comparison
        session_settings = session_settings_df.to_dict(as_series=False)
        
        # Verify settings
        for key, value in config["settings_qa_dict"].items():
            if key not in session_settings.keys():
                print(f"{key} not found in session_settings_df")
                return True  # Check fails
            # Compare unique values - allows for repeated values in actual
            actual_unique = set(session_settings[key])
            expected_unique = set(value)
            if actual_unique != expected_unique:
                print(f"{key} does not match expected value")
                print(f"Expected: {value}, Actual: {session_settings[key]}")
                return True  # Check fails
    
    return False  # All checks pass


def _detector_settings_row_for_qa(
    session_settings_df: pl.DataFrame,
    min_gap_ms: int = DETECTOR_SETTINGS_MIN_GAP_MS,
) -> dict:
    """
    Pick the detector-settings row to use for QA when a session CSV has multiple snapshots.

    If a row follows the previous row within ``min_gap_ms``, the earlier row is treated as a
    transient config at session start and is skipped. QA is run on the last row after this
    filtering (typically the stable on-device settings).
    """
    if session_settings_df.height == 0:
        raise ValueError("DetectorSettings.csv is empty")

    if session_settings_df.height == 1 or "HostUnixTime" not in session_settings_df.columns:
        row = session_settings_df.row(-1, named=True)
    else:
        sorted_df = session_settings_df.sort("HostUnixTime")
        kept_row_indices = [0]
        for i in range(1, sorted_df.height):
            prev_time = sorted_df["HostUnixTime"][kept_row_indices[-1]]
            curr_time = sorted_df["HostUnixTime"][i]
            if (curr_time - prev_time) < min_gap_ms:
                kept_row_indices[-1] = i
            else:
                kept_row_indices.append(i)

        final_row_index = kept_row_indices[-1]
        skipped = final_row_index
        if skipped > 0:
            gap_s = (
                sorted_df["HostUnixTime"][final_row_index]
                - sorted_df["HostUnixTime"][final_row_index - 1]
            ) / 1000
            print(
                f"DetectorSettings: skipped {skipped} early row(s) "
                f"(< {min_gap_ms / 60000:.0f} min before next update); "
                f"using row {final_row_index + 1}/{sorted_df.height} "
                f"({gap_s:.0f}s after previous kept row)"
            )
        row = sorted_df.row(final_row_index, named=True)

    return {key: [value] for key, value in row.items()}


def check_rcs_adaptive_settings(_: pl.DataFrame, sessions_df: pl.DataFrame, **config: dict) -> bool:
    """
    Check if RCS device adaptive settings match expected values from template.
    Returns True if check fails (bad data), False if passes.
    
    Parameters
    ----------
    _ : pl.DataFrame
        DataFrame containing device data
    sessions_df : pl.DataFrame
        DataFrame containing session information
    config : dict
        Configuration dictionary containing settings_qa_dict_filepath, 
        session_detector_settings_csv_template_path, and csv_to_template_field_mapping
        
    Returns
    -------
    bool
        True if check fails (bad data), False if passes
    """
    # Get device_id and session from data
    for session in sessions_df.iter_rows(named=True):
        participant = session["RCS#"]
        side = session["Side"][0]
        device_id = participant + side
        session = session["Session#"]

        print(f"Checking RCS adaptive settings for {device_id} and session {session}")
    
        # Load template settings
        template_path = config["settings_qa_dict_filepath"].format(
            participant=participant,
            device=device_id,
            side=side
        )
        with open(template_path, 'r') as f:
            template_settings = json.load(f)
        
        # Get session settings
        session_settings_csv_path = config["session_detector_settings_csv_template_path"].format(
            device=device_id,
            session=session
        )
        session_settings_df = pl.read_csv(session_settings_csv_path)

        min_gap_ms = int(config.get("detector_settings_min_gap_minutes", 5) * 60 * 1000)
        session_settings = _detector_settings_row_for_qa(
            session_settings_df, min_gap_ms=min_gap_ms
        )
        
        # Get fractional fixed point value for scaling
        ffp_value = float(get_nested_value(template_settings, "Detection.LD0.FractionalFixedPointValue"))
        
        # Check each mapping
        for csv_key, template_path in config["csv_to_template_field_mapping"]["detector"].items():
            # Handle vector fields (those with *)
            if "*" in csv_key:
                base_key = csv_key.replace("_*", "")
                vector_template_value = get_nested_value(template_settings, template_path)
                
                # Check each vector element
                for i, template_val in enumerate(vector_template_value, start=1):
                    csv_key_with_index = f"{base_key}_{i}"
                    if csv_key_with_index not in session_settings:
                        print(f"{csv_key_with_index} not found in session settings")
                        return True
                    
                    csv_val = session_settings[csv_key_with_index][0]  # Get first element if list
                    
                    # Apply scaling for bias and vector values
                    if "bias" in csv_key.lower() or "vector" in csv_key.lower():
                        # csv_val = int(float(csv_val) * (2 ** ffp_value))
                        # Correct template value for scaling
                        template_val = int(template_val * (2 ** ffp_value)) & 0xFFFFFFFF
                    
                    if csv_val != template_val:
                        print(f"{csv_key_with_index} does not match expected value")
                        print(f"Expected: {template_val}, Actual: {csv_val}")
                        return True
            else:
                # Handle non-vector fields
                template_val = get_nested_value(template_settings, template_path)
                if csv_key not in list(session_settings.keys()):
                    print(f"{csv_key} not found in session settings")
                    return True
                
                csv_val = session_settings[csv_key][0]  # Get first element if list
                
                # Apply scaling for bias and vector values
                if "bias" in csv_key.lower() or "vector" in csv_key.lower():
                    # csv_val = int(float(csv_val) * (2 ** ffp_value))
                    # Correct template value for scaling
                    template_val = int(template_val * (2 ** ffp_value)) & 0xFFFFFFFF
                
                if csv_val != template_val:
                    print(f"{csv_key} does not match expected value")
                    print(f"Expected: {template_val}, Actual: {csv_val}")
                    return True
        
    return False  # All checks pass


def _normalize_stim_group(group: str) -> str:
    """Normalize stim group labels to a single letter (e.g. 'D', 'GroupD' -> 'D')."""
    group = str(group).strip().upper()
    if group.startswith("GROUP") and len(group) > 5:
        return group[-1]
    return group


def check_rcs_active_stim_group(_: pl.DataFrame, sessions_df: pl.DataFrame, **config: dict) -> bool:
    """
    Check that the expected stim group is selected on the device.

    Reads ``activeGroup`` from StimSettings.csv (using the same snapshot-selection
    logic as detector QA when multiple rows exist).

    Returns True if check fails (bad data), False if passes.
    """
    expected_group = _normalize_stim_group(config.get("expected_active_group", "D"))

    for session in sessions_df.iter_rows(named=True):
        device_id = session["RCS#"] + session["Side"][0]
        session_id = session["Session#"]

        stim_settings_path = config["session_stim_settings_csv_template_path"].format(
            device=device_id,
            session=session_id,
        )
        stim_settings_df = pl.read_csv(stim_settings_path)

        if "activeGroup" not in stim_settings_df.columns:
            print(f"activeGroup not found in {stim_settings_path}")
            return True

        min_gap_ms = int(config.get("settings_min_gap_minutes", 5) * 60 * 1000)
        stim_settings = _detector_settings_row_for_qa(
            stim_settings_df, min_gap_ms=min_gap_ms
        )
        active_group = _normalize_stim_group(stim_settings["activeGroup"][0])

        print(
            f"Checking active stim group for {device_id} session {session_id}: "
            f"expected {expected_group}, found {active_group}"
        )

        if active_group != expected_group:
            stim_params = stim_settings.get("stimParams_prog1", ["?"])[0]
            rate_key = f"Group{active_group}_RateInHz"
            active_rate = stim_settings.get(rate_key, ["?"])[0]
            expected_rate_key = f"Group{expected_group}_RateInHz"
            expected_rate = stim_settings.get(expected_rate_key, ["?"])[0]
            print(
                f"Wrong active stim group: expected Group{expected_group} "
                f"({expected_rate} Hz), found Group{active_group} "
                f"({active_rate} Hz); stimParams_prog1={stim_params}"
            )
            return True

    return False


def check_if_both_sides_are_present(_: pl.DataFrame, sessions_df: pl.DataFrame, **config: dict) -> bool:
    """
    Check if all sides in the current_target_amps_path are present in the sessions_df.
    Returns True if any side is missing, False if all are present.
    """

    participant = sessions_df["RCS#"].unique()[0]
    # Read the current_target_amps_path file
    with open(
        Path(config['current_target_amps_path'].format(participant=participant)),
        encoding='utf-8-sig',
    ) as f:
        target_amps = json.load(f)
    
    # Get the set of sides present in sessions_df
    sides_present = set(sessions_df.get_column('Side').to_list())
    
    # Check for each key in target_amps
    for side in target_amps.keys():
        if side not in sides_present:
            return True  # Missing side found
    
    return False  # All sides are present


def get_nested_value(d: dict, path: str) -> any:
    """Helper function to get nested dictionary values using dot notation."""
    keys = path.split('.')
    value = d
    for key in keys:
        value = value[key]
    return value
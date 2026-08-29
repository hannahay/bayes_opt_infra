import json
import os
import sys
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

DEFAULT_RAMP_MA_PER_S = 2.0
DEFAULT_DISCONNECTION_GAP_S = 30.0
DEFAULT_NREM_NOISE_STD_MULTIPLIER = 3.0
TRANSITION_ONLY_GAP_THRESHOLD_S = 2.0
HZ_FILL_INTERVAL_S = 1.0
HOLD_AMP_MA = 25.5

ADAPTIVE_STATE_COL = "Adaptive_CurrentAdaptiveState"
ADAPTIVE_STATE_ORIGINAL_COL = "Adaptive_CurrentAdaptiveState_original"
AMP_LIST_COL = "Adaptive_CurrentProgramAmplitudesInMilliamps"
AMP_LIST_ORIGINAL_COL = "Adaptive_CurrentProgramAmplitudesInMilliamps_original"
AMP_MA_COL = "amp_mA"
AMP_MA_ORIGINAL_COL = "amp_mA_original"
POWER_BAND5_COL = "Power_Band5"

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from rcs_sim import transform_ramp_rate_int_to_mas  # noqa: E402


def load_adaptive_program_config(config_path: str | Path) -> tuple[dict[str, float], float, float]:
    """Return ({State N: target mA}, rise mA/s, fall mA/s) from adaptive_config JSON."""
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    program = cfg["Adaptive"]["Program0"]
    state_targets = {
        f"State {i}": float(program[f"State{i}AmpInMilliamps"])
        for i in range(9)
        if f"State{i}AmpInMilliamps" in program
    }
    rise = transform_ramp_rate_int_to_mas(int(program["RiseTimes"]))
    fall = transform_ramp_rate_int_to_mas(int(program["FallTimes"]))
    return state_targets, rise, fall


def _sort_chronologically(df: pl.DataFrame) -> pl.DataFrame:
    if "localTime" in df.columns:
        return df.sort("localTime")
    if "DerivedTime" in df.columns:
        return df.sort("DerivedTime")
    return df


def _transition_events(df: pl.DataFrame) -> pl.DataFrame:
    """Rows where the device logged an adaptive transition (sparse state/amp events)."""
    state_col = (
        ADAPTIVE_STATE_ORIGINAL_COL
        if ADAPTIVE_STATE_ORIGINAL_COL in df.columns
        else ADAPTIVE_STATE_COL
    )
    has_amp = AMP_MA_ORIGINAL_COL in df.columns or AMP_LIST_COL in df.columns
    if has_amp:
        amp_expr = (
            pl.col(AMP_MA_ORIGINAL_COL)
            if AMP_MA_ORIGINAL_COL in df.columns
            else pl.col(AMP_LIST_COL).list.get(0)
        )
        return (
            df.filter(pl.col(state_col).is_not_null() | amp_expr.is_not_null())
            .sort("localTime")
            .select(
                "localTime",
                pl.col(state_col).alias("_state"),
                amp_expr.alias(AMP_MA_COL),
            )
        )
    return (
        df.filter(pl.col(state_col).is_not_null())
        .sort("localTime")
        .select("localTime", pl.col(state_col).alias("_state"))
    )


def median_adaptive_event_gap_s(df: pl.DataFrame) -> float | None:
    """Median seconds between logged adaptive state/amp events."""
    times = _transition_events(df).get_column("localTime").to_list()
    if len(times) < 2:
        return None
    gaps = [(times[i] - times[i - 1]).total_seconds() for i in range(1, len(times))]
    return float(np.median(gaps))


def warn_if_transition_only_logging(
    df: pl.DataFrame,
    gap_threshold_s: float = TRANSITION_ONLY_GAP_THRESHOLD_S,
) -> bool:
    """
    Warn when adaptive state/amp are not logged at ~1 Hz (only on transitions).

    Returns True when transition-only logging is detected.
    """
    median_gap = median_adaptive_event_gap_s(df)
    if median_gap is None:
        return False
    if median_gap > gap_threshold_s:
        warnings.warn(
            f"Adaptive state/amplitude appear transition-only "
            f"(median gap {median_gap:.1f}s, expected ~{HZ_FILL_INTERVAL_S}s). "
            f"Will expand to 1 Hz using adaptive config ramps when available.",
            stacklevel=2,
        )
        return True
    return False


def power_band_disconnection_intervals(
    df: pl.DataFrame,
    power_col: str = POWER_BAND5_COL,
    gap_threshold_s: float = DEFAULT_DISCONNECTION_GAP_S,
) -> list[tuple]:
    """
    Intervals where Power_Band5 is missing (NaN / null) for longer than gap_threshold_s.

    These epochs indicate RCS disconnections; do not infer state or amplitude inside them.
    """
    if power_col not in df.columns:
        return []

    fft_times = (
        df.filter(pl.col(power_col).is_not_null())
        .sort("localTime")
        .get_column("localTime")
        .to_list()
    )
    if len(fft_times) < 2:
        return []

    intervals: list[tuple] = []
    for i in range(1, len(fft_times)):
        gap_s = (fft_times[i] - fft_times[i - 1]).total_seconds()
        if gap_s > gap_threshold_s:
            intervals.append((fft_times[i - 1], fft_times[i]))
    return intervals


def _mask_columns_during_intervals(
    df: pl.DataFrame,
    intervals: list[tuple],
    columns: list[str],
) -> pl.DataFrame:
    if not intervals:
        return df

    in_disconnect = pl.lit(False)
    for t0, t1 in intervals:
        in_disconnect = in_disconnect | (
            (pl.col("localTime") > t0) & (pl.col("localTime") < t1)
        )

    exprs = [
        pl.when(in_disconnect).then(None).otherwise(pl.col(col)).alias(col)
        for col in columns
        if col in df.columns
    ]
    if not exprs:
        return df
    return df.with_columns(exprs)


def reconstruct_delivered_amp_mA(
    df: pl.DataFrame,
    state_targets: dict[str, float],
    rise_ma_per_s: float = DEFAULT_RAMP_MA_PER_S,
    fall_ma_per_s: float | None = None,
    events_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """
    Reconstruct delivered stimulation amplitude on every row from state timeline + config ramps.
    """
    if fall_ma_per_s is None:
        fall_ma_per_s = rise_ma_per_s

    events = events_df if events_df is not None else _transition_events(df)
    if events.height == 0:
        return df.with_columns(pl.lit(None).cast(pl.Float64).alias(AMP_MA_COL))

    state_indices = (
        events.with_columns(
            pl.col("_state")
            .str.replace("State ", "")
            .cast(pl.Int64)
            .alias("_state_idx")
        )
        .sort("localTime")
    )
    times = state_indices["localTime"].dt.epoch("s").to_numpy().astype(float)
    states = state_indices["_state_idx"].to_numpy().astype(int)
    target_vec = np.array(
        [state_targets.get(f"State {i}", HOLD_AMP_MA) for i in range(9)],
        dtype=float,
    )

    stim, time_stim = _state_to_stim_delivered(
        states, times, target_vec, rise_ma_per_s, fall_ma_per_s
    )
    t_all = df["localTime"].dt.epoch("s").to_numpy().astype(float)
    delivered = np.interp(t_all, time_stim, stim).astype(float)
    delivered[t_all < times[0]] = np.nan

    return df.with_columns(pl.Series(AMP_MA_COL, delivered))


def _state_to_stim_delivered(
    states: np.ndarray,
    times: np.ndarray,
    target_amp: np.ndarray,
    rise_time: float,
    fall_time: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Like rcs_sim.state_to_stim but skip the artificial 0 mA session start."""
    if len(states) == 0:
        return np.array([]), np.array([])

    state_change_idx = np.squeeze(np.argwhere(np.diff(states) != 0) + 1)
    if state_change_idx.ndim == 0:
        state_change_idx = np.array([state_change_idx.item()])

    first_target = target_amp[states[0]]
    if first_target >= HOLD_AMP_MA:
        stim = np.array([0.0, 0.0])
        time_stim = np.array([times[0], times[0]])
    else:
        partner = 1 - states[0]
        prev = target_amp[partner] if target_amp[partner] < HOLD_AMP_MA else first_target
        stim = np.array([prev, prev])
        time_stim = np.array([times[0], times[0]])
        rate = rise_time if first_target > prev else fall_time
        ramp_dur = (
            abs(first_target - prev) / rate
            if rate > 0 and first_target < HOLD_AMP_MA
            else 0.0
        )
        if ramp_dur > 0:
            stim = np.append(stim, first_target)
            time_stim = np.append(time_stim, times[0] + ramp_dur)

    for idx in state_change_idx:
        if time_stim[-1] > times[idx]:
            time_stim[-1] = times[idx]
            if stim[-1] > stim[-2]:
                stim[-1] = stim[-2] + (time_stim[-1] - time_stim[-2]) * rise_time
            else:
                stim[-1] = stim[-2] - (time_stim[-1] - time_stim[-2]) * fall_time
            new_target = target_amp[states[idx]]
            if new_target < HOLD_AMP_MA:
                stim = np.append(stim, new_target)
                rate = rise_time if stim[-1] > stim[-2] else fall_time
                ramp_dur = abs(stim[-1] - stim[-2]) / rate if rate > 0 else 0.0
                time_stim = np.append(time_stim, time_stim[-1] + ramp_dur)
        else:
            time_stim = np.append(time_stim, times[idx])
            stim = np.append(stim, stim[-1])
            new_target = target_amp[states[idx]]
            if new_target < HOLD_AMP_MA:
                stim = np.append(stim, new_target)
                rate = rise_time if stim[-1] > stim[-2] else fall_time
                ramp_dur = abs(stim[-1] - stim[-2]) / rate if rate > 0 else 0.0
                time_stim = np.append(time_stim, time_stim[-1] + ramp_dur)

    if time_stim[-1] < times[-1]:
        time_stim = np.append(time_stim, times[-1] + 3600.0)
        stim = np.append(stim, stim[-1])

    return stim, time_stim


def _build_1hz_grid(t_min, t_max) -> pl.DataFrame:
    end = t_max
    times = []
    t = t_min
    while t <= end:
        times.append(t)
        t = t + timedelta(seconds=HZ_FILL_INTERVAL_S)
    return pl.DataFrame({"localTime": times})


def _preserve_original_adaptive_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Copy sparse logged state/amp into *_original columns before any fill."""
    if ADAPTIVE_STATE_ORIGINAL_COL not in df.columns:
        df = df.with_columns(
            pl.col(ADAPTIVE_STATE_COL).alias(ADAPTIVE_STATE_ORIGINAL_COL)
        )
    if AMP_LIST_COL in df.columns:
        if AMP_LIST_ORIGINAL_COL not in df.columns:
            df = df.with_columns(pl.col(AMP_LIST_COL).alias(AMP_LIST_ORIGINAL_COL))
        if AMP_MA_ORIGINAL_COL not in df.columns:
            df = df.with_columns(
                pl.col(AMP_LIST_COL).list.get(0).alias(AMP_MA_ORIGINAL_COL)
            )
    return df


def fill_state_and_amp_at_1hz(
    df: pl.DataFrame,
    adaptive_config_path: str | Path | None = None,
    gap_threshold_s: float = DEFAULT_DISCONNECTION_GAP_S,
) -> pl.DataFrame:
    """
    Expand transition-only adaptive state/amp to a 1 Hz timeline.

    Logged values are copied to *_original columns first. State is forward-filled
    from transition events on a 1 Hz grid. Amplitude is reconstructed from the
    adaptive config (state targets + rise/fall ramps): at a transition the
    delivered amp stays at the previous level and only then ramps toward the new
    state's target — the logged amp at t=0 of a transition is not used as delivered.

    Rows during Power_Band5 disconnection gaps are left null (not inferred).
    """
    if ADAPTIVE_STATE_COL not in df.columns:
        return df

    df = _sort_chronologically(df)
    df = _preserve_original_adaptive_columns(df)

    if not warn_if_transition_only_logging(df):
        return df

    disconnect_intervals = power_band_disconnection_intervals(
        df, gap_threshold_s=gap_threshold_s
    )

    events = _transition_events(df)
    if events.height == 0:
        return df

    config_path = Path(adaptive_config_path) if adaptive_config_path else None
    if config_path is None or not config_path.exists():
        warnings.warn(
            "Transition-only adaptive logging detected but no adaptive_config JSON "
            "was found; state will be filled at 1 Hz but amplitude cannot be "
            "ramp-reconstructed without config.",
            stacklevel=2,
        )
        state_targets = rise = fall = None
    else:
        state_targets, rise, fall = load_adaptive_program_config(config_path)

    t_min = df["localTime"].min()
    t_max = df["localTime"].max()
    grid = _build_1hz_grid(t_min, t_max)

    # State: forward-fill from sparse transition events on 1 Hz grid.
    grid = grid.join_asof(
        events.select(
            "localTime",
            pl.col("_state").alias(ADAPTIVE_STATE_COL),
        ).sort("localTime"),
        on="localTime",
        strategy="backward",
    )

    # Amp: config-based ramp reconstruction (not forward-fill of logged transition amps).
    if state_targets is not None:
        grid = reconstruct_delivered_amp_mA(
            grid, state_targets, rise, fall, events_df=events
        )
    else:
        grid = grid.with_columns(pl.lit(None).cast(pl.Float64).alias(AMP_MA_COL))

    grid = _mask_columns_during_intervals(
        grid,
        disconnect_intervals,
        [ADAPTIVE_STATE_COL, AMP_MA_COL],
    )

    filled = grid.select(
        "localTime",
        pl.col(ADAPTIVE_STATE_COL).alias("_filled_state"),
        pl.col(AMP_MA_COL).alias("_filled_amp_mA"),
    )

    out = df.join_asof(filled.sort("localTime"), on="localTime", strategy="backward")

    first_event_time = events["localTime"].min()
    out = out.with_columns(
        pl.when(pl.col("localTime") >= first_event_time)
        .then(pl.col("_filled_state"))
        .otherwise(pl.col(ADAPTIVE_STATE_COL))
        .alias(ADAPTIVE_STATE_COL)
    )

    if AMP_LIST_COL in out.columns:
        amp_scalar = (
            pl.when(pl.col("localTime") >= first_event_time)
            .then(pl.col("_filled_amp_mA"))
            .otherwise(pl.col(AMP_LIST_COL).list.get(0))
        )
        out = out.with_columns(
            amp_scalar.alias(AMP_MA_COL),
            pl.when(amp_scalar.is_not_null())
            .then(pl.concat_list([amp_scalar]))
            .otherwise(pl.col(AMP_LIST_COL))
            .alias(AMP_LIST_COL),
        )
    elif "_filled_amp_mA" in out.columns:
        out = out.with_columns(pl.col("_filled_amp_mA").alias(AMP_MA_COL))

    return out.drop("_filled_state", "_filled_amp_mA")


def find_adaptive_config_path(
    session_report_path: str | Path,
    side: str,
    participant: str | None = None,
) -> Path | None:
    """Locate adaptive_config_{L|R}.json near session, trial dirs, or experiment root."""
    side_letter = side[0].upper()
    names = (
        f"adaptive_config_{side_letter}.json",
        f"adaptive_config_{side}.json",
        f"adaptive_config_{side_letter}_template.json",
    )
    session_path = Path(session_report_path)
    search_roots = [
        session_path,
        session_path.parent,
        session_path.parent.parent,
        session_path.parent.parent / "trials",
    ]
    if participant:
        exp_root = Path(
            f"/media/usb_data/hannac_backup/Sleep_aDBS/bayes_opt_experiments/{participant}"
        )
        search_roots = [exp_root, exp_root / "trials", *search_roots]

    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists() or root in seen:
            continue
        seen.add(root)
        for name in names:
            candidate = root / name
            if candidate.exists():
                return candidate
        trial_dirs = sorted(root.glob("trials/[0-9]*"), reverse=True)
        for trial_dir in trial_dirs:
            for name in names:
                candidate = trial_dir / name
                if candidate.exists():
                    return candidate
    return None


def get_bilateral_rcs_data(
    sessions: pl.DataFrame,
    file_name: str = "raw_data.parquet",
) -> dict:
    """
    Get data from the Bilateral ARCS data source.

    For recordings that log adaptive state/amplitude only on transitions (not 1 Hz),
    state and amplitude are expanded to 1 Hz with ramp-aware reconstruction when an
    adaptive config is available. Disconnection gaps in Power_Band5 are not filled.
    """
    unique_sessions = sessions.select("session_report_path", "Side").unique()

    if unique_sessions.height > 2:
        raise ValueError(
            f"Expected at most 2 unique sessions, but found {unique_sessions.height}"
        )

    sides = unique_sessions["Side"].to_list()
    if "Left" not in sides and "Right" not in sides:
        raise ValueError(
            f"Missing required sides. Found: {sides}, need at least one 'Left' or one 'Right'"
        )

    participant = (
        sessions.get_column("RCS#").unique().item()
        if "RCS#" in sessions.columns and sessions.height
        else None
    )

    result = {}
    for row in unique_sessions.iter_rows(named=True):
        side = row["Side"]
        path = row["session_report_path"]
        df = pl.read_parquet(os.path.join(path, file_name))
        adaptive_config = find_adaptive_config_path(path, side, participant=participant)
        df = fill_state_and_amp_at_1hz(
            df,
            adaptive_config_path=adaptive_config,
        )
        result[side] = df

    return result


def drop_first_n_fft_intervals(
    df: pl.DataFrame,
    n: int,
    power_col: str = POWER_BAND5_COL,
) -> pl.DataFrame:
    """Drop the first n FFT-grid rows (matches baseline first_n_of_each_session_to_drop)."""
    if n <= 0 or power_col not in df.columns:
        return df
    fft_rows = (
        df.with_row_index()
        .filter(pl.col(power_col).is_not_null())
        .sort("index")
    )
    if fft_rows.height <= n:
        return df.head(0)
    start_time = fft_rows.row(n, named=True)["localTime"]
    return df.filter(pl.col("localTime") >= start_time)


def drop_nrem_delta_outliers(
    df: pl.DataFrame,
    nrem_label: str,
    power_col: str = POWER_BAND5_COL,
    std_multiplier: float = DEFAULT_NREM_NOISE_STD_MULTIPLIER,
) -> pl.DataFrame:
    """Remove NREM rows above mean + std_multiplier * std (baseline summary-stats rule)."""
    if power_col not in df.columns or std_multiplier <= 0:
        return df
    nrem = df.filter(
        pl.col(power_col).is_not_null()
        & (pl.col(ADAPTIVE_STATE_COL) == nrem_label)
    )
    if nrem.height == 0:
        return df
    mu = nrem[power_col].mean()
    sd = nrem[power_col].std()
    if sd is None or (isinstance(sd, float) and np.isnan(sd)):
        sd = 0.0
    threshold = float(mu + std_multiplier * sd)
    return df.filter(pl.col(power_col) <= threshold)


def prepare_trial_nrem_delta_series(
    df: pl.DataFrame,
    nrem_label: str,
    target_amp: float,
    pattern_match_config: dict,
    std_multiplier: float = DEFAULT_NREM_NOISE_STD_MULTIPLIER,
) -> pl.DataFrame:
    """
    NREM @ target-amp Power_Band5 FFT series for scoring/plots.

    Matches baseline prep: drop first N FFT bins, NREM+amp filter, stable-NREM
    pattern match, then drop NREM outliers above mean + k*std.
    """
    from src.evaluation.evaluation_funcs import find_binary_pattern_match

    first_n_fft = int(pattern_match_config.get("first_n_of_each_session_to_drop", 0))
    window_length = pattern_match_config["window_length"]
    corr_threshold = pattern_match_config["correlation_threshold"]

    work = drop_first_n_fft_intervals(df, first_n_fft)

    amp_match = (
        (pl.col(AMP_MA_COL) - target_amp).abs() <= 0.05
        if AMP_MA_COL in work.columns
        else (
            pl.col("Adaptive_CurrentProgramAmplitudesInMilliamps").list.get(0)
            == target_amp
        )
    )

    nrem = (
        work.filter(
            pl.col(POWER_BAND5_COL).is_not_null()
            & (pl.col(ADAPTIVE_STATE_COL) == nrem_label)
            & amp_match
        )
        .select("localTime", POWER_BAND5_COL, ADAPTIVE_STATE_COL)
    )
    if nrem.height == 0:
        return nrem

    start_idx = find_binary_pattern_match(
        nrem,
        ADAPTIVE_STATE_COL,
        value_to_match=nrem_label,
        window_length=window_length,
        match_threshold=corr_threshold,
    )
    if start_idx == -1:
        return nrem.head(0)
    nrem = nrem.slice(start_idx, None)

    nrem = drop_nrem_delta_outliers(
        nrem, nrem_label, power_col=POWER_BAND5_COL, std_multiplier=std_multiplier
    )
    if nrem.height == 0:
        return nrem

    # Align with baseline parquet: t=0 at first post-prep NREM@target bin (not session wall-clock).
    return nrem.with_columns(
        (pl.col("localTime") - pl.col("localTime").min())
        .dt.total_seconds()
        .cast(pl.Float64)
        .alias("Time_Since_Start_Seconds")
    )

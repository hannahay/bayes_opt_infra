import polars as pl
import os
import warnings

ADAPTIVE_STATE_COL = "Adaptive_CurrentAdaptiveState"
ADAPTIVE_STATE_ORIGINAL_COL = "Adaptive_CurrentAdaptiveState_original"


def forward_fill_adaptive_state(df: pl.DataFrame) -> pl.DataFrame:
    """
    Preserve sparse (transition-logged) adaptive state and forward-fill gaps.

    Some RCS exports log Adaptive_CurrentAdaptiveState only on state transitions,
    leaving nulls between events. Downstream QC and reward calc expect a state
    value on each row (as if logged continuously).

    - Copies Adaptive_CurrentAdaptiveState -> Adaptive_CurrentAdaptiveState_original
    - Treats string "None" as null
    - Forward-fills, then backward-fills leading nulls before the first event
    - Idempotent if _original already exists
    """
    if ADAPTIVE_STATE_COL not in df.columns:
        warnings.warn(
            f"{ADAPTIVE_STATE_COL} not found; skipping adaptive-state forward fill"
        )
        return df

    if ADAPTIVE_STATE_ORIGINAL_COL in df.columns:
        # Already processed (e.g. re-read of an in-memory frame)
        return df

    # Ensure chronological order for fill
    if "localTime" in df.columns:
        df = df.sort("localTime")
    elif "DerivedTime" in df.columns:
        df = df.sort("DerivedTime")

    state_dtype = df.schema[ADAPTIVE_STATE_COL]
    # Normalize string "None" to null when column is string-like
    if state_dtype in (pl.Utf8, pl.String, pl.Categorical, pl.Enum):
        state_expr = (
            pl.when(pl.col(ADAPTIVE_STATE_COL).cast(pl.Utf8) == "None")
            .then(None)
            .otherwise(pl.col(ADAPTIVE_STATE_COL))
            .alias(ADAPTIVE_STATE_COL)
        )
        df = df.with_columns(state_expr)

    n_before = df.filter(pl.col(ADAPTIVE_STATE_COL).is_not_null()).height
    df = df.with_columns(
        pl.col(ADAPTIVE_STATE_COL).alias(ADAPTIVE_STATE_ORIGINAL_COL)
    ).with_columns(
        pl.col(ADAPTIVE_STATE_COL)
        .fill_null(strategy="forward")
        .fill_null(strategy="backward")
        .alias(ADAPTIVE_STATE_COL)
    )
    n_after = df.filter(pl.col(ADAPTIVE_STATE_COL).is_not_null()).height
    print(
        f"Adaptive state forward-fill: {n_before} -> {n_after} non-null rows "
        f"(original kept in {ADAPTIVE_STATE_ORIGINAL_COL})"
    )
    return df


def get_bilateral_rcs_data(sessions: pl.DataFrame, file_name: str = 'raw_data.parquet') -> dict:
    """
    Get data from the Bilateral ARCS data source.
    
    Returns a dictionary with 'Left' and 'Right' keys, each containing
    the corresponding side's data from the parquet file.

    After load, Adaptive_CurrentAdaptiveState is forward-filled (transition-only
    logging) so QC and evaluation see a continuous state series. The sparse
    original is kept as Adaptive_CurrentAdaptiveState_original.
    """
    # Get unique session report paths
    unique_sessions = sessions.select('session_report_path', 'Side').unique()
    
    # Check that we have exactly two sides (Left and Right)
    if unique_sessions.height > 2:
        raise ValueError(f"Expected at most 2 unique sessions, but found {unique_sessions.height}")
    
    # Verify we have both Left and Right sides
    sides = unique_sessions['Side'].to_list()
    if 'Left' not in sides and 'Right' not in sides:
        raise ValueError(f"Missing required sides. Found: {sides}, need at least one 'Left' or one 'Right'")
    
    # Create dictionary with data for each side
    result = {}
    for row in unique_sessions.iter_rows(named=True):
        side = row['Side']
        path = row['session_report_path']
        df = pl.read_parquet(os.path.join(path, file_name))
        result[side] = forward_fill_adaptive_state(df)
    
    return result

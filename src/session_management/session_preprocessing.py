import os

import polars as pl

TIME_STARTED_FORMAT = "%m-%d-%Y %H:%M:%S"
RAW_DATA_FILE = "raw_data.parquet"


def _session_has_raw_data(session_report_path: str | None) -> bool:
    if not session_report_path:
        return False
    return os.path.isfile(os.path.join(session_report_path, RAW_DATA_FILE))


def preprocess_RCS_bayes_opt_csv(sessions: pl.DataFrame) -> pl.DataFrame:
    """Keep the latest session per side for each participant.

    Bayes opt evaluates one bilateral (or unilateral) night at a time. The incoming
    queue can contain many unreported rows per participant; this reduces each
    participant to at most one Left and one Right session with raw_data.parquet.
    """
    if sessions.is_empty():
        return sessions

    ready = sessions.filter(
        pl.col("session_report_path").is_not_null()
        & pl.col("session_report_path").map_elements(
            _session_has_raw_data, return_dtype=pl.Boolean
        )
    )
    if ready.is_empty():
        return ready

    ready = ready.with_columns(
        pl.col("TimeStarted")
        .str.to_datetime(TIME_STARTED_FORMAT, strict=False)
        .alias("_time_started")
    )

    selected = []
    for participant_sessions in ready.partition_by("RCS#", maintain_order=True):
        latest_per_side = (
            participant_sessions.sort("_time_started")
            .group_by("Side", maintain_order=True)
            .tail(1)
        )
        selected.append(latest_per_side)

    return pl.concat(selected).drop("_time_started")

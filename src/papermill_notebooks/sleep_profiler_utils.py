"""Utilities for sleep_profiler DuckDB ingest and model-vs-stage validation notebooks."""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import polars as pl
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from baseline_summary_utils import verify_session_settings

STAGE_LABELS = {
    0: "NREM",
    1: "NREM",
    2: "NREM",
    3: "REM",
    4: "Wake",
}

DEFAULT_POWER_BANDS = [
    "Power_Band5",
    "Power_Band6",
    "Power_Band7",
    "Power_Band8",
]

POWER_BAND_FREQ_LABELS = {
    "Power_Band5": "0.73–4.15 Hz",
    "Power_Band6": "4.64–12.45 Hz",
    "Power_Band7": "13.43–30.03 Hz",
    "Power_Band8": "31.01–59.81 Hz",
}

DEFAULT_EXPECTED_STAGE_CODES = {0, 1, 2, 3, 4}


def normalize_sleep_stage_column(df: pl.DataFrame) -> pl.DataFrame:
    """Rename Stage -> SleepStage when needed."""
    if "SleepStage" in df.columns:
        return df
    if "Stage" in df.columns:
        return df.rename({"Stage": "SleepStage"})
    return df


def load_sleep_profiler_session_data(
    raw_data_parquet_path: str,
    sleep_data_filename: str = "sleep_data.parquet",
    original_filename: str = "raw_data_original.parquet",
    merged_filename: str = "raw_data.parquet",
) -> Tuple[Optional[pl.DataFrame], List[str]]:
    """
    Load one session for DuckDB / validation.

    Handles common sleep_profiler layouts:
    - Full ``raw_data.parquet`` (power + optional stage)
    - ``raw_data_original.parquet`` (power) + ``sleep_data.parquet`` or merged ``raw_data.parquet`` (stage)
  """
    messages: List[str] = []
    session_dir = os.path.dirname(raw_data_parquet_path)

    power_path = raw_data_parquet_path
    schema = pl.read_parquet_schema(power_path)
    if "Power_Band5" not in schema:
        alt = os.path.join(session_dir, original_filename)
        if os.path.exists(alt):
            power_path = alt
            messages.append(f"using {original_filename} for power bands")
        else:
            return None, [f"no Power_Band5 in raw_data and {original_filename} not found"]

    df = pl.read_parquet(power_path)
    df = normalize_sleep_stage_column(df)
    if "SleepStage" in df.columns:
        return df, messages

    merged_path = os.path.join(session_dir, merged_filename)
    if merged_path != power_path and os.path.exists(merged_path):
        merged_schema = pl.read_parquet_schema(merged_path)
        if "SleepStage" in merged_schema or "Stage" in merged_schema:
            mdf = normalize_sleep_stage_column(pl.read_parquet(merged_path))
            n = min(df.height, mdf.height)
            df = df.head(n).with_columns(mdf.head(n).get_column("SleepStage"))
            messages.append(f"joined SleepStage from {merged_filename}")
            return df, messages

    df, join_msg = join_sleep_data_if_needed(df, power_path, sleep_data_filename)
    if join_msg:
        messages.append(join_msg)
    if "SleepStage" not in df.columns:
        return None, messages + ["SleepStage missing after sleep_data join"]
    return df, messages


def join_sleep_data_if_needed(
    df: pl.DataFrame,
    raw_data_parquet_path: str,
    sleep_data_filename: str = "sleep_data.parquet",
) -> Tuple[pl.DataFrame, Optional[str]]:
    """
    If SleepStage is not in raw_data, join from sibling sleep_data.parquet (row-aligned, truncated to shorter length).

    Returns (dataframe, message). message is None on success without join, or a info string if join was applied.
    """
    df = normalize_sleep_stage_column(df)
    if "SleepStage" in df.columns:
        return df, None

    sleep_path = os.path.join(os.path.dirname(raw_data_parquet_path), sleep_data_filename)
    if not os.path.exists(sleep_path):
        return df, f"no SleepStage in raw_data and {sleep_data_filename} not found"

    sleep_df = pl.read_parquet(sleep_path)
    sleep_df = normalize_sleep_stage_column(sleep_df)
    if "SleepStage" not in sleep_df.columns:
        return df, f"no SleepStage/Stage column in {sleep_path}"

    n = min(df.height, sleep_df.height)
    if n == 0:
        return df, "empty raw_data or sleep_data after read"

    if df.height != sleep_df.height:
        msg = (
            f"joined SleepStage from {sleep_data_filename} "
            f"(truncated {df.height} vs {sleep_df.height} rows to {n})"
        )
    else:
        msg = f"joined SleepStage from {sleep_data_filename}"

    df_out = df.head(n).with_columns(sleep_df.head(n).get_column("SleepStage"))
    return df_out, msg


def session_id_from_path(parquet_path: str) -> str:
    """Parent folder name, e.g. Session1740378175456 from .../Session1740.../raw_data.parquet."""
    return os.path.basename(os.path.dirname(parquet_path))


def discover_raw_data_parquets(
    parquet_path_template: str,
    device_id: str,
    session_type: str = "sleep_profiler",
) -> List[str]:
    """Glob session_reports raw_data.parquet files for a device."""
    pattern = parquet_path_template.format(
        session_type=session_type,
        device_id=device_id,
        device=device_id,
    )
    return sorted(glob.glob(pattern))


def log_session_skip(
    device_id: str,
    session_id: str,
    reason: str,
    level: str = "error",
) -> Dict[str, str]:
    msg = f"{level.upper()} [{device_id} {session_id}] SKIP: {reason}"
    print(msg)
    return {"session": session_id, "reason": reason, "level": level}


def power_band_coverage_hours(df: pl.DataFrame, power_col: str = "Power_Band5") -> float:
    """Wall-clock hours between first and last non-null power sample (uses localTime)."""
    pb = df.filter(pl.col(power_col).is_not_null())
    if pb.height == 0 or "localTime" not in pb.columns:
        return 0.0
    return (pb["localTime"].max() - pb["localTime"].min()).total_seconds() / 3600.0


def sleep_stage_coverage_hours(df: pl.DataFrame, stage_col: str = "SleepStage") -> float:
    stages = df.filter(pl.col(stage_col).is_not_null() & (pl.col(stage_col) != -1))
    if stages.height == 0 or "localTime" not in stages.columns:
        return 0.0
    return (stages["localTime"].max() - stages["localTime"].min()).total_seconds() / 3600.0


def validate_session(
    df: pl.DataFrame,
    session_id: str,
    device_id: str,
    power_bands: Optional[List[str]] = None,
    expected_td_samplerate: float = 500,
    require_td_samplerate: bool = False,
    min_session_hours: Optional[float] = None,
    expected_stage_codes: Optional[set] = None,
    unexpected_stage_fraction_warn: float = 0.01,
    samples_per_hour_at_15s: float = 240.0,
) -> Tuple[bool, str, List[str]]:
    """
    Per-session QA. Returns (ok, reason, warnings).
    """
    power_bands = power_bands or DEFAULT_POWER_BANDS
    expected_stage_codes = expected_stage_codes or DEFAULT_EXPECTED_STAGE_CODES
    warnings: List[str] = []

    df = normalize_sleep_stage_column(df)

    missing = [c for c in ["localTime", "SleepStage", *power_bands] if c not in df.columns]
    if missing:
        return False, f"missing columns: {missing}", warnings

    usable = df.filter(pl.col("Power_Band5").is_not_null())
    if usable.height == 0:
        return False, "no usable power band data (Power_Band5 all null)", warnings

    if "TD_samplerate" in df.columns:
        rates = usable.select(pl.col("TD_samplerate").drop_nulls().unique()).to_series().to_list()
        if rates:
            non_matching = [r for r in rates if r != expected_td_samplerate]
            if non_matching:
                return (
                    False,
                    f"TD_samplerate={non_matching} (expected {expected_td_samplerate})",
                    warnings,
                )
    elif require_td_samplerate:
        return False, "TD_samplerate column missing", warnings
    else:
        warnings.append("TD_samplerate column missing")

    power_hours = power_band_coverage_hours(df)
    stage_hours = sleep_stage_coverage_hours(df)
    if stage_hours > 0 and power_hours > 0 and stage_hours > power_hours * 1.5:
        warnings.append(
            f"SleepStage spans {stage_hours:.2f}h but Power_Band5 only {power_hours:.2f}h "
            "(stages may be row-joined beyond power data; metrics/plots use power timestamps only)"
        )

    if min_session_hours is not None and min_session_hours > 0:
        if power_hours < min_session_hours:
            return (
                False,
                f"insufficient Power_Band5 coverage ({power_hours:.2f}h < {min_session_hours}h wall-clock)",
                warnings,
            )

    stages = (
        usable.filter(pl.col("SleepStage").is_not_null())
        .filter(pl.col("SleepStage") != -1)
        .select(pl.col("SleepStage").cast(pl.Int64, strict=False))
    )
    if stages.height == 0:
        return False, "no valid SleepStage values", warnings

    stage_vals = stages["SleepStage"].to_list()
    unexpected = [s for s in stage_vals if s not in expected_stage_codes]
    if unexpected:
        frac = len(unexpected) / len(stage_vals)
        if frac > unexpected_stage_fraction_warn:
            warnings.append(
                f"unexpected SleepStage codes in {frac*100:.1f}% of rows "
                f"(e.g. {set(unexpected)})"
            )

    return True, "", warnings


def verify_session_settings_file(
    device_id: str,
    session_id: str,
    session_type: str,
    session_settings_csv_template_path: str,
    settings_QA_dict: dict,
) -> Tuple[bool, str]:
    """Optional FftAndPowerSettings.csv QA."""
    session_settings_csv_path = session_settings_csv_template_path.format(
        session_type=session_type,
        device=device_id,
        session=session_id,
    )
    if not os.path.exists(session_settings_csv_path):
        return False, f"settings file not found: {session_settings_csv_path}"

    session_settings = pl.read_csv(session_settings_csv_path)
    if verify_session_settings(session_settings.to_dict(as_series=False), settings_QA_dict):
        return True, ""
    return False, "FftAndPowerSettings.csv QA failed"


def save_skipped_sessions(
    output_dir: str,
    device_id: str,
    skipped: List[Dict[str, str]],
    filename: Optional[str] = None,
) -> str:
    """Write skip log under shared output_dir (one file per device_id)."""
    os.makedirs(output_dir, exist_ok=True)
    if filename is None:
        filename = f"{device_id}_skipped_sessions.json"
    path = os.path.join(output_dir, filename)
    payload = {"device_id": device_id, "skipped": skipped}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {len(skipped)} skipped session(s) to {path}")
    return path


def summarize_duckdb_sleep_profiler_tables(
    conn,
    table_name: str = "sleep_profiler",
) -> List[Dict[str, Any]]:
    """
    List device schemas and row counts in a shared sleep_profiler DuckDB file.
    Same pattern as baseline_data.duckdb: one file, schema per device_id.
    """
    rows = conn.execute(
        """
        SELECT table_schema AS device_id, table_name
        FROM information_schema.tables
        WHERE table_name = ?
          AND table_schema NOT IN ('main', 'information_schema', 'pg_catalog')
        ORDER BY table_schema
        """,
        [table_name],
    ).fetchall()

    summary = []
    for device_id, tbl in rows:
        count = conn.execute(
            f'SELECT count(*) FROM "{device_id}"."{tbl}"'
        ).fetchone()[0]
        summary.append({"device_id": device_id, "table": tbl, "rows": count})
    return summary


def add_ground_truth_binary(
    df: pl.DataFrame,
    nrem_stage_codes: List[int],
    wake_rem_stage_codes: List[int],
    stage_col: str = "SleepStage",
) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col(stage_col).is_in(nrem_stage_codes))
        .then(pl.lit(1))
        .when(pl.col(stage_col).is_in(wake_rem_stage_codes))
        .then(pl.lit(0))
        .otherwise(None)
        .cast(pl.Int64)
        .alias("gt_binary")
    )


def aggregate_sleep_stage_mode(
    df: pl.DataFrame,
    time_column: str = "localTime",
    stage_col: str = "SleepStage",
    interval: str = "15s",
    period: str = "15s",
    group_by: Optional[List[str]] = None,
) -> pl.DataFrame:
    """Mode of SleepStage per dynamic time window (for alignment with 15s power averages)."""
    group_by = group_by or []
    return (
        df.sort(time_column)
        .group_by_dynamic(time_column, every=interval, period=period, group_by=group_by)
        .agg(pl.col(stage_col).mode().first().alias(stage_col))
    )


def compute_binary_recall_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Binary metrics: gt/pred 1=NREM, 0=Wake+REM."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask].astype(int)
    y_pred = y_pred[mask].astype(int)

    if len(y_true) == 0:
        return {
            "n_samples": 0,
            "recall_nrem": None,
            "recall_wake_rem": None,
            "precision_nrem": None,
            "precision_wake_rem": None,
            "f1_nrem": None,
            "f1_wake_rem": None,
            "accuracy": None,
            "confusion_matrix": None,
            "support_nrem": 0,
            "support_wake_rem": 0,
        }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "n_samples": int(len(y_true)),
        "recall_nrem": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_wake_rem": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_nrem": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_wake_rem": float(
            precision_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "f1_nrem": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_wake_rem": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": cm.tolist(),
        "support_nrem": int((y_true == 1).sum()),
        "support_wake_rem": int((y_true == 0).sum()),
    }


def compute_per_sleep_stage_state_recall(
    sleep_stages: np.ndarray,
    states: np.ndarray,
    stage_codes: Optional[List[int]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    For each SleepStage code, fraction of windows predicted as State 0 vs State 1.

    recall_state_0 = P(pred State=0 | SleepStage=s)
    recall_state_1 = P(pred State=1 | SleepStage=s)
    """
    mask = ~(np.isnan(sleep_stages) | np.isnan(states))
    stages = sleep_stages[mask].astype(int)
    preds = states[mask].astype(int)

    if stage_codes is None:
        stage_codes = sorted({int(s) for s in np.unique(stages)})

    out: Dict[str, Dict[str, Any]] = {}
    for stage in stage_codes:
        idx = stages == stage
        n = int(idx.sum())
        label = STAGE_LABELS.get(stage, f"stage_{stage}")
        if n == 0:
            out[str(stage)] = {
                "sleep_stage": stage,
                "label": label,
                "n": 0,
                "recall_state_0": None,
                "recall_state_1": None,
            }
        else:
            subset = preds[idx]
            out[str(stage)] = {
                "sleep_stage": stage,
                "label": label,
                "n": n,
                "recall_state_0": float((subset == 0).mean()),
                "recall_state_1": float((subset == 1).mean()),
            }
    return out


def _format_per_sleep_stage_lines(per_stage: Dict[str, Dict[str, Any]], indent: str = "    ") -> List[str]:
    lines: List[str] = []
    for key in sorted(per_stage.keys(), key=lambda k: int(k)):
        row = per_stage[key]
        label = row.get("label", key)
        stage = row.get("sleep_stage", key)
        n = row.get("n", 0)
        r0 = row.get("recall_state_0")
        r1 = row.get("recall_state_1")
        if n == 0 or r0 is None or r1 is None:
            lines.append(f"{indent}SleepStage {stage} ({label}): n=0")
        else:
            lines.append(
                f"{indent}SleepStage {stage} ({label}): n={n}  "
                f"Recall State 0={r0:.3f}  Recall State 1={r1:.3f}"
            )
    return lines


def configure_notebook_matplotlib() -> None:
    """Use inline backend in Jupyter/papermill so multiple figures can be shown."""
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is not None:
            ip.run_line_magic("matplotlib", "inline")
    except Exception:
        pass


def display_notebook_figures(figures: List[Optional[plt.Figure]]) -> None:
    """Show each figure once in notebook output (avoid inline backend double-render)."""
    configure_notebook_matplotlib()
    plt.ioff()
    for fig in figures:
        if fig is None:
            continue
        try:
            from IPython.display import display

            display(fig)
        except ImportError:
            plt.show(fig)
        finally:
            plt.close(fig)


def _recall_metrics_caption(metrics: Dict[str, Any]) -> str:
    rn = metrics.get("recall_nrem")
    rw = metrics.get("recall_wake_rem")
    acc = metrics.get("accuracy")
    n = metrics.get("n_samples", 0)
    if rn is None or rw is None:
        return f"n={n}"
    return (
        f"n={n}  |  Recall State 1 (gt NREM)={rn:.3f}  "
        f"Recall State 0 (gt Wake+REM)={rw:.3f}  acc={acc:.3f}"
    )


def plot_confusion_matrix(
    cm: List[List[int]],
    output_path: Optional[str] = None,
    title: str = "Confusion matrix (binary)",
    metrics: Optional[Dict[str, Any]] = None,
    close: bool = True,
) -> plt.Figure:
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred State 0", "Pred State 1"])
    ax.set_yticklabels(["GT State 0 (Wake+REM)", "GT State 1 (NREM)"])
    ax.set_xlabel("Predicted State")
    ax.set_ylabel("Ground truth (from SleepStage)")
    ax.set_title(title, fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm_arr[i, j]), ha="center", va="center", color="black", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if close:
        plt.close(fig)
    return fig


BINARY_STATE_YLABELS = ["0 = Wake+REM", "1 = NREM"]
GT_STATE_0_LABEL = "GT State 0 (Wake+REM)"
GT_STATE_1_LABEL = "GT State 1 (NREM)"
PRED_STATE_0_LABEL = "Pred State 0 (Wake+REM)"
PRED_STATE_1_LABEL = "Pred State 1 (NREM)"


def plot_state_and_sleep_stage(
    sessions: List[Tuple[str, pl.DataFrame]],
    output_path: Optional[str] = None,
    state_column: str = "Adaptive_CurrentAdaptiveState_mapped",
    stage_col: str = "SleepStage",
    max_x_axis: int = 40_000,
    metrics_by_session: Optional[Dict[str, Dict[str, Any]]] = None,
) -> plt.Figure:
    """
    Per session: three aligned panels sharing the same time axis.

    Columns use comparable y=0/1 for binary panels so Wake (SleepStage 4) is not
    visually confused with State 1 (NREM):
      - predicted State (0=Wake+REM, 1=NREM)
      - ground-truth binary from SleepStage
      - raw SleepStage codes 0-4
    """
    n = len(sessions)
    if n == 0:
        fig, ax = plt.subplots(1, 1, figsize=(12, 4))
        ax.text(0.5, 0.5, "No sessions to plot", ha="center", va="center")
        return fig

    fig, axes = plt.subplots(n, 3, figsize=(16, 3.2 * n), squeeze=False)

    for i, (session_id, df) in enumerate(sessions):
        if df.height == 0:
            continue
        first_ts = df["localTime"].min()
        df = df.with_columns(
            (pl.col("localTime") - first_ts).dt.total_seconds().alias("Time_Since_Start_Seconds")
        )
        pdf = df.to_pandas()
        t = pdf["Time_Since_Start_Seconds"]

        ax_pred = axes[i, 0]
        if "State" in pdf.columns:
            ax_pred.scatter(t, pdf["State"], s=8, alpha=0.5, c=pdf["State"], cmap="coolwarm")
        elif state_column in pdf.columns:
            state_map = {"Wake+REM": 0, "NREM": 1}
            ax_pred.scatter(t, pdf[state_column].map(state_map), s=8, alpha=0.5)
        ax_pred.set_yticks([0, 1])
        ax_pred.set_yticklabels(["Pred 0 Wake+REM", "Pred 1 NREM"], fontsize=8)
        ax_pred.set_ylim(-0.15, 1.15)
        ax_pred.set_title("Model `State` (predicted)", fontsize=9)
        ax_pred.set_xlim(0, max_x_axis)
        ax_pred.grid(True, alpha=0.3)

        ax_gt = axes[i, 1]
        if "gt_binary" in pdf.columns:
            ax_gt.scatter(t, pdf["gt_binary"], s=8, alpha=0.5, c=pdf["gt_binary"], cmap="coolwarm")
        ax_gt.set_yticks([0, 1])
        ax_gt.set_yticklabels(["GT 0 Wake+REM", "GT 1 NREM"], fontsize=8)
        ax_gt.set_ylim(-0.15, 1.15)
        ax_gt.set_title("GT `gt_binary` (from SleepStage)", fontsize=9)
        ax_gt.set_xlim(0, max_x_axis)
        ax_gt.grid(True, alpha=0.3)

        ax_stage = axes[i, 2]
        if stage_col in pdf.columns:
            ax_stage.scatter(t, pdf[stage_col], s=8, alpha=0.5, c=pdf[stage_col], cmap="tab10")
            ax_stage.set_yticks([0, 1, 2, 3, 4])
            ax_stage.set_yticklabels(
                ["0 NREM", "1 NREM", "2 NREM", "3 REM", "4 Wake"]
            )
        ax_stage.set_title("Raw SleepStage", fontsize=9)
        ax_stage.set_xlim(0, max_x_axis)
        ax_stage.grid(True, alpha=0.3)

        if i == n - 1:
            ax_pred.set_xlabel("Time since start (s)")
            ax_gt.set_xlabel("Time since start (s)")
            ax_stage.set_xlabel("Time since start (s)")

        axes[i, 0].text(
            -0.28,
            0.5,
            session_id,
            transform=axes[i, 0].transAxes,
            fontsize=9,
            va="center",
            rotation=90,
        )

    fig.suptitle(
        "Aligned comparison: model State vs GT binary (same 0/1 scale) + raw stages",
        fontsize=13,
        y=1.01,
    )
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def _session_dot_jitter(n_sessions: int, span: float) -> np.ndarray:
    if n_sessions <= 1:
        return np.array([0.0])
    return np.linspace(-span, span, n_sessions)


def _draw_bars_and_session_dots(
    ax: plt.Axes,
    x_centers: np.ndarray,
    bar_width: float,
    aggregate_values: List[Optional[float]],
    session_values_by_metric: List[List[float]],
    colors: List[str],
) -> None:
    """Draw aggregate bars with per-session dots at each x position."""
    for x0, agg, sess_vals, color in zip(
        x_centers, aggregate_values, session_values_by_metric, colors
    ):
        if agg is not None:
            ax.bar(
                x0,
                agg,
                width=bar_width,
                color=color,
                alpha=0.75,
                edgecolor="white",
                linewidth=0.8,
            )
        valid = [float(v) for v in sess_vals if v is not None and not np.isnan(v)]
        if valid:
            jitter = _session_dot_jitter(len(valid), bar_width * 0.22)
            ax.scatter(
                x0 + jitter,
                valid,
                s=52,
                c="#1a1a1a",
                alpha=0.85,
                zorder=5,
                edgecolors="white",
                linewidths=0.6,
            )


def _style_recall_axis(ax: plt.Axes, *, ylabel: str = "Recall", title: str = "") -> None:
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.axhline(1.0, color="gray", linewidth=0.5, linestyle=":")


def plot_recall_summary_bars(
    per_session_metrics: List[Dict[str, Any]],
    aggregate_metrics: Dict[str, Any],
    output_path: Optional[str] = None,
    close: bool = True,
) -> plt.Figure:
    """
    Bar charts for recall: aggregate bars with per-session dots overlaid.

    Top panel: binary gt (Wake+REM vs NREM). Bottom: State 0/1 rate per SleepStage code.
    """
    fig, axes = plt.subplots(2, 1, figsize=(11, 9), gridspec_kw={"height_ratios": [1, 1.6]})

    # --- Binary recall ---
    ax_bin = axes[0]
    bin_labels = ["State 0\n(gt Wake+REM)", "State 1\n(gt NREM)"]
    bin_colors = ["#4C78A8", "#E45756"]
    x_bin = np.array([0.0, 1.0])
    agg_bin = [
        aggregate_metrics.get("recall_wake_rem"),
        aggregate_metrics.get("recall_nrem"),
    ]
    sess_bin = [
        [m["recall_wake_rem"] for m in per_session_metrics if m.get("recall_wake_rem") is not None],
        [m["recall_nrem"] for m in per_session_metrics if m.get("recall_nrem") is not None],
    ]
    _draw_bars_and_session_dots(ax_bin, x_bin, 0.5, agg_bin, sess_bin, bin_colors)
    ax_bin.set_xticks(x_bin)
    ax_bin.set_xticklabels(bin_labels, fontsize=9)
    _style_recall_axis(
        ax_bin,
        title="Binary recall (bars = all sessions pooled; dots = per session)",
    )
    n_agg = aggregate_metrics.get("n_samples", 0)
    acc = aggregate_metrics.get("accuracy")
    acc_txt = f"{acc:.3f}" if acc is not None else "—"
    ax_bin.text(
        0.99,
        0.97,
        f"n={n_agg}  accuracy={acc_txt}",
        transform=ax_bin.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )
    ax_bin.legend(
        handles=[
            Patch(facecolor=bin_colors[0], alpha=0.75, label="State 0 (aggregate)"),
            Patch(facecolor=bin_colors[1], alpha=0.75, label="State 1 (aggregate)"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="#1a1a1a",
                markersize=8,
                label="Session",
            ),
        ],
        loc="lower right",
        fontsize=8,
    )

    # --- Per SleepStage ---
    ax_stage = axes[1]
    agg_per_stage = aggregate_metrics.get("per_sleep_stage") or {}
    stage_keys = sorted(agg_per_stage.keys(), key=int)
    if not stage_keys:
        ax_stage.text(0.5, 0.5, "No per-stage data", ha="center", va="center", transform=ax_stage.transAxes)
    else:
        n_stages = len(stage_keys)
        group_spacing = 1.0
        x_groups = np.arange(n_stages) * group_spacing
        bar_w = 0.32
        x_state0 = x_groups - bar_w / 2
        x_state1 = x_groups + bar_w / 2

        stage_xtick_labels = []
        agg_s0, agg_s1 = [], []
        sess_s0, sess_s1 = [], []

        for sk in stage_keys:
            row = agg_per_stage[sk]
            stage = row.get("sleep_stage", sk)
            label = row.get("label", STAGE_LABELS.get(int(stage), ""))
            stage_xtick_labels.append(f"{stage}\n{label}")

            agg_s0.append(row.get("recall_state_0"))
            agg_s1.append(row.get("recall_state_1"))

            s0_vals, s1_vals = [], []
            for m in per_session_metrics:
                ps = m.get("per_sleep_stage") or {}
                if sk not in ps:
                    continue
                pr = ps[sk]
                if pr.get("n", 0) == 0:
                    continue
                if pr.get("recall_state_0") is not None:
                    s0_vals.append(pr["recall_state_0"])
                if pr.get("recall_state_1") is not None:
                    s1_vals.append(pr["recall_state_1"])
            sess_s0.append(s0_vals)
            sess_s1.append(s1_vals)

        _draw_bars_and_session_dots(
            ax_stage,
            x_state0,
            bar_w,
            agg_s0,
            sess_s0,
            ["#72B7B2"] * n_stages,
        )
        _draw_bars_and_session_dots(
            ax_stage,
            x_state1,
            bar_w,
            agg_s1,
            sess_s1,
            ["#F58518"] * n_stages,
        )
        ax_stage.set_xticks(x_groups)
        ax_stage.set_xticklabels(stage_xtick_labels, fontsize=9)
        ax_stage.set_xlabel("SleepStage")
        _style_recall_axis(
            ax_stage,
            title="Per SleepStage: fraction predicted as each State",
        )
        ax_stage.legend(
            handles=[
                Patch(facecolor="#72B7B2", alpha=0.75, label="State 0 (aggregate)"),
                Patch(facecolor="#F58518", alpha=0.75, label="State 1 (aggregate)"),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="#1a1a1a",
                    markersize=8,
                    label="Session",
                ),
            ],
            loc="upper right",
            fontsize=8,
        )

    fig.suptitle(
        "Recall summary (bars = pooled across sessions; dots = individual sessions)",
        fontsize=12,
        y=1.01,
    )
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if close:
        plt.close(fig)
    return fig


# Backward-compatible alias
plot_recall_summary_table = plot_recall_summary_bars


def _positive_finite_power(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return v[np.isfinite(v) & (v > 0)]


def _overlay_density_histogram(
    ax: plt.Axes,
    group_a: np.ndarray,
    group_b: np.ndarray,
    label_a: str,
    label_b: str,
    *,
    log_x: bool = True,
    bins: int = 40,
) -> None:
    a = _positive_finite_power(group_a)
    b = _positive_finite_power(group_b)
    if len(a) == 0 and len(b) == 0:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return
    combined = np.concatenate([a, b]) if len(a) and len(b) else (a if len(a) else b)
    bin_edges = np.histogram_bin_edges(combined, bins=bins)
    if log_x and bin_edges[0] > 0:
        ax.hist(a, bins=bin_edges, density=True, alpha=0.45, label=f"{label_a} (n={len(a)})")
        ax.hist(b, bins=bin_edges, density=True, alpha=0.45, label=f"{label_b} (n={len(b)})")
        ax.set_xscale("log")
    else:
        ax.hist(a, bins=bins, density=True, alpha=0.45, label=f"{label_a} (n={len(a)})")
        ax.hist(b, bins=bins, density=True, alpha=0.45, label=f"{label_b} (n={len(b)})")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylabel("density")
    ax.grid(True, alpha=0.25)


def _plot_one_band_separation(
    pdf,
    band: str,
    freq_label: str,
    title: str,
    output_path: str,
    *,
    log_x: bool,
    close: bool,
) -> plt.Figure:
    """
    One band, four histogram rows.

    ``State`` is the **model** prediction (LDA on power). ``gt_binary`` is from SleepStage.
    """
    if "State" not in pdf.columns or "gt_binary" not in pdf.columns:
        fig, ax = plt.subplots(figsize=(7, 2))
        ax.text(0.5, 0.5, "missing State or gt_binary", ha="center", va="center")
        return fig

    fig, axes = plt.subplots(4, 1, figsize=(7, 11), squeeze=False)
    xlabel = "power (log)" if log_x else "power"

    panels = [
        (
            pdf.loc[pdf["gt_binary"] == 0, band].to_numpy(),
            pdf.loc[pdf["gt_binary"] == 1, band].to_numpy(),
            GT_STATE_0_LABEL,
            GT_STATE_1_LABEL,
            f"GT from SleepStage — {band} ({freq_label})",
        ),
        (
            pdf.loc[pdf["State"] == 0, band].to_numpy(),
            pdf.loc[pdf["State"] == 1, band].to_numpy(),
            PRED_STATE_0_LABEL,
            PRED_STATE_1_LABEL,
            f"Model prediction (State column) — {band} ({freq_label})",
        ),
        (
            pdf.loc[pdf["gt_binary"] == 0, band].to_numpy(),
            pdf.loc[pdf["State"] == 0, band].to_numpy(),
            GT_STATE_0_LABEL,
            PRED_STATE_0_LABEL,
            f"Class 0 (Wake+REM): GT vs model — {band}",
        ),
        (
            pdf.loc[pdf["gt_binary"] == 1, band].to_numpy(),
            pdf.loc[pdf["State"] == 1, band].to_numpy(),
            GT_STATE_1_LABEL,
            PRED_STATE_1_LABEL,
            f"Class 1 (NREM): GT vs model — {band}",
        ),
    ]

    for ax, (vals_a, vals_b, label_a, label_b, row_title) in zip(axes[:, 0], panels):
        _overlay_density_histogram(ax, vals_a, vals_b, label_a, label_b, log_x=log_x)
        ax.set_title(row_title, fontsize=9)
        ax.set_xlabel(xlabel)

    fig.suptitle(
        title + "\n(State = model output; gt_binary = SleepStage 0,1,2→1 and 3,4→0)",
        fontsize=10,
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if close:
        plt.close(fig)
    return fig


def plot_power_band_separation(
    plot_sessions: List[Tuple[str, pl.DataFrame]],
    output_dir: str,
    power_bands: Optional[List[str]] = None,
    band_freq_labels: Optional[Dict[str, str]] = None,
    close: bool = False,
    log_x: bool = True,
    window_label: str = "60s time windows",
) -> List[plt.Figure]:
    """
    Plot each frequency band in its **own** figure (four histogram rows per band).

    Rows: GT 0 vs GT 1; Pred 0 vs Pred 1; GT 0 vs Pred 0; GT 1 vs Pred 1.
    ``State`` is always the embeddable-clustering **model** prediction.
    """
    band_freq_labels = band_freq_labels or POWER_BAND_FREQ_LABELS
    figures: List[plt.Figure] = []

    if not plot_sessions:
        return figures

    for session_id, df in plot_sessions:
        if df.height == 0:
            continue
        bands = [b for b in (power_bands or DEFAULT_POWER_BANDS) if b in df.columns]
        if not bands or "State" not in df.columns or "gt_binary" not in df.columns:
            continue

        pdf = df.select(["State", "gt_binary", *bands]).to_pandas()
        for band in bands:
            freq = band_freq_labels.get(band, band)
            out = os.path.join(
                output_dir,
                f"power_band_separation_{session_id}_{band}.png",
            )
            fig = _plot_one_band_separation(
                pdf,
                band,
                freq,
                f"{session_id} — {band} only ({window_label})",
                out,
                log_x=log_x,
                close=close,
            )
            figures.append(fig)

    if len(plot_sessions) <= 1:
        return figures

    pooled = pl.concat([df for _, df in plot_sessions], how="diagonal_relaxed")
    bands = [b for b in (power_bands or DEFAULT_POWER_BANDS) if b in pooled.columns]
    if bands and pooled.height > 0 and "State" in pooled.columns:
        pdf = pooled.select(["State", "gt_binary", *bands]).to_pandas()
        for band in bands:
            freq = band_freq_labels.get(band, band)
            out = os.path.join(output_dir, f"power_band_separation_all_sessions_{band}.png")
            fig = _plot_one_band_separation(
                pdf,
                band,
                freq,
                f"All sessions pooled — {band} only ({window_label})",
                out,
                log_x=log_x,
                close=close,
            )
            figures.append(fig)

    return figures


def show_validation_results(
    per_session_metrics: List[Dict[str, Any]],
    aggregate_metrics: Dict[str, Any],
    plot_sessions: List[Tuple[str, pl.DataFrame]],
    output_dir: str,
    nrem_stage_codes: List[int],
    wake_rem_stage_codes: List[int],
    power_bands: Optional[List[str]] = None,
    interval: str = "60s",
) -> None:
    """Print recall, save artifacts, and display all figures in the notebook."""
    configure_notebook_matplotlib()
    plt.ioff()
    print_recall_summary(
        per_session_metrics, aggregate_metrics, nrem_stage_codes, wake_rem_stage_codes
    )

    metrics_by_session = {m["session_id"]: m for m in per_session_metrics if "session_id" in m}
    notebook_figures: List[Optional[plt.Figure]] = []

    notebook_figures.append(
        plot_recall_summary_bars(
            per_session_metrics,
            aggregate_metrics,
            os.path.join(output_dir, "recall_summary.png"),
            close=False,
        )
    )

    if aggregate_metrics.get("confusion_matrix"):
        notebook_figures.append(
            plot_confusion_matrix(
                aggregate_metrics["confusion_matrix"],
                os.path.join(output_dir, "confusion_matrix.png"),
                metrics=aggregate_metrics,
                close=False,
            )
        )

    if plot_sessions:
        for session_id, df in plot_sessions:
            if df.height == 0 or "State" not in df.columns or "gt_binary" not in df.columns:
                continue
            wake_mask = df["SleepStage"] == 4
            if wake_mask.any():
                agree = (df.filter(wake_mask)["State"] == 0).mean()
                print(
                    f"  Sanity [{session_id}] when SleepStage=Wake(4): "
                    f"Pred State 0 rate = {agree:.1%} (expect high if State 0 = wake)"
                )
        notebook_figures.append(
            plot_state_and_sleep_stage(
                plot_sessions,
                os.path.join(output_dir, "state_and_sleep_stage_per_session.png"),
                metrics_by_session=metrics_by_session,
            )
        )
        notebook_figures.extend(
            plot_power_band_separation(
                plot_sessions,
                output_dir,
                power_bands=power_bands,
                close=False,
                window_label=f"{interval} windows",
            )
        )

    display_notebook_figures(notebook_figures)

    print(f"\nValidation complete. Outputs in {output_dir}")
    print(
        "  recall_metrics.json, recall_summary.png, confusion_matrix.png, "
        "state_and_sleep_stage_per_session.png, "
        "power_band_separation_<session>_Power_Band5.png (one file per band)"
    )


def print_recall_summary(
    per_session_metrics: List[Dict[str, Any]],
    aggregate_metrics: Dict[str, Any],
    nrem_stage_codes: List[int],
    wake_rem_stage_codes: List[int],
) -> None:
    """Brief stdout pointer; full metrics are in recall_summary.png and recall_metrics.json."""
    n_sessions = len(per_session_metrics)
    n_samples = aggregate_metrics.get("n_samples", 0)
    print(
        f"\nRecall: {n_sessions} session(s), {n_samples} pooled windows — "
        f"see recall_summary.png (bars = aggregate, dots = sessions). "
        f"GT NREM={nrem_stage_codes}, Wake+REM={wake_rem_stage_codes}.\n"
    )


def ensure_session_number_column(df: pl.DataFrame, session_id: str) -> pl.DataFrame:
    if "SessionNumber" not in df.columns:
        return df.with_columns(pl.lit(session_id).alias("SessionNumber"))
    return df

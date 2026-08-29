"""Tests for 1 Hz adaptive state/amp fill and disconnection masking."""
import json
import tempfile
import unittest
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from src.data_source.data_source_funcs import (
    ADAPTIVE_STATE_COL,
    ADAPTIVE_STATE_ORIGINAL_COL,
    AMP_LIST_COL,
    AMP_LIST_ORIGINAL_COL,
    AMP_MA_COL,
    AMP_MA_ORIGINAL_COL,
    POWER_BAND5_COL,
    fill_state_and_amp_at_1hz,
    median_adaptive_event_gap_s,
    power_band_disconnection_intervals,
    reconstruct_delivered_amp_mA,
    warn_if_transition_only_logging,
)


def _transition_only_session(seconds: int = 120) -> pl.DataFrame:
    """Sparse adaptive events every ~30s on a 1 Hz TD grid."""
    base = datetime(2025, 1, 1, 22, 0, 0)
    rows = []
    for sec in range(seconds):
        t = base + timedelta(seconds=sec)
        is_fft = sec % 15 == 0
        is_adaptive = sec in (0, 30, 60, 90)
        rows.append(
            {
                "localTime": t,
                POWER_BAND5_COL: 7000.0 if is_fft else None,
                ADAPTIVE_STATE_COL: (
                    "State 0" if sec == 0 else "State 1" if sec == 30 else "State 0" if sec == 60 else "State 1" if sec == 90 else None
                ),
                AMP_LIST_COL: (
                    [4.0] if sec == 0 else [4.9] if sec == 30 else [2.5] if sec == 60 else [4.9] if sec == 90 else None
                ),
            }
        )
    return pl.DataFrame(
        rows,
        schema_overrides={AMP_LIST_COL: pl.List(pl.Float64)},
    )


def _one_hz_session(seconds: int = 10) -> pl.DataFrame:
    """Adaptive state/amp logged every second."""
    base = datetime(2025, 1, 1, 22, 0, 0)
    rows = []
    for sec in range(seconds):
        t = base + timedelta(seconds=sec)
        rows.append(
            {
                "localTime": t,
                POWER_BAND5_COL: 7000.0 if sec % 15 == 0 else None,
                ADAPTIVE_STATE_COL: "State 0",
                AMP_LIST_COL: [4.0],
            }
        )
    return pl.DataFrame(
        rows,
        schema_overrides={AMP_LIST_COL: pl.List(pl.Float64)},
    )


class TestAdaptive1HzFill(unittest.TestCase):
    def test_transition_only_triggers_warning(self):
        df = _transition_only_session()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertTrue(warn_if_transition_only_logging(df))
        self.assertTrue(any("transition-only" in str(w.message) for w in caught))

    def test_one_hz_session_skips_fill(self):
        df = _one_hz_session()
        self.assertLessEqual(median_adaptive_event_gap_s(df), 2.0)
        out = fill_state_and_amp_at_1hz(df)
        self.assertNotIn(AMP_MA_COL, out.columns)

    def test_transition_only_fills_state_on_all_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "adaptive_config_L.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "Adaptive": {
                            "Program0": {
                                "State0AmpInMilliamps": 2.5,
                                "State1AmpInMilliamps": 4.9,
                                "RiseTimes": 2,
                                "FallTimes": 2,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            df = fill_state_and_amp_at_1hz(
                _transition_only_session(),
                adaptive_config_path=cfg_path,
            )
        filled = df.filter(pl.col(ADAPTIVE_STATE_COL).is_not_null())
        self.assertGreater(filled.height, 90)
        self.assertIn(ADAPTIVE_STATE_ORIGINAL_COL, df.columns)
        self.assertIn(AMP_LIST_ORIGINAL_COL, df.columns)
        self.assertIn(AMP_MA_ORIGINAL_COL, df.columns)

    def test_disconnection_interval_detected_from_power_band_gap(self):
        df = _transition_only_session()
        intervals = power_band_disconnection_intervals(df, gap_threshold_s=30.0)
        self.assertEqual(len(intervals), 0)

        base = datetime(2025, 1, 1, 22, 0, 0)
        rows = []
        fft_seconds = {0, 15, 60, 75}
        for sec in range(0, 90):
            t = base + timedelta(seconds=sec)
            rows.append(
                {
                    "localTime": t,
                    POWER_BAND5_COL: 7000.0 if sec in fft_seconds else None,
                    ADAPTIVE_STATE_COL: "State 0" if sec in (0, 30) else None,
                    AMP_LIST_COL: [4.0] if sec in (0, 30) else None,
                }
            )
        gap_df = pl.DataFrame(
            rows,
            schema_overrides={AMP_LIST_COL: pl.List(pl.Float64)},
        )
        intervals = power_band_disconnection_intervals(gap_df, gap_threshold_s=30.0)
        self.assertEqual(len(intervals), 1)

    def test_disconnection_masks_state_and_amp(self):
        base = datetime(2025, 1, 1, 22, 0, 0)
        rows = []
        fft_seconds = {0, 15, 60, 75, 90}
        for sec in range(0, 120):
            t = base + timedelta(seconds=sec)
            rows.append(
                {
                    "localTime": t,
                    POWER_BAND5_COL: 7000.0 if sec in fft_seconds else None,
                    ADAPTIVE_STATE_COL: (
                        "State 0" if sec == 0 else "State 1" if sec == 30 else "State 0" if sec == 80 else None
                    ),
                    AMP_LIST_COL: (
                        [4.0] if sec == 0 else [4.9] if sec == 30 else [2.5] if sec == 80 else None
                    ),
                }
            )
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "adaptive_config_L.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "Adaptive": {
                            "Program0": {
                                "State0AmpInMilliamps": 2.5,
                                "State1AmpInMilliamps": 4.9,
                                "RiseTimes": 2,
                                "FallTimes": 2,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            df = fill_state_and_amp_at_1hz(
                pl.DataFrame(
                    rows,
                    schema_overrides={AMP_LIST_COL: pl.List(pl.Float64)},
                ),
                adaptive_config_path=cfg_path,
            )
        gap_rows = df.filter(
            (pl.col("localTime") > base + timedelta(seconds=15))
            & (pl.col("localTime") < base + timedelta(seconds=60))
        )
        self.assertGreater(gap_rows.height, 0)
        self.assertEqual(
            gap_rows.filter(pl.col(ADAPTIVE_STATE_COL).is_null()).height,
            gap_rows.height,
        )

    def test_at_transition_delivered_amp_stays_at_previous_level(self):
        """Logged amp at transition is not delivered instantly; ramp starts from prior level."""
        base = datetime(2025, 1, 1, 22, 0, 0)
        t0 = base
        t1 = base + timedelta(seconds=10)
        events = pl.DataFrame(
            {
                "localTime": [t0, t1],
                "_state": ["State 1", "State 0"],
                AMP_MA_COL: [4.9, 2.5],
            }
        )
        grid = pl.DataFrame(
            {
                "localTime": [base + timedelta(seconds=s) for s in range(0, 16)],
                ADAPTIVE_STATE_COL: ["State 1"] * 10 + ["State 0"] * 6,
            }
        )
        state_targets = {"State 0": 2.5, "State 1": 4.9}
        out = reconstruct_delivered_amp_mA(
            grid, state_targets, rise_ma_per_s=2.0, events_df=events
        )
        at_transition = out.filter(pl.col("localTime") == t1)
        logged_at_transition = 2.5
        delivered_at_transition = at_transition[AMP_MA_COL].item()
        # Delivered should still be near 4.9 (State 1 level), not the logged 2.5.
        self.assertGreater(delivered_at_transition, logged_at_transition)
        self.assertAlmostEqual(delivered_at_transition, 4.9, places=1)

    def test_fill_uses_adaptive_config_when_provided(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "adaptive_config_L.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "Adaptive": {
                            "Program0": {
                                "State0AmpInMilliamps": 2.5,
                                "State1AmpInMilliamps": 4.9,
                                "RiseTimes": 2,
                                "FallTimes": 2,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            df = fill_state_and_amp_at_1hz(
                _transition_only_session(),
                adaptive_config_path=cfg_path,
            )
            self.assertIn(AMP_MA_COL, df.columns)
            self.assertIn(AMP_MA_ORIGINAL_COL, df.columns)
            self.assertIn(AMP_LIST_ORIGINAL_COL, df.columns)
            # Filled list amp should differ from sparse originals on non-event rows.
            has_filled = df.filter(
                pl.col(AMP_MA_ORIGINAL_COL).is_null()
                & pl.col(AMP_LIST_COL).list.get(0).is_not_null()
            )
            self.assertGreater(has_filled.height, 0)


if __name__ == "__main__":
    unittest.main()

"""Tests for baseline-aligned NREM delta prep (FFT burn-in, pattern match, 3σ)."""
import unittest
from datetime import datetime, timedelta

import polars as pl

from src.data_source.data_source_funcs import (
    ADAPTIVE_STATE_COL,
    AMP_MA_COL,
    POWER_BAND5_COL,
    drop_first_n_fft_intervals,
    drop_nrem_delta_outliers,
    prepare_trial_nrem_delta_series,
)


def _trial_df(n_fft: int = 10, nrem_from: int = 0) -> pl.DataFrame:
    base = datetime(2025, 1, 1, 22, 0, 0)
    rows = []
    for i in range(n_fft):
        t = base + timedelta(seconds=15 * i)
        state = "NREM" if i >= nrem_from else "Wake"
        rows.append(
            {
                "localTime": t,
                POWER_BAND5_COL: float(1000 + i * 100),
                ADAPTIVE_STATE_COL: state,
                AMP_MA_COL: 4.9,
            }
        )
    return pl.DataFrame(rows)


class TestNremDeltaPrep(unittest.TestCase):
    def test_drop_first_n_fft_intervals(self):
        df = _trial_df(n_fft=8)
        out = drop_first_n_fft_intervals(df, n=3)
        self.assertEqual(out.height, 5)
        self.assertAlmostEqual(out[POWER_BAND5_COL].min(), 1300.0)

    def test_drop_nrem_delta_outliers(self):
        df = pl.DataFrame(
            {
                POWER_BAND5_COL: [1000.0] * 10 + [50000.0],
                ADAPTIVE_STATE_COL: ["NREM"] * 11,
            }
        )
        out = drop_nrem_delta_outliers(df, "NREM", std_multiplier=3)
        self.assertEqual(out.height, 10)
        self.assertLess(out[POWER_BAND5_COL].max(), 50000.0)

    def test_prepare_drops_burn_in_and_outliers(self):
        df = _trial_df(n_fft=20, nrem_from=2)
        df = pl.concat(
            [
                df.slice(0, 19),
                pl.DataFrame(
                    {
                        "localTime": [df["localTime"].max() + timedelta(seconds=15)],
                        POWER_BAND5_COL: [50000.0],
                        ADAPTIVE_STATE_COL: ["NREM"],
                        AMP_MA_COL: [4.9],
                    }
                ),
            ]
        )
        pattern = {
            "first_n_of_each_session_to_drop": 2,
            "window_length": 3,
            "correlation_threshold": 0.5,
        }
        out = prepare_trial_nrem_delta_series(
            df, nrem_label="NREM", target_amp=4.9, pattern_match_config=pattern
        )
        self.assertGreater(out.height, 0)
        self.assertLess(out[POWER_BAND5_COL].max(), 50000.0)
        self.assertEqual(out["Time_Since_Start_Seconds"].min(), 0)


if __name__ == "__main__":
    unittest.main()

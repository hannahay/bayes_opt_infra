"""Tests for inverted LD amp-slot routing helpers."""
import json
import tempfile
import unittest
from pathlib import Path

import polars as pl

from src.shipment.nrem_state_mapping_utils import (
    infer_stream_state_at_target_amp_from_data,
    is_inverted_ld_model,
    partner_state,
    resolve_nrem_state_label,
)


class TestNremAmpRouting(unittest.TestCase):
    def test_gaitrl_inverted_mappings(self):
        rcs = {"State 0": "NREM", "State 1": "Wake+REM"}
        sklearn = {"State 1": "NREM", "State 0": "Wake+REM"}
        self.assertTrue(is_inverted_ld_model(rcs, sklearn))
        self.assertEqual(resolve_nrem_state_label(rcs), "State 0")
        # Inverted: rcs vs sklearn disagree; device may cross amp slots (QC only)
        self.assertNotEqual(
            resolve_nrem_state_label(rcs), resolve_nrem_state_label(sklearn)
        )

    def test_non_inverted_uses_nrem_slot(self):
        rcs = {"State 1": "NREM", "State 0": "Wake+REM"}
        sklearn = {"State 1": "NREM", "State 0": "Wake+REM"}
        self.assertFalse(is_inverted_ld_model(rcs, sklearn))
        # Shipment uses rcs NREM label directly (State 1), not partner slot
        self.assertEqual(resolve_nrem_state_label(rcs), "State 1")

    def test_infer_stream_state_legacy_shipment(self):
        # Trial 1 pattern: State0Amp=2.5, device shows 2.5 on stream State 1
        rows = []
        for st, amp in [("State 0", 4.9), ("State 1", 2.5), ("State 1", 2.5)]:
            rows.append({"Adaptive_CurrentAdaptiveState": st, "amp": amp})
        df = pl.DataFrame(rows).with_columns(
            pl.col("amp").alias("Adaptive_CurrentProgramAmplitudesInMilliamps")
        )
        df = df.with_columns(
            pl.col("Adaptive_CurrentProgramAmplitudesInMilliamps").map_elements(
                lambda x: [x], return_dtype=pl.List(pl.Float64)
            )
        )
        state = infer_stream_state_at_target_amp_from_data(
            df, 2.5, "State 0", inverted=True
        )
        self.assertEqual(state, "State 1")

    def test_partner_state(self):
        self.assertEqual(partner_state("State 0"), "State 1")
        self.assertEqual(partner_state("State 1"), "State 0")


if __name__ == "__main__":
    unittest.main()

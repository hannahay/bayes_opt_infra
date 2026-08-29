from src.utils import load_funcs
import polars as pl
import warnings
import json
from typing import Dict, Any, Optional
from pathlib import Path


class Evaluation:
    """
    A class to evaluate optimization objectives from session data.
    Currently, only expects a single evaluation function for each experiment.
    The evaluation function should exist in the evaluation_funcs module.
    """

    def __init__(self, evaluation_config: Dict[str, Any]):
        self.config = evaluation_config
        assert (
            self.config["evaluation_function"] is not None
        ), "functions must be defined in evaluation_config"
        
        # Load supporting parameters paths
        self.supporting_params_paths = self.config.get("supporting_params", {})
        self.supporting_params = {}
        
        # Initialize evaluation function
        self.func_name = list(self.config["evaluation_function"].keys())[0]
        self._evaluate_task = load_funcs(self.config["evaluation_function"], "evaluation")
        self._evaluate = self._evaluate_task[self.func_name]
        self.last_result: Optional[Dict[str, float]] = None

    def evaluate(self, session_data: pl.DataFrame, participant: str) -> Dict[str, float]:
        """
        Evaluate objective(s) from session data.
        Returns a dictionary with the objective name(s) and value(s).
        """
        result = self._evaluate(session_data, participant)
        if not isinstance(result, dict):
            warnings.warn(f"Expected dictionary but got {type(result)}")
        self.last_result = result
        return result

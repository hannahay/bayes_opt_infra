from typing import Dict, Any
from ax.service.ax_client import AxClient
import json

def get_rcs_sleep_aDBS_ax_client(participant: str, experiment: str, base_dir_template: str) -> None:
    """
    Get the Ax client for the RCS Sleep aDBS experiment.
    """
    filepath = base_dir_template.format(participant=participant, experiment=experiment)
    return (
        AxClient.load_from_json_file(filepath=filepath), 
        filepath
    )


def get_rcs_sleep_aDBS_ax_client_first_trial_parameters(participant: str, base_init_params_filepath: str) -> None:
    """
    Get the Ax client for the RCS Sleep aDBS experiment.
    """
    with open(base_init_params_filepath.format(participant=participant), "r") as f:
        init_params = json.load(f)
    
    return init_params


def validate_fixed_features_against_search_space(
    parameters: Dict[str, Any], ax_client: AxClient
) -> Dict[str, Any]:
    """
    Ensure first-trial / fixed-feature amps exist in each ChoiceParameter's values.

    If a value is missing, snap to the nearest allowed choice and warn.
    Raises if the parameter name is not in the search space.
    """
    search_space = ax_client.experiment.search_space
    fixed = dict(parameters)
    for name, value in list(fixed.items()):
        if name not in search_space.parameters:
            raise KeyError(
                f"Fixed feature '{name}'={value} is not in the Ax search space "
                f"for this experiment. Available: {list(search_space.parameters)}"
            )
        param = search_space.parameters[name]
        allowed = getattr(param, "values", None)
        if allowed is None:
            continue
        if value in allowed:
            continue
        # Snap to nearest allowed choice (ordered amp grids)
        nearest = min(allowed, key=lambda v: abs(float(v) - float(value)))
        print(
            f"WARNING: fixed feature {name}={value} is not in search-space choices "
            f"{list(allowed)}. Snapping to nearest allowed value {nearest}."
        )
        fixed[name] = nearest
    return fixed

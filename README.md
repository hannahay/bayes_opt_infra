# bayes_opt_infra
Infrastructure to run bayesian optimization on neural data. (WORK IN PROGRESS)

This project uses Bayesian Optimization to determine neural stimulation parameters for participants to optimize some clinically or scientifically relevant outcome. It draws on data from a local server. 

It uses config files to initialize sub-pipeline objects, and then uses these objects to run the Bayesian Optimization pipeline. Config files contain the parameters and functions to run for each sub-pipeline object.

The general workflow is as follows:

0. Create an experiment folder in the base directory (can be done by running src/experiment_tracker/initialize_experiment.py from terminal). For RC+S experiments, it's recommended to also place your shipment template file in the experiment folder.

1. Global config is loaded from a yaml file. This holds the configuration for all sub-pipeline objects and high-level file paths.

2. Pipeline objects are initialized:
   - Reporter: Manages visualizations and reports, handling both local files and W&B logging. Much of the reporting functionality code is taken from claysmyth/sleep_aDBS_infra repository.
   - Experiment Tracker: Manages Bayes optimization experiments and parameter updates
   - Session Manager: Tracks reported/unreported sessions via Project CSV
   - Data Source: Retrieves session data from storage
   - Quality AC (optional): Performs quality assurance and control checks
   - Evaluation: Calculates objective values from session data

3. For each new session:
   a. Get experiment ID and update experimental context
   b. Retrieve recent session data from data source (which presumably corresponds to the last bayesian optimization trial)
   c. If Quality AC is enabled:
      - Run quality assurance checks (prevents bad data from entering optimization)
      - Run quality control checks (holds insufficient data until complete)
   d. Calculate objective value(s) using evaluation function
   e. Update Bayesian optimizer with results using Ax
   f. Get next parameters to try
   g. Save and ship new parameters to destination (e.g., RC+S device)
   h. Generate visualizations and reports
   i. Mark session as reported in session manager

This pipeline relies heavily on the 'Ax' library, which abstracts much of the Bayesian Optimization process using Botorch: [Ax](https://ax.dev/)

The pipeline is designed to be:
- Modular: Each component has a specific responsibility
- Configurable: All behaviors defined in YAML configs
- Extensible: New components can be added via config
- Robust: Includes quality checks and error handling
- Traceable: Full logging and visualization support

## Setup
[Installation instructions here]

## Configuration
[Configuration details here]

## Usage

### Manual run (Hydra CLI)

```bash
cd bayes_opt_infra
conda activate RCS_SC_env
python dags/main_bayes_opt_pipeline.py
```

### Scheduled run (Prefect, daily 5 PM Pacific)

Requires Prefect server (`prefect server start`) and a worker.

```bash
# One-time: create pool + deploy (or after prefect.yaml changes)
prefect work-pool create bayes-opt-local --type process  # skip if pool exists
prefect deploy --all

# Keep running in a separate terminal
./scripts/start_prefect_worker.sh
```

Test without waiting for 5 PM:

```bash
prefect deployment run 'bayes-opt-main-pipeline/sleep-adbs-daily'
```

UI: http://127.0.0.1:4200


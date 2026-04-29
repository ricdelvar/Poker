import math

import mlflow
import numpy as np
import torch


class MlflowTrackingError(Exception):
    pass


# -----------------------------
# SAFE VALUE CONVERSION
# -----------------------------
def _safe_value(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item()
    if isinstance(value, np.ndarray):
        return float(value)
    return value


# -----------------------------
# EXPERIMENT CONTEXT
# -----------------------------
_logged_params: dict = {}


def start_experiment_run(experiment_name: str, run_name: str = None, run_id: str = None):
    global _logged_params
    _logged_params = {}
    try:
        mlflow.set_experiment(experiment_name)
        if run_id is not None:
            mlflow.start_run(run_id=run_id)
            run = mlflow.active_run()
            if run is not None:
                existing = run.data.params
                _logged_params.update(existing)
        else:
            mlflow.start_run(run_name=run_name)
    except Exception:
        pass
    run = mlflow.active_run()
    rid = run.info.run_id if run else None
    print(f"[MLFLOW] experiment started: {experiment_name} (run_id={rid})")
    return rid


def end_experiment(status: str = "FINISHED"):
    global _logged_params
    _logged_params = {}
    try:
        mlflow.end_run(status=status)
    except Exception:
        pass
    print(f"[MLFLOW] experiment ended (status={status})")


# Alias for backward compatibility
def start_experiment(name="poker_cfr_ai"):
    return start_experiment_run(name)


# -----------------------------
# METRICS
# -----------------------------
def log_metric(name, value, step=None):
    value = _safe_value(value)
    try:
        if mlflow.active_run() is not None:
            mlflow.log_metric(name, value, step=step)
    except Exception:
        pass
    print(f"[MLFLOW] {name}: {value}")


def log_metrics_batch(metrics: dict, step: int = None):
    for k, v in metrics.items():
        v = _safe_value(v)
        if not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
            raise MlflowTrackingError(
                f"Non-finite value for metric '{k}': {v}"
            )
    try:
        if mlflow.active_run() is not None:
            mlflow.log_metrics(
                {k: _safe_value(v) for k, v in metrics.items()}, step=step
            )
    except Exception:
        pass
    for k, v in metrics.items():
        print(f"[MLFLOW] {k}: {v}")


# -----------------------------
# PARAMETERS
# -----------------------------
def log_param(name, value):
    global _logged_params
    value = _safe_value(value)
    existing = _logged_params.get(name)
    if existing is not None and str(existing) != str(value):
        raise MlflowTrackingError(
            f"Param '{name}' already logged with value '{existing}', "
            f"cannot overwrite with '{value}'"
        )
    _logged_params[name] = value
    try:
        if mlflow.active_run() is not None:
            mlflow.log_param(name, value)
    except mlflow.exceptions.MlflowException:
        pass
    except Exception:
        pass
    print(f"[MLFLOW PARAM] {name}: {value}")


# -----------------------------
# TAGS
# -----------------------------
def set_run_tags(tags: dict):
    try:
        if mlflow.active_run() is not None:
            mlflow.set_tags(tags)
    except Exception:
        pass
    for k, v in tags.items():
        print(f"[MLFLOW TAG] {k}: {v}")


# -----------------------------
# ARTIFACTS
# -----------------------------
def log_artifact(path):
    try:
        if mlflow.active_run() is not None:
            mlflow.log_artifact(path)
    except Exception:
        pass
    print(f"[MLFLOW ARTIFACT] {path}")

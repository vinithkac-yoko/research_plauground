import json
import time
from pathlib import Path
from typing import Any, Optional


class ExperimentTracker:
    """Experiment tracker with MLflow backend and JSON fallback."""

    def __init__(self, tracking_uri: str = "mlruns/", experiment_name: str = "vla",
                 tags: Optional[dict] = None, run_name: Optional[str] = None):
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.tags = tags or {}
        self.run_name = run_name or f"run_{int(time.time())}"
        self._mlflow = None
        self._run_id: Optional[str] = None
        self._local_log: list[dict] = []
        self._log_path: Optional[Path] = None

        self._init_mlflow()

    def _init_mlflow(self) -> None:
        try:
            import mlflow
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            self._run = mlflow.start_run(run_name=self.run_name, tags=self.tags)
            self._run_id = self._run.info.run_id
            self._mlflow = mlflow
        except Exception:
            # Fallback: write to JSON
            log_dir = Path(self.tracking_uri) / self.experiment_name / self.run_name
            log_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = log_dir / "metrics.jsonl"

    def log_params(self, params: dict) -> None:
        if self._mlflow:
            self._mlflow.log_params(params)
        elif self._log_path:
            with open(self._log_path.parent / "params.json", "w") as f:
                json.dump(params, f, indent=2)

    def log_metrics(self, metrics: dict, step: Optional[int] = None) -> None:
        scalar_metrics = {k: v for k, v in metrics.items()
                         if isinstance(v, (int, float))}
        if self._mlflow:
            self._mlflow.log_metrics(scalar_metrics, step=step)
        elif self._log_path:
            record = {"step": step, **scalar_metrics}
            self._local_log.append(record)
            with open(self._log_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def log_artifact(self, local_path: str) -> None:
        if self._mlflow:
            self._mlflow.log_artifact(local_path)

    def log_config(self, cfg) -> None:
        from omegaconf import OmegaConf
        flat = OmegaConf.to_container(cfg, resolve=True)
        self.log_params(_flatten_dict(flat))

    def end(self) -> None:
        if self._mlflow and self._run:
            self._mlflow.end_run()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.end()

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    @staticmethod
    def list_runs(tracking_uri: str = "mlruns/",
                  experiment_name: str = "vla") -> list[dict]:
        try:
            import mlflow
            mlflow.set_tracking_uri(tracking_uri)
            client = mlflow.tracking.MlflowClient()
            exp = client.get_experiment_by_name(experiment_name)
            if exp is None:
                return []
            runs = client.search_runs([exp.experiment_id],
                                      order_by=["start_time DESC"])
            return [
                {
                    "run_id": r.info.run_id,
                    "run_name": r.info.run_name,
                    "status": r.info.status,
                    "metrics": dict(r.data.metrics),
                    "params": dict(r.data.params),
                    "start_time": r.info.start_time,
                }
                for r in runs
            ]
        except Exception:
            return []

    @staticmethod
    def get_run_history(run_id: str, metric: str,
                        tracking_uri: str = "mlruns/") -> list[dict]:
        try:
            import mlflow
            mlflow.set_tracking_uri(tracking_uri)
            client = mlflow.tracking.MlflowClient()
            history = client.get_metric_history(run_id, metric)
            return [{"step": h.step, "value": h.value} for h in history]
        except Exception:
            return []


def _flatten_dict(d: Any, prefix: str = "") -> dict:
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten_dict(v, f"{prefix}{k}."))
    elif isinstance(d, (list, tuple)):
        out[prefix.rstrip(".")] = str(d)
    else:
        out[prefix.rstrip(".")] = d
    return out

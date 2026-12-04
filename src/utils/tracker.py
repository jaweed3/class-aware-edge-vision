from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import mlflow


class ExperimentTracker:
    """Unified MLflow + timestamped Markdown tracker with epoch-level curve logging."""

    def __init__(
        self,
        experiment_name: str,
        tracking_uri: str = "sqlite:///mlflow.db",
        reports_dir: str | Path = "reports",
    ) -> None:
        self.experiment_name = experiment_name
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    @contextmanager
    def start_run(
        self,
        run_name: str,
        params: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
    ) -> Iterator[mlflow.ActiveRun]:
        ts_name = f"{run_name}_{self.run_ts}"
        with mlflow.start_run(run_name=ts_name) as run:
            if params:
                mlflow.log_params({k: str(v) for k, v in params.items()})
            if tags:
                mlflow.set_tags(tags)
            mlflow.set_tag("run_timestamp", self.run_ts)
            yield run

    def log_step_metrics(self, metrics: dict[str, float], step: int) -> None:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_final_metrics(
        self,
        metrics: dict[str, float],
        artifacts: list[str | Path] | None = None,
    ) -> None:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        if artifacts:
            for art in artifacts:
                p = Path(art)
                if p.exists():
                    mlflow.log_artifact(str(p))

    def log_run(
        self,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
        artifacts: list[str | Path] | None = None,
        tags: dict[str, str] | None = None,
    ) -> str:
        with self.start_run(run_name, params=params, tags=tags) as run:
            self.log_final_metrics(metrics, artifacts=artifacts)
            return run.info.run_id

    def write_markdown_report(
        self,
        filename_prefix: str,
        title: str,
        headers: list[str],
        rows: list[list[Any]],
        notes: list[str] | None = None,
    ) -> Path:
        out_path = self.reports_dir / f"{filename_prefix}_{self.run_ts}.md"
        lines = [
            f"# {title}",
            "",
            f"- **Timestamp:** `{self.run_ts}`",
            f"- **Experiment:** `{self.experiment_name}`",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in rows:
            lines.append("| " + " | ".join(str(x) for x in row) + " |")
        if notes:
            lines.extend(["", "## Notes", *[f"- {n}" for n in notes]])
        out_path.write_text("\n".join(lines) + "\n")

        index_path = self.reports_dir / "EXPERIMENT_LOG.md"
        if not index_path.exists():
            index_path.write_text("# Experiment Run Log\n\n| Timestamp | Experiment | Report |\n| --- | --- | --- |\n")
        with index_path.open("a") as f:
            f.write(f"| `{self.run_ts}` | `{self.experiment_name}` | [{out_path.name}]({out_path.name}) |\n")

        return out_path

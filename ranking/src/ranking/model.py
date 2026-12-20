from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
from typing import Any, Callable


def _git_short_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "nogit"
    except Exception:
        return "nogit"


def save_versioned_model(
    save_fn: Callable[[Path], Any],
    outputs_dir: Path,
    metric_value: float,
    feature_names: list[str],
    model_type: str,
    artifact_name: str,
    extra_meta: dict[str, Any] | None = None,
    tag: str | None = None,
    update_latest: bool = True,
) -> Path:
    repo_dir = outputs_dir.parent
    sha = _git_short_sha(repo_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = tag or model_type
    version_name = f"{prefix}_ndcg{metric_value:.5f}_{ts}_{sha}"

    models_dir = outputs_dir / "models" / version_name
    models_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = models_dir / artifact_name
    save_fn(artifact_path)

    manifest = {
        "version": version_name,
        "model_type": model_type,
        "artifact_name": artifact_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_sha": sha,
        "ndcg_at_10": metric_value,
        "n_features": len(feature_names),
        "features": feature_names,
        **(extra_meta or {}),
    }
    (models_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if update_latest:
        (outputs_dir / "models" / "LATEST.txt").write_text(
            str(artifact_path), encoding="utf-8"
        )
    (outputs_dir / "models" / f"LATEST_{model_type}.txt").write_text(
        str(artifact_path), encoding="utf-8"
    )
    return artifact_path


def save_versioned_lgb_model(
    booster: Any,
    outputs_dir: Path,
    metric_value: float,
    feature_names: list[str],
    extra_meta: dict[str, Any] | None = None,
    tag: str = "lgbm_ranker",
    update_latest: bool = True,
) -> Path:
    return save_versioned_model(
        save_fn=lambda path: booster.save_model(str(path)),
        outputs_dir=outputs_dir,
        metric_value=metric_value,
        feature_names=feature_names,
        model_type="lgbm",
        artifact_name="model.txt",
        extra_meta=extra_meta,
        tag=tag,
        update_latest=update_latest,
    )
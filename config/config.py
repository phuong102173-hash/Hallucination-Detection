"""Configuration loader and runtime settings for the Hallucination Detection System."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv_file(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _str_to_bool(val: str, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AppConfig:
    """Central configuration object shared across all modules and the UI."""

    project_root: Path = PROJECT_ROOT
    settings: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        config_path: Optional[Path] = None,
        env_path: Optional[Path] = None,
    ) -> "AppConfig":
        """Load configuration from YAML settings and .env / environment variables."""
        _load_dotenv_file(env_path or (PROJECT_ROOT / ".env"))
        cfg_file = config_path or (PROJECT_ROOT / "config" / "settings.yaml")
        data: Dict[str, Any] = {}
        if cfg_file.exists():
            with cfg_file.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}

        instance = cls(project_root=PROJECT_ROOT, settings=data)
        instance._apply_env_overrides()
        instance.ensure_directories()
        hf_home = os.getenv("HF_HOME")
        if hf_home:
            hf_path = Path(hf_home).expanduser()
            if not hf_path.is_absolute():
                hf_path = instance.resolve_path(hf_path)
            os.environ["HF_HOME"] = str(hf_path)
        else:
            os.environ["HF_HOME"] = str(instance.cache_dir)
        return instance

    def _apply_env_overrides(self) -> None:
        app_cfg = self.settings.setdefault("app", {})
        paths_cfg = self.settings.setdefault("paths", {})
        models_cfg = self.settings.setdefault("models", {})
        det_cfg = self.settings.setdefault("detection", {})

        if os.getenv("APP_DEVICE"):
            app_cfg["device"] = os.getenv("APP_DEVICE", "auto")
        if os.getenv("DB_PATH"):
            paths_cfg["db_path"] = os.getenv("DB_PATH")
        if os.getenv("DATA_DIR"):
            paths_cfg["data_dir"] = os.getenv("DATA_DIR")
        if os.getenv("MODELS_DIR"):
            paths_cfg["models_dir"] = os.getenv("MODELS_DIR")
        if os.getenv("RESULTS_DIR"):
            paths_cfg["results_dir"] = os.getenv("RESULTS_DIR")
        if os.getenv("HF_LOCAL_FILES_ONLY") is not None:
            models_cfg["local_files_only"] = _str_to_bool(
                os.getenv("HF_LOCAL_FILES_ONLY", "true"), default=True
            )
        if os.getenv("QWEN_MODEL_ID"):
            models_cfg.setdefault("qwen_judge", {})["model_id"] = os.getenv("QWEN_MODEL_ID")
        if os.getenv("QWEN_LORA_PATH"):
            models_cfg.setdefault("qwen_judge", {})["lora_adapter_path"] = os.getenv("QWEN_LORA_PATH")
        if os.getenv("HHEM_MODEL_ID"):
            models_cfg.setdefault("hhem", {})["model_id"] = os.getenv("HHEM_MODEL_ID")
        if os.getenv("NLI_MODEL_ID"):
            models_cfg.setdefault("nli", {})["model_id"] = os.getenv("NLI_MODEL_ID")
        if os.getenv("EMBEDDING_MODEL_ID"):
            models_cfg.setdefault("embedding", {})["model_id"] = os.getenv("EMBEDDING_MODEL_ID")
        if os.getenv("LLM_PROVIDER"):
            det_cfg.setdefault("llm_judge", {})["provider"] = os.getenv("LLM_PROVIDER")
        if os.getenv("LLM_API_BASE"):
            det_cfg.setdefault("llm_judge", {})["api_base"] = os.getenv("LLM_API_BASE")
        if os.getenv("LLM_API_MODEL"):
            det_cfg.setdefault("llm_judge", {})["api_model"] = os.getenv("LLM_API_MODEL")
        if os.getenv("LLM_TIMEOUT_SECONDS"):
            det_cfg.setdefault("llm_judge", {})["timeout_seconds"] = int(
                os.getenv("LLM_TIMEOUT_SECONDS", "60")
            )
        if os.getenv("LLM_JUDGE_PROMPT_PATH") is not None:
            det_cfg.setdefault("llm_judge", {})["system_prompt_path"] = os.getenv(
                "LLM_JUDGE_PROMPT_PATH", ""
            )
        if os.getenv("HALLUCINATION_THRESHOLD"):
            det_cfg["hallucination_threshold"] = float(
                os.getenv("HALLUCINATION_THRESHOLD", "0.5")
            )
        if os.getenv("SELFCHECK_NUM_SAMPLES"):
            det_cfg.setdefault("selfcheckgpt", {})["num_samples"] = int(
                os.getenv("SELFCHECK_NUM_SAMPLES", "5")
            )
        if os.getenv("FACTSCORE_TOP_K_EVIDENCE"):
            det_cfg.setdefault("factscore", {})["top_k_evidence"] = int(
                os.getenv("FACTSCORE_TOP_K_EVIDENCE", "3")
            )

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        p = Path(relative_or_abs)
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def data_dir(self) -> Path:
        return self.resolve_path(self.settings.get("paths", {}).get("data_dir", "data"))

    @property
    def raw_data_dir(self) -> Path:
        return self.resolve_path(self.settings.get("paths", {}).get("raw_data_dir", "data/raw"))

    @property
    def processed_data_dir(self) -> Path:
        return self.resolve_path(
            self.settings.get("paths", {}).get("processed_data_dir", "data/processed")
        )

    @property
    def models_dir(self) -> Path:
        return self.resolve_path(self.settings.get("paths", {}).get("models_dir", "models"))

    @property
    def cache_dir(self) -> Path:
        return self.resolve_path(self.settings.get("paths", {}).get("cache_dir", "models/cache"))

    @property
    def checkpoints_dir(self) -> Path:
        return self.resolve_path(
            self.settings.get("paths", {}).get("checkpoints_dir", "models/checkpoints")
        )

    @property
    def results_dir(self) -> Path:
        return self.resolve_path(self.settings.get("paths", {}).get("results_dir", "results"))

    @property
    def logs_dir(self) -> Path:
        return self.resolve_path(self.settings.get("paths", {}).get("logs_dir", "logs"))

    @property
    def db_path(self) -> Path:
        return self.resolve_path(
            self.settings.get("paths", {}).get("db_path", "results/hallucination_detection.db")
        )

    @property
    def device_preference(self) -> str:
        return str(self.settings.get("app", {}).get("device", "auto"))

    def ensure_directories(self) -> None:
        for directory in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.cache_dir,
            self.checkpoints_dir,
            self.results_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Retrieve nested config values using dot-separated keys."""
        node: Any = self.settings
        for part in dotted_key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node

    def set(self, dotted_key: str, value: Any) -> None:
        """Update nested config values in memory using dot-separated keys."""
        parts = dotted_key.split(".")
        node = self.settings
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

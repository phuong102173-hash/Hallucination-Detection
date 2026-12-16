"""Centralized model registry, loading, unloading, and CPU/GPU lifecycle management."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from config.config import AppConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _package_available(pkg_name: str) -> bool:
    return importlib.util.find_spec(pkg_name) is not None


@dataclass
class ModelRecord:
    """Runtime state and metadata for a managed model."""

    key: str
    display_name: str
    model_id: str
    local_path: Path
    model_type: str  # llm | hhem | nli | embedding
    lora_adapter_path: str = ""
    status: str = "not_loaded"  # not_loaded | loading | loaded | error | unavailable
    device: str = "cpu"
    last_error: Optional[str] = None
    loaded_at: Optional[str] = None
    instance: Any = field(default=None, repr=False)
    tokenizer: Any = field(default=None, repr=False)

    def has_local_files(self) -> bool:
        if not self.local_path.is_dir():
            return False

        # Ignore partial download metadata: require model configuration and actual weights.
        config_files = ("config.json", "modules.json", "sentence_bert_config.json")
        has_config = any((self.local_path / filename).is_file() for filename in config_files)
        if not has_config:
            return False

        weight_patterns = (
            "*.safetensors",
            "pytorch_model*.bin",
            "model*.bin",
            "*.pt",
            "*.onnx",
        )
        return any(
            next(self.local_path.rglob(pattern), None) is not None
            for pattern in weight_patterns
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "model_id": self.model_id,
            "local_path": str(self.local_path),
            "lora_adapter_path": self.lora_adapter_path,
            "model_type": self.model_type,
            "status": self.status,
            "device": self.device,
            "has_local_files": self.has_local_files(),
            "last_error": self.last_error,
            "loaded_at": self.loaded_at,
        }


class ModelManager:
    """Manages Hugging Face, SentenceTransformer, and LoRA models across CPU and GPU."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig.load()
        self._records: Dict[str, ModelRecord] = {}
        self._init_registry()

    def resolve_device(self, requested: Optional[str] = None) -> str:
        pref = (requested or self.config.device_preference or "auto").strip().lower()
        if pref == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if pref == "cpu":
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def set_device_preference(self, device: str) -> str:
        normalized = device.strip().lower()
        if normalized not in {"auto", "cpu", "cuda"}:
            raise ValueError("Device phải là 'auto', 'cpu' hoặc 'cuda'.")
        self.config.set("app.device", normalized)
        return self.resolve_device(normalized)

    def _init_registry(self) -> None:
        models_cfg = self.config.settings.get("models", {})
        specs = [
            (
                "qwen_judge",
                "Qwen2.5-7B-Instruct (LLM-as-a-Judge)",
                "llm",
                models_cfg.get("qwen_judge", {}),
                "Qwen/Qwen2.5-7B-Instruct",
                "models/cache/Qwen2.5-7B-Instruct",
            ),
            (
                "hhem",
                "HHEM-2.1 (Hallucination Evaluation Model)",
                "hhem",
                models_cfg.get("hhem", {}),
                "vectara/hallucination_evaluation_model",
                "models/cache/hhem-2.1",
            ),
            (
                "nli",
                "DeBERTa-v3 NLI (Entailment / Contradiction)",
                "nli",
                models_cfg.get("nli", {}),
                "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                "models/cache/deberta-v3-nli",
            ),
            (
                "embedding",
                "SentenceTransformer (Evidence Embedding)",
                "embedding",
                models_cfg.get("embedding", {}),
                "sentence-transformers/all-MiniLM-L6-v2",
                "models/cache/all-MiniLM-L6-v2",
            ),
            (
                "qwen_vl",
                "Qwen2.5-VL-7B-Instruct (Vision-Language Model)",
                "vlm",
                models_cfg.get("qwen_vl", {}),
                "Qwen/Qwen2.5-VL-7B-Instruct",
                "models/cache/Qwen2.5-VL-7B-Instruct",
            ),
        ]

        resolved_device = self.resolve_device()
        for key, display_name, model_type, section, default_id, default_local in specs:
            model_id = str(section.get("model_id") or default_id)
            local_path = self.config.resolve_path(section.get("local_path") or default_local)
            lora_path = str(section.get("lora_adapter_path") or "")
            self._records[key] = ModelRecord(
                key=key,
                display_name=display_name,
                model_id=model_id,
                local_path=local_path,
                model_type=model_type,
                lora_adapter_path=lora_path,
                device=resolved_device,
            )

    def get_record(self, key: str) -> ModelRecord:
        if key not in self._records:
            raise KeyError(f"Không tìm thấy model key: {key}")
        return self._records[key]

    def list_models(self) -> List[Dict[str, Any]]:
        return [rec.to_dict() for rec in self._records.values()]

    def is_loaded(self, key: str) -> bool:
        rec = self._records.get(key)
        return bool(rec and rec.status == "loaded" and rec.instance is not None)

    def update_model_config(
        self,
        key: str,
        model_id: Optional[str] = None,
        local_path: Optional[str] = None,
        lora_adapter_path: Optional[str] = None,
    ) -> ModelRecord:
        rec = self.get_record(key)
        if model_id is not None and model_id.strip():
            rec.model_id = model_id.strip()
        if local_path is not None and local_path.strip():
            rec.local_path = self.config.resolve_path(local_path.strip())
        if lora_adapter_path is not None:
            rec.lora_adapter_path = lora_adapter_path.strip()
        return rec

    def register_external_model(
        self,
        key: str,
        instance: Any,
        tokenizer: Any = None,
        device: str = "cpu",
    ) -> ModelRecord:
        """Allow injecting an already-loaded model (e.g., from Kaggle notebooks or unit tests)."""
        rec = self.get_record(key)
        rec.instance = instance
        rec.tokenizer = tokenizer
        rec.device = device
        rec.status = "loaded"
        rec.last_error = None
        rec.loaded_at = datetime.now(timezone.utc).isoformat()
        return rec

    def unload_model(self, key: str) -> None:
        rec = self.get_record(key)
        rec.instance = None
        rec.tokenizer = None
        rec.status = "not_loaded"
        rec.loaded_at = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _validate_load_dependencies(self, rec: ModelRecord, device: str) -> None:
        """Fail fast before downloading large model files when runtime dependencies are missing."""
        if rec.model_type == "embedding" and not _package_available("sentence_transformers"):
            raise ImportError("Thư viện 'sentence-transformers' chưa được cài đặt.")
        if rec.model_type == "hhem" and not (
            _package_available("sentence_transformers") or _package_available("transformers")
        ):
            raise ImportError("HHEM cần sentence-transformers hoặc transformers.")
        if rec.model_type in {"nli", "llm", "vlm"} and not _package_available("transformers"):
            raise ImportError("Thư viện 'transformers' chưa được cài đặt.")
        if rec.model_type == "llm" and rec.lora_adapter_path and not _package_available("peft"):
            raise ImportError("Đang cấu hình LoRA adapter nhưng chưa cài thư viện 'peft'.")

        if device == "cuda" and rec.model_type == "llm":
            if bool(self.config.get("models.qwen_judge.load_in_4bit", False)) and not _package_available("bitsandbytes"):
                raise ImportError("Đã bật Qwen 4-bit nhưng chưa cài bitsandbytes.")
        if device == "cuda" and rec.model_type == "vlm":
            if bool(self.config.get("models.qwen_vl.load_in_4bit", False)) and not _package_available("bitsandbytes"):
                raise ImportError("Đã bật Qwen-VL 4-bit nhưng chưa cài bitsandbytes.")

    def _resolve_model_source(self, rec: ModelRecord, local_files_only: bool) -> str:
        """Use a local snapshot or download the pre-trained model into its configured folder."""
        if rec.has_local_files():
            return str(rec.local_path)

        if local_files_only:
            # Transformers may still resolve this identifier from its shared HF cache.
            return rec.model_id

        if not _package_available("huggingface_hub"):
            raise ImportError(
                "Chưa cài huggingface-hub. Hãy chạy: pip install -r requirements.txt"
            )

        from huggingface_hub import snapshot_download

        rec.local_path.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading pre-trained model %s into %s", rec.model_id, rec.local_path)
        downloaded_path = snapshot_download(
            repo_id=rec.model_id,
            local_dir=str(rec.local_path),
            local_files_only=False,
        )
        return str(downloaded_path or rec.local_path)

    def load_model(self, key: str, local_files_only: Optional[bool] = None) -> ModelRecord:
        """Load a model from local_path or Hugging Face Hub into memory."""
        rec = self.get_record(key)
        rec.status = "loading"
        rec.last_error = None
        device = self.resolve_device()
        rec.device = device

        use_local_only = (
            bool(self.config.get("models.local_files_only", True))
            if local_files_only is None
            else local_files_only
        )
        try:
            self._validate_load_dependencies(rec, device)
            source = self._resolve_model_source(rec, use_local_only)
            if rec.model_type == "embedding":
                if not _package_available("sentence_transformers"):
                    raise ImportError("Thư viện 'sentence-transformers' chưa được cài đặt.")
                from sentence_transformers import SentenceTransformer

                rec.instance = SentenceTransformer(
                    source,
                    device=device,
                    local_files_only=use_local_only,
                )
            elif rec.model_type == "hhem":
                if _package_available("sentence_transformers"):
                    try:
                        from sentence_transformers import CrossEncoder

                        rec.instance = CrossEncoder(
                            source,
                            device=device,
                            trust_remote_code=True,
                            local_files_only=use_local_only,
                        )
                        rec.tokenizer = None
                    except Exception:
                        rec.instance = None

                if rec.instance is None:
                    if not _package_available("transformers"):
                        raise ImportError("Thư viện 'transformers' chưa được cài đặt.")
                    from transformers import AutoModelForSequenceClassification, AutoTokenizer

                    rec.tokenizer = AutoTokenizer.from_pretrained(
                        source,
                        local_files_only=use_local_only,
                        trust_remote_code=True,
                    )
                    rec.instance = AutoModelForSequenceClassification.from_pretrained(
                        source,
                        local_files_only=use_local_only,
                        trust_remote_code=True,
                    ).to(device)
                    rec.instance.eval()
            elif rec.model_type == "nli":
                if not _package_available("transformers"):
                    raise ImportError("Thư viện 'transformers' chưa được cài đặt.")
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                rec.tokenizer = AutoTokenizer.from_pretrained(
                    source,
                    local_files_only=use_local_only,
                )
                rec.instance = AutoModelForSequenceClassification.from_pretrained(
                    source,
                    local_files_only=use_local_only,
                ).to(device)
                rec.instance.eval()
            elif rec.model_type == "llm":
                if not _package_available("transformers"):
                    raise ImportError("Thư viện 'transformers' chưa được cài đặt.")
                from transformers import AutoModelForCausalLM, AutoTokenizer

                dtype = torch.float16 if device == "cuda" else torch.float32
                rec.tokenizer = AutoTokenizer.from_pretrained(
                    source,
                    local_files_only=use_local_only,
                    trust_remote_code=True,
                )
                model_kwargs: Dict[str, Any] = {
                    "local_files_only": use_local_only,
                    "torch_dtype": dtype,
                    "trust_remote_code": True,
                }
                load_4bit = bool(self.config.get("models.qwen_judge.load_in_4bit", False))
                if device == "cuda":
                    model_kwargs["device_map"] = "auto"
                    if load_4bit:
                        if not _package_available("bitsandbytes"):
                            raise ImportError(
                                "Đã bật Qwen 4-bit nhưng chưa cài bitsandbytes. "
                                "Trên Kaggle hãy cài requirements-kaggle.txt trước khi tải model."
                            )
                        from transformers import BitsAndBytesConfig

                        model_kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.float16,
                        )

                model = AutoModelForCausalLM.from_pretrained(source, **model_kwargs)
                if rec.lora_adapter_path:
                    adapter_path = self.config.resolve_path(rec.lora_adapter_path)
                    if not adapter_path.exists():
                        raise FileNotFoundError(
                            f"Không tìm thấy LoRA adapter tại: {adapter_path}"
                        )
                    if not _package_available("peft"):
                        raise ImportError("Thư viện 'peft' chưa được cài đặt để tải LoRA adapter.")
                    from peft import PeftModel

                    model = PeftModel.from_pretrained(model, str(adapter_path))
                if device != "cuda":
                    model = model.to(device)
                model.eval()
                rec.instance = model
            elif rec.model_type == "vlm":
                if not _package_available("transformers"):
                    raise ImportError("Thư viện 'transformers' chưa được cài đặt.")
                from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

                rec.tokenizer = AutoProcessor.from_pretrained(
                    source,
                    local_files_only=use_local_only,
                    trust_remote_code=True,
                )
                vlm_kwargs: Dict[str, Any] = {
                    "local_files_only": use_local_only,
                    "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
                    "trust_remote_code": True,
                }
                if device == "cuda":
                    vlm_kwargs["device_map"] = "auto"
                    load_vlm_4bit = bool(self.config.get("models.qwen_vl.load_in_4bit", True))
                    if load_vlm_4bit:
                        if not _package_available("bitsandbytes"):
                            raise ImportError(
                                "Đã bật Qwen2.5-VL 4-bit nhưng chưa cài bitsandbytes. "
                                "Hãy cài requirements-kaggle.txt trên Kaggle."
                            )
                        from transformers import BitsAndBytesConfig

                        vlm_kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.float16,
                        )
                rec.instance = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    source, **vlm_kwargs
                )
                rec.instance.eval()
            else:
                raise ValueError(f"Model type không hợp lệ: {rec.model_type}")

            rec.status = "loaded"
            rec.loaded_at = datetime.now(timezone.utc).isoformat()
            logger.info("Loaded model %s (%s) on %s", key, source, device)
        except Exception as exc:
            rec.instance = None
            rec.tokenizer = None
            rec.status = "error"
            rec.last_error = str(exc)
            logger.warning("Failed to load model %s: %s", key, exc)

        return rec

    def system_capabilities(self) -> Dict[str, Any]:
        """Return environment capabilities for UI inspection."""
        return {
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
            "transformers_installed": _package_available("transformers"),
            "sentence_transformers_installed": _package_available("sentence_transformers"),
            "peft_installed": _package_available("peft"),
            "active_device": self.resolve_device(),
        }

"""LLM provider adapters for LLM-as-a-Judge and SelfCheckGPT sample generation."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import requests
import torch

from config.config import AppConfig
from src.models.model_manager import ModelManager
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BaseLLMProvider(ABC):
    """Unified interface for local Hugging Face models and external LLM APIs."""

    provider_name: str = "base"

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return (is_ready, human_readable_reason)."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a completion from the configured LLM."""

    def generate_samples(
        self,
        prompt: str,
        num_samples: int = 5,
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> List[str]:
        """Generate multiple independent stochastic completions for SelfCheckGPT."""
        stochastic_temp = max(0.2, float(temperature))
        samples: List[str] = []
        for _ in range(max(1, num_samples)):
            samples.append(
                self.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=stochastic_temp,
                    max_tokens=max_tokens,
                )
            )
        return samples


class LocalHuggingFaceProvider(BaseLLMProvider):
    """Runs Qwen2.5-7B-Instruct (or other HF CausalLM) managed by ModelManager."""

    provider_name = "local_hf"

    def __init__(self, model_manager: ModelManager, model_key: str = "qwen_judge") -> None:
        self.model_manager = model_manager
        self.model_key = model_key

    def is_available(self) -> tuple[bool, str]:
        if self.model_manager.is_loaded(self.model_key):
            rec = self.model_manager.get_record(self.model_key)
            return True, f"Model '{rec.model_id}' đã tải trên {rec.device}."
        rec = self.model_manager.get_record(self.model_key)
        detail = rec.last_error or "Model chưa được tải vào bộ nhớ."
        return False, f"Model '{rec.model_id}' chưa sẵn sàng ({detail})"

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        ready, reason = self.is_available()
        if not ready:
            raise RuntimeError(reason)

        rec = self.model_manager.get_record(self.model_key)
        model = rec.instance
        tokenizer = rec.tokenizer

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if hasattr(tokenizer, "apply_chat_template"):
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            rendered = f"{system_prompt}\n\n{prompt}".strip()

        inputs = tokenizer([rendered], return_tensors="pt")
        target_device = next(model.parameters()).device if hasattr(model, "parameters") else rec.device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        do_sample = temperature > 0.0
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][prompt_len:]
        return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


class OpenAICompatibleProvider(BaseLLMProvider):
    """Calls any OpenAI-compatible chat/completions endpoint (vLLM, Ollama, LM Studio, API)."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        api_base: str,
        model_name: str,
        api_key: str = "",
        timeout_seconds: int = 60,
    ) -> None:
        self.api_base = (api_base or "").rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> tuple[bool, str]:
        if not self.api_base:
            return False, "Thiếu LLM_API_BASE cho provider OpenAI-compatible."
        if not self.model_name:
            return False, "Thiếu LLM_API_MODEL cho provider OpenAI-compatible."
        return True, f"Endpoint {self.api_base} ({self.model_name}) đã cấu hình."

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        ready, reason = self.is_available()
        if not ready:
            raise RuntimeError(reason)

        url = f"{self.api_base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM endpoint trả về danh sách choices rỗng.")
        return str(choices[0].get("message", {}).get("content", "")).strip()


class UnconfiguredLLMProvider(BaseLLMProvider):
    """Explicit placeholder returned when no LLM provider is configured."""

    provider_name = "none"

    def is_available(self) -> tuple[bool, str]:
        return (
            False,
            "Chưa cấu hình LLM provider (hãy tải Qwen2.5-7B-Instruct hoặc cấu hình OpenAI-compatible API).",
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        _, reason = self.is_available()
        raise RuntimeError(reason)


def create_llm_provider(
    config: AppConfig,
    model_manager: ModelManager,
    override_provider: Optional[str] = None,
) -> BaseLLMProvider:
    """Instantiate the configured LLM provider."""
    judge_cfg = config.settings.get("detection", {}).get("llm_judge", {})
    provider = (override_provider or judge_cfg.get("provider") or "none").strip().lower()

    if provider == "local_hf":
        return LocalHuggingFaceProvider(model_manager=model_manager, model_key="qwen_judge")
    if provider == "openai_compatible":
        return OpenAICompatibleProvider(
            api_base=str(judge_cfg.get("api_base") or ""),
            model_name=str(judge_cfg.get("api_model") or "Qwen/Qwen2.5-7B-Instruct"),
            api_key=os.getenv("LLM_API_KEY", ""),
            timeout_seconds=int(judge_cfg.get("timeout_seconds") or 60),
        )
    if model_manager.is_loaded("qwen_judge"):
        return LocalHuggingFaceProvider(model_manager=model_manager, model_key="qwen_judge")
    return UnconfiguredLLMProvider()

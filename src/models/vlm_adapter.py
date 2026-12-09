"""Vision-Language Model (VLM) adapter for HallusionBench image branch."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch

from config.config import AppConfig
from src.models.model_manager import ModelManager
from src.schemas import ReadinessStatus


class QwenVLAdapter:
    """Adapter for Qwen2.5-VL-7B-Instruct (or compatible VLM) handling real image + question inputs.

    Strictly never falls back to text-only Qwen2.5-7B-Instruct for image samples.
    """

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.config = config or AppConfig.load()
        self.model_manager = model_manager or ModelManager(self.config)
        self.model_key = "qwen_vl"

    def check_readiness(self) -> ReadinessStatus:
        rec = self.model_manager.get_record(self.model_key)
        if self.model_manager.is_loaded(self.model_key):
            return ReadinessStatus(
                method_name="vlm_image_generator",
                is_ready=True,
                reason=f"VLM ({rec.model_id}) đã sẵn sàng trên {rec.device}.",
                model_id=rec.model_id,
                device=rec.device,
            )
        reason = rec.last_error or (
            f"Mô hình VLM ({rec.model_id}) chưa được tải. "
            "Nhánh image của HallusionBench cần VLM thật (không dùng text-only LLM)."
        )
        return ReadinessStatus(
            method_name="vlm_image_generator",
            is_ready=False,
            reason=reason,
            model_id=rec.model_id,
            device=rec.device,
            details={"status": rec.status},
        )

    def generate_from_image(
        self,
        image_path: str | Path,
        question: str,
        max_new_tokens: int = 256,
    ) -> str:
        """Pass an actual image file and question to the loaded VLM."""
        readiness = self.check_readiness()
        if not readiness.is_ready:
            raise RuntimeError(readiness.reason)

        resolved_path = self.config.resolve_path(image_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp hình ảnh: {resolved_path}")

        from PIL import Image

        image = Image.open(resolved_path).convert("RGB")
        rec = self.model_manager.get_record(self.model_key)
        model = rec.instance
        processor = rec.tokenizer

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[prompt_text], images=[image], padding=True, return_tensors="pt")
        target_device = next(model.parameters()).device if hasattr(model, "parameters") else rec.device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

        prompt_len = inputs["input_ids"].shape[1]
        trimmed = generated_ids[0][prompt_len:]
        return processor.decode(trimmed, skip_special_tokens=True).strip()

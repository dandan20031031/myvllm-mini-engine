from __future__ import annotations

from dataclasses import dataclass

import torch

from .outputs import IncrementalGenerationResult  # Compatibility export.


@dataclass
class Qwen3ModelRunner:
    """Transformers reference for native generation validation."""

    model_name_or_path: str
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    enable_thinking: bool = False

    def __post_init__(self):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Qwen3 loading requires: pip install '.[model]'") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()

    def _prompt_tensor(self, prompt: str) -> torch.Tensor:
        """Build the same generation prompt used by the chat API."""
        encoded = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
            return_tensors="pt",
        )
        return encoded.to(self.model.device)

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 128, **kwargs) -> str:
        """Reference generation path used to validate engine outputs."""
        encoded = self._prompt_tensor(prompt)
        output = self.model.generate(encoded, max_new_tokens=max_new_tokens, **kwargs)
        generated = output[0, encoded.shape[-1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True)

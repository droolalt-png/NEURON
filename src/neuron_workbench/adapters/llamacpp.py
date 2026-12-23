from __future__ import annotations

from pydantic import BaseModel

from .base import AdapterUnavailable, HealthResult, HealthStatus, ModelAdapter
from .base import GenerationUsage


class LlamaCppAdapter(ModelAdapter):
    def __init__(self, *args, lora_id: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if lora_id is not None and (type(lora_id) is not int or lora_id < 0):
            raise ValueError("lora_id must be a non-negative integer")
        # llama-server is started with --lora-init-without-apply, so every adapter is off
        # unless a request names it; requests without lora_id get the base model.
        self.lora_id = lora_id

    def health(self) -> HealthResult:
        try:
            status, body = self._request("GET", "/health")
        except AdapterUnavailable as error:
            return HealthResult(HealthStatus.NOT_RUNNING, str(error))
        if status == 200 and isinstance(body, dict) and body.get("status") == "ok":
            return HealthResult(HealthStatus.READY, "llama.cpp model loaded")
        if status == 503:
            return HealthResult(HealthStatus.NOT_RUNNING, "llama.cpp model is loading")
        return HealthResult(HealthStatus.ERROR, f"llama.cpp health returned HTTP {status}")

    def generate(self, system: str, user: str, response_model: type[BaseModel]) -> BaseModel:
        self.last_usage = GenerationUsage()
        self.last_completion = None
        health = self.health()
        if health.status is not HealthStatus.READY:
            raise AdapterUnavailable(health.detail)
        # llama.cpp's own usage.total_tokens is kept with basis "reported" when present.
        extra = {"lora": [{"id": self.lora_id, "scale": 1.0}]} if self.lora_id is not None else None
        return self._openai_chat(system, user, response_model, "llama.cpp", extra)

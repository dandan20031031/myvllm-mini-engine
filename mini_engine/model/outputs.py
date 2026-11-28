"""Native generation results, also re-exported by the reference adapter."""

from dataclasses import dataclass


@dataclass
class IncrementalGenerationResult:
    text: str
    token_ids: list[int]
    finish_reason: str
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float

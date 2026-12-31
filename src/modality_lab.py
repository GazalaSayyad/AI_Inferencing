"""Small VLM and speech workload simulators.

They model prefill and turn budgets locally. Real model calls require optional packages
and network access.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VLMRequest:
    image_tiles: int
    visual_tokens_per_tile: int = 256

    def visual_tokens(self) -> int:
        return self.image_tiles * self.visual_tokens_per_tile


@dataclass(frozen=True)
class VoiceTurn:
    vad_ms: float
    asr_ms: float
    llm_ttft_ms: float
    llm_generation_ms: float
    tts_first_chunk_ms: float

    def total_ms(self) -> float:
        return self.vad_ms + self.asr_ms + self.llm_ttft_ms + self.llm_generation_ms + self.tts_first_chunk_ms

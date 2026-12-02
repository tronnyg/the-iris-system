"""Phonon 31M (Gradium): tiny, CPU-only (no torch, no GPU memory), ~4x real time here.

Cues: silence for pauses and a per-tone speed through Phonon's `duration_delta` condition.
It has no emotion control; it is the fast, VRAM-free voice.
"""

from __future__ import annotations

import re

import numpy as np

from ...textproc import cues


def _delta(speed: float) -> int:
    """Speed factor -> `duration_delta` (+ = longer). Beyond +-1 the model drifts, so clamp."""
    return int(max(-1, min(1, round((1.0 / max(speed, 0.1) - 1.0) * 4))))


class Engine:
    name = "phonon"
    sr = 24000

    def __init__(self) -> None:
        self.tts = None
        self.delta = 0

    def load(self, options: dict) -> dict:
        import ptts
        kw = {"lang": options.get("lang", "en")}
        if options.get("voice"):
            kw["voice"] = options["voice"]
        if options.get("temperature") is not None:
            kw["temperature"] = float(options["temperature"])
        self.tts = ptts.TTS(device="cpu", **kw)         # this build is CPU-only; keeps the GPU for the LLM
        self.sr = int(self.tts.sample_rate)
        return {"device": "cpu", "voices": list(self.tts.voices), "notes": "CPU only, no emotion control"}

    def synth(self, text: str, speed: float = 1.0, opts: dict | None = None) -> np.ndarray:
        opts = opts or {}
        delivery = opts.get("delivery") or {}
        tone_speed = delivery.get("speed") or {}
        out: list[np.ndarray] = []
        for seg in cues.parse(text, opts.get("tones"), opts.get("events"), delivery.get("pause_ms")):
            if seg.pause_ms:
                out.append(np.zeros(int(self.sr * seg.pause_ms / 1000), dtype=np.float32))
            if not seg.text or not re.search(r"\w", seg.text):
                continue
            sp = float(speed) * float(tone_speed.get(seg.tone, 1.0) if seg.tone else 1.0)
            d = _delta(sp)
            if d != self.delta:
                self.tts.set_conditions({"duration_delta": d})
                self.delta = d
            out.append(np.asarray(self.tts.synth(seg.text), dtype=np.float32).reshape(-1))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

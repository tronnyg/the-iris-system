"""ZONOS3-Mini (Zyphra): 100M-active-parameter voice-cloning model, 44.1 kHz, run through its C++/ggml server.

The worker starts `zonos3-server` (built under .tools/, see install_zonos3 in setup.sh) on a free local port and
talks to it over HTTP; the server dies with the worker (PR_SET_PDEATHSIG), which is how memory is given back.
`device: cpu` (default) keeps the GPU for the language model; `gpu` needs a CUDA build of the server.
Cues: silence for pauses, a per-tone speaking rate. The emotion steering bundle (steer.gguf) is not wired in.
"""

from __future__ import annotations

import json
import re
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

from ... import paths
from ...textproc import cues

BASE_RATE = 15.0        # UTF-8 bytes per second of ordinary English speech; the model's speaking-rate unit


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _die_with_parent() -> None:
    import ctypes
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)       # PR_SET_PDEATHSIG


class Engine:
    name = "zonos3"
    sr = 44100

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.url = ""
        self.voice_id = ""
        self.temperature = 0.75

    def _call(self, path: str, body: dict | None = None, timeout: float = 120):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def load(self, options: dict) -> dict:
        root = Path(options.get("home") or paths.REPO / ".tools" / "zonos3")
        ggml = root / "servers" / "ggml"
        gpu = options.get("device") == "gpu"
        build = options.get("build") or ("build-cuda" if gpu else "build")
        gguf = ggml / "gguf"
        for f in (ggml / build / "zonos3-server", gguf / "backbone-ptq.gguf", gguf / "zac-keep2.gguf"):
            if not f.exists():
                raise RuntimeError(f"zonos3 file missing: {f} (see setup.sh --tts zonos3)")
        port = _free_port()
        cmd = [str(ggml / build / "zonos3-server"), str(gguf / "backbone-ptq.gguf"),
               "--zac", str(gguf / "zac-keep2.gguf"), "--host", "127.0.0.1", "--port", str(port),
               "--gpu" if gpu else "--cpu"]
        if (gguf / "spk-encoder.gguf").exists():
            cmd += ["--spk-encoder", str(gguf / "spk-encoder.gguf")]
        if (gguf / "voices").is_dir():
            cmd += ["--tts-default-voices-dir", str(gguf / "voices")]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, preexec_fn=_die_with_parent)   # stderr = worker log
        self.url = f"http://127.0.0.1:{port}"
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError("zonos3-server exited during startup; see the worker log")
            try:
                self._call("/v2/speakers", timeout=5)
                break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("zonos3-server did not become ready")
        speakers = json.loads(self._call("/v2/speakers"))["speakers"]
        self.voices = {s["label"].lower(): s["id"] for s in speakers}
        want = str(options.get("voice") or "Savannah en American F 1").lower()
        label = want if want in self.voices else next((k for k in self.voices if " en " in k), next(iter(self.voices)))
        self.voice_id = self.voices[label]
        self.temperature = float(options.get("temperature", 0.75))
        return {"device": "gpu" if gpu else "cpu", "voice": label,
                "voices": [k for k in self.voices if " en " in k],
                "notes": "C++/ggml server; pick the voice by its label"}

    def _speak(self, text: str, rate: float, voice_id: str) -> np.ndarray:
        body = {"text": text, "language": "en_us", "stream": False, "speaker_embedding_id": voice_id,
                "temperature": self.temperature, "condition_values": {"speaking_rate": BASE_RATE * rate}}
        return np.frombuffer(self._call("/v2/generate", body), dtype="<f4").astype(np.float32)

    def synth(self, text: str, speed: float = 1.0, opts: dict | None = None) -> np.ndarray:
        opts = opts or {}
        delivery = opts.get("delivery") or {}
        tone_speed = delivery.get("speed") or {}
        voice_id = self.voices.get(str(opts.get("voice") or "").lower(), self.voice_id)
        out: list[np.ndarray] = []
        for seg in cues.parse(text, opts.get("tones"), opts.get("events"), delivery.get("pause_ms")):
            if seg.pause_ms:
                out.append(np.zeros(int(self.sr * seg.pause_ms / 1000), dtype=np.float32))
            if not seg.text or not re.search(r"\w", seg.text):
                continue
            rate = float(speed) * float(tone_speed.get(seg.tone, 1.0) if seg.tone else 1.0)
            out.append(self._speak(seg.text, rate, voice_id))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

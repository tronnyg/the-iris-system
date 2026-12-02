# ADR-0035: Phonon and ZONOS3-Mini as extra voice engines, switchable live

- **Status:** Accepted
- **Date:** 2026-12-02
- **Supersedes:** none
- **Related:** [ADR-0005](0005-one-venv-per-voice-engine.md), [ADR-0016](0016-kokoro-default-voice-and-vram-preflight.md), [architecture/04](../architecture/04-speaking.md)

## Context

Kokoro is fast and clean but reads everything at one level. Two small open models were worth trying next to it
on the GTX 1070 (8 GB, shared with the LLM and Whisper): Phonon 31M (Gradium, CPU, no torch) and ZONOS3-Mini
(Zyphra, 100M active parameters, cloning, 44.1 kHz). Zonos-v0.1 (1.6B) and ZONOS3's CUDA server (flash-attention,
bf16, H100) do not fit this card; ZONOS3's C++/ggml server does.

## Decision

Both are engines (`iris/tts/engines/phonon.py`, `zonos3.py`) behind the existing worker contract, each in its own
venv. Both run on the CPU by default (`vram.DEFAULT_MB` 0), so they cost no GPU memory. Phonon is the `ptts`
Python wheel; ZONOS3 is a CPU build of Zyphra's `zonos3-server` under `.tools/` (cmake and Rust installed in user
space by `./setup.sh --tts zonos3`) that the worker starts and kills with itself. The web UI's Voice tab gets an
engine dropdown (`voice_engine` command, `Session.use_voice`): the new engine loads while the old one keeps
speaking, then replaces it, and the choice is saved to `pod.yaml`. Kokoro stays the default.

## Consequences

* Measured here: Phonon about 3.5x real time on the CPU, ZONOS3 about 1.7x (about 0.9 s for a short sentence).
* Neither has emotion control yet; ZONOS3's steering bundle (`steer.gguf`) is not wired in.
* Not adopted: CosyVoice2-0.5B (pinned torch 2.3.1, deepspeed, TensorRT; about 3.5 GB in fp32 on Pascal, not measured).

## Alternatives considered

Replacing Kokoro (no evidence yet that either is better); ZONOS3's CUDA server (needs Hopper-class features).

## Evidence

`iris say --engine phonon|zonos3` through the real workers on the i5-12400F: Phonon 5.2 s of audio in 1.5 s (3.5x),
ZONOS3 5.5 s in 3.2 s (1.7x), load 0.5 s and 4 s. Quality was not measured; samples were left for listening.
Sources: the ZONOS3-Mini and Phonon model cards and READMEs.

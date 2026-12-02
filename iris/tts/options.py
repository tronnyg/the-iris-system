"""The settings each voice engine has (they differ a lot), and writing one back to pod.yaml `tts.<engine>`.

The web UI's Voice tab builds its controls from `describe`; a change goes through `set_option`, which edits the
one line in place (comments stay) and returns True if the file changed. The engine reloads afterwards: these
are load-time options, not per-sentence knobs."""

from __future__ import annotations

import os
import re
from pathlib import Path

from .. import paths
from ..config import _render

# key -> {label, kind: number|choice|text, min/max/step | choices}
SCHEMA: dict[str, dict[str, dict]] = {
    "kokoro": {
        "voice": {"label": "voice", "kind": "mix"},
        "lang": {"label": "accent", "kind": "choice", "choices": ["a", "b"]},
    },
    "chatterbox": {
        "variant": {"label": "variant", "kind": "choice", "choices": ["turbo", "original"]},
        "temperature": {"label": "temperature", "kind": "number", "min": 0.1, "max": 1.5, "step": 0.05},
        "exaggeration": {"label": "exaggeration (original only)", "kind": "number", "min": 0.0, "max": 2.0, "step": 0.1},
        "reference": {"label": "voice to clone", "kind": "select"},
    },
    "phonon": {
        "voice": {"label": "voice", "kind": "select"},
        "temperature": {"label": "temperature", "kind": "number", "min": 0.0, "max": 1.0, "step": 0.05},
    },
    "zonos3": {
        "device": {"label": "device", "kind": "choice", "choices": ["cpu", "gpu"]},
        "voice": {"label": "voice", "kind": "select"},
        "temperature": {"label": "temperature", "kind": "number", "min": 0.1, "max": 1.2, "step": 0.05},
    },
}


def kokoro_voices() -> list[str]:
    """Kokoro's voice names, from the downloaded model (empty if it isn't downloaded yet)."""
    root = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub/models--hexgrad--Kokoro-82M"
    return sorted({f.stem for f in root.glob("snapshots/*/voices/*.pt")})


def clone_clips(root: Path) -> list[str]:
    """Audio clips that can be cloned: whatever is in a `voices/` folder of the agent or the repo."""
    found = []
    for d in (root / "voices", paths.REPO / "voices"):
        found += sorted(str(f) for f in d.glob("*") if f.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg"))
    return found


def template_defaults(engine: str) -> dict:
    """The repo template's values for an engine (an older agent's pod.yaml may not have the section yet)."""
    import yaml
    try:
        t = yaml.safe_load((paths.REPO / "self_template/pods/voice/pod.yaml").read_text()) or {}
    except OSError:
        return {}
    return dict((t.get("tts") or {}).get(engine) or {})


def describe(settings, engine: str, voices: list[str] | None = None) -> list[dict]:
    """Controls for one engine with their current values (`voices` = names the loaded engine reported).
    Every voice-like setting comes back as a list to pick from, so nothing has to be typed."""
    cur = {**template_defaults(engine), **settings.tts_options(engine)}
    out = []
    for key, spec in SCHEMA.get(engine, {}).items():
        row = dict(spec, key=key, value=cur.get(key))
        if spec["kind"] == "mix":
            row["choices"] = kokoro_voices() or sorted({p.split(":")[0] for p in str(cur.get(key) or "").split(",") if p})
        elif spec["kind"] == "select":
            if engine == "chatterbox":
                opts = clone_clips(settings.root)
                row["empty"] = "built-in voice"
            else:
                opts = list(voices or [])
                row["empty"] = "default voice"
            match = next((o for o in opts if o.lower() == str(cur.get(key) or "").lower()), None)
            if match:
                row["value"] = match
            elif cur.get(key):
                opts.insert(0, cur[key])
            row["choices"] = opts
        out.append(row)
    return out


def coerce(engine: str, key: str, value):
    spec = SCHEMA.get(engine, {}).get(key)
    if spec is None:
        raise KeyError(f"{engine} has no setting {key!r}")
    if spec["kind"] == "number":
        v = float(value)
        if not spec["min"] <= v <= spec["max"]:
            raise ValueError(f"{key} must be between {spec['min']} and {spec['max']}")
        return v
    if spec["kind"] == "choice":
        if value not in spec["choices"]:
            raise ValueError(f"{key} must be one of {spec['choices']}")
        return value
    v = str(value).strip()
    if spec["kind"] == "mix" and not re.fullmatch(r"[\w]+(:\d+(\.\d+)?)?(,[\w]+(:\d+(\.\d+)?)?)*", v):
        raise ValueError("voice must look like name:percent,name:percent")
    return v or None


def set_option(engine: str, key: str, value, root: Path | None = None) -> bool:
    root = root or paths.self_dir()
    value = coerce(engine, key, value)
    path = root / "pods/voice/pod.yaml"
    lines = path.read_text().split("\n")
    if not any(l.startswith("tts:") for l in lines):                 # older agents: no tts section yet
        lines += ["", "tts:"]
    start = next(i for i, l in enumerate(lines) if l.startswith("tts:"))
    pat_eng = re.compile(rf"^  {re.escape(engine)}:\s*(#.*)?$")
    eng = next((i for i in range(start + 1, len(lines)) if pat_eng.match(lines[i])), None)
    if eng is None:                                                  # ...or no section for this engine: copy the template's
        lines.insert(start + 1, f"  {engine}:")
        eng = start + 1
        extra = [f"    {k}: {'null' if v is None else _render(v)}" for k, v in template_defaults(engine).items() if k != key]
        lines[eng + 1:eng + 1] = extra
    rendered = "null" if value is None else (f'"{value}"' if isinstance(value, str) else _render(value))
    # the old value is a quoted string or everything up to a trailing comment (it may hold spaces, unquoted)
    pat = re.compile(rf"^(    {re.escape(key)}:\s*)(\"[^\"]*\"|.*?)(?=\s+#|\s*$)")
    for i in range(eng + 1, len(lines)):
        if lines[i] and not lines[i].startswith("    "):
            break
        m = pat.match(lines[i])
        if m:
            if m.group(2).strip('"') == rendered.strip('"'):
                return False
            lines[i] = m.group(1) + rendered + lines[i][m.end():]
            path.write_text("\n".join(lines))
            return True
    lines.insert(eng + 1, f"    {key}: {rendered}")      # not in the file yet: add it right under the engine
    path.write_text("\n".join(lines))
    return True

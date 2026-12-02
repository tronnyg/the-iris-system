"""The settings each voice engine has (they differ a lot), and writing one back to pod.yaml `tts.<engine>`.

The web UI's Voice tab builds its controls from `describe`; a change goes through `set_option`, which edits the
one line in place (comments stay) and returns True if the file changed. The engine reloads afterwards: these
are load-time options, not per-sentence knobs."""

from __future__ import annotations

import re
from pathlib import Path

from .. import paths
from ..config import _render

# key -> {label, kind: number|choice|text, min/max/step | choices}
SCHEMA: dict[str, dict[str, dict]] = {
    "kokoro": {
        "voice": {"label": "voice mix (name:percent,...)", "kind": "text"},
        "lang": {"label": "accent", "kind": "choice", "choices": ["a", "b"]},
    },
    "chatterbox": {
        "variant": {"label": "variant", "kind": "choice", "choices": ["turbo", "original"]},
        "temperature": {"label": "temperature", "kind": "number", "min": 0.1, "max": 1.5, "step": 0.05},
        "exaggeration": {"label": "exaggeration (original only)", "kind": "number", "min": 0.0, "max": 2.0, "step": 0.1},
        "reference": {"label": "clone from clip (path)", "kind": "text"},
    },
    "phonon": {
        "voice": {"label": "voice", "kind": "text"},
        "temperature": {"label": "temperature", "kind": "number", "min": 0.0, "max": 1.0, "step": 0.05},
    },
    "zonos3": {
        "device": {"label": "device", "kind": "choice", "choices": ["cpu", "gpu"]},
        "voice": {"label": "voice", "kind": "text"},
        "temperature": {"label": "temperature", "kind": "number", "min": 0.1, "max": 1.2, "step": 0.05},
    },
}


def describe(settings, engine: str, voices: list[str] | None = None) -> list[dict]:
    """Controls for one engine with their current values (`voices` = names the loaded engine reported)."""
    cur = settings.tts_options(engine)
    out = []
    for key, spec in SCHEMA.get(engine, {}).items():
        row = dict(spec, key=key, value=cur.get(key))
        if key == "voice" and voices:
            row["suggest"] = voices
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
    return v or None


def set_option(engine: str, key: str, value, root: Path | None = None) -> bool:
    root = root or paths.self_dir()
    value = coerce(engine, key, value)
    path = root / "pods/voice/pod.yaml"
    lines = path.read_text().split("\n")
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("tts:"))
        eng = next(i for i in range(start + 1, len(lines)) if re.match(rf"^  {re.escape(engine)}:\s*(#.*)?$", lines[i]))
    except StopIteration:
        raise KeyError(f"tts.{engine} not in pod.yaml") from None
    rendered = "null" if value is None else _render(value)
    pat = re.compile(rf"^(    {re.escape(key)}:\s*)(\"[^\"]*\"|[^\s#]+)")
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

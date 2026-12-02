# ADR-0036: An optional cloud brain through a signed-in CLI

- **Status:** Accepted
- **Date:** 2026-12-02
- **Supersedes:** none (relaxes the "no cloud calls" rule in CLAUDE.md for this one opt-in path)
- **Related:** [architecture/03](../architecture/03-thinking.md)

## Context

IRIS is local by design. The user also wants to run replies through Claude, Codex or opencode models they already
use through installed, signed-in CLIs, without an API plan, and to switch between those and the local model.

## Decision

`iris/llm_cli.py` adds `CLIModel`, which has the same methods as `llm.Ollama`. Names are `cli:claude[:model]`,
`cli:codex:<model>`, `cli:opencode:<provider/model>`. Each reply is one headless process in an empty scratch
directory with every tool off (Claude `--tools ""`, Codex read-only sandbox, opencode empty config and edit/bash/web
denied), so the model can only answer. It is chosen in the web UI's Models tab, lasts for the session and is never
written to `pod.yaml`, so the night loops, evals and replay keep using the local model and a restart comes back local.
Tools use the text protocol. The local model is unloaded while a CLI is active.

## Consequences

* What you say goes to the provider while a CLI is selected; local stays the default.
* Measured first-token latency: Claude haiku 1.4 s, opencode free model 3.6 s, Codex 4.7 s (Codex and opencode
  return the whole reply at once).
* The CLIs' own models and logins can change under it; Codex needs an explicit model (`gpt-5.6-luna`).

## Alternatives considered

An API client (needs a paid plan, rejected by the user); saving the choice in `pod.yaml` (would send the night
loops' data to the cloud).

## Evidence

`CLIModel.stream` against the real CLIs (2026-12-02): `cli:claude:haiku` kept a 3-message history, returned JSON, and
cancelled mid-stream (first token 1.4 s, 2.4 s total); `cli:codex:gpt-5.6-luna` 4.7 s / 7.4 s; `cli:opencode:opencode/
deepseek-v4.1-flash-free` 3.6 s. Codex's configured default `gpt-6-astra` is rejected on a ChatGPT account.
Not tested: the Models-tab switch in a live session.

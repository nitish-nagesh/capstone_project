---
title: Memisis Synthetic Health Data
emoji: 🧬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Memisis — Synthetic Health Data (SDV + Fairness + Privacy)

An agentic dashboard for generating and evaluating synthetic tabular health data.
Runs SDV synthesizers (GaussianCopula, CTGAN, TVAE) and evaluates each for
**quality** (SDMetrics), **fairness** (fairlearn), and **privacy**, with an LLM
copilot that explains results and an Auto-Pilot agent that generates, evaluates,
and refines runs against a goal.

## Architecture (single container)

`supervisord` runs four processes:

- **redis** — job queue
- **api** (FastAPI, :8000) — planning, runs, results, and LLM endpoints
- **worker** — trains synthesizers and computes metrics
- **ui** (Streamlit, :7860) — the dashboard (the exposed Space port)

## LLM

The LLM is provided by **OpenAI** (OpenAI-compatible API). Set the following as a
**Space secret**:

- `OPENAI_API_KEY` — your OpenAI API key (https://platform.openai.com/api-keys)

Optional overrides (Space variables): `OPENAI_MODEL` (default `gpt-4o-mini`),
`LLM_PROVIDER` (default `openai`).

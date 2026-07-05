from __future__ import annotations

import json
import os
import requests

# Provider selection: "ollama" (local/self-hosted) or an OpenAI-compatible API
# such as Groq ("groq" / "openai" / "openai_compatible").
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

# Ollama (native /api/chat)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434/api")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

# OpenAI-compatible (Groq by default)
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "llama-3.1-8b-instant")
OPENAI_API_KEY = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY", "")


class LLMError(RuntimeError):
    pass


def _is_openai_compatible() -> bool:
    return LLM_PROVIDER in ("groq", "openai", "openai_compatible", "llamacpp")


def _openai_chat(messages: list[dict], *, schema: dict | None, temperature: float, timeout: int) -> str:
    """Call an OpenAI-compatible chat endpoint (Groq/OpenAI/etc.)."""
    msgs = list(messages)
    body: dict = {
        "model": OPENAI_MODEL,
        "messages": msgs,
        "temperature": temperature,
    }
    if schema is not None:
        # Use JSON mode and instruct the model to match the schema. This is the most
        # broadly-supported way to get structured output across OpenAI-compatible servers.
        body["response_format"] = {"type": "json_object"}
        msgs.append({
            "role": "system",
            "content": (
                "Respond with ONLY a valid JSON object that matches this JSON schema "
                "(no prose, no markdown code fences):\n" + json.dumps(schema)
            ),
        })
        body["messages"] = msgs

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    resp = requests.post(
        f"{OPENAI_BASE_URL.rstrip('/')}/chat/completions",
        json=body,
        headers=headers,
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise LLMError(f"LLM error {resp.status_code} : {resp.text[:666]}")
    return resp.json()["choices"][0]["message"]["content"]


def _ollama_chat(messages: list[dict], *, schema: dict | None, temperature: float, timeout: int) -> str:
    """Call Ollama's native /api/chat endpoint."""
    payload: dict = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if schema is not None:
        payload["format"] = schema

    resp = requests.post(f"{OLLAMA_BASE_URL.rstrip('/')}/chat", json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise LLMError(f"Ollama error {resp.status_code} : {resp.text[:666]}")
    return resp.json()["message"]["content"]


def ollama_chat(messages: list[dict], *, schema: dict | None = None, temperature: float, timeout: int = 120) -> str:
    """Provider-aware chat. Name kept for backwards compatibility with main.py."""
    if _is_openai_compatible():
        return _openai_chat(messages, schema=schema, temperature=temperature, timeout=timeout)
    return _ollama_chat(messages, schema=schema, temperature=temperature, timeout=timeout)


def ollama_json(messages: list[dict], schema: dict, *, temperature: float, timeout: int = 120) -> dict:
    """Provider-aware structured output. Returns a parsed JSON object."""
    raw = ollama_chat(messages, schema=schema, temperature=temperature, timeout=timeout)
    text = raw.strip()
    # Strip accidental markdown fences some models add around JSON.
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:])
    return json.loads(text)

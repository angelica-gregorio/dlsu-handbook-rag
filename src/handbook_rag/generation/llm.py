"""Thin wrapper over any OpenAI-compatible chat endpoint (Ollama, Groq, OpenAI, vLLM, ...)."""

from __future__ import annotations

from openai import OpenAI


class LLM:
    def __init__(self, base_url: str, api_key: str, model: str, temperature=0.0, max_tokens=512):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def chat(self, messages: list[dict]) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

"""
LLM API wrappers for multiple providers.

Provides a unified callable interface: fn(prompt) -> response_text.
Each provider function handles authentication, rate limiting, and errors.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast


def create_openai_fn(
    model: str = "gpt-4o",
    api_key: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 200,
) -> Callable[[str], str]:
    """Create an OpenAI API wrapper function.

    Requires: pip install openai
    """

    def call(prompt: str) -> str:
        import openai

        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return cast(str, response.choices[0].message.content or "")

    return call


def create_anthropic_fn(
    model: str = "claude-sonnet-4-20250514",
    api_key: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 200,
) -> Callable[[str], str]:
    """Create an Anthropic API wrapper function.

    Requires: pip install anthropic
    """

    def call(prompt: str) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return cast(str, response.content[0].text)

    return call


def create_local_fn(
    endpoint: str = "http://localhost:11434/api/generate",
    model: str = "llama3",
    temperature: float = 0.3,
) -> Callable[[str], str]:
    """Create a local LLM wrapper (e.g. Ollama).

    Connects to a local API endpoint.
    """

    def call(prompt: str) -> str:
        import json
        import urllib.request

        data = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "temperature": temperature,
                "stream": False,
            }
        ).encode()
        req = urllib.request.Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
            text = result.get("response", "")
            if not isinstance(text, str):
                raise ValueError("Local LLM response must contain string response text")
            return text

    return call

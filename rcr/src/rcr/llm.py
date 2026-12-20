"""Minimal LLM backends using only the standard library.

Any object with a ``complete(messages, *, temperature, max_tokens)`` method that
returns a :class:`Completion` can be used, so plugging in another client is a
few lines of code.
"""

from __future__ import annotations

import http.client
import json
import os
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    def complete(
        self, messages: Sequence[Message], *, temperature: float = 0.7, max_tokens: int = 1024
    ) -> Completion: ...


class LLMError(RuntimeError):
    pass


def _post(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"HTTP {e.code} from {url}: {body}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"cannot reach {url}: {e.reason}") from e
    except (OSError, http.client.HTTPException, ValueError) as e:
        # read timeouts, dropped connections and truncated JSON are not URLErrors
        raise LLMError(f"bad response from {url}: {type(e).__name__}: {e}") from e


class OllamaLLM:
    """Local models through Ollama's ``/api/chat`` endpoint."""

    def __init__(self, model: str, host: str | None = None, timeout: float = 600):
        host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not host.startswith("http"):
            host = "http://" + host
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout

    def complete(self, messages, *, temperature=0.7, max_tokens=1024):
        out = _post(
            f"{self.host}/api/chat",
            {
                "model": self.model,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            },
            {},
            self.timeout,
        )
        return Completion(
            out["message"]["content"], out.get("prompt_eval_count", 0), out.get("eval_count", 0)
        )


class OpenAICompatibleLLM:
    """OpenAI's API or any compatible server (vLLM, SGLang, LM Studio, Ollama ``/v1``)."""

    def __init__(
        self, model: str, base_url: str | None = None, api_key: str | None = None, timeout: float = 600
    ):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def complete(self, messages, *, temperature=0.7, max_tokens=1024):
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        out = _post(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            headers,
            self.timeout,
        )
        usage = out.get("usage") or {}
        return Completion(
            out["choices"][0]["message"]["content"] or "",
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
        )


class AnthropicLLM:
    """Claude models through the Messages API."""

    def __init__(self, model: str, api_key: str | None = None, timeout: float = 600):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.timeout = timeout

    def complete(self, messages, *, temperature=0.7, max_tokens=1024):
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        payload: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": m.role, "content": m.content} for m in messages if m.role != "system"],
        }
        if system:
            payload["system"] = system
        out = _post(
            "https://api.anthropic.com/v1/messages",
            payload,
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            self.timeout,
        )
        text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        usage = out.get("usage") or {}
        return Completion(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0))


def from_spec(spec: str) -> LLM:
    """Build a backend from ``provider:model``, e.g. ``ollama:llama3.2``."""
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"expected 'provider:model', got {spec!r}")
    provider = provider.lower()
    if provider == "ollama":
        return OllamaLLM(model)
    if provider in ("openai", "oai"):
        return OpenAICompatibleLLM(model)
    if provider == "anthropic":
        return AnthropicLLM(model)
    raise ValueError(f"unknown provider {provider!r} (use ollama, openai or anthropic)")


class MeteredLLM:
    """Wraps a backend and counts calls and tokens (thread-safe)."""

    def __init__(self, inner: LLM):
        self.inner = inner
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = threading.Lock()

    def complete(self, messages, *, temperature=0.7, max_tokens=1024):
        out = self.inner.complete(messages, temperature=temperature, max_tokens=max_tokens)
        with self._lock:
            self.calls += 1
            self.input_tokens += out.input_tokens
            self.output_tokens += out.output_tokens
        return out

    def usage(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }

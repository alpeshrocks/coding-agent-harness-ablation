"""Chat model interface: Ollama, MLX and a scripted stand-in for tests.

Every call returns token counts from the model's own tokenizer, because the study compares
harnesses by tokens and calls, not by seconds on a shared laptop.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

log = logging.getLogger(__name__)

OLLAMA_URL = "http://127.0.0.1:11434"
NUM_CTX = 8192


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    output_tokens: int
    error: str | None = None


class ChatModel(Protocol):
    name: str

    def complete(
        self, messages: Sequence[Message], *, max_tokens: int, seed: int
    ) -> Completion: ...


class OllamaModel:
    """Greedy decoding through a local Ollama server. A failed call returns a Completion with
    `error` set, so one bad call ends one episode instead of a whole chunk."""

    def __init__(self, name: str, base_url: str = OLLAMA_URL, timeout_s: float = 300.0) -> None:
        self.name = name
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def complete(self, messages: Sequence[Message], *, max_tokens: int, seed: int) -> Completion:
        body = {
            "model": self.name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "keep_alive": "5m",
            "options": {
                "temperature": 0.0,
                "seed": seed,
                "num_predict": max_tokens,
                "num_ctx": NUM_CTX,
            },
        }
        try:
            r = self._client.post("/api/chat", json=body)
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("ollama call failed: %s", exc)
            return Completion("", 0, 0, error=str(exc)[:300])
        return Completion(
            text=str(data.get("message", {}).get("content", "")),
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
        )


class MlxModel:
    """Greedy decoding with mlx-lm from the local Hugging Face cache. Calls are serialized
    because one MLX model is not safe to share between threads."""

    def __init__(self, repo: str) -> None:
        from mlx_lm import load  # optional dependency, macOS only

        self.name = repo
        loaded = load(repo)
        self._model: Any = loaded[0]
        self._tok: Any = loaded[1]
        self._lock = threading.Lock()

    def complete(self, messages: Sequence[Message], *, max_tokens: int, seed: int) -> Completion:
        from mlx_lm import generate

        chat = [{"role": m.role, "content": m.content} for m in messages]
        prompt: Any = self._tok.apply_chat_template(chat, add_generation_prompt=True)
        with self._lock:
            try:
                text = str(generate(self._model, self._tok, prompt=prompt, max_tokens=max_tokens))
            except (RuntimeError, ValueError) as exc:
                return Completion("", 0, 0, error=str(exc)[:300])
        return Completion(text, len(prompt), len(self._tok.encode(text)))


Responder = Callable[[Sequence[Message]], str]


class ScriptedModel:
    """A rule-based stand-in used by tests and the offline demo. Token counts are word
    counts, enough to check the accounting but saying nothing about a real model."""

    def __init__(self, responder: Responder, name: str = "scripted") -> None:
        self.name = name
        self._responder = responder
        self.calls: list[list[Message]] = []

    def complete(self, messages: Sequence[Message], *, max_tokens: int, seed: int) -> Completion:
        self.calls.append(list(messages))
        text = self._responder(messages)
        prompt_words = sum(len(m.content.split()) for m in messages)
        return Completion(text, prompt_words, min(len(text.split()), max_tokens))


class ReplayModel:
    """Plays back recorded replies in order; used by the offline demo."""

    def __init__(self, replies: Sequence[str], name: str = "replay") -> None:
        self.name = name
        self._replies = list(replies)
        self._i = 0

    def complete(self, messages: Sequence[Message], *, max_tokens: int, seed: int) -> Completion:
        if self._i >= len(self._replies):
            return Completion("DONE", 0, 1)
        text = self._replies[self._i]
        self._i += 1
        return Completion(text, sum(len(m.content.split()) for m in messages), len(text.split()))


def make_model(spec: str) -> ChatModel:
    """`ollama:<name>` or `mlx:<hf repo>`; a bare name means Ollama."""
    if spec.startswith("mlx:"):
        return MlxModel(spec.removeprefix("mlx:"))
    return OllamaModel(spec.removeprefix("ollama:"))

"""Provider access. Live timing always bypasses cache reads."""
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import time
from collections import deque
from contextlib import closing
from functools import cache
from threading import Lock

import httpx
from dotenv import load_dotenv

from .config import DATA

LOG = logging.getLogger(__name__)
load_dotenv(DATA.parent / ".env")


def generator_provider():
    name = os.getenv("GENERATOR_PROVIDER", "gemini").lower()
    if name not in ("gemini", "groq"):
        raise ValueError("GENERATOR_PROVIDER must be gemini or groq")
    return "GROQ_GEN" if name == "groq" else "GEMINI"


def key_name(provider):
    return "GROQ_API_KEY" if provider == "GROQ_GEN" else provider + "_API_KEY"


class Limiter:
    """Rolling requests and conservative byte-based token reservations per process."""
    def __init__(self, provider):
        self.rpm = int(os.getenv(provider + "_RPM", "4" if provider == "GROQ_GEN" else "10"))
        self.tpm = int(os.getenv(provider + "_TPM", "8000" if provider == "GROQ_GEN" else "60000"))
        self.spacing = 60 / max(1, self.rpm) + 0.1 if provider == "GROQ_GEN" else 0
        self.window = deque()
        self.lock = Lock()
        self.until = 0
        self.failures = 0

    def reserve(self, tokens):
        if tokens > self.tpm or self.rpm < 1:
            raise ValueError("Request exceeds configured RPM/TPM budget")
        backoff_ms = throttle_ms = 0.0
        with self.lock:
            while True:
                now = time.monotonic()
                while self.window and now - self.window[0][0] >= 60:
                    self.window.popleft()
                if now < self.until:
                    time.sleep(self.until - now)
                    backoff_ms += (time.monotonic() - now) * 1000
                elif self.window and self.window[-1][0] + self.spacing > now:
                    time.sleep(self.window[-1][0] + self.spacing - now)
                    throttle_ms += (time.monotonic() - now) * 1000
                elif (len(self.window) >= self.rpm or
                      sum(x[1] for x in self.window) + tokens > self.tpm):
                    time.sleep(max(0, 60 + self.window[0][0] - now))
                    throttle_ms += (time.monotonic() - now) * 1000
                else:
                    self.window.append((now, tokens))
                    return backoff_ms, throttle_ms

    def backoff(self, retry_after=0):
        with self.lock:
            self.failures = min(self.failures + 1, 7)
            delay = max(retry_after, 2 ** (self.failures - 1) + random.random())
            self.until = time.monotonic() + delay


@cache
def provider_limit(provider):
    return Limiter(provider)


class LLMClient:
    def __init__(self, db=DATA / "cache.db", *, benchmark=False):
        self.benchmark = benchmark
        self.db = db
        self.limits = {p: provider_limit(p) for p in ("GEMINI", "GROQ", "GROQ_GEN")}
        with closing(sqlite3.connect(db)) as con:
            con.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, body TEXT)")

    @staticmethod
    def model(provider):
        model = os.getenv(provider + "_MODEL")
        if not model or not os.getenv(key_name(provider)):
            raise ValueError(f"Set {provider}_MODEL and {key_name(provider)} in .env")
        return model

    def call(self, stage, query, prompt, evidence_ids, pipeline_config, *,
             prompt_version="m2.1", live=False):
        provider = "GROQ" if stage == "judge" else generator_provider()
        model = self.model(provider)
        start = time.perf_counter()
        parts = [query, model, prompt_version, evidence_ids, pipeline_config, stage, provider, prompt]
        key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        usage = dict(stage=stage, provider=provider, model=model, cache_hit=False,
                     inference_latency_ms=0.0, provider_backoff_ms=0.0, rate_limit_wait_ms=0.0,
                     failed_request_ms=0.0, failures=[], api_calls=0, input_tokens=0, output_tokens=0, total_tokens=0)
        with closing(sqlite3.connect(self.db)) as con:
            row = None if live else con.execute(
                "SELECT body FROM responses WHERE key=?", (key,)).fetchone()
            if row:
                usage["cache_hit"] = True
                body = row[0]
            else:
                body = self._send(provider, model, prompt, usage, live=live)
                # Some instruction-tuned models wrap a complete JSON response in Markdown.
                fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", body, re.I | re.S)
                if fenced:
                    body = fenced[1]
                try:
                    json.loads(body)
                except json.JSONDecodeError:
                    # Only accept an unambiguous structured answer after a prose preamble.
                    LOG.warning("%s %s non-JSON response, length %d", provider, stage, len(body))
                    start_json = body.find("{")
                    if start_json < 0:
                        raise
                    parsed, end = json.JSONDecoder().raw_decode(body, start_json)
                    if body[end:].strip() not in ("", "```"):
                        raise
                    body = json.dumps(parsed)
                con.execute("INSERT OR REPLACE INTO responses VALUES (?,?)", (key, body))
                con.commit()
        usage["latency_ms"] = (time.perf_counter() - start) * 1000
        LOG.info("LLM usage %s", usage)
        return json.loads(body), usage

    def _send(self, provider, model, prompt, usage, *, live=False):
        key = os.environ[key_name(provider)]
        limit = self.limits[provider]
        max_tokens = 2048 if usage["stage"] == "generate" else 1024
        if provider == "GROQ_GEN":
            max_tokens = 768 if usage["stage"] == "generate" else 160
        # Gemma reasoning tokens share the output allowance with the final JSON.
        if provider == "GEMINI" and model.startswith("gemma-"):
            max_tokens = 8192
        if provider == "GEMINI":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            headers = {"x-goog-api-key": key}
            payload = {"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"responseMimeType": "application/json",
                                            "temperature": 0, "maxOutputTokens": max_tokens}}
            if model.startswith("gemma-"):
                payload["generationConfig"].pop("responseMimeType")
                payload["contents"][0]["parts"][0]["text"] = (
                    "Return only the requested JSON object, no Markdown or commentary.\n" + prompt)
        else:
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {key}"}
            payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_completion_tokens": max_tokens,
                       "response_format": {"type": "json_object"}}
            if model == "qwen/qwen3.8-27b":
                payload["reasoning_effort"] = "none"
            if model.startswith("openai/gpt-oss"):
                payload["reasoning_effort"] = "low"
        # Only offline benchmark jobs resume rejected or timed-out provider attempts.
        # Online queries and live judge calls never replay a sent request.
        resume = self.benchmark and provider == "GEMINI"
        attempts = 5 if resume else 4
        for attempt in range(attempts):
            # Five <=220 WordPiece chunks plus instructions. Reserve 2k per
            # benchmark call, including output, and pace requests independently.
            reservation = len(prompt.encode()) + max_tokens + 128
            if provider == "GROQ_GEN":
                reservation = max(2000, len(prompt.encode()) // 3 + max_tokens)
            backoff, throttle = limit.reserve(reservation)
            usage["provider_backoff_ms"] += backoff
            usage["rate_limit_wait_ms"] += throttle
            sent = time.perf_counter()
            try:
                response = httpx.post(url, headers=headers, json=payload, timeout=90)
            except httpx.TransportError as exc:
                usage["failed_request_ms"] += (time.perf_counter() - sent) * 1000
                LOG.error("%s %s", provider, type(exc).__name__)
                usage["failures"].append(type(exc).__name__)
                sent_request = not isinstance(exc, (httpx.ConnectTimeout, httpx.ConnectError))
                usage["api_calls"] += int(sent_request)
                limit.backoff(5 * 2**attempt if resume else 0)
                if attempt + 1 == attempts or (sent_request and not resume):
                    raise
                continue
            elapsed = (time.perf_counter() - sent) * 1000
            usage["api_calls"] += 1
            if response.is_error:
                usage["failed_request_ms"] += elapsed
                usage["failures"].append(str(response.status_code))
                detail = response.text.replace(key, "[redacted]")[:650]
                LOG.error("%s HTTP %s %s", provider, response.status_code, detail)
            if response.status_code == 429 or response.status_code >= 500:
                retry = response.headers.get("retry-after", "")
                delay = int(retry) if retry.isdigit() else 0
                if resume:
                    hint = re.search(r"retry in ([0-9.]+)s", response.text, re.I)
                    delay = max(delay, 5 * 2**attempt + random.random(),
                                float(hint[1]) + 1 if hint else 0)
                limit.backoff(delay)
                transient = response.status_code >= 500 or "per minute" in response.text.lower()
                if attempt + 1 < attempts and ((resume and transient) or
                                                (provider == "GROQ" and not live)):
                    continue
            response.raise_for_status()
            usage["inference_latency_ms"] = elapsed
            limit.failures = 0
            data = response.json()
            if provider == "GEMINI":
                counts = data["usageMetadata"]
                if data["candidates"][0].get("finishReason") != "STOP":
                    LOG.warning("Gemini finish reason %s counts %s",
                                data["candidates"][0].get("finishReason"), counts)
                usage.update(input_tokens=counts["promptTokenCount"],
                             output_tokens=counts.get("candidatesTokenCount", 0),
                             total_tokens=counts["totalTokenCount"])
                return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]
                               if not p.get("thought"))
            counts = data["usage"]
            usage.update(input_tokens=counts["prompt_tokens"],
                         output_tokens=counts["completion_tokens"], total_tokens=counts["total_tokens"])
            return data["choices"][0]["message"]["content"]

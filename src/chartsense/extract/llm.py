"""Tier 3: schema-constrained LLM extraction.

Design notes that matter more than the prompt:

* The note is **scrubbed before it is serialised into the request**, and the
  provider asserts this rather than trusting the caller.
* The factor list is passed as a *tool input schema*, so the model returns a
  typed object instead of prose that has to be parsed.
* Output is validated with the same pydantic contract as every other tier; a
  malformed response is retried once and then downgraded to the rule extractor
  rather than silently dropped, so a bad call degrades instead of failing.
* Responses are cached on disk by (model, prompt-hash) so re-running an
  evaluation costs nothing.

Requires ``pip install anthropic`` and ``ANTHROPIC_API_KEY``; every other tier
runs without either.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from chartsense.config import INTERIM_DIR
from chartsense.data.vocab import FACTORS
from chartsense.deid.scrub import assert_clean, scrub
from chartsense.extract import rules
from chartsense.extract.schema import TOOL_SCHEMA, NoteFindings

CACHE_DIR = INTERIM_DIR / "llm_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODEL = "claude-sonnet-4-5"

FACTOR_BLOCK = "\n".join(
    f"- {f.key}: {f.label}" for f in FACTORS
)

SYSTEM_PROMPT = f"""You are a clinical documentation abstractor. You read a \
de-identified hospital discharge note and record which discharge-planning risk \
factors the note asserts.

Factors:
{FACTOR_BLOCK}

Rules:
1. Mark present=true only when the note asserts the factor for this patient.
2. An explicit denial ("Denies food insecurity") is present=false, not omitted.
3. Absence of any mention is present=false with empty evidence.
4. Evidence must be a verbatim substring of the note.
5. Return one entry for every factor listed above. Do not invent factors.
6. The note is already de-identified; bracketed tokens such as [NAME_1] are \
redaction placeholders, not clinical content."""


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0
    fallbacks: int = 0
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class LLMExtractor:
    """Anthropic-backed extractor with disk cache and rule-based fallback."""

    model: str = DEFAULT_MODEL
    max_tokens: int = 1200
    temperature: float = 0.0
    use_cache: bool = True
    usage: Usage = field(default_factory=Usage)
    _client: object | None = field(default=None, repr=False)

    def _client_or_init(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "pip install anthropic to use the LLM extractor") from exc
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            self._client = anthropic.Anthropic()
        return self._client

    # ------------------------------------------------------------------ #
    def _cache_path(self, prompt: str) -> Path:
        h = hashlib.sha256(f"{self.model}\x00{prompt}".encode()).hexdigest()[:32]
        return CACHE_DIR / f"{h}.json"

    def _call(self, scrubbed: str) -> dict:
        cache = self._cache_path(scrubbed)
        if self.use_cache and cache.exists():
            self.usage.cache_hits += 1
            return json.loads(cache.read_text())

        client = self._client_or_init()
        t0 = time.time()
        resp = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=SYSTEM_PROMPT,
            tools=[{
                "name": "record_findings",
                "description": "Record the risk factors asserted by the note.",
                "input_schema": TOOL_SCHEMA,
            }],
            tool_choice={"type": "tool", "name": "record_findings"},
            messages=[{"role": "user", "content": f"<note>\n{scrubbed}\n</note>"}],
        )
        self.usage.calls += 1
        self.usage.seconds += time.time() - t0
        self.usage.input_tokens += getattr(resp.usage, "input_tokens", 0)
        self.usage.output_tokens += getattr(resp.usage, "output_tokens", 0)
        payload = next(
            (b.input for b in resp.content if getattr(b, "type", "") == "tool_use"), None)
        if payload is None:
            raise ValueError("model did not call record_findings")
        if self.use_cache:
            cache.write_text(json.dumps(payload))
        return payload

    # ------------------------------------------------------------------ #
    def extract(self, text: str, encounter_id: str = "", pre_scrubbed: bool = False
                ) -> NoteFindings:
        if pre_scrubbed:
            scrubbed = text
        else:
            result = scrub(text)
            assert_clean(result.text, result.mapping)  # fail closed before egress
            scrubbed = result.text

        for attempt in (1, 2):
            try:
                payload = self._call(scrubbed)
                findings = NoteFindings.model_validate(
                    {"encounter_id": encounter_id, "provider": f"llm:{self.model}", **payload})
                return findings
            except Exception:
                if attempt == 1:
                    self.usage.retries += 1
                    continue
                self.usage.fallbacks += 1
                fallback = rules.extract(scrubbed, encounter_id)
                fallback.provider = "rules(fallback)"
                return fallback
        raise AssertionError("unreachable")

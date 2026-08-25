"""The LLM tier is tested with a fake client, so the suite needs no API key."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from chartsense.extract.llm import LLMExtractor


class _Block(SimpleNamespace):
    pass


def _response(payload):
    return SimpleNamespace(
        content=[_Block(type="tool_use", name="record_findings", input=payload)],
        usage=SimpleNamespace(input_tokens=100, output_tokens=40),
    )


class FakeClient:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    @property
    def messages(self):
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.payloads.pop(0)
        if isinstance(item, Exception):
            raise item
        return _response(item)


GOOD = {"findings": [
    {"factor": "lives_alone", "present": True, "evidence": "Lives alone.", "confidence": 0.9},
    {"factor": "substance_use", "present": False, "evidence": "", "confidence": 0.8},
]}


def _extractor(payloads):
    ex = LLMExtractor(use_cache=False)
    ex._client = FakeClient(payloads)
    return ex


def test_valid_response_is_parsed_into_the_contract():
    ex = _extractor([GOOD])
    out = ex.extract("Lives alone.", "E1", pre_scrubbed=True)
    assert out.as_dict()["lives_alone"] == 1
    assert out.as_dict()["substance_use"] == 0
    assert ex.usage.calls == 1


def test_malformed_response_retries_then_falls_back_to_rules():
    bad = {"findings": [{"factor": "not_a_factor", "present": True}]}
    ex = _extractor([bad, bad])
    out = ex.extract("Patient lives alone in a small house.", "E2", pre_scrubbed=True)
    assert ex.usage.retries == 1
    assert ex.usage.fallbacks == 1
    assert out.provider == "rules(fallback)"
    assert out.as_dict()["lives_alone"] == 1  # degraded, not lost


def test_request_carries_the_tool_schema_and_zero_temperature():
    ex = _extractor([GOOD])
    ex.extract("Lives alone.", "E3", pre_scrubbed=True)
    kwargs = ex._client.calls[0]
    assert kwargs["tool_choice"] == {"type": "tool", "name": "record_findings"}
    assert kwargs["tools"][0]["input_schema"]["properties"]["findings"]["type"] == "array"
    assert kwargs["temperature"] == 0.0


def test_raw_phi_never_reaches_the_client():
    ex = _extractor([GOOD])
    note = ("Lakeshore Regional Medical Center\nPatient: Marcus Whitfield    MRN: 4820193\n"
            "Attending: Dr. Elaine Ruiz\nMarcus lives alone.\n")
    ex.extract(note, "E4")  # pre_scrubbed=False -> the extractor must scrub
    sent = ex._client.calls[0]["messages"][0]["content"]
    for leaked in ("Marcus", "Whitfield", "4820193", "Elaine"):
        assert leaked not in sent


def test_cache_key_is_model_scoped(tmp_path, monkeypatch):
    import chartsense.extract.llm as mod
    monkeypatch.setattr(mod, "CACHE_DIR", tmp_path)
    a = LLMExtractor(model="model-a")
    b = LLMExtractor(model="model-b")
    assert a._cache_path("same text") != b._cache_path("same text")

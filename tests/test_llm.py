import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from litkit import llm


class Answer(BaseModel):
    decision: str


def _ok(text: str, cost: float | None = 0.0001, finish: str = "stop") -> tuple[int, dict]:
    usage = {"prompt_tokens": 1000, "completion_tokens": 100}
    if cost is not None:
        usage["cost"] = cost
    return 200, {
        "id": "gen-1",
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": usage,
    }


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Fake OpenRouter: queue (status, body) replies; requests are recorded."""
    monkeypatch.setenv("LITKIT_LLM_LOG", str(tmp_path / "calls.jsonl"))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    replies: list[tuple[int, dict | str]] = []
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        status, body = replies.pop(0)
        if isinstance(body, str):  # raw body, e.g. an HTML error page
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)

    client = httpx.Client(base_url="https://test/api/v1", transport=httpx.MockTransport(handler))
    monkeypatch.setitem(llm._CLIENTS, "openrouter", client)
    return SimpleNamespace(replies=replies, requests=requests, log=tmp_path / "calls.jsonl")


def _log(server) -> list[dict]:
    return [json.loads(line) for line in server.log.read_text().splitlines()]


def _model_with(structured_output: str) -> str:
    return next(n for n, m in llm.load_models().items() if m.structured_output == structured_output)


def test_complete_sends_registry_settings_and_reports_cost(server):
    server.replies.append(_ok("hello"))
    c = llm.complete("claude_haiku_4_5", [{"role": "user", "content": "hi"}])

    [sent] = server.requests
    assert sent["model"] == "anthropic/claude-haiku-4.5"
    assert (sent["temperature"], sent["max_tokens"]) == (0.0, 8192)
    assert sent["usage"] == {"include": True}  # OpenRouter cost accounting
    assert (c.text, c.cost_usd, c.cost_source, c.attempts) == ("hello", 0.0001, "reported", 1)

    prov = c.provenance(producer="single-llm", run_id="r1", prompt_version="v1")
    assert prov.model == "anthropic/claude-haiku-4.5"
    assert prov.model_params["temperature"] == 0.0

    [entry] = _log(server)
    assert entry["ok"] and entry["cost_usd"] == 0.0001 and "messages" not in entry


def test_complete_omits_temperature_when_unsupported(server):
    name = next(n for n, m in llm.load_models().items() if not m.supports_temperature)
    server.replies.append(_ok("x"))
    llm.complete(name, [])
    assert "temperature" not in server.requests[0]


def test_complete_merges_model_extra_body(server):
    name = next(n for n, m in llm.load_models().items() if m.extra_body)
    server.replies.append(_ok("x"))
    llm.complete(name, [])
    for key, value in llm.get_model(name).extra_body.items():
        assert server.requests[0][key] == value


def test_complete_estimates_cost_when_not_reported(server):
    server.replies.append(_ok("x", cost=None))
    c = llm.complete("claude_haiku_4_5", [])
    spec = llm.get_model("claude_haiku_4_5")
    assert c.cost_source == "estimated"
    assert c.cost_usd == pytest.approx(spec.cost_per_1k_input_usd + 0.1 * spec.cost_per_1k_output_usd)


def test_complete_retries_transient_errors(server):
    server.replies += [(429, {"error": {"message": "rate limited"}}), (502, {}), _ok("x")]
    assert llm.complete("claude_haiku_4_5", []).attempts == 3


def test_complete_retries_non_json_bodies(server):
    server.replies += [(502, "<html>Bad Gateway</html>"), (200, "<html>oops</html>"), _ok("x")]
    assert llm.complete("claude_haiku_4_5", []).attempts == 3


def test_complete_logs_non_json_error_after_retries(server):
    server.replies += [(503, "<html>Service Unavailable</html>")] * 2
    with pytest.raises(llm.LLMError) as e:
        llm.complete("claude_haiku_4_5", [], max_retries=1)
    assert e.value.error_type == "HTTP503"
    [entry] = _log(server)
    assert entry["ok"] is False and entry["attempts"] == 2


def test_complete_handles_string_error_field(server):
    server.replies.append((400, {"error": "bad request"}))
    with pytest.raises(llm.LLMError) as e:
        llm.complete("claude_haiku_4_5", [])
    assert (e.value.error_type, str(e.value)) == ("HTTP400", "HTTP400: bad request")
    assert _log(server)[0]["ok"] is False


def test_complete_fails_fast_on_client_errors(server):
    server.replies.append((400, {"error": {"code": 400, "message": "bad request"}}))
    with pytest.raises(llm.LLMError) as e:
        llm.complete("claude_haiku_4_5", [])
    assert e.value.error_type == "HTTP400"
    assert len(server.requests) == 1
    assert _log(server)[0]["ok"] is False


def test_complete_rejects_truncated_output(server):
    server.replies.append(_ok("partial", finish="length"))
    with pytest.raises(llm.LLMError) as e:
        llm.complete("claude_haiku_4_5", [])
    assert e.value.error_type == "truncated"


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delitem(llm._CLIENTS, "openrouter", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(llm, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(llm.LLMError) as e:
        llm.complete("claude_haiku_4_5", [])
    assert e.value.error_type == "missing_key"


def test_unknown_model():
    with pytest.raises(KeyError):
        llm.get_model("no-such-model")


def test_complete_structured_uses_json_schema_and_retries(server):
    server.replies += [_ok("not json"), _ok('{"decision": "include"}')]
    answer, completion = llm.complete_structured(
        _model_with("json_schema"), [{"role": "user", "content": "q"}], Answer
    )
    assert answer.decision == "include"
    assert server.requests[0]["response_format"]["type"] == "json_schema"
    assert "Invalid output" in server.requests[1]["messages"][-1]["content"]
    assert completion.attempts == 1  # HTTP attempts of the call that succeeded


def test_complete_structured_puts_schema_in_prompt_for_json_mode(server):
    server.replies.append(_ok('{"decision": "exclude"}'))
    answer, _ = llm.complete_structured(_model_with("json_object"), [{"role": "user", "content": "q"}], Answer)
    assert answer.decision == "exclude"
    sent = server.requests[0]
    assert sent["response_format"] == {"type": "json_object"}
    assert "JSON schema" in sent["messages"][0]["content"]


def test_complete_structured_gives_up_after_max_retries(server):
    server.replies += [_ok("not json"), _ok("still not json")]
    with pytest.raises(ValidationError):
        llm.complete_structured("claude_haiku_4_5", [], Answer, max_retries=1)


def test_run_context_tags_calls_and_totals_their_cost(server):
    server.replies += [_ok("a", cost=0.25), _ok("b", cost=0.5), _ok("c", cost=1.0)]
    with llm.run_context("run-1"):
        assert llm.current_run_id() == "run-1"
        llm.complete("claude_haiku_4_5", [])
        llm.complete("claude_haiku_4_5", [])
    assert llm.current_run_id() is None
    llm.complete("claude_haiku_4_5", [])
    assert [e["run_id"] for e in _log(server)] == ["run-1", "run-1", None]
    assert llm.run_cost("run-1") == 0.75
    assert llm.run_cost("other") == 0.0

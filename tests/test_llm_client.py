from pydantic import BaseModel

from litkit import llm
from litkit.llm import LLMClient, LLMRequest, LLMResponse, OpenRouterClient


class Verdict(BaseModel):
    label: str


def test_openrouter_client_routes_by_operation(monkeypatch):
    calls = []

    def fake(model, messages, schema):
        calls.append(model)
        c = llm.Completion(text='{"label": "include"}', model=model, model_id=f"id/{model}",
                           request_params={"temperature": 0}, finish_reason="stop", prompt_tokens=10,
                           completion_tokens=2, cost_usd=0.001, latency_s=0.1, attempts=1)
        return schema.model_validate_json(c.text), c

    monkeypatch.setattr(llm, "complete_structured", fake)
    client: LLMClient = OpenRouterClient({"screening.judge": "claude_sonnet_4_6", "default": "claude_haiku_4_5"})
    msgs = [{"role": "user", "content": "x"}]
    r = client.complete(LLMRequest("screening.reviewer_a", msgs, Verdict))
    client.complete(LLMRequest("screening.judge", msgs, Verdict))
    assert calls == ["claude_haiku_4_5", "claude_sonnet_4_6"]
    assert (r.output.label, r.model, r.cost_usd) == ("include", "id/claude_haiku_4_5", 0.001)
    p = r.provenance(producer="dual+judge", run_id="run1", prompt_version="v2")
    assert (p.model, p.model_params, p.prompt_version) == ("id/claude_haiku_4_5", {"temperature": 0}, "v2")


def test_pipeline_adapter_satisfies_the_protocol():
    """How a pipeline plugs in its own LLM layer, e.g. ad-kg's llm.call(task, system, user, model)
    with its cache and budget: a few lines, no change to the module using it."""

    def adkg_call(task, system, user, model, pmid=None):  # stand-in for adkg.llm.call
        return model(label="exclude")

    class AdkgClient:
        def complete(self, request: LLMRequest) -> LLMResponse:
            system = next(m["content"] for m in request.messages if m["role"] == "system")
            user = next(m["content"] for m in request.messages if m["role"] == "user")
            out = adkg_call(request.operation, system, user, request.output, pmid=request.metadata.get("pmid"))
            return LLMResponse(output=out, model="claude-cli", cached=False)

    client: LLMClient = AdkgClient()
    r = client.complete(LLMRequest("eligibility", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                                   Verdict, metadata={"pmid": "1"}))
    assert r.output.label == "exclude"


def test_cost_ledger_counts_any_client_per_run():
    from litkit.llm import CostLedger, run_context

    replies = iter([LLMResponse(Verdict(label="a"), cost_usd=0.002), LLMResponse(Verdict(label="a"), cached=True),
                    LLMResponse(Verdict(label="a")), LLMResponse(Verdict(label="a"), cost_usd=0.001)])

    class AnyClient:  # e.g. a Claude CLI adapter that reports cost only sometimes
        def complete(self, request):
            return next(replies)

    ledger = CostLedger()
    client = ledger.wrap(AnyClient())
    req = LLMRequest("op", [{"role": "user", "content": "x"}], Verdict)
    with run_context("run-1"):
        for _ in range(3):
            client.complete(req)
    with run_context("run-2"):
        client.complete(req)
    r1 = ledger.run("run-1")
    assert (r1.calls, r1.cached_calls, r1.unpriced_calls, r1.cost_usd, r1.complete) == (3, 1, 1, 0.002, False)
    assert ledger.run("run-2").cost_usd == 0.001 and ledger.run("run-2").complete
    assert ledger.run("never").calls == 0

"""Refresh a model registry from OpenRouter's public model list: the packaged
src/litkit/config/registry.yaml by default, or a pipeline's own registry (the file named
by LITKIT_REGISTRY) given as the first argument.

For every OpenRouter model in the registry: prices (USD per token -> per 1k
tokens), structured-output support (`supported_parameters`: `structured_outputs`
-> json_schema, `response_format` only -> json_object, neither -> prompt_only)
and temperature support are updated in place. Models no longer in the list are
removed and reported. Every other field (model_id, temperature, max_tokens,
extra settings) is kept as written.

Add a model by adding an entry with at least `provider` and `model_id`, then
run this script:

    uv run python tools/refresh_models.py [registry.yaml]
"""

import datetime
import sys
from pathlib import Path

import httpx
import yaml

default = Path(__file__).resolve().parents[1] / "src" / "litkit" / "config" / "registry.yaml"
path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
catalog = {m["id"]: m for m in httpx.get("https://openrouter.ai/api/v1/models", timeout=60).json()["data"]}

models, removed = {}, []
for name, entry in yaml.safe_load(path.read_text())["models"].items():
    if entry.get("provider") != "openrouter":
        models[name] = entry
        continue
    info = catalog.get(entry["model_id"])
    if info is None:
        removed.append(f"{name} ({entry['model_id']})")
        continue
    params = set(info.get("supported_parameters", []))
    entry = {
        "provider": entry["provider"],
        "model_id": entry["model_id"],
        "temperature": entry.get("temperature", 0.0),
        "max_tokens": entry.get("max_tokens", 8192),
        **{k: v for k, v in entry.items() if k not in {
            "provider", "model_id", "temperature", "max_tokens", "cost_per_1k_input_usd",
            "cost_per_1k_output_usd", "structured_output", "supports_temperature"}},
        "cost_per_1k_input_usd": round(float(info["pricing"]["prompt"]) * 1000, 10),
        "cost_per_1k_output_usd": round(float(info["pricing"]["completion"]) * 1000, 10),
        "structured_output": "json_schema" if "structured_outputs" in params
        else "json_object" if "response_format" in params else "prompt_only",
        "supports_temperature": "temperature" in params,
    }
    models[name] = entry

header = (
    "# Model registry. Add a model by adding an entry (provider, model_id, temperature,\n"
    "# max_tokens), then refresh with `uv run python tools/refresh_models.py [this file]`.\n"
    "# Pipelines add their own models in a file named by LITKIT_REGISTRY.\n"
    f"# Refreshed from the OpenRouter model list on {datetime.date.today()}: prices (USD per 1k\n"
    "# tokens), structured_output (json_schema = strict schema via response_format,\n"
    "# json_object, or prompt_only) and supports_temperature.\n"
)
path.write_text(header + yaml.safe_dump({"models": models}, sort_keys=False, allow_unicode=True))
print(f"wrote {path} with {len(models)} models")
for r in removed:
    print(f"REMOVED (not in the OpenRouter model list): {r}", file=sys.stderr)

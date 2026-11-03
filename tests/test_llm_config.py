from litkit import llm


def test_pipeline_can_add_models_and_providers(tmp_path, monkeypatch):
    (tmp_path / "models.yaml").write_text(
        "models:\n  iu_gpt:\n    provider: iu\n    model_id: gpt-5-mini\n"
    )
    (tmp_path / "providers.yaml").write_text(
        "providers:\n  iu:\n    base_url: https://iu.example/v1\n    api_key_env: IU_AI_KEY\n"
    )
    monkeypatch.setenv("LITKIT_REGISTRY", str(tmp_path / "models.yaml"))
    monkeypatch.setenv("LITKIT_PROVIDERS", str(tmp_path / "providers.yaml"))
    llm.load_models.cache_clear()
    llm.load_providers.cache_clear()
    try:
        assert llm.get_model("iu_gpt").provider == "iu"
        assert "claude_haiku_4_5" in llm.load_models()  # packaged entries are kept
        assert {"iu", "openrouter"} <= llm.load_providers().keys()
    finally:
        llm.load_models.cache_clear()
        llm.load_providers.cache_clear()

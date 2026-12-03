from tests.test_cli_provider_payloads import ANTHROPIC_KEY, _assert_no_credentials, _invoke, completion

def test_provider_error_cannot_echo_an_environment_key_into_artifacts(
    tmp_path, monkeypatch, completion,
):
    source = tmp_path / "numbers.csv"
    source.write_text("amount\n1\n2\n3\n", encoding="utf-8")

    def auth_error(**kwargs):
        completion.append(kwargs)
        raise RuntimeError(f"Provider rejected credential {kwargs['api_key']}")

    monkeypatch.setattr("saturn.llm.gateway._completion", auth_error)
    data, html = _invoke(tmp_path, ["analyze", str(source), "--llm", "anthropic"])
    assert data["meta"]["row_count"] == 3
    assert data["insights"]["errors"]
    assert {call["api_key"] for call in completion} == {ANTHROPIC_KEY}
    _assert_no_credentials(data, html, completion)


def test_provider_errors_redact_all_configured_credentials(tmp_path, monkeypatch, completion):
    source = tmp_path / "slices.csv"
    source.write_text("slice,amount\na,1\na,2\nb,8\nb,9\n", encoding="utf-8")
    names = (
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
        "XAI_API_KEY", "MISTRAL_API_KEY", "HF_TOKEN", "GROQ_API_KEY", "COHERE_API_KEY",
        "PERPLEXITY_API_KEY", "OLLAMA_API_KEY", "HUGGINGFACE_API_KEY", "CO_API_KEY",
        "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_IDENTITY_TOKEN", "HUGGING_FACE_HUB_TOKEN",
        "MISTRAL_AZURE_API_KEY", "PERPLEXITYAI_API_KEY", "PALM_API_KEY", "VERTEXAI_CREDENTIALS",
        "GOOGLE_APPLICATION_CREDENTIALS", "ANTHROPIC_IDENTITY_TOKEN_FILE",
    )
    # The OpenAI key is a prefix of the Anthropic key and contains regex metacharacters.
    credentials = ["test.echo+", "test.echo+long", *(f"secret-for-{name}" for name in names[2:])]
    for name, key in zip(names, credentials):
        monkeypatch.setenv(name, key)

    def auth_error(**kwargs):
        raise RuntimeError("Provider echoed " + " ".join(credentials))

    monkeypatch.setattr("saturn.llm.gateway._completion", auth_error)
    data, html = _invoke(tmp_path, [
        "compare", str(source), "--by", "slice", "--values", "a,b", "--llm", "anthropic",
    ])

    errors = data["insights"]["errors"]
    assert errors
    expected = "Provider echoed " + " ".join(["[redacted]"] * len(names))
    assert all(error["message"] == expected for error in errors)
    assert expected in html
    assert all(key not in html for key in credentials)


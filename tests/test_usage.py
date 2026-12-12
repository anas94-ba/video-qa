from types import SimpleNamespace

from app.gemini import usage_from


def response(prompt=0, candidates=0, thoughts=None):
    meta = SimpleNamespace(prompt_token_count=prompt, candidates_token_count=candidates,
                           thoughts_token_count=thoughts)
    return SimpleNamespace(usage_metadata=meta)


def test_thinking_tokens_count_as_output():
    usage = usage_from(response(prompt=1200, candidates=80, thoughts=300))
    assert usage == {"input_tokens": 1200, "output_tokens": 380, "thinking_tokens": 300}


def test_missing_thinking_count_is_zero():
    assert usage_from(response(prompt=10, candidates=5))["output_tokens"] == 5


def test_response_without_metadata_gives_zeros():
    assert usage_from(SimpleNamespace()) == {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}

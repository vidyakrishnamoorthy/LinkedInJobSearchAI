import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover - pre-1.0 SDK
    OpenAI = None  # type: ignore

try:
    import openai as legacy_openai  # type: ignore
except Exception:
    legacy_openai = None  # type: ignore


_client: Optional["OpenAI"] = None
if OpenAI is not None:
    try:
        _client = OpenAI()
    except TypeError as exc:  # handles unexpected kwargs such as proxies
        _client = None
        if legacy_openai is not None:
            legacy_openai.api_key = os.getenv("OPENAI_API_KEY")

elif legacy_openai is not None:
    legacy_openai.api_key = os.getenv("OPENAI_API_KEY")


def _call_modern(question: str) -> str:
    assert _client is not None  # nosec - guarded by caller
    response = _client.responses.create(
        model="gpt-4o-mini",
        input=question,
        temperature=0.2,
    )
    return response.output_text


def _call_legacy(question: str) -> str:
    if legacy_openai is None:
        raise RuntimeError("No compatible OpenAI SDK is installed.")
    completion = legacy_openai.ChatCompletion.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[
            {"role": "system", "content": "You are a concise career coach."},
            {"role": "user", "content": question},
        ],
    )
    return completion["choices"][0]["message"]["content"]


def model_client(question: str) -> str:
    if _client is not None:
        return _call_modern(question)
    return _call_legacy(question)

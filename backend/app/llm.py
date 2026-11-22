"""LLM client: Groq first, Gemini fallback (both OpenAI-compatible, both free tier).
`structured()` returns a validated Pydantic object, re-prompting with the validation error on failure."""
import json
import logging
from typing import TypeVar

from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, ValidationError

from app.config import get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _providers(fast: bool, prefer: str | None = None) -> list[tuple[str, AsyncOpenAI, str]]:
    s = get_settings()
    out = []
    if s.groq_api_key:
        out.append(("groq", AsyncOpenAI(api_key=s.groq_api_key, base_url="https://api.groq.com/openai/v1"),
                    s.groq_fast_model if fast else s.groq_model))
    if s.gemini_api_key:
        out.append(("gemini", AsyncOpenAI(api_key=s.gemini_api_key,
                                          base_url="https://generativelanguage.googleapis.com/v1beta/openai/"),
                    s.gemini_model))
    if not out:
        raise RuntimeError("No LLM key configured (GROQ_API_KEY / GEMINI_API_KEY)")
    return sorted(out, key=lambda p: p[0] != prefer)  # preferred provider first, others as fallback


async def chat(messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False,
               fast: bool = False, temperature: float = 0.2, prefer: str | None = None):
    """Returns (message, model_name). Falls through providers on API errors (rate limits, outages)."""
    last_err = None
    for name, client, model in _providers(fast, prefer):
        try:
            kw = {"model": model, "messages": messages, "temperature": temperature}
            if tools:
                kw["tools"] = tools
            if json_mode:
                kw["response_format"] = {"type": "json_object"}
            resp = await client.chat.completions.create(**kw)
            return resp.choices[0].message, f"{name}/{model}"
        except APIError as e:
            log.warning("LLM provider %s failed: %s", name, e)
            last_err = e
    raise RuntimeError(f"all LLM providers failed: {last_err}")


async def structured(system: str, user: str, schema: type[T], fast: bool = False, retries: int = 2,
                     prefer: str | None = None) -> tuple[T, str]:
    sys = (f"{system}\n\nRespond with ONLY a JSON object matching this JSON Schema:\n"
           f"{json.dumps(schema.model_json_schema())}")
    messages = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
    for attempt in range(retries + 1):
        msg, model = await chat(messages, json_mode=True, fast=fast, prefer=prefer)
        try:
            return schema.model_validate_json(msg.content or ""), model
        except ValidationError as e:
            log.info("structured output invalid (attempt %d): %s", attempt + 1, e.errors()[:3])
            messages += [{"role": "assistant", "content": msg.content},
                         {"role": "user", "content": f"That JSON failed validation: {e}. Return corrected JSON only."}]
    raise ValueError(f"could not get valid {schema.__name__} after {retries + 1} attempts")

import json
import re
from typing import Any, Dict

try:
    from openai import OpenAI
except ImportError:
    OpenAI = Any

MAX_RETRIES = 2


def _sanitize_json_text(text: str) -> str:
    # Remove control characters that break strict JSON parsing,
    # but keep standard whitespace (\n, \r, \t).
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)


def extract_json_from_text(text: str) -> Dict[str, Any]:
    if not text:
        raise ValueError("Empty response received from model.")
    text = _sanitize_json_text(text.strip())
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Model response did not contain JSON.")
        return json.loads(text[start : end + 1], strict=False)


class BaseAgent:
    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    def ask_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        last_error = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.client.responses.create(
                    model=self.model,
                    input=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                return extract_json_from_text(response.output_text)
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                if attempt < MAX_RETRIES:
                    print(f"      [retry {attempt}/{MAX_RETRIES}] Bad JSON from model, retrying...", flush=True)
        raise last_error

    @staticmethod
    def dump_json(data: Any) -> str:
        return json.dumps(data, ensure_ascii=True, indent=2)

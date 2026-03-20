import json
from typing import Any, Dict

try:
    from openai import OpenAI
except ImportError:
    OpenAI = Any


def extract_json_from_text(text: str) -> Dict[str, Any]:
    if not text:
        raise ValueError("Empty response received from model.")
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Model response did not contain JSON.")
        return json.loads(text[start : end + 1])


class BaseAgent:
    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    def ask_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return extract_json_from_text(response.output_text)

    @staticmethod
    def dump_json(data: Any) -> str:
        return json.dumps(data, ensure_ascii=True, indent=2)

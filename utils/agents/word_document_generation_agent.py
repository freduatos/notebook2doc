from typing import Any, Dict

from utils.agents.base_agent import BaseAgent


class WordDocumentGenerationAgent(BaseAgent):
    def run(self, analysis: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
        system_prompt = (
            "You are a Word document generation agent. "
            "Write complete section content based on analysis and plan. "
            "Return strict JSON only."
        )
        user_prompt = f"""
Generate detailed report content from the analysis and plan.
Write in clear business+technical style.
Return JSON with this exact shape:
{{
  "title": "...",
  "subtitle": "...",
  "sections": [
    {{
      "heading": "...",
      "paragraphs": ["...", "..."],
      "bullets": ["...", "..."]
    }}
  ],
  "appendix": [
    {{
      "heading": "...",
      "items": ["...", "..."]
    }}
  ]
}}

Analysis:
{self.dump_json(analysis)}

Plan:
{self.dump_json(plan)}
"""
        return self.ask_json(system_prompt=system_prompt, user_prompt=user_prompt)

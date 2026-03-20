from typing import Any, Dict

from utils.agents.base_agent import BaseAgent


class PlanningAgent(BaseAgent):
    def run(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        system_prompt = (
            "You are a planning agent for technical documentation. "
            "Create a detailed, practical Word-document plan from analysis. "
            "Return strict JSON only."
        )
        user_prompt = f"""
Using the notebook analysis below, produce a document plan.
Return JSON with this exact shape:
{{
  "document_title": "...",
  "audience": "...",
  "objective": "...",
  "sections": [
    {{
      "heading": "...",
      "purpose": "...",
      "key_points": ["...", "..."]
    }}
  ],
  "appendix_items": ["...", "..."]
}}

Notebook analysis:
{self.dump_json(analysis)}
"""
        return self.ask_json(system_prompt=system_prompt, user_prompt=user_prompt)

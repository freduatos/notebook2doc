from typing import Any, Dict, List

from utils.agents.base_agent import BaseAgent


class FigureDescriptionAgent(BaseAgent):
    def run(self, analysis: Dict[str, Any], figure_metadata: List[Dict[str, Any]]) -> Dict[str, Any]:
        system_prompt = (
            "You are a figure interpretation agent for ML reports. "
            "Write detailed but concise explanations for each figure. "
            "Return strict JSON only."
        )
        user_prompt = f"""
Given notebook analysis and figure metadata, return JSON with this exact shape:
{{
  "figures": [
    {{
      "figure_id": "...",
      "title": "...",
      "description": "...",
      "discussion": "...",
      "business_recommendation": "..."
    }}
  ]
}}

Analysis:
{self.dump_json(analysis)}

Figure metadata:
{self.dump_json(figure_metadata)}
"""
        return self.ask_json(system_prompt=system_prompt, user_prompt=user_prompt)

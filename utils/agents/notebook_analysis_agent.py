from typing import Any, Dict

from utils.agents.base_agent import BaseAgent


class NotebookAnalysisAgent(BaseAgent):
    def run(self, notebook_context: str) -> Dict[str, Any]:
        system_prompt = (
            "You are a notebook analysis agent. "
            "Read notebook content and extract structured details. "
            "Return strict JSON only."
        )
        user_prompt = f"""
Analyze this notebook and return JSON with this exact shape:
{{
  "project_title": "...",
  "problem_background": "...",
  "why_this_model": "...",
  "dataset_summary": "...",
  "data_preparation_steps": ["...", "..."],
  "training_steps": ["...", "..."],
  "evaluation_metrics": ["...", "..."],
  "figures_found": ["...", "..."],
  "discussion_points": ["...", "..."],
  "code_highlights": [
    {{"label": "...", "snippet": "..."}}
  ]
}}

Notebook content:
{notebook_context}
"""
        return self.ask_json(system_prompt=system_prompt, user_prompt=user_prompt)

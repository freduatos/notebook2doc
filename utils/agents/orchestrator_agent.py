from typing import Any, Dict

try:
    from openai import OpenAI
except ImportError:
    OpenAI = Any

from utils.agents.figure_description_agent import FigureDescriptionAgent
from utils.agents.notebook_analysis_agent import NotebookAnalysisAgent
from utils.agents.planning_agent import PlanningAgent
from utils.agents.word_document_generation_agent import WordDocumentGenerationAgent


class OrchestratorAgent:
    def __init__(self, client: OpenAI, model: str, figure_model: str | None = None) -> None:
        self.analysis_agent = NotebookAnalysisAgent(client=client, model=model)
        self.planning_agent = PlanningAgent(client=client, model=model)
        self.word_agent = WordDocumentGenerationAgent(client=client, model=model)
        self.figure_desc_agent = FigureDescriptionAgent(client=client, model=figure_model or model)

    def run(self, notebook_context: str) -> Dict[str, Any]:
        analysis = self.analysis_agent.run(notebook_context=notebook_context)
        plan = self.planning_agent.run(analysis=analysis)
        content = self.word_agent.run(analysis=analysis, plan=plan)
        return {"analysis": analysis, "plan": plan, "content": content}

import argparse
import os
import sys
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from utils.agents.orchestrator_agent import OrchestratorAgent
from utils.pipeline.doc_renderer import render_docx, write_debug_json
from utils.pipeline.notebook_assets import (
    build_notebook_context,
    execute_notebook_and_collect_assets,
    load_notebook_cells,
)


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    default_notebook = project_root / "data" / "model_lifecycle_churn.ipynb"
    default_output = project_root / "result" / "model_lifecycle_churn_documentation.docx"

    parser = argparse.ArgumentParser(
        description="Generate detailed Word documentation from a Jupyter notebook using an agentic workflow."
    )
    parser.add_argument(
        "--notebook",
        default=str(default_notebook),
        help="Path to input notebook (.ipynb)",
    )
    parser.add_argument(
        "--output",
        default=str(default_output),
        help="Path to output Word file (.docx)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "gpt-5"),
        help="OpenAI model to use",
    )
    args = parser.parse_args()

    if OpenAI is None:
        print("ERROR: 'openai' package is not installed.")
        print("Install it with: pip install openai")
        return 1

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY is not set.")
        print("Set your environment variable and retry.")
        return 1

    notebook_path = Path(args.notebook).resolve()
    output_docx = Path(args.output).resolve()
    output_docx.parent.mkdir(parents=True, exist_ok=True)

    if not notebook_path.exists():
        print(f"ERROR: Notebook not found: {notebook_path}")
        return 1

    try:
        cells = load_notebook_cells(notebook_path)
        notebook_context = build_notebook_context(cells)

        client = OpenAI(api_key=api_key)
        orchestrator = OrchestratorAgent(client=client, model=args.model)
        result = orchestrator.run(notebook_context=notebook_context)

        execution_assets = execute_notebook_and_collect_assets(
            notebook_path=notebook_path,
            output_dir=output_docx.parent,
        )
        figure_metadata = execution_assets["figure_metadata"]
        figure_descriptions = orchestrator.figure_desc_agent.run(
            analysis=result["analysis"],
            figure_metadata=figure_metadata,
        )

        result["figure_metadata"] = figure_metadata
        result["figure_descriptions"] = figure_descriptions
        result["execution_results"] = execution_assets["execution_results"]
        result["executed_notebook_path"] = execution_assets["executed_notebook_path"]

        render_docx(
            output_docx=output_docx,
            result=result,
            figure_metadata=figure_metadata,
            figure_descriptions=figure_descriptions,
        )
        write_debug_json(output_dir=output_docx.parent, result=result)

        print("Documentation generation succeeded.")
        print(f"Notebook: {notebook_path}")
        print(f"Executed notebook: {execution_assets['executed_notebook_path']}")
        print(f"Word document: {output_docx}")
        print(f"Agent debug JSON: {output_docx.parent / 'agent_outputs.json'}")
        return 0
    except Exception as exc:
        print("ERROR: Generation failed.")
        print(type(exc).__name__, str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())

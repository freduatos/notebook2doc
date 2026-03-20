import asyncio
import base64
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4


def load_notebook_cells(notebook_path: Path) -> List[Dict[str, Any]]:
    with notebook_path.open("r", encoding="utf-8") as f:
        notebook = json.load(f)
    return notebook.get("cells", [])


def build_notebook_context(cells: List[Dict[str, Any]], max_chars: int = 16000) -> str:
    chunks: List[str] = []
    for idx, cell in enumerate(cells):
        cell_type = cell.get("cell_type", "unknown")
        source = "".join(cell.get("source", []))
        source = source.strip()
        if not source:
            continue
        chunks.append(f"[Cell {idx} | {cell_type}]\n{source}\n")
    context = "\n".join(chunks)
    if len(context) > max_chars:
        return context[:max_chars] + "\n\n[Truncated for token/length safety]"
    return context


def _extract_markdown_heading(markdown_text: str) -> str:
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or "General"
    return "General"


def _short_code_title(code: str, fallback: str) -> str:
    for line in code.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped[:80]
    return fallback


def execute_notebook_and_collect_assets(
    notebook_path: Path, output_dir: Path, verbose: bool = True
) -> Dict[str, Any]:
    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError as exc:
        raise RuntimeError(
            "Missing notebook execution dependencies. Install with: "
            "pip install nbformat nbclient"
        ) from exc

    # Avoid noisy warning during read; we normalize missing IDs immediately after.
    if verbose:
        print("      reading notebook file...", flush=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Cell is missing an id field.*")
        with notebook_path.open("r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)

    # Future-proof notebooks: ensure every cell has an ID.
    for cell in nb.get("cells", []):
        if not cell.get("id"):
            cell["id"] = uuid4().hex[:8]

    # Avoid zmq/tornado warning on Windows Proactor loop.
    if sys.platform.startswith("win") and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    if verbose:
        print("      executing notebook cells...", flush=True)
    client = NotebookClient(
        nb=nb,
        timeout=1200,
        kernel_name="python3",
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    client.execute()

    executed_notebook_path = output_dir / f"{notebook_path.stem}_executed.ipynb"
    with executed_notebook_path.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    if verbose:
        print(f"      saved executed notebook: {executed_notebook_path}", flush=True)

    figures_dir = output_dir / "generated_figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    figure_metadata: List[Dict[str, Any]] = []
    execution_results: List[Dict[str, Any]] = []
    current_section = "General"
    figure_count = 0

    for cell_index, cell in enumerate(nb.cells):
        cell_type = cell.get("cell_type", "unknown")
        source = "".join(cell.get("source", ""))

        if cell_type == "markdown":
            current_section = _extract_markdown_heading(source)
            continue

        if cell_type != "code":
            continue

        outputs = cell.get("outputs", [])
        code_title = _short_code_title(source, fallback=f"Code cell {cell_index}")
        text_chunks: List[str] = []

        for output in outputs:
            output_type = output.get("output_type", "")
            if output_type == "stream":
                text_chunks.append(output.get("text", ""))
            elif output_type in {"execute_result", "display_data"}:
                data = output.get("data", {})
                if "text/plain" in data:
                    plain = data["text/plain"]
                    text_chunks.append("".join(plain) if isinstance(plain, list) else str(plain))
            elif output_type == "error":
                err = " ".join(output.get("traceback", [])) or output.get("evalue", "Execution error")
                text_chunks.append(err)

            data = output.get("data", {})
            image_b64 = data.get("image/png")
            if image_b64:
                figure_count += 1
                image_bytes = base64.b64decode(image_b64)
                image_path = figures_dir / f"figure_{figure_count:02d}_cell_{cell_index}.png"
                with image_path.open("wb") as img_f:
                    img_f.write(image_bytes)

                figure_metadata.append(
                    {
                        "figure_id": f"fig_{figure_count:02d}",
                        "title": f"{current_section} - {code_title}",
                        "image_path": str(image_path),
                        "stats": {
                            "cell_index": cell_index,
                            "section_hint": current_section,
                        },
                    }
                )

        output_excerpt = "\n".join(text_chunks).strip()
        if output_excerpt:
            execution_results.append(
                {
                    "cell_index": cell_index,
                    "section_hint": current_section,
                    "code_title": code_title,
                    "output_excerpt": output_excerpt[:1200],
                }
            )

    if verbose:
        print(
            f"      extracted {len(figure_metadata)} figures and {len(execution_results)} result snippets",
            flush=True,
        )

    return {
        "executed_notebook_path": str(executed_notebook_path),
        "figure_metadata": figure_metadata,
        "execution_results": execution_results,
    }

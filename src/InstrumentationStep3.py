"""
Third instrumentation step: generate instrumented code and write results to disk.

This module provides functions for step 3 of the pipeline:
- Generating instrumented Java code via LLM
- Writing both original and instrumented versions to .results folder
"""

import json
from pathlib import Path

from langchain_core.prompts import PromptTemplate
from analysis_logger import get_current_run_index, log_llm_output


def get_code_generation_prompt():
    """Return the LLM prompt template for code instrumentation."""
    return PromptTemplate.from_template(
        "Given the Java file and instrumentation plan, generate the complete instrumented version of the file. "
        "For each plan entry, add two System.out.println lines: "
        "one immediately before the target statement and one immediately after. "
        "Use: System.out.println(\"[TIMING] \" + System.currentTimeMillis()); "
        "Preserve all other code exactly as-is, maintaining original formatting and structure. "
        "Return the complete instrumented file as plain Java code (no markdown, no fencing).\n\n"
        "File path: {relative_path}\n"
        "Instrumentation plan (JSON array): {plan_json}\n"
        "Original file contents:\n"
        "{file_contents}\n"
    )


def llm_generate_instrumented_code(file_path, plan, get_llm_fn):
    """
    Ask the LLM to generate the instrumented version of the Java file.

    Args:
        file_path: Absolute or relative path to the Java file.
        plan: List of dicts with keys method, line_number, target_statement.
        get_llm_fn: Callable that returns the LLM instance.

    Returns:
        The raw LLM response string (expected to contain the instrumented Java code).
    """
    repo_root = Path(__file__).resolve().parent.parent
    path = Path(file_path)

    try:
        relative_path = path.relative_to(repo_root)
    except ValueError:
        relative_path = path

    file_contents = path.read_text(encoding="utf-8", errors="replace")
    prompt_chain = get_code_generation_prompt() | get_llm_fn()
    return prompt_chain.invoke(
        {
            "relative_path": str(relative_path),
            "plan_json": json.dumps(plan),
            "file_contents": file_contents,
        }
    )


def _ensure_results_folder():
    """
    Create the per-run .results folder structure if it does not exist.

    Returns:
        Path to the current run directory under .results.
    """
    results_root = Path(__file__).resolve().parent.parent / ".results"
    run_root = results_root / f"run-{get_current_run_index()}"
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "original").mkdir(exist_ok=True)
    (run_root / "instrumented").mkdir(exist_ok=True)
    return run_root


def write_results(file_path, instrumented_code, original_code):
    """
    Write original and instrumented versions to the current run folder.

    Preserves the directory structure from jsoup-working.

    Args:
        file_path: Original file path (absolute).
        instrumented_code: String containing the instrumented Java code.
        original_code: String containing the original Java code.
    """
    results_root = _ensure_results_folder()
    path = Path(file_path)

    try:
        jsoup_root = Path(__file__).resolve().parent.parent / "jsoup-working"
        rel_path = path.relative_to(jsoup_root)
    except ValueError:
        rel_path = path.name

    original_file = results_root / "original" / rel_path
    original_file.parent.mkdir(parents=True, exist_ok=True)
    original_file.write_text(original_code, encoding="utf-8")

    instrumented_file = results_root / "instrumented" / rel_path
    instrumented_file.parent.mkdir(parents=True, exist_ok=True)
    instrumented_file.write_text(instrumented_code, encoding="utf-8")

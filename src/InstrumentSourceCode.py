import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
import re
import threading
from urllib import error, request

try:
    from langchain_core.language_models.llms import LLM
    from langchain_core.prompts import PromptTemplate
except ImportError as exc:
    raise RuntimeError(
        "LangChain is required for InstrumentSourceCode.py. "
        "Install with: pip install langchain-core"
    ) from exc

from analysis_logger import log_llm_output

OLLAMA_CLOUD_URL = os.getenv("OLLAMA_CLOUD_URL", "https://ollama.com/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "glm-5:cloud")
OLLAMA_API_KEY_ENV_VAR = "OLLAMA_API_KEY"
REQUEST_TIMEOUT_SECONDS = 600
STRUCTURE_PREVIEW_LIMIT = 2000

# Debug shortcut: set to True to run method extraction on TokenQueueTest.java only.
TOKEN_QUEUE_ONLY = True

# When True, the LLM is explicitly instructed that it must return at least one method to instrument.
FORCE_INSTRUMENT = True

_LANGCHAIN_LLM_INSTANCE = None
_LANGCHAIN_LLM_LOCK = threading.Lock()

TEST_FILE_IDENTIFICATION_PROMPT = PromptTemplate.from_template(
    "You are given the file structure for the jsoup-working repository. "
    "Identify likely Java test files and test classes. "
    "Return strict JSON with the fields: test_files (array of repo-relative file paths) "
    "and test_classes (array of class names).\n\n"
    "Repository structure:\n"
    "{structure}\n"
)

_METHOD_EXTRACTION_PROMPT_BASE = (
    "Given the Java file below, identify only the method names that are high-priority for review. "
    "Select methods that are complex or difficult to understand, and methods that may significantly impact performance. "
    "Also prioritize methods with one or more of these signals: high branching/deep nesting, large method bodies, nested loops, heavy I/O or regex usage in loops, expensive allocations, synchronization/lock contention, recursion, or broad side effects on shared state. "
)

_METHOD_EXTRACTION_PROMPT_FORCE = (
    "You must return at least one method to instrument — do not return an empty list. "
    "If no method clearly stands out, choose the most complex or longest method available. "
)

METHOD_EXTRACTION_PROMPT = PromptTemplate.from_template(
    _METHOD_EXTRACTION_PROMPT_BASE
    + (_METHOD_EXTRACTION_PROMPT_FORCE if FORCE_INSTRUMENT else "")
    + "Return strict JSON with this schema: "
    "{{\"file\": string, \"methods\": [string]}}.\n\n"
    "File path: {relative_path}\n"
    "File contents:\n"
    "{file_contents}\n"
)

STATEMENT_SELECTION_PROMPT = PromptTemplate.from_template(
    "Given the Java file and selected methods, choose at least one concrete statement inside each method "
    "where we should add timing logs. "
    "For each chosen statement provide its 1-based line number in the file and the exact statement text. "
    "Return strict JSON with this schema: "
    "{{\"file\": string, \"plans\": [{{\"method\": string, \"line_number\": int, \"target_statement\": string}}]}}. "
    "Include at least one plan entry for every method provided.\n\n"
    "File path: {relative_path}\n"
    "Selected methods (JSON array): {methods_json}\n"
    "File contents:\n"
    "{file_contents}\n"
)


class OllamaCloudLangChainLLM(LLM):
    model_name: str = OLLAMA_MODEL
    cloud_url: str = OLLAMA_CLOUD_URL
    timeout_seconds: int = REQUEST_TIMEOUT_SECONDS

    @property
    def _llm_type(self):
        return "ollama_cloud_langchain"

    def _call(self, prompt, stop=None, run_manager=None, **kwargs):
        del stop
        del run_manager
        del kwargs

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        api_key = get_ollama_api_key()
        http_request = request.Request(
            self.cloud_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        with request.urlopen(http_request, timeout=self.timeout_seconds) as response:
            response_body = response.read().decode("utf-8")

        parsed = json.loads(response_body)
        return parsed.get("response", "")


def get_langchain_ollama_llm():
    global _LANGCHAIN_LLM_INSTANCE

    if _LANGCHAIN_LLM_INSTANCE is not None:
        return _LANGCHAIN_LLM_INSTANCE

    with _LANGCHAIN_LLM_LOCK:
        if _LANGCHAIN_LLM_INSTANCE is None:
            _LANGCHAIN_LLM_INSTANCE = OllamaCloudLangChainLLM()

    return _LANGCHAIN_LLM_INSTANCE


# return from system environment variable, raise issue if it does not exist
def get_ollama_api_key():
    api_key = os.getenv(OLLAMA_API_KEY_ENV_VAR)
    if not api_key:
        raise RuntimeError(
            f"Missing required environment variable: {OLLAMA_API_KEY_ENV_VAR}"
        )
    return api_key

# Send the prompt to an OLLAMA cloud model using a given api key. Returns the response, or raises an exception if the request fails.
def send_ollama_message(prompt, task_name):
    llm = get_langchain_ollama_llm()
    try:
        return llm.invoke(prompt)
    except error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{task_name} failed with HTTP {exc.code}: {details}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"{task_name} could not reach Ollama: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"{task_name} failed with unexpected error: {exc}") from exc

# This file contains code to send requests to an LLM to analyze source code files, and to log the responses.
def _extract_json_object(text):
    text = text.strip()
    if text.startswith("{"):
        return text

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        return match.group(0)

    raise ValueError("Could not find JSON object in LLM response")


def llm_identify_methods_in_file(file_path):
    repo_root = Path(__file__).resolve().parent.parent
    path = Path(file_path)

    try:
        relative_path = path.relative_to(repo_root)
    except ValueError:
        relative_path = path

    file_contents = path.read_text(encoding="utf-8", errors="replace")
    prompt_chain = METHOD_EXTRACTION_PROMPT | get_langchain_ollama_llm()
    return prompt_chain.invoke(
        {
            "relative_path": str(relative_path),
            "file_contents": file_contents,
        }
    )


def llm_identify_statements_in_methods(file_path, methods):
    repo_root = Path(__file__).resolve().parent.parent
    path = Path(file_path)

    try:
        relative_path = path.relative_to(repo_root)
    except ValueError:
        relative_path = path

    file_contents = path.read_text(encoding="utf-8", errors="replace")
    prompt_chain = STATEMENT_SELECTION_PROMPT | get_langchain_ollama_llm()
    return prompt_chain.invoke(
        {
            "relative_path": str(relative_path),
            "methods_json": json.dumps(methods),
            "file_contents": file_contents,
        }
    )


def _parse_methods_from_response(response):
    parsed = json.loads(_extract_json_object(response))
    methods = parsed.get("methods", [])
    if not isinstance(methods, list):
        return []

    normalized = []
    for method in methods:
        if isinstance(method, str) and method.strip():
            normalized.append(method.strip())

    return normalized


# This will get the repo structure so the LLM can identify test files first.
def _build_repo_structure(repo_root):
    lines = []
    root_name = repo_root.name

    for current_dir, dir_names, file_names in os.walk(repo_root):
        relative = Path(current_dir).relative_to(repo_root)
        depth = len(relative.parts)
        indent = "  " * depth

        if depth == 0:
            lines.append(f"{root_name}/")
        else:
            lines.append(f"{indent}{Path(current_dir).name}/")

        dir_names.sort()
        file_names.sort()

        for file_name in file_names:
            lines.append(f"{indent}  {file_name}")

        if len(lines) >= STRUCTURE_PREVIEW_LIMIT:
            lines.append("  ... (truncated)")
            break

    return "\n".join(lines)


def identify_jsoup_test_files_with_llm():
    repo_root = Path(__file__).resolve().parent.parent
    jsoup_repo_path = repo_root / "jsoup-working"

    if not jsoup_repo_path.exists():
        raise RuntimeError(f"Could not find repository path: {jsoup_repo_path}")

    structure = _build_repo_structure(jsoup_repo_path)
    prompt_chain = TEST_FILE_IDENTIFICATION_PROMPT | get_langchain_ollama_llm()
    return prompt_chain.invoke(
        {
            "structure": structure,
        }
    )


def run_pre_concurrency_analysis():
    try:
        response = identify_jsoup_test_files_with_llm()
        parsed = json.loads(_extract_json_object(response))
        test_files = parsed.get("test_files", [])

        log_llm_output(
            task_name="identify_jsoup_test_files_with_llm",
            model_name=OLLAMA_MODEL,
            prompt="Identify test files in jsoup-working",
            response=response,
        )

        if not isinstance(test_files, list):
            raise RuntimeError("LLM response field 'test_files' is not a list")

        repo_root = Path(__file__).resolve().parent.parent
        jsoup_repo_path = repo_root / "jsoup-working"
        absolute_test_files = [jsoup_repo_path / path for path in test_files]
        return [path for path in absolute_test_files if path.is_file()]
    except Exception as exc:
        log_llm_output(
            task_name="identify_jsoup_test_files_with_llm",
            model_name=OLLAMA_MODEL,
            prompt="Failed to run jsoup test-file identification pre-step",
            error_message=str(exc),
        )
        return []

# This specifies one worker action: analyze one file and log the response.
def llm_file_analysis(file_path, thread_index):
    threading.current_thread().name = f"thread_{thread_index}"
    file_name = str(file_path)

    try:
        method_result = llm_identify_methods_in_file(file_path)
        log_llm_output(
            task_name="identify_methods_in_file",
            model_name=OLLAMA_MODEL,
            prompt=f"Extract methods from file: {file_name}",
            response=method_result,
        )

        methods = _parse_methods_from_response(method_result)
        if not methods:
            log_llm_output(
                task_name="identify_statements_in_methods",
                model_name=OLLAMA_MODEL,
                prompt=f"Select statements for instrumentation in file: {file_name}",
                error_message="No methods identified; skipped statement selection",
            )
            return

        statement_result = llm_identify_statements_in_methods(file_path, methods)
        log_llm_output(
            task_name="identify_statements_in_methods",
            model_name=OLLAMA_MODEL,
            prompt=(
                f"Select at least one statement per method for instrumentation in file: {file_name}; "
                f"methods={json.dumps(methods)}"
            ),
            response=statement_result,
        )
    except Exception as exc:
        log_llm_output(
            task_name="identify_methods_and_statements_in_file",
            model_name=OLLAMA_MODEL,
            prompt=(
                f"Extract methods and select statements for instrumentation in file: {file_name}"
            ),
            error_message=str(exc),
        )


def _worker_loop(work_queue, thread_index):
    while True:
        try:
            file_path = work_queue.get_nowait()
        except Empty:
            return

        llm_file_analysis(file_path, thread_index)


# This code will concurrently send requests to an LLM, each with a file and a prompt, and will log the response.
def run_concurrently(files):
    if not files:
        log_llm_output(
            task_name="identify_methods_in_file",
            model_name=OLLAMA_MODEL,
            prompt="No files were available for concurrent method extraction",
            error_message="No files to process",
        )
        return

    work_queue = Queue()
    for file_path in files:
        work_queue.put(file_path)

    worker_count = min(len(files), 8)
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="thread") as executor:
        futures = [
            executor.submit(_worker_loop, work_queue, thread_index)
            for thread_index in range(1, worker_count + 1)
        ]

        for future in futures:
            future.result()


def _resolve_token_queue_test_file():
    """Return the absolute path to PositionTest.java inside jsoup-working, or None if not found."""
    repo_root = Path(__file__).resolve().parent.parent
    matches = list((repo_root / "jsoup-working").rglob("PositionTest.java"))
    return matches[0] if matches else None


if __name__ == "__main__":
    if TOKEN_QUEUE_ONLY:
        target = _resolve_token_queue_test_file()
        if target is None:
            raise RuntimeError("Could not find TokenQueueTest.java inside jsoup-working/")
        test_files = [target]
    else:
        test_files = run_pre_concurrency_analysis()

    run_concurrently(test_files)

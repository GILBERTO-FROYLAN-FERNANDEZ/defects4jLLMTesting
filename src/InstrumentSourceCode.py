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
from InstrumentationStep3 import (
    llm_generate_instrumented_code,
    write_results,
)

"""
The flow is generally something like this:

- First, we statically get the repo structure and get all of the file names.
- We feed that into an llm prompt and ask it to identify the test files
    - we will put those test files in a pool

- Then we start up min (8, num_files) threads
    - each thread will do the following:
    - It will take a test file from a pool, and prompt an LLM to do 3 things:
        - select methods that would be valuable to instrument
        - select statements within those methods to instrument (put logging statements around them)
        - Generate the modified file with the instrumentation specified. Put these files a separate .results/instrumented directory and put copies of the original in .results/original directory.

In total, the LLM calls are as follows:
- 1 to get the test files / files of interest
- 3 For each file 
	- 1 prompt to select methods
	- 1 prompt to select statements within those methods
	- 1 prompt to generate teh instrumented code
"""

OLLAMA_CLOUD_URL = os.getenv("OLLAMA_CLOUD_URL", "https://ollama.com/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "glm-5:cloud")
OLLAMA_API_KEY_ENV_VAR = "OLLAMA_API_KEY"
REQUEST_TIMEOUT_SECONDS = 600
STRUCTURE_PREVIEW_LIMIT = 2000

# Debug shortcut: set to True to run method extraction on PositionTest.java only.
TOKEN_QUEUE_ONLY = False

# When True, the LLM is explicitly instructed that it must return at least one method to instrument.
FORCE_INSTRUMENT = False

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
    "where we should add timing logs. Make this decision based on high-impact or high-cost statements, or "
    "lines which are the focus of the testing method.\n"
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
        """Return the LangChain LLM type identifier for this implementation."""
        return "ollama_cloud_langchain"

    def _call(self, prompt, stop=None, run_manager=None, **kwargs):
        """
        Send a prompt to the Ollama Cloud API and return the model's response text.

        Args:
            prompt: The text prompt to send to the model.
            stop: Unused; required by the LangChain LLM interface.
            run_manager: Unused; required by the LangChain LLM interface.
            **kwargs: Additional keyword arguments are ignored.

        Returns:
            The response string from the model.

        Raises:
            RuntimeError: If the OLLAMA_API_KEY environment variable is not set.
            urllib.error.HTTPError: If the API returns a non-200 status code.
        """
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
    """
    Return the shared singleton OllamaCloudLangChainLLM instance.

    The instance is created on first call and reused for all subsequent calls.
    Thread-safe via a module-level lock.

    Returns:
        The singleton OllamaCloudLangChainLLM instance.
    """
    global _LANGCHAIN_LLM_INSTANCE

    if _LANGCHAIN_LLM_INSTANCE is not None:
        return _LANGCHAIN_LLM_INSTANCE

    with _LANGCHAIN_LLM_LOCK:
        if _LANGCHAIN_LLM_INSTANCE is None:
            _LANGCHAIN_LLM_INSTANCE = OllamaCloudLangChainLLM()

    return _LANGCHAIN_LLM_INSTANCE

def get_ollama_api_key():
    """
    Read and return the Ollama API key from the environment.

    Returns:
        The API key string from the OLLAMA_API_KEY environment variable.

    Raises:
        RuntimeError: If the OLLAMA_API_KEY environment variable is not set or is empty.
    """
    api_key = os.getenv(OLLAMA_API_KEY_ENV_VAR)
    if not api_key:
        raise RuntimeError(
            f"Missing required environment variable: {OLLAMA_API_KEY_ENV_VAR}"
        )
    return api_key

def run_pre_concurrency_analysis():
    """
    Run the pre-concurrency LLM step to discover jsoup test files.

    Calls identify_jsoup_test_files_with_llm(), parses the JSON response, logs
    the result, and returns a list of absolute Paths for test files that exist
    on disk. On any failure the error is logged and an empty list is returned
    so the main pipeline can continue gracefully.

    Returns:
        A list of Path objects for discovered test files that exist on disk.
        Returns an empty list if the LLM step fails or finds no files.
    """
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

def llm_file_analysis(file_path, thread_index):
    """
    Perform the full LLM analysis pipeline for a single Java file.

    This is the core worker action executed by each thread. It runs three
    sequential LangChain steps:

    1. Method identification — asks the LLM which methods in the file are
       high-priority for instrumentation and logs the result.
    2. Statement selection — for each identified method, asks the LLM to
       choose at least one statement and record its line number. This step
       is skipped (and logged as such) if step 1 returns no methods.
    3. Code generation — uses the instrumentation plan from step 2 to generate
       the instrumented Java code and writes both original and instrumented
       versions to .results folder. Skipped if step 2 returns no plan.

    All results and errors are written to the analysis log via log_llm_output.

    Args:
        file_path: Path to the Java file to analyse.
        thread_index: Integer index of the calling worker thread, used to
            label the thread for log correlation.
    """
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

        # Step 3: Code generation and file writing
        plan = _parse_instrumentation_plan(statement_result)
        if not plan:
            log_llm_output(
                task_name="generate_instrumented_code",
                model_name=OLLAMA_MODEL,
                prompt=f"Generate instrumented code for file: {file_name}",
                error_message="No instrumentation plan from step 2; skipped code generation",
            )
            return

        instrumented_result = llm_generate_instrumented_code(
            file_path, plan, get_langchain_ollama_llm
        )
        original_code = file_path.read_text(encoding="utf-8", errors="replace")
        write_results(file_path, instrumented_result, original_code)

        log_llm_output(
            task_name="generate_instrumented_code",
            model_name=OLLAMA_MODEL,
            prompt=(
                f"Generate instrumented code for file: {file_name}; "
                f"plan={json.dumps(plan)}"
            ),
            response=instrumented_result,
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

def run_concurrently(files):
    """
    Process a list of Java files concurrently using a thread pool.

    Distributes files across up to 8 worker threads, each running _worker_loop.
    If ``files`` is empty, logs an error and returns immediately. Blocks until
    all worker threads have finished.

    Args:
        files: A list of Path objects representing Java files to analyse.
    """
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

def _worker_loop(work_queue, thread_index):
    """
    Continuously dequeue and analyse files until the work queue is empty.

    Calls llm_file_analysis() for each file dequeued. Returns as soon as the
    queue raises Empty, signalling that all work has been claimed.

    Args:
        work_queue: A Queue containing file Path objects to process.
        thread_index: Integer index passed through to llm_file_analysis for
            thread-labelling purposes.
    """
    while True:
        try:
            file_path = work_queue.get_nowait()
        except Empty:
            return

        llm_file_analysis(file_path, thread_index)

def send_ollama_message(prompt, task_name):
    """
    Send a prompt to the Ollama cloud model and return the response text.

    Args:
        prompt: The text prompt to send to the model.
        task_name: A human-readable label used in error messages to identify the calling task.

    Returns:
        The model's response string.

    Raises:
        RuntimeError: On HTTP errors, network errors, or any other unexpected failure.
    """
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

def identify_jsoup_test_files_with_llm():
    """
    Use the LLM to identify test files in the jsoup-working repository.

    Builds a directory-tree preview of the jsoup-working folder, sends it to
    the LLM via TEST_FILE_IDENTIFICATION_PROMPT, and returns the raw response.
    The response is expected to be a JSON object with the schema
    ``{"test_files": [str], "test_classes": [str]}``.

    Returns:
        The raw LLM response string.

    Raises:
        RuntimeError: If the jsoup-working directory does not exist.
    """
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

def llm_identify_methods_in_file(file_path):
    """
    Ask the LLM to identify high-priority methods in a Java source file.

    Reads the file at ``file_path``, builds a prompt via METHOD_EXTRACTION_PROMPT,
    and invokes the LangChain LLM chain. Returns the raw response string from the
    model, which should be a JSON object matching the schema
    ``{"file": str, "methods": [str]}``.

    Args:
        file_path: Absolute or relative path to the Java file to analyse.

    Returns:
        The raw LLM response string (expected to contain a JSON object).
    """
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
    """
    Ask the LLM to select instrumentation points inside each of the given methods.

    For each method in ``methods``, the LLM chooses at least one statement and
    returns its 1-based line number together with the exact statement text.
    The raw response should match the schema
    ``{"file": str, "plans": [{"method": str, "line_number": int, "target_statement": str}]}``.

    Args:
        file_path: Absolute or relative path to the Java file that contains the methods.
        methods: List of method name strings previously identified by the LLM.

    Returns:
        The raw LLM response string (expected to contain a JSON object).
    """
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

def _extract_json_object(text):
    """
    Extract the first JSON object from an arbitrary text string.

    LLM responses often include prose or markdown fences around the JSON payload.
    This function strips that wrapper and returns only the raw JSON object string.

    Args:
        text: Raw text that contains (or is) a JSON object.

    Returns:
        A string containing the JSON object.

    Raises:
        ValueError: If no JSON object can be found in the input text.
    """
    text = text.strip()
    if text.startswith("{"):
        return text

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        return match.group(0)

    raise ValueError("Could not find JSON object in LLM response")

def _parse_methods_from_response(response):
    """
    Parse and normalise the list of method names from an LLM method-extraction response.

    Extracts the JSON object from the raw response text and returns the ``methods``
    array as a list of stripped, non-empty strings. Returns an empty list if the
    field is missing or is not a list.

    Args:
        response: Raw text response from the LLM (may include markdown fencing).

    Returns:
        A list of method name strings. May be empty if the LLM found no methods.
    """
    parsed = json.loads(_extract_json_object(response))
    methods = parsed.get("methods", [])
    if not isinstance(methods, list):
        return []

    normalized = []
    for method in methods:
        if isinstance(method, str) and method.strip():
            normalized.append(method.strip())

    return normalized

def _parse_instrumentation_plan(response):
    """
    Parse the instrumentation plan from an LLM statement-selection response.

    Extracts the JSON object from the raw response text and returns the
    ``plans`` array. Each element should be a dict with keys
    ``method``, ``line_number``, and ``target_statement``. Returns an empty
    list if the field is missing or is not a list. For backward compatibility,
    also accepts ``instrumentation_plan``.

    Args:
        response: Raw text response from the LLM (may include markdown fencing).

    Returns:
        A list of dicts representing the instrumentation plan. May be empty.
    """
    parsed = json.loads(_extract_json_object(response))
    plan = parsed.get("plans")
    if plan is None:
        plan = parsed.get("instrumentation_plan", [])
    if not isinstance(plan, list):
        return []

    return plan

def _build_repo_structure(repo_root):
    """
    Build a human-readable directory-tree string for the given repository root.

    Walks the directory tree under ``repo_root`` and formats it as an indented
    listing. Output is capped at STRUCTURE_PREVIEW_LIMIT lines to avoid
    exceeding LLM context limits.

    Args:
        repo_root: A Path object pointing to the root of the repository.

    Returns:
        A newline-joined string representing the directory tree.
    """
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

def _resolve_token_queue_test_file():
    """
    Locate PositionTest.java inside the jsoup-working directory.

    Note:
        The function name is kept for backward compatibility with earlier
        debugging workflows that targeted TokenQueueTest.java.

    Used by the TOKEN_QUEUE_ONLY debug shortcut to run the pipeline against a
    single known test file instead of discovering all test files via the LLM.

    Returns:
        The absolute Path to PositionTest.java if found, otherwise None.
    """
    repo_root = Path(__file__).resolve().parent.parent
    matches = list((repo_root / "jsoup-working").rglob("PositionTest.java"))
    return matches[0] if matches else None


if __name__ == "__main__":
    if TOKEN_QUEUE_ONLY:
        target = _resolve_token_queue_test_file()
        if target is None:
            raise RuntimeError("Could not find PositionTest.java inside jsoup-working/")
        test_files = [target]
    else:
        test_files = run_pre_concurrency_analysis()

    run_concurrently(test_files)

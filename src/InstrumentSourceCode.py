import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
import re
import threading
from urllib import error, request

from analysis_logger import log_llm_output

OLLAMA_CLOUD_URL = os.getenv("OLLAMA_CLOUD_URL", "https://ollama.com/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "glm-5:cloud")
OLLAMA_API_KEY_ENV_VAR = "OLLAMA_API_KEY"
REQUEST_TIMEOUT_SECONDS = 600
STRUCTURE_PREVIEW_LIMIT = 2000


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
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    api_key = get_ollama_api_key()
    http_request = request.Request(
        OLLAMA_CLOUD_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with request.urlopen(http_request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            response_body = response.read().decode("utf-8")
    except error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{task_name} failed with HTTP {exc.code}: {details}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"{task_name} could not reach Ollama: {exc}") from exc

    parsed = json.loads(response_body)
    return parsed.get("response", "")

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
    prompt = (
        "Given the Java file below, identify the method names declared in this file. "
        "Return strict JSON with this schema: "
        "{\"file\": string, \"methods\": [string]}.\n\n"
        f"File path: {relative_path}\n"
        "File contents:\n"
        f"{file_contents}\n"
    )

    return send_ollama_message(prompt, f"identify_methods_in_file:{relative_path}")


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
    prompt = (
        "You are given the file structure for the jsoup-working repository. "
        "Identify likely Java test files and test classes. "
        "Return strict JSON with the fields: test_files (array of repo-relative file paths) "
        "and test_classes (array of class names).\n\n"
        "Repository structure:\n"
        f"{structure}\n"
    )

    return send_ollama_message(prompt, "identify_jsoup_test_files_with_llm")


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
        result = llm_identify_methods_in_file(file_path)
        log_llm_output(
            task_name="identify_methods_in_file",
            model_name=OLLAMA_MODEL,
            prompt=f"Extract methods from file: {file_name}",
            response=result,
        )
    except Exception as exc:
        log_llm_output(
            task_name="identify_methods_in_file",
            model_name=OLLAMA_MODEL,
            prompt=f"Extract methods from file: {file_name}",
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


if __name__ == "__main__":
    test_files = run_pre_concurrency_analysis()
    run_concurrently(test_files)

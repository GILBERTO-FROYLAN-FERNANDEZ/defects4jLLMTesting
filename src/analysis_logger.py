import json
import threading
import atexit
from datetime import datetime, timezone
from pathlib import Path

_log_lock = threading.Lock()
_run_log_path = None
_has_written_entries = False
_is_finalized = False


def _format_entry_two_lines(entry):
    first_line_fields = {
        "timestamp_utc": entry["timestamp_utc"],
        "thread": entry["thread"],
        "task": entry["task"],
        "model": entry["model"],
        "prompt": entry["prompt"],
    }
    second_line_fields = {
        "response": entry["response"],
        "error": entry["error"],
    }

    first_line = json.dumps(first_line_fields, ensure_ascii=False)
    second_line = json.dumps(second_line_fields, ensure_ascii=False)

    # Merge two compact JSON objects into one object with exactly two lines.
    return f"{{{first_line[1:-1]},\n    {second_line[1:]}"


def _get_log_path():
    repo_root = Path(__file__).resolve().parent.parent
    log_dir = repo_root / ".analysis"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def _get_or_create_run_log_path():
    global _run_log_path
    global _has_written_entries
    global _is_finalized

    if _run_log_path is not None:
        return _run_log_path

    log_dir = _get_log_path()
    existing_indices = []
    for path in log_dir.glob("log_*"):
        suffix = path.name[4:]
        if suffix.isdigit():
            existing_indices.append(int(suffix))

    next_index = max(existing_indices, default=0) + 1

    while True:
        candidate = log_dir / f"log_{next_index}"
        try:
            # Reserve the file name for this run.
            with candidate.open("x", encoding="utf-8") as handle:
                handle.write("[\n")
            _run_log_path = candidate
            _has_written_entries = False
            _is_finalized = False
            return _run_log_path
        except FileExistsError:
            next_index += 1


def get_current_run_index():
    """
    Return the numeric run index associated with the current process log file.

    The value matches the ``n`` in ``.analysis/log_n`` and is stable for the
    lifetime of the process.
    """
    with _log_lock:
        log_path = _get_or_create_run_log_path()

    suffix = log_path.name[4:]
    return int(suffix)


def _finalize_run_log():
    global _is_finalized

    with _log_lock:
        if _is_finalized or _run_log_path is None:
            return

        with _run_log_path.open("a", encoding="utf-8") as handle:
            if _has_written_entries:
                handle.write("\n]\n")
            else:
                handle.write("]\n")

        _is_finalized = True


def log_llm_output(task_name, model_name, prompt, response=None, error_message=None):
    global _has_written_entries

    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "thread": threading.current_thread().name,
        "task": task_name,
        "model": model_name,
        "prompt": prompt,
        "response": response,
        "error": error_message,
    }

    # Guard each append so concurrent workers never interleave writes.
    with _log_lock:
        log_path = _get_or_create_run_log_path()
        line = _format_entry_two_lines(entry)

        with log_path.open("a", encoding="utf-8") as handle:
            if _has_written_entries:
                handle.write(",\n")
            handle.write(line)

        _has_written_entries = True


atexit.register(_finalize_run_log)

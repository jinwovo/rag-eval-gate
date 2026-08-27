"""Where rankings come from — HTTP, a subprocess, or a file already on disk.

The evaluation, the statistics and the gate do not care how a ranking was produced, and
tying them to one API shape is what keeps most eval harnesses locked to the repository
they were born in. Three adapters cover essentially everything:

* `HttpBackend` — a URL template plus a small field map, for a service that answers JSON.
  No assumption about the route, the parameter names, or where the hits sit in the body.
* `CommandBackend` — runs any command and reads JSON from its stdout. A retrieval system
  written in Go, Rust, TypeScript or a notebook is one shell line away from being gated.
* `RunFileBackend` — a TREC run file, the format the IR community already exchanges. Rank
  a corpus once, evaluate it many times, with no service running at all.

All three return the same thing: `Hit` objects in rank order.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Hit", "Backend", "HttpBackend", "CommandBackend", "RunFileBackend",
           "BackendError", "build_backend"]


class BackendError(RuntimeError):
    """A ranking could not be obtained — distinct from a query legitimately scoring zero."""


@dataclass(frozen=True)
class Hit:
    """One retrieved item. `score` is optional; only calibration needs it."""

    doc_id: str
    score: float | None = None


class Backend:
    """Anything that can rank documents for a query."""

    def search(self, query: str, mode: str) -> list[Hit]:      # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


def _dig(payload, path: str):
    """Follow a dotted path into nested dicts/lists — `results`, `data.hits`, `hits.hits`."""
    current = payload
    for part in path.split("."):
        if part == "":
            continue
        if isinstance(current, list):
            try:
                current = current[int(part)]
                continue
            except (ValueError, IndexError) as e:
                raise BackendError(f"cannot index list with '{part}' in path '{path}'") from e
        if not isinstance(current, dict) or part not in current:
            available = list(current)[:8] if isinstance(current, dict) else type(current).__name__
            raise BackendError(f"path '{path}': no '{part}' — found {available}")
        current = current[part]
    return current


@dataclass
class HttpBackend(Backend):
    """A search service that answers JSON.

    `url_template` is formatted with `query` (already percent-encoded) and `mode`, so any
    route shape works:

        http://localhost:8080/api/search?q={query}&mode={mode}
        https://api.example.com/v2/retrieve?text={query}&strategy={mode}&k=10

    `results_path` locates the hit list in the response body and `id_field` / `score_field`
    name the keys inside a hit, so no particular schema is assumed. A hit may also be a
    bare string, in which case it is the document id.
    """

    url_template: str
    results_path: str = "results"
    id_field: str = "docId"
    score_field: str | None = "score"
    timeout: float = 120.0
    attempts: int = 3
    headers: dict[str, str] = field(default_factory=dict)

    def search(self, query: str, mode: str) -> list[Hit]:
        url = self.url_template.format(query=urllib.parse.quote(query), mode=mode)
        payload = self._get(url)
        rows = _dig(payload, self.results_path)
        if not isinstance(rows, list):
            raise BackendError(f"'{self.results_path}' is {type(rows).__name__}, not a list")
        return [self._hit(row, url) for row in rows]

    def _hit(self, row, url: str) -> Hit:
        if isinstance(row, str):
            return Hit(row)
        if not isinstance(row, dict):
            raise BackendError(f"hit is {type(row).__name__}, expected object or string")
        if self.id_field not in row:
            raise BackendError(f"hit has no '{self.id_field}' — keys: {list(row)[:8]} ({url})")
        score = row.get(self.score_field) if self.score_field else None
        return Hit(str(row[self.id_field]), float(score) if score is not None else None)

    def _get(self, url: str):
        last: Exception | None = None
        for attempt in range(self.attempts):
            try:
                request = urllib.request.Request(
                    url, headers={"User-Agent": "rag-eval-gate", **self.headers})
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last = e
                if attempt + 1 < self.attempts:
                    time.sleep(2 ** attempt)
        raise BackendError(f"{url}: failed after {self.attempts} attempts ({last})") from last


@dataclass
class CommandBackend(Backend):
    """Runs a command and reads JSON from its stdout.

    The escape hatch that makes the language of your retrieval system irrelevant:

        rag-eval-gate eval gold.jsonl \\
            --backend command \\
            --command './my-retriever --query {query} --mode {mode} --json'

    `{query}` and `{mode}` are substituted as single shell-quoted arguments, so a query
    containing spaces, quotes or a semicolon is passed through as one argument rather than
    reinterpreted by the shell.
    """

    command_template: str
    results_path: str = "results"
    id_field: str = "docId"
    score_field: str | None = "score"
    timeout: float = 120.0

    def search(self, query: str, mode: str) -> list[Hit]:
        command = self.command_template.format(query=shlex.quote(query),
                                               mode=shlex.quote(mode))
        try:
            finished = subprocess.run(shlex.split(command), capture_output=True, text=True,
                                      timeout=self.timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise BackendError(f"{command}: {e}") from e
        if finished.returncode != 0:
            tail = (finished.stderr or "").strip()[-400:]
            raise BackendError(f"exit {finished.returncode}: {command}\n{tail}")
        try:
            payload = json.loads(finished.stdout)
        except json.JSONDecodeError as e:
            raise BackendError(f"{command}: stdout is not JSON ({e})") from e
        rows = _dig(payload, self.results_path)
        http = HttpBackend("", self.results_path, self.id_field, self.score_field)
        return [http._hit(row, command) for row in rows]


@dataclass
class RunFileBackend(Backend):
    """A TREC run file: `query_id Q0 doc_id rank score run_name`, whitespace separated.

    The format the IR community already exchanges results in, so a corpus can be ranked
    once — offline, on a GPU, in whatever language — and evaluated as often as needed with
    nothing running. Queries are addressed by id, so the gold set must supply ids too;
    `--mode` is ignored, since a run file holds exactly one system's output.

    Lines are sorted by the rank column when present, and otherwise kept in file order.
    """

    path: str | Path
    _by_query: dict[str, list[Hit]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        try:
            text = Path(self.path).read_text(encoding="utf-8")
        except OSError as e:
            # Surfaced as a backend error so the CLI exits 2 (a usage problem) rather than
            # 1 (a gate breach) — the two mean very different things to a CI job.
            raise BackendError(f"cannot read run file {self.path}: {e}") from e
        staged: dict[str, list[tuple[int, Hit]]] = {}
        for number, line in enumerate(text.splitlines(), 1):
            parts = line.split()
            if not parts or line.lstrip().startswith("#"):
                continue
            if len(parts) < 3:
                raise BackendError(f"{self.path}:{number}: expected at least 3 columns")
            query_id, doc_id = parts[0], parts[2]
            rank = _maybe_int(parts[3]) if len(parts) > 3 else None
            score = _maybe_float(parts[4]) if len(parts) > 4 else None
            staged.setdefault(query_id, []).append(
                (rank if rank is not None else len(staged.get(query_id, [])), Hit(doc_id, score)))
        self._by_query = {q: [hit for _, hit in sorted(rows, key=lambda r: r[0])]
                          for q, rows in staged.items()}

    def search(self, query: str, mode: str) -> list[Hit]:
        if query not in self._by_query:
            raise BackendError(f"{self.path}: no rankings for query id '{query}'. "
                               "A run file is addressed by query id — does the gold set "
                               "supply ids matching it?")
        return self._by_query[query]

    @property
    def query_ids(self) -> list[str]:
        return list(self._by_query)


def _maybe_int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _maybe_float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def build_backend(kind: str, **options) -> Backend:
    """Construct a backend from CLI-shaped options, ignoring the ones it does not take."""
    if kind == "http":
        return HttpBackend(
            url_template=options["url_template"],
            results_path=options.get("results_path", "results"),
            id_field=options.get("id_field", "docId"),
            score_field=options.get("score_field", "score"),
            timeout=options.get("timeout", 120.0),
        )
    if kind == "command":
        return CommandBackend(
            command_template=options["command"],
            results_path=options.get("results_path", "results"),
            id_field=options.get("id_field", "docId"),
            score_field=options.get("score_field", "score"),
            timeout=options.get("timeout", 120.0),
        )
    if kind == "run-file":
        return RunFileBackend(options["run_file"])
    raise BackendError(f"unknown backend '{kind}' — expected http, command or run-file")

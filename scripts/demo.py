"""Keyless demo: the whole stack with FAKE models, then two users asking the same question.

    uv run python scripts/demo.py          # build, start, run the demo, leave it running
    uv run python scripts/demo.py --down   # remove the demo's containers, networks and volumes

Needs Docker with Compose v2.24.4 or newer and uv; no account, API key or GPU. No language model
runs: a deterministic stand-in answers every model call, so this shows the plumbing and the
permissions, not answer quality. It only ever touches the Compose project `rag-harness-demo`.
Missing files under secrets/ are created; existing ones are never changed or printed.

Exit status: 0 every expectation held (or --down succeeded), 1 an expectation did not hold,
2 the stack could not be built, started or reached.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import jwt

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "rag-harness-demo"
COMPOSE_FILES = ("docker-compose.yml", "docker-compose.demo.yml")
APP_URL = "http://127.0.0.1:58100"
TENANT = "demo"
BUILD_TIMEOUT_SECONDS = 1800
START_TIMEOUT_SECONDS = 420
INGEST_TIMEOUT_SECONDS = 90
FAKE_NOTICE = (
    "THE MODELS IN THIS DEMO ARE FAKE: no language model runs. It shows the plumbing and the "
    "permissions, not answer quality."
)


@dataclass(frozen=True)
class Document:
    doc_id: str
    classification: str
    department: str | None
    text: str
    marker: str  # a word found only in this document: it must never reach a user who cannot read it


@dataclass(frozen=True)
class User:
    name: str
    clearance: str
    departments: tuple[str, ...]
    roles: tuple[str, ...]
    can_read: frozenset[str] = frozenset()


QUESTION = "What is the travel budget limit for a conference trip?"
DOCUMENTS = (
    Document(
        "travel-policy",
        "internal",
        None,
        "Travel policy: the budget limit for a conference trip is 1500 euros per person.",
        "1500 euros",
    ),
    Document(
        "acquisition-travel-freeze",
        "confidential",
        None,
        "Travel budget freeze: from May the limit for a conference trip is zero, "
        "because of the Larkspur acquisition.",
        "Larkspur",
    ),
    Document(
        "finance-travel-forecast",
        "internal",
        "finance",
        "Finance forecast: the travel budget limit for a conference trip drops to the Heron tier.",
        "Heron",
    ),
)
EVERY_DOCUMENT = frozenset(document.doc_id for document in DOCUMENTS)
LIBRARIAN = User("librarian", "restricted", ("finance",), ("editor",), EVERY_DOCUMENT)
READERS = (
    User("dana", "confidential", ("finance",), ("reader",), EVERY_DOCUMENT),
    User("sam", "internal", ("sales",), ("reader",), frozenset({"travel-policy"})),
)


class DemoError(Exception):
    """The stack could not be built, started or reached."""


class ExpectationError(Exception):
    """The stack answered, but not as it must."""


def compose_command(*args: str) -> list[str]:
    """Every Compose call names the demo project and both files, and reads no .env file."""
    command = ["docker", "compose", "--project-name", PROJECT, "--env-file", os.devnull]
    for name in COMPOSE_FILES:
        command += ["--file", str(ROOT / name)]
    return [*command, "--profile", "dev", *args]


def child_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """Without COMPOSE_* variables, which could add files or profiles or rename the project."""
    return {key: value for key, value in environ.items() if not key.startswith("COMPOSE_")}


def run_compose(args: Sequence[str], *, timeout: int, step: str) -> str:
    try:
        done = subprocess.run(
            compose_command(*args),
            cwd=ROOT,
            env=child_environment(os.environ),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        raise DemoError("docker was not found; install Docker with Compose v2.24.4+") from None
    except subprocess.TimeoutExpired:
        raise DemoError(f"{step} did not finish within {timeout} s") from None
    if done.returncode != 0:
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-25:])
        raise DemoError(f"{step} failed (exit {done.returncode}):\n{tail}")
    return done.stdout


def ensure_secrets() -> None:
    """Create any missing secret file with the dev-secrets script (it never overwrites)."""
    path = ROOT / "scripts" / "make_dev_secrets.py"
    spec = importlib.util.spec_from_file_location("make_dev_secrets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ensure_secrets(ROOT / "secrets")


def start_stack() -> None:
    ensure_secrets()
    print("Building (the first run downloads images and can take several minutes)...", flush=True)
    run_compose(["build"], timeout=BUILD_TIMEOUT_SECONDS, step="the build")
    print("Starting and waiting for every service to be healthy...", flush=True)
    wait = ["up", "--detach", "--wait", "--wait-timeout", str(START_TIMEOUT_SECONDS)]
    try:
        run_compose(wait, timeout=START_TIMEOUT_SECONDS + 60, step="starting the stack")
    except DemoError as error:
        try:
            status = run_compose(["ps", "--all"], timeout=60, step="listing services")
        except DemoError:
            status = "(service list unavailable)"
        raise DemoError(
            f"{error}\n{status}\nSee a service's log with: docker compose -p {PROJECT} logs "
            "<service>\nIf secrets/ was recreated since the last run, the old volumes no longer "
            "match: run with --down first."
        ) from None


def token(secret: str, user: User, *, now: int) -> str:
    claims = {
        "sub": user.name,
        "tenant_id": TENANT,
        "clearance": user.clearance,
        "roles": list(user.roles),
        "department": list(user.departments),
        "iat": now,
        "exp": now + 900,
    }
    return jwt.encode(claims, secret, algorithm="HS256")


def checked(response: httpx.Response, status: int, what: str) -> dict:
    if response.status_code != status:
        raise ExpectationError(
            f"{what}: expected HTTP {status}, got {response.status_code}: {response.text[:300]}"
        )
    return response.json()


def ingest(client: httpx.Client, auth: dict[str, str], document: Document) -> None:
    form = {"classification": document.classification, "doc_id": document.doc_id}
    if document.department:
        form["department"] = document.department
    files = {"file": (f"{document.doc_id}.txt", document.text.encode(), "text/plain")}
    what = f"ingest {document.doc_id}"
    accepted = client.post("/api/v1/rag/ingest", headers=auth, data=form, files=files)
    job_id = checked(accepted, 202, what)["job_id"]
    deadline = time.monotonic() + INGEST_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        job = checked(client.get(f"/api/v1/rag/ingest/{job_id}", headers=auth), 200, what)
        if job["status"] == "completed":
            return
        if job["status"] == "failed":
            raise ExpectationError(f"{what} failed: {job['error']}")
        time.sleep(0.5)
    raise ExpectationError(f"{what} did not complete within {INGEST_TIMEOUT_SECONDS} s")


def answer_problems(user: User, body: Mapping, raw: str) -> list[str]:
    """What is wrong with `user`'s answer: it must use every document they may read, and no id or
    marker of any other document may appear anywhere in the response."""
    problems = []
    if body.get("status") != "answered":
        problems.append(f"status is {body.get('status')!r}, not 'answered'")
    for field in ("citations", "retrieved_doc_ids"):
        got = set(body.get(field) or ())
        if got != user.can_read:
            problems.append(f"{field} are {sorted(got)}, expected {sorted(user.can_read)}")
    if body.get("unknown_citations"):
        problems.append(f"unknown citations: {body['unknown_citations']}")
    answer = body.get("answer") or ""
    for document in DOCUMENTS:
        if document.doc_id in user.can_read:
            if document.marker not in answer:
                problems.append(f"the answer lacks the text of {document.doc_id}")
        elif document.doc_id in raw or document.marker in raw:
            problems.append(f"the response reveals {document.doc_id}")
    return [f"{user.name}: {problem}" for problem in problems]


def missing_id_for(doc_id: str) -> str:
    """An id of no document, the same length, so even Content-Length must match."""
    return "z" * len(doc_id)


def comparable_404(status: int, headers: Mapping[str, str], body: str, doc_id: str) -> tuple:
    """A response with the requested id masked and the clock header dropped."""
    kept = sorted((k.lower(), v) for k, v in headers.items() if k.lower() != "date")
    return status, kept, body.replace(doc_id, "<id>")


def check_hidden(client: httpx.Client, auth: dict[str, str], user: User, doc_id: str) -> None:
    """A document `user` may not read must look exactly like one that does not exist."""
    seen = []
    for requested in (doc_id, missing_id_for(doc_id)):
        got = client.get(f"/api/v1/rag/documents/{requested}", headers=auth)
        seen.append(comparable_404(got.status_code, got.headers, got.text, requested))
    hidden, missing = seen
    if hidden[0] != 404 or hidden != missing:
        raise ExpectationError(
            f"{user.name}: {doc_id} is distinguishable from a missing document "
            f"(HTTP {hidden[0]} and {missing[0]})"
        )


def run_scenario(client: httpx.Client, secret: str) -> None:
    def auth(user: User) -> dict[str, str]:
        return {"Authorization": f"Bearer {token(secret, user, now=int(time.time()))}"}

    print(f"\nIngesting {len(DOCUMENTS)} documents as '{LIBRARIAN.name}':")
    for document in DOCUMENTS:
        ingest(client, auth(LIBRARIAN), document)
        scope = f"department {document.department}" if document.department else "any department"
        print(f"  {document.doc_id}: {document.classification}, {scope}")

    print(f'\nBoth users now ask: "{QUESTION}"')
    for user in READERS:
        response = client.post("/api/v1/rag/query", headers=auth(user), json={"question": QUESTION})
        body = checked(response, 200, f"query as {user.name}")
        print(f"\n{user.name} (clearance {user.clearance}, {', '.join(user.departments)}):")
        print(f"  answer: {body.get('answer')}")
        print(f"  citations: {', '.join(sorted(body.get('citations') or ())) or '(none)'}")
        problems = answer_problems(user, body, response.text)
        if problems:
            raise ExpectationError("; ".join(problems))
        for document in DOCUMENTS:
            path = f"/api/v1/rag/documents/{document.doc_id}"
            if document.doc_id in user.can_read:
                checked(client.get(path, headers=auth(user)), 200, f"{user.name} reads {path}")
                print(f"  GET {document.doc_id}: 200")
            else:
                check_hidden(client, auth(user), user, document.doc_id)
                print(f"  GET {document.doc_id}: 404, identical to a missing document")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--down",
        action="store_true",
        help="stop the demo and delete its containers, networks and volumes (images are kept); "
        "without it the stack is left running after the demo",
    )
    args = parser.parse_args(argv)
    print(FAKE_NOTICE, flush=True)
    try:
        if args.down:
            run_compose(["down", "--volumes", "--remove-orphans"], timeout=300, step="teardown")
            print(f"Removed the {PROJECT} containers, networks and volumes.")
            return 0
        start_stack()
        secret = (ROOT / "secrets" / "jwt_secret").read_text(encoding="utf-8").strip()
        with httpx.Client(base_url=APP_URL, timeout=60, trust_env=False) as client:
            run_scenario(client, secret)
    except ExpectationError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    except (DemoError, httpx.HTTPError, OSError) as error:
        print(f"ERROR: {error or type(error).__name__}", file=sys.stderr)
        return 2
    print("\nOK: every expectation held (with FAKE models).")
    print(f"Still running at {APP_URL}. Stop it with: uv run python scripts/demo.py --down")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

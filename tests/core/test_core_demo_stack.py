"""The keyless demo stack (docker-compose.demo.yml): the merged graph, its fake-model Gateway config
and the pure logic of scripts/demo.py. No Docker: the two Compose files are merged here with the
rules Compose applies to the constructs they use, including `!override` and `!reset`."""

import copy
import importlib.util
import json
import re
import threading
import urllib.request
from pathlib import Path
from typing import Any

import jwt
import pytest
import yaml

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.loader import load_policy
from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.core.config import Settings
from rag_harness_service.core.safety import verify_citations, wrap_untrusted_context
from rag_harness_service.core.security.identity import Classification, Identity
from tests.core.test_core_gateway_config import CONFIG_PATH, LITELLM_DIR, lint_config, load
from tests.core.test_core_gateway_profiles import shape

ROOT = Path(__file__).resolve().parents[2]
FAKE_CONFIG = load(LITELLM_DIR / "config.fake.yaml")


def load_script(path: Path, name: str):
    import sys

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses looks the module up while it is being built
    spec.loader.exec_module(module)
    return module


demo = load_script(ROOT / "scripts" / "demo.py", "demo_script")
fake = load_script(ROOT / "docker" / "fake-upstream" / "server.py", "demo_fake_upstream")


# ---- merging the two Compose files --------------------------------------------------------------


class Override(list):
    pass


RESET = object()


class MergeLoader(yaml.SafeLoader):
    pass


MergeLoader.add_constructor(
    "!override", lambda loader, node: Override(loader.construct_sequence(node, deep=True))
)
MergeLoader.add_constructor("!reset", lambda loader, node: RESET)


def mount_target(item: Any) -> Any:
    return item.split(":")[1] if isinstance(item, str) and ":" in item else item


def merge(base: Any, over: Any, key: str = "") -> Any:
    if isinstance(over, Override):
        return list(over)
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for name, value in over.items():
            if value is RESET:
                out.pop(name, None)
            else:
                out[name] = merge(out[name], value, name) if name in out else value
        return out
    if isinstance(base, list) and isinstance(over, list) and key not in ("command", "test"):
        if key == "volumes":  # one mount per container path
            replaced = {mount_target(item) for item in over}
            return [item for item in base if mount_target(item) not in replaced] + over
        return base + [item for item in over if item not in base]
    return over


BASE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
OVERRIDE_TEXT = (ROOT / "docker-compose.demo.yml").read_text(encoding="utf-8")
MERGED = merge(BASE, yaml.load(OVERRIDE_TEXT, Loader=MergeLoader))
SERVICES = MERGED["services"]


def published(compose: dict[str, Any]) -> set[str]:
    return {
        port.rsplit(":", 1)[0]
        for service in compose["services"].values()
        for port in service.get("ports", [])
    }


def test_the_demo_shares_no_project_volume_network_port_or_image_tag_with_the_base_stack():
    assert MERGED["name"] == "rag-harness-demo" != BASE["name"]
    for section in ("volumes", "networks"):
        ours = {spec["name"] for spec in MERGED[section].values()}
        theirs = {spec["name"] for spec in BASE[section].values()}
        assert all(name.startswith("rag-harness-demo-") for name in ours), section
        assert not ours & theirs
    assert published(MERGED) and not published(MERGED) & published(BASE)
    assert all(port.startswith("127.0.0.1:") for port in published(MERGED))
    # Every base port was replaced, not appended to.
    assert all(len(service.get("ports", [])) <= 1 for service in SERVICES.values())
    tags = {s["image"] for s in SERVICES.values() if "build" in s}
    assert tags == {"rag-harness-service:demo"}


def test_the_fake_upstream_is_reachable_by_the_gateway_only():
    on_network = {n for n, s in SERVICES.items() if "fakeupstream" in s.get("networks", [])}
    assert on_network == {"gateway", "fake-upstream"}
    assert SERVICES["fake-upstream"]["networks"] == ["fakeupstream"]
    assert MERGED["networks"]["fakeupstream"]["internal"] is True
    assert "ports" not in SERVICES["fake-upstream"]
    depends = SERVICES["gateway"]["depends_on"]
    assert depends["fake-upstream"] == {"condition": "service_healthy"}
    assert depends["gateway-db"] == {"condition": "service_healthy"}


def test_the_fake_upstream_is_hardened_and_adds_no_image():
    service = SERVICES["fake-upstream"]
    assert service["image"] == SERVICES["app"]["image"]
    assert service["user"] == "10001:10001"
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert service["security_opt"] == ["no-new-privileges:true"]
    assert service["mem_limit"] and service["healthcheck"]["test"]
    assert not service.get("secrets") and not service.get("environment")
    assert service["volumes"] == [
        "./docker/fake-upstream/server.py:/srv/fake-upstream/server.py:ro"
    ]
    assert "--allow-non-loopback" in service["command"]


def test_the_gateway_needs_no_gateway_env_provider_key_or_host_route():
    gateway = SERVICES["gateway"]
    assert "env_file" not in gateway and "extra_hosts" not in gateway
    assert "env_file" not in SERVICES["app"]
    assert set(gateway["secrets"]) == {
        "gateway_master_key",
        "gateway_salt_key",
        "gateway_db_password",
    }
    environment = gateway["environment"]
    file_env = set(environment["GATEWAY_FILE_ENV"].split())
    assert {k for k in environment if k.endswith("_FILE")} == {f"{n}_FILE" for n in file_env}
    required = set(environment["GATEWAY_REQUIRED_ENV"].split())
    refs = set(re.findall(r"os\.environ/([A-Z_]+)", json.dumps(FAKE_CONFIG)))
    assert refs <= required <= file_env | set(environment)
    for name in ("CHAT_API_KEY", "EMBEDDING_API_KEY"):
        assert environment[name] == "fake-placeholder-not-a-secret"
    mounts = {mount_target(v): v.split(":")[0] for v in gateway["volumes"]}
    assert mounts["/app/config.yaml"] == "./docker/litellm/config.fake.yaml"
    assert len(gateway["volumes"]) == 2


# ---- the fake-model Gateway config --------------------------------------------------------------


def test_the_fake_config_passes_the_config_lint_and_matches_the_real_shape():
    assert lint_config(FAKE_CONFIG) == []
    assert shape(FAKE_CONFIG) == shape(load(CONFIG_PATH))
    assert [e["model_name"] for e in FAKE_CONFIG["model_list"]] == ["fast", "smart", "embed"]


def test_every_model_id_says_fake_and_is_served_by_the_fake_upstream():
    command = SERVICES["fake-upstream"]["command"]
    flags = dict(item.split("=", 1) for item in command if "=" in item)
    for entry in FAKE_CONFIG["model_list"]:
        served = entry["litellm_params"]["model"].removeprefix("openai/")
        kind = "embed" if entry["model_info"]["mode"] == "embedding" else "chat"
        assert served == flags[f"--{kind}-model"] and "FAKE" in served
        assert "FAKE" in entry["model_info"]["id"]
    assert int(flags["--embed-dim"]) == 1024  # the width of the real profile's embedding model


# ---- the fake's cited answers -------------------------------------------------------------------


def chunk(doc_id: str, text: str) -> dict[str, Any]:
    return {"doc_id": doc_id, "chunk_id": f"{doc_id}:0", "score": 0.5, "text": text}


def test_the_fake_cites_exactly_the_passages_of_the_real_context_block():
    chunks = [chunk("a", "Alpha [not-a-citation] text\nsecond line."), chunk("b.1", "x" * 500)]
    prompt = f"{wrap_untrusted_context(chunks)}\n\nQuestion: what?"

    answer = fake._answer(prompt)

    check = verify_citations(answer, {"a", "b.1"})
    assert check.cited_doc_ids == ("a", "b.1") and check.verified
    assert answer.startswith("FAKE ANSWER (no model ran")
    assert "Alpha (not-a-citation) text second line." in answer
    assert "x" * fake.QUOTE_CHARS in answer and "x" * (fake.QUOTE_CHARS + 1) not in answer


def test_the_fake_answers_over_http_with_the_quoted_form():
    server = fake.build_server(port=0, embed_dim=8)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        content = wrap_untrusted_context([chunk("doc-1", "Hello.")])
        body = {"model": "fake-chat", "messages": [{"role": "user", "content": content}]}
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        request = urllib.request.Request(url, data=json.dumps(body).encode())
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=5) as response:
            reply = json.load(response)["choices"][0]["message"]["content"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert reply.endswith('"Hello." [doc-1]')


def test_the_fake_still_echoes_a_message_without_context():
    assert fake._answer("hello   world") == "FAKE ANSWER: hello world"
    assert fake._answer("<untrusted_context>\n</untrusted_context>").startswith("FAKE ANSWER: <")


# ---- scripts/demo.py ----------------------------------------------------------------------------


def identity(user) -> Identity:
    return Identity(
        tenant_id=demo.TENANT,
        user_id=user.name,
        clearance=Classification(user.clearance),
        roles=frozenset(user.roles),
        departments=frozenset(user.departments),
    )


@pytest.mark.parametrize("user", [demo.LIBRARIAN, *demo.READERS], ids=lambda u: u.name)
def test_the_expected_visibility_is_what_the_real_policy_says(user):
    scope = PolicyEngine(load_policy("builtin:default")).scope_for(identity(user))
    visible = {
        d.doc_id
        for d in demo.DOCUMENTS
        if scope.allows(DocAttributes(Classification(d.classification), d.department))
    }
    assert visible == user.can_read


def test_the_scenario_restricts_by_both_classification_and_department():
    dana, sam = demo.READERS
    hidden = [d for d in demo.DOCUMENTS if d.doc_id not in sam.can_read]
    assert {d.classification for d in hidden} >= {"confidential"}
    assert {d.department for d in hidden} >= {"finance"}
    assert dana.can_read == demo.EVERY_DOCUMENT > sam.can_read
    for document in demo.DOCUMENTS:
        assert [d for d in demo.DOCUMENTS if document.marker in d.text] == [document]
        assert document.marker not in demo.QUESTION
        assert len(document.text) <= fake.QUOTE_CHARS


@pytest.mark.parametrize("user", demo.READERS, ids=lambda u: u.name)
def test_the_demo_question_clears_the_low_confidence_review(user):
    """The approval step stays on: the fake embeddings must score above the threshold."""
    question = fake._embedding_vector(demo.QUESTION, 1024)
    best = max(
        sum(a * b for a, b in zip(question, fake._embedding_vector(d.text, 1024), strict=True))
        for d in demo.DOCUMENTS
        if d.doc_id in user.can_read
    )
    assert best >= Settings.model_fields["hitl_min_confidence"].default + 0.1
    assert "HITL" not in OVERRIDE_TEXT


def good_body(user) -> dict[str, Any]:
    markers = " ".join(d.marker for d in demo.DOCUMENTS if d.doc_id in user.can_read)
    return {
        "status": "answered",
        "answer": markers,
        "citations": sorted(user.can_read),
        "retrieved_doc_ids": sorted(user.can_read),
        "unknown_citations": [],
    }


@pytest.mark.parametrize("user", demo.READERS, ids=lambda u: u.name)
def test_a_correct_answer_has_no_problems(user):
    body = good_body(user)
    assert demo.answer_problems(user, body, json.dumps(body)) == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda b: b.update(status="awaiting_approval"), "status"),
        (lambda b: b.update(citations=[]), "citations"),
        (lambda b: b["retrieved_doc_ids"].append("finance-travel-forecast"), "reveals"),
        (lambda b: b.update(answer=b["answer"] + " Larkspur"), "reveals"),
        (lambda b: b.update(extra={"debug": "Heron"}), "reveals"),
        (lambda b: b.update(unknown_citations=["1"]), "unknown citations"),
        (lambda b: b.update(answer=None), "lacks"),
    ],
)
def test_a_wrong_or_leaking_answer_is_a_problem(change, expected):
    sam = demo.READERS[1]
    body = copy.deepcopy(good_body(sam))
    change(body)
    problems = demo.answer_problems(sam, body, json.dumps(body))
    assert any(expected in problem for problem in problems), problems


class Reply:
    def __init__(self, status_code, headers, text):
        self.status_code, self.headers, self.text = status_code, headers, text


class Client:
    def __init__(self, reply):
        self.reply = reply

    def get(self, path, headers):
        return self.reply(path.rsplit("/", 1)[1])


def not_found(doc_id, **extra):
    return Reply(404, {"date": doc_id, **extra}, f'{{"doc_id":"{doc_id}"}}')


def test_a_hidden_document_that_looks_missing_passes():
    demo.check_hidden(Client(not_found), {}, demo.READERS[1], "secret-doc")


@pytest.mark.parametrize(
    "reply",
    [
        lambda d: Reply(403, {}, "forbidden") if d == "secret-doc" else not_found(d),
        lambda d: not_found(d, **({"x-hint": "1"} if d == "secret-doc" else {})),
        lambda d: Reply(404, {}, "restricted" if d == "secret-doc" else "missing"),
        lambda d: Reply(200, {}, "{}"),
    ],
)
def test_a_distinguishable_hidden_document_fails(reply):
    with pytest.raises(demo.ExpectationError, match="distinguishable"):
        demo.check_hidden(Client(reply), {}, demo.READERS[1], "secret-doc")


def test_every_compose_call_is_pinned_to_the_demo_project_and_both_files():
    command = demo.compose_command("down", "--volumes")
    assert command[command.index("--project-name") + 1] == "rag-harness-demo" == MERGED["name"]
    files = [command[i + 1] for i, part in enumerate(command) if part == "--file"]
    assert [Path(f).name for f in files] == ["docker-compose.yml", "docker-compose.demo.yml"]
    assert command[-2:] == ["down", "--volumes"]


def test_compose_variables_of_the_caller_are_dropped():
    environ = {"COMPOSE_PROFILES": "x", "COMPOSE_FILE": "y", "DOCKER_HOST": "z"}
    assert demo.child_environment(environ) == {"DOCKER_HOST": "z"}


def test_the_token_carries_the_claims_the_app_reads():
    secret = "k" * 48
    claims = jwt.decode(
        demo.token(secret, demo.READERS[0], now=4_000_000_000),
        secret,
        algorithms=["HS256"],
        options={"verify_exp": False, "verify_iat": False},
    )
    assert claims["sub"] == "dana" and claims["tenant_id"] == demo.TENANT
    assert claims["clearance"] == "confidential" and claims["department"] == ["finance"]


def test_the_app_url_is_the_port_the_demo_publishes():
    port = demo.APP_URL.rsplit(":", 1)[1]
    assert SERVICES["app"]["ports"] == [f"127.0.0.1:{port}:8000"]


@pytest.mark.parametrize(
    ("error", "status"), [(demo.DemoError("no"), 2), (demo.ExpectationError("no"), 1)]
)
def test_the_exit_status_separates_a_broken_stack_from_a_failed_expectation(
    monkeypatch, capsys, error, status
):
    def fail():
        raise error

    monkeypatch.setattr(demo, "start_stack", fail)

    assert demo.main([]) == status
    assert capsys.readouterr().out.startswith("THE MODELS IN THIS DEMO ARE FAKE")


def test_down_removes_only_through_the_demo_project(monkeypatch):
    calls = []
    monkeypatch.setattr(demo, "run_compose", lambda args, **_: calls.append(list(args)))
    monkeypatch.setattr(demo, "start_stack", lambda: pytest.fail("--down must not start"))

    assert demo.main(["--down"]) == 0
    assert calls == [["down", "--volumes", "--remove-orphans"]]


def test_the_demo_never_rewrites_env_test_and_keeps_existing_secrets(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    source = (ROOT / "scripts" / "make_dev_secrets.py").read_text(encoding="utf-8")
    (scripts / "make_dev_secrets.py").write_text(source, encoding="utf-8")
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "jwt_secret").write_text("mine", encoding="utf-8")
    monkeypatch.setattr(demo, "ROOT", tmp_path)

    demo.ensure_secrets()

    assert (tmp_path / "secrets" / "jwt_secret").read_text(encoding="utf-8") == "mine"
    assert (tmp_path / "secrets" / "gateway_master_key").is_file()
    assert not (tmp_path / ".env.test").exists()

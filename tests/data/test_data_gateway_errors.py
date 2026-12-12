"""describe_upstream_error: failure kinds from hand-built exceptions; no SDK imported."""

import pytest

from rag_harness_service.core.exceptions import UpstreamModelError
from rag_harness_service.gateway.errors import KINDS, describe_upstream_error, upstream_failure


class FakeResponse:
    def __init__(self, status_code=None, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


class StatusError(Exception):
    def __init__(self, status_code, body=None, headers=None, with_response=True):
        super().__init__("message text that must never be parsed: budget exceeded")
        self.status_code = status_code
        self.body = body
        if with_response:
            self.response = FakeResponse(status_code, headers)


class APIConnectionError(Exception):
    pass


class APITimeoutError(APIConnectionError):  # the SDK subclasses connection error for timeouts
    pass


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, "rejected"),
        (401, "rejected"),
        (403, "rejected"),
        (404, "rejected"),
        (422, "rejected"),
        (408, "timeout"),
        (429, "throttled"),
        (500, "server"),
        (502, "server"),
        (503, "server"),
        (200, "malformed"),
    ],
)
def test_status_classes_map_to_d4_kinds(status, kind):
    described = describe_upstream_error(StatusError(status))

    assert described["kind"] == kind
    assert described["status"] == status


def test_timeout_beats_connection_error_and_both_have_no_status():
    assert describe_upstream_error(APITimeoutError()) == {
        "kind": "timeout",
        "status": None,
        "gateway_error_type": None,
        "call_id": None,
    }
    assert describe_upstream_error(APIConnectionError())["kind"] == "unreachable"
    assert describe_upstream_error(ConnectionResetError())["kind"] == "unreachable"
    assert describe_upstream_error(TimeoutError())["kind"] == "timeout"


def test_unclassifiable_exception_is_unknown():
    assert describe_upstream_error(KeyError("data"))["kind"] == "unknown"


def test_status_taken_from_response_when_not_on_the_exception():
    class Wrapped(Exception):
        response = FakeResponse(429)

    assert describe_upstream_error(Wrapped())["kind"] == "throttled"


def test_classification_ignores_message_text():
    budget = StatusError(400, {"error": {"type": "budget_exceeded", "message": "Budget exceeded"}})
    other = StatusError(400, {"error": {"type": "budget_exceeded", "message": "totally different"}})

    assert describe_upstream_error(budget) == describe_upstream_error(other)
    assert describe_upstream_error(budget)["kind"] == "rejected"


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"type": "budget_exceeded"}},
        {"type": "budget_exceeded"},
    ],
)
def test_gateway_error_type_read_from_nested_or_flat_body(body):
    assert describe_upstream_error(StatusError(400, body))["gateway_error_type"] == (
        "budget_exceeded"
    )


@pytest.mark.parametrize(
    "body", [None, "text", ["x"], {"error": "plain"}, {"error": {"type": 7.5}}]
)
def test_odd_bodies_give_no_error_type(body):
    assert describe_upstream_error(StatusError(400, body))["gateway_error_type"] is None


def test_call_id_read_from_response_headers_and_sanitized():
    clean = StatusError(500, headers={"x-litellm-call-id": "abc-123"})
    hostile = StatusError(500, headers={"x-litellm-call-id": "a b\nc" + "x" * 500})

    assert describe_upstream_error(clean)["call_id"] == "abc-123"
    hostile_id = describe_upstream_error(hostile)["call_id"]
    assert hostile_id is not None and len(hostile_id) == 128
    assert " " not in hostile_id and "\n" not in hostile_id


def test_missing_or_broken_headers_give_no_call_id():
    class BrokenHeaders:
        def get(self, name):
            raise RuntimeError("boom")

    broken = StatusError(500, with_response=False)
    broken.response = FakeResponse(500, BrokenHeaders())
    assert describe_upstream_error(broken)["call_id"] is None
    assert describe_upstream_error(StatusError(500, with_response=False))["call_id"] is None
    assert describe_upstream_error(StatusError(500))["call_id"] is None


def test_boolean_or_non_int_status_is_ignored():
    err = Exception()
    err.status_code = True
    assert describe_upstream_error(err)["status"] is None
    err.status_code = "500"
    assert describe_upstream_error(err)["status"] is None


def test_module_imports_no_sdk():
    import rag_harness_service.gateway.errors as module

    source = open(module.__file__).read()
    for name in ("openai", "httpx", "langchain", "botocore"):
        assert f"import {name}" not in source and f"from {name}" not in source


def test_raising_status_property_returns_unknown_instead_of_crashing():
    class Hostile(Exception):
        @property
        def status_code(self):
            raise RuntimeError("boom")

    assert describe_upstream_error(Hostile()) == {
        "kind": "unknown",
        "status": None,
        "gateway_error_type": None,
        "call_id": None,
    }


def test_raising_body_property_keeps_the_status_kind():
    class Hostile(Exception):
        status_code = 400

        @property
        def body(self):
            raise RuntimeError("boom")

    described = describe_upstream_error(Hostile())

    assert described["kind"] == "rejected" and described["gateway_error_type"] is None


def test_absurd_body_and_response_types_do_not_crash():
    class BadDict(dict):
        def get(self, *args):
            raise RuntimeError("boom")

        def __getitem__(self, key):
            raise RuntimeError("boom")

    class BadResponse:
        status_code = 500

        @property
        def headers(self):
            raise RuntimeError("boom")

    err = StatusError(500, body=BadDict(error={"type": "x"}), with_response=False)
    err.response = BadResponse()

    described = describe_upstream_error(err)

    assert described["kind"] == "server"
    assert described["gateway_error_type"] is None and described["call_id"] is None
    for body in (object(), 3, b"x", {"error": BadDict()}):
        assert describe_upstream_error(StatusError(400, body=body))["kind"] == "rejected"


# ---- an explicit kind carried on the exception ---------------------------------------------


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_an_explicit_kind_in_details_wins_over_inference(kind):
    # The embedding tollgate raises UpstreamModelError(details={"kind": "malformed"}): no status,
    # no SDK class name, so inference alone would say "unknown".
    error = UpstreamModelError("x", details={"alias": "embed", "kind": kind})

    assert describe_upstream_error(error)["kind"] == kind


def test_an_explicit_kind_beats_a_status_the_same_exception_also_carries():
    error = StatusError(500)
    error.details = {"kind": "malformed"}

    assert describe_upstream_error(error)["kind"] == "malformed"


@pytest.mark.parametrize("bogus", ["nonsense", "", None, 7, ["rejected"], "REJECTED"])
def test_an_unrecognised_explicit_kind_falls_back_to_inference(bogus):
    error = StatusError(429)
    error.details = {"kind": bogus}

    assert describe_upstream_error(error)["kind"] == "throttled"


def test_a_bare_exception_without_status_or_kind_is_unknown():
    assert describe_upstream_error(ValueError("x"))["kind"] == "unknown"
    assert describe_upstream_error(UpstreamModelError("x"))["kind"] == "unknown"


def test_a_hostile_details_attribute_cannot_break_the_error_path():
    class Hostile(Exception):
        status_code = 400

        @property
        def details(self):
            raise RuntimeError("boom")

    assert describe_upstream_error(Hostile())["kind"] == "rejected"


def test_the_kind_attribute_form_is_read_too():
    class Tagged(Exception):
        kind = "timeout"

    assert describe_upstream_error(Tagged())["kind"] == "timeout"


def test_the_tollgate_kind_survives_upstream_failure_logging(caplog):
    error = upstream_failure(
        UpstreamModelError("bad", details={"kind": "malformed"}), alias="embed", what="embedding"
    )

    assert error.details == {"alias": "embed", "kind": "malformed"}


# ---- upstream_failure never logs or returns the exception text ------------------------------

KEY_CANARY = "sk-canary-key-0123456789"
PROMPT_CANARY = "PROMPT-CANARY tenant document text"


class LeakyError(Exception):
    status_code = 502

    def __init__(self):
        super().__init__(f"Error 502: {KEY_CANARY} echoed {PROMPT_CANARY}")
        self.body = {"error": {"message": PROMPT_CANARY, "type": "server_error"}}


@pytest.mark.parametrize("status", [None, 401, 403, 429, 500])
def test_the_exception_text_reaches_neither_the_log_nor_the_returned_error(status, caplog):
    import logging

    exc = LeakyError()
    exc.status_code = status
    caplog.set_level(logging.INFO)

    error = upstream_failure(exc, alias="fast", what="model call")

    rendered = caplog.text + str(error) + repr(error) + repr(error.details) + error.message
    assert KEY_CANARY not in rendered and PROMPT_CANARY not in rendered
    assert "LeakyError" in caplog.text or status in (401, 403)  # the class name is logged


def test_debug_adds_a_traceback_and_info_does_not(caplog):
    import logging

    try:
        raise LeakyError()
    except LeakyError as exc:
        caught = exc

    caplog.set_level(logging.INFO)
    upstream_failure(caught, alias="fast", what="model call")
    info_text = caplog.text
    caplog.clear()
    caplog.set_level(logging.DEBUG, logger="rag_harness_service.gateway.errors")
    upstream_failure(caught, alias="fast", what="model call")

    assert "Traceback" not in info_text and KEY_CANARY not in info_text
    assert "Traceback" in caplog.text and "LeakyError" in caplog.text

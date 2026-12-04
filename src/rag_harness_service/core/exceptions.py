"""Typed service errors; api/errors.py maps them to {"error": {code, message, details}}."""

from typing import Any, ClassVar


class ServiceError(Exception):
    code: ClassVar[str] = "INTERNAL_ERROR"
    http_status: ClassVar[int] = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class ConfigurationError(ServiceError):
    code = "CONFIGURATION_ERROR"


class AuthenticationError(ServiceError):
    code, http_status = "UNAUTHENTICATED", 401


class AuthorizationError(ServiceError):
    code, http_status = "FORBIDDEN", 403


class ClearanceExceededError(AuthorizationError):
    code = "CLASSIFICATION_EXCEEDS_CLEARANCE"


class DeclassificationForbiddenError(AuthorizationError):
    code = "DECLASSIFICATION_FORBIDDEN"


class NotFoundError(ServiceError):
    code, http_status = "NOT_FOUND", 404


class ThreadNotFoundError(NotFoundError):
    code = "THREAD_NOT_FOUND"


class JobNotFoundError(NotFoundError):
    code = "JOB_NOT_FOUND"


class TraceNotFoundError(NotFoundError):
    code = "TRACE_NOT_FOUND"


class DocumentNotFoundError(NotFoundError):
    code = "DOCUMENT_NOT_FOUND"


class FeedbackNotFoundError(NotFoundError):
    code = "FEEDBACK_NOT_FOUND"


class UnknownFlagError(NotFoundError):
    code = "UNKNOWN_FLAG"


class DocumentOwnershipError(AuthorizationError):
    code = "DOCUMENT_OWNER_REQUIRED"


class ConflictError(ServiceError):
    code, http_status = "CONFLICT", 409


class ThreadAwaitingApprovalError(ConflictError):
    code = "THREAD_AWAITING_APPROVAL"


class ThreadNotAwaitingApprovalError(ConflictError):
    code = "THREAD_NOT_AWAITING_APPROVAL"


class CandidateNotPendingError(ConflictError):
    code = "CANDIDATE_NOT_PENDING"


class PayloadTooLargeError(ServiceError):
    code, http_status = "PAYLOAD_TOO_LARGE", 413


class InvalidRequestError(ServiceError):
    code, http_status = "INVALID_REQUEST", 422


class UnknownModelAliasError(InvalidRequestError):
    code = "UNKNOWN_MODEL_ALIAS"


class UnknownSkillError(InvalidRequestError):
    code = "UNKNOWN_SKILL"


class UnsupportedMediaTypeError(InvalidRequestError):
    code = "UNSUPPORTED_MEDIA_TYPE"


class ParserUnavailableError(InvalidRequestError):
    code = "PARSER_UNAVAILABLE"


class LimitExceededError(InvalidRequestError):
    code = "LIMIT_EXCEEDED"


class IngestionError(ServiceError):
    code = "INGESTION_FAILED"  # recorded on the job; never surfaces after the 202


class UpstreamModelError(ServiceError):
    code, http_status = "UPSTREAM_MODEL_ERROR", 502


class CircuitOpenError(ServiceError):
    code, http_status = "CIRCUIT_OPEN", 503


class IngestCapacityError(ServiceError):
    code, http_status = "INGEST_CAPACITY_EXCEEDED", 429


class ServiceUnavailableError(ServiceError):
    code, http_status = "SERVICE_UNAVAILABLE", 503

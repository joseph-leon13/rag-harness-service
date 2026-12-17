"""Request dependencies: the single place a bearer token becomes an Identity.

No header other than Authorization is consulted for identity. Tenant and clearance come only
from the verified token claims.
"""

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from rag_harness_service.authz.actions import Action
from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import AuthenticationError
from rag_harness_service.core.flags import FeatureFlags
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.services.contracts import RagServiceProtocol
from rag_harness_service.services.documents import DocumentService
from rag_harness_service.services.eval import EvalService
from rag_harness_service.services.feedback import CandidateReviewService, FeedbackService
from rag_harness_service.services.ingestion import IngestionService

if TYPE_CHECKING:  # container imports the router, which imports this module
    from rag_harness_service.container import Container
    from rag_harness_service.repositories.base import CheckpointerFactory
    from rag_harness_service.repositories.postgres.database import PostgresDatabase

bearer_scheme = HTTPBearer(auto_error=False)


def get_container(request: Request) -> "Container":
    return request.app.state.container


def get_settings_dep(request: Request) -> Settings:
    return get_container(request).settings


def get_database(request: Request) -> "PostgresDatabase | None":
    """The Postgres pool, or None under the in-memory backend."""
    return get_container(request).database


def get_checkpointer_factory(request: Request) -> "CheckpointerFactory":
    return get_container(request).checkpointer_factory


def get_flags(request: Request) -> FeatureFlags:
    return get_container(request).flags


def get_ingestion(request: Request) -> IngestionService:
    return get_container(request).ingestion


def get_feedback_service(request: Request) -> FeedbackService:
    return get_container(request).feedback_service


def get_document_service(request: Request) -> DocumentService:
    return get_container(request).documents


def get_review_service(request: Request) -> CandidateReviewService:
    return get_container(request).review


def get_rag(request: Request) -> RagServiceProtocol:
    return request.app.state.rag


def get_eval_service(request: Request) -> EvalService:
    return request.app.state.eval_service


async def get_identity(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> Identity:
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("missing bearer token")
    return await get_container(request).identity_provider.authenticate(credentials.credentials)


def require_action(action: Action) -> Callable[..., Awaitable[Identity]]:
    """The one authorization dependency: the caller's roles must grant `action`, else 403.

    Every API operation declares the action it needs through this function; a route never
    compares a role name itself. Returns the authenticated Identity.
    """

    async def check(
        request: Request, identity: Annotated[Identity, Depends(get_identity)]
    ) -> Identity:
        get_container(request).policy.require(identity, action)
        return identity

    return check

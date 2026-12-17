"""The closed set of things a caller may be allowed to do.

An action is checked against the caller's ROLES. Roles never change which documents a caller may
read; that is the visibility scope (`authz.scope`), computed from clearance and attributes only.
Each action has a scope: `tenant` actions act inside the caller's own tenant, `platform` actions
reach every tenant and may be held only by a role marked `platform` in the policy.
"""

from enum import StrEnum


class ActionScope(StrEnum):
    TENANT = "tenant"
    PLATFORM = "platform"


class Action(StrEnum):
    RAG_QUERY = "rag.query"
    RAG_RESUME = "rag.resume"
    RAG_REWIND = "rag.rewind"
    RAG_CHECKPOINTS = "rag.checkpoints"
    INGEST_SUBMIT = "ingest.submit"
    INGEST_STATUS = "ingest.status"
    DOCUMENT_READ = "document.read"
    DOCUMENT_UPDATE = "document.update"
    DOCUMENT_DELETE = "document.delete"
    DOCUMENT_OVERRIDE_OWNER = "document.override_owner"
    DOCUMENT_WIDEN = "document.widen"
    FEEDBACK_SUBMIT = "feedback.submit"
    FEEDBACK_REVIEW_LIST = "feedback.review.list"
    FEEDBACK_REVIEW_DECIDE = "feedback.review.decide"
    EVAL_RUN = "eval.run"
    FLAGS_READ = "flags.read"
    FLAGS_WRITE = "flags.write"

    @property
    def scope(self) -> ActionScope:
        return ACTION_SCOPES[self]


ACTION_SCOPES: dict[Action, ActionScope] = {
    action: ActionScope.PLATFORM if action is Action.FLAGS_WRITE else ActionScope.TENANT
    for action in Action
}

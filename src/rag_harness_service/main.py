"""ASGI entry point: `uvicorn rag_harness_service.main:app`. Tests build their own app."""

from rag_harness_service.container import create_app

app = create_app()

"""Local read-only web interface for Short-Form Content Orchestrator V1."""

from .app import create_app

__all__ = ["create_app"]

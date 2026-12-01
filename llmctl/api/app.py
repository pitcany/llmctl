"""Fail closed for old Uvicorn service definitions and embedded factories."""

from llmctl.retired import refuse


def create_app(*args, **kwargs):
    refuse("control-plane HTTP API")


def __getattr__(name):
    if name == "app":
        # Reject the import target itself: a server's automatic lifespan
        # fallback must not turn a startup exception into a listening service.
        refuse("control-plane HTTP API")
    raise AttributeError(name)

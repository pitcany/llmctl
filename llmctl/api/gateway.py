"""The retired Python inference gateway has no fallback routing path."""

from llmctl.retired import refuse


def create_gateway_app(*args, **kwargs):
    refuse("inference gateway; use the configured request gateway")

"""Compatibility for ``python -m llmctl.main``; all work belongs to Rust."""

from llmctl.compat import main

if __name__ == "__main__":
    main()

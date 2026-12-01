"""Compatibility for already-installed ``llmctl.cli:app`` console scripts."""

from llmctl.compat import main

# Older wheels generated an entry point named app. Keep only its call shape;
# neither a Typer application nor Python lifecycle handlers remain here.
app = main


if __name__ == "__main__":
    main()

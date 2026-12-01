"""Forward old ``MissionControlApp().run()`` launches to the Rust TUI."""

from llmctl.compat import main
from llmctl.retired import refuse


class MissionControlApp:
    """Minimal launch shim, not a Python application or plugin host."""

    def __init__(self, *args, **kwargs):
        if args or kwargs:
            refuse("TUI configuration; use llmctl-next tui --help")

    def run(self, *args, **kwargs):
        if args or kwargs:
            refuse("TUI run options; use llmctl-next tui --help")
        main(["tui"])


if __name__ == "__main__":
    main(["tui"])

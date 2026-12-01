"""Run a keyboard-only Hosts study prototype with python3. All data is simulated."""

import curses
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    model_id: str
    alias: str
    state: str
    port: int


# Workstation names and ports match the November 29 inventory. States are fixed
# for repeatable sessions. The peer entries are fictional comparison cases.
FLASH = Model("qwen3.8-flash-next-strata", "flash", "Running / Ready", 8007)
FLEET = {
    "workstation": {
        "Strata": (
            FLASH,
            Model("qwen3.8-flash-next-fast-strata", "strata-fast", "Stopped", 8009),
            Model("qwen3.8-flash-next-uncensored-strata", "flash-uncensored", "Stopped", 8008),
            Model("deepseek-v4.1-flash", "dsv41", "Stopped", 8018),
            Model("glm-5.3-flash", "glm53", "Stopped", 8006),
        ),
        "Ollama": (Model("ollama", "ollama", "Running / Ready", 11434),),
    },
    "study-host-b": {"Strata": (Model(FLASH.model_id, "flash", "Stopped", 8007),)},
    "study-host-c": {"Ollama": (Model("ollama", "ollama", "Unknown (host offline)", 11434),)},
}


def study(screen: curses.window) -> None:
    """Display the simulated fleet and navigate with arrows, Enter and Esc."""
    curses.set_escdelay(50)
    path: list[str] = []
    positions = [0]
    preview = False
    while True:
        engine_models = FLEET[path[0]][path[1]] if len(path) >= 2 else ()
        if not path:
            rows = list(FLEET)
        elif len(path) == 1:
            rows = list(FLEET[path[0]])
        elif len(path) == 2:
            rows = [f"{item.model_id}  {item.state}" for item in engine_models]
        else:
            item = engine_models[positions[-2]]
            rows = [f"Status  {item.state}", f"Workload  {item.alias}", f"Port  {item.port}"]
            if preview:
                rows = [f"Would go offline  {item.model_id}", f"Host  {path[0]}",
                        f"Service  {item.alias}", "Other services keep their current state."]
        hint = "Up/Down select   Enter open   Esc back   q quit"
        if len(path) == 3:
            hint = "Esc back   q quit"
            if not preview and item.state.startswith("Running"):
                hint = "s preview stop   " + hint
        screen.erase()
        height, width = screen.getmaxyx()
        title = " / ".join(["Hosts", *path])
        lines = ["Hosts study   Simulated fleet", title, "", *rows, "", hint]
        for y, line in enumerate(lines[:height]):
            selected = len(path) < 3 and y == positions[-1] + 3
            text = ("> " if selected else "  ") + line
            screen.addnstr(y, 0, text, max(0, width - 1), curses.A_REVERSE if selected else 0)
        screen.refresh()
        key = screen.getch()
        if key == ord("q"):
            return
        if key == 27 and preview:
            preview = False
        elif key == 27 and path:
            path.pop()
            positions.pop()
        elif len(path) < 3:
            if key == curses.KEY_DOWN:
                positions[-1] = min(positions[-1] + 1, len(rows) - 1)
            elif key == curses.KEY_UP:
                positions[-1] = max(positions[-1] - 1, 0)
            elif key in (10, 13, curses.KEY_ENTER):
                selected = positions[-1]
                name = engine_models[selected].model_id if len(path) == 2 else rows[selected]
                path.append(name)
                positions.append(0)
        elif key == ord("s") and item.state.startswith("Running"):
            preview = True


if __name__ == "__main__":
    curses.wrapper(study)

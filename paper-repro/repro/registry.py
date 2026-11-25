"""Load and validate the task table."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

TASKS_FILE = Path(__file__).with_name("tasks.toml")
BACKENDS = {"mjx", "mjlab"}


@dataclass(frozen=True)
class Task:
    name: str
    backend: str
    upstream_env: str
    suite: str
    total_steps: int
    campaign_steps: int
    num_envs: int
    num_steps: int
    gamma: float
    vmin: int | str
    vmax: int | str
    paper_anchor: str
    campaign_default: bool

    @property
    def has_paper_anchor(self) -> bool:
        """False for tasks the paper never evaluates. Those are congruence-only."""
        return self.paper_anchor != "none"


def load_tasks(path: Path = TASKS_FILE) -> dict[str, Task]:
    raw = tomllib.loads(path.read_text())
    tasks: dict[str, Task] = {}
    for name, block in raw.items():
        missing = {f for f in Task.__dataclass_fields__ if f != "name"} - set(block)
        if missing:
            raise ValueError(f"{name}: missing keys {sorted(missing)}")
        if block["backend"] not in BACKENDS:
            raise ValueError(f"{name}: unknown backend {block['backend']!r}, expected one of {sorted(BACKENDS)}")
        tasks[name] = Task(name=name, **block)
    return tasks


def campaign_tasks() -> list[Task]:
    """Chris's selection. The launcher can still be given any subset by name."""
    return [task for task in load_tasks().values() if task.campaign_default]


def get_task(name: str) -> Task:
    tasks = load_tasks()
    if name not in tasks:
        raise SystemExit(f"unknown task {name!r}. Known: {', '.join(sorted(tasks))}")
    return tasks[name]

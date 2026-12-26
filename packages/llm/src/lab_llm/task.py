"""A task: a versioned prompt plus the schema its output must satisfy."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from .tools import Tool


@dataclass(frozen=True)
class Task[In, Out: BaseModel]:
    """Prompt and output contract for one kind of work.

    `name` matches a task in the project's configuration, which supplies the
    models, budget and limits. Bump `version` when the meaning of the prompt or
    schema changes; cached results are keyed on it and on the prompt text.
    """

    name: str
    version: str
    system: str
    render: Callable[[In], str]
    output: type[Out]
    tools: Sequence[Tool] = ()  # added to the tools named in the configuration

    def messages(self, item: In) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.render(item)},
        ]

    def json_schema(self) -> dict[str, Any]:
        return self.output.model_json_schema()

    def cache_key(self, model: str, item: In, tools: Sequence[str] = ()) -> str:
        payload = json.dumps(
            [self.name, self.version, model, self.messages(item), sorted(tools)],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .constants import STATE_VERSION
from .files import atomic_write


@dataclass
class PipelineState:
    path: Path
    identity: dict[str, str]
    source_dir: Path
    jobs: dict[str, dict[str, str]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path, identity: dict[str, str]) -> PipelineState:
        if not path.is_file():
            raise RuntimeError(
                f"Missing submit artifact {path}. Download artifacts from the submit "
                "job using needs:artifacts. Refusing to submit from a result job."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != STATE_VERSION or data.get("identity") != identity:
            raise ValueError(
                "ML Space state belongs to another pipeline/commit or version"
            )
        return cls(path, identity, Path(data["source_dir"]), data["jobs"])

    def save(self) -> None:
        data = {
            "version": STATE_VERSION,
            "identity": self.identity,
            "source_dir": str(self.source_dir),
            "jobs": self.jobs,
        }
        atomic_write(self.path, json.dumps(data, indent=2) + "\n")

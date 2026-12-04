import json
import shlex
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4


@dataclass
class CheckpointTransferMetadata:
    source_nfs_path: str
    s3_uri: str
    error: str = ""

    def save(self) -> None:
        source = Path(self.source_nfs_path)
        path = source / "artifacts" / f"where_is_my_{source.name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def build_metadata_callback(source: Path, destination: str) -> str:
    writer = Path(__file__).read_text(encoding="utf-8")
    writer += f"\nCheckpointTransferMetadata({str(source)!r}, {destination!r}).save()\n"
    return shlex.join(["python3", "-c", writer])

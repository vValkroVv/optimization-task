import json

import pytest

from node_runner.src.trace.report.collect import TraceLogs
from node_runner.src.trace.report.model import Event

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["benchmark", "benchmark\ud800"])
def test_events_skip_invalid_records_and_preserve_legacy_unicode(tmp_path, name):
    node = tmp_path / "master"
    node.mkdir()
    common = {"kind": "shooter", "name": name, "event_id": "one"}
    start = {**common, "event": "start", "ts": 10.0}
    end = {**common, "event": "end", "ts": 20.0, "status": "ok"}
    (node / "events-job.jsonl").write_text(
        json.dumps(start) + '\n\n[]\n{"incomplete":\n' + json.dumps(end) + "\n"
    )

    assert TraceLogs(tmp_path).events("job") == [
        Event(
            kind="shooter",
            name=name,
            start_ts=10.0,
            end_ts=20.0,
            status="ok",
            attempt=1,
        )
    ]

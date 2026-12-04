from unittest.mock import Mock

import pytest

from node_runner.src.job_dispatcher import JD


@pytest.fixture(autouse=True)
def trace_report_upload(monkeypatch):
    upload = Mock(return_value=None)
    monkeypatch.setattr(JD, "upload_trace_report", upload)
    return upload

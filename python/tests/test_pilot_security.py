from types import SimpleNamespace
from unittest.mock import Mock
import urllib.request

import pytest

from costzera._pipeline import http_transport
from costzera._wire import _label


def test_default_transport_requires_https_and_refuses_redirects(monkeypatch):
    settings = SimpleNamespace(endpoint="http://example.invalid/ingest", api_key="test", sdk_version="test", timeout_s=1)
    opener = Mock()
    monkeypatch.setattr(urllib.request, "build_opener", opener)
    with pytest.raises(ValueError):
        http_transport(settings)
    opener.assert_not_called()
    settings.endpoint = "https://example.invalid/ingest"
    assert callable(http_transport(settings))
    redirect_handler = opener.call_args.args[0]
    assert redirect_handler.redirect_request(None, None, 302, "", {}, "https://another.invalid/") is None


def test_telemetry_labels_drop_free_text():
    assert _label("What is the status of my invoice?", "tool") == "tool"
    assert _label("customer@example.com", "tool") == "tool"
    assert _label("messages.create") == "messages.create"

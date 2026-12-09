"""Safety checks of the embedding recording driver that run without a proxy or provider."""

import socket
import subprocess
import sys

import pytest

from scripts import record_embedding_cassettes


def test_occupied_port_fails_before_the_proxy_starts(tmp_path, monkeypatch):
    """Ensures a key cannot reach another process that already listens on the proxy port."""
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: pytest.fail("Popen"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(RuntimeError, match="already in use"):
            record_embedding_cassettes.record_provider(
                target="https://provider.invalid",
                port=port,
                output_dir=tmp_path,
                filename="provider.yaml",
                calls={"scenario": lambda base: pytest.fail("SDK call")},
                secret="dummy-key",
            )


def test_exited_proxy_stops_the_wait():
    """Ensures the driver stops when its proxy exits instead of trusting any listener."""
    proxy = subprocess.Popen([sys.executable, "-c", "pass"])
    proxy.wait()
    with pytest.raises(RuntimeError, match="exited"):
        record_embedding_cassettes.wait_for_proxy(proxy, port=1, timeout=5)

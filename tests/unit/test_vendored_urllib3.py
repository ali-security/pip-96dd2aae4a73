"""Tests for the vendored urllib3's handling of 303 See Other redirects.

A 303 redirect switches the request method to GET; the original request body
and its content-specific headers must not be forwarded to the redirect target
(CVE-2023-45803, RFC 9110 Section 15.4.4).
"""

import http.server
import json
import socketserver
import threading
from typing import Any, Dict, Iterator

import pytest
from pip._vendor.urllib3 import HTTPConnectionPool, PoolManager
from pip._vendor.urllib3._collections import HTTPHeaderDict

CONTENT_SPECIFIC_HEADERS = [
    "Content-Encoding",
    "Content-Language",
    "Content-Location",
    "Content-Type",
    "Content-Length",
    "Digest",
    "Last-Modified",
]

SECRET_BODY = "password=hunter2&token=s3cr3t"


class _RedirectHandler(http.server.BaseHTTPRequestHandler):
    """Redirect ``/redirect/<status>`` to ``/echo`` and echo requests to it."""

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            return self.rfile.read(length)
        return b""

    def _send(self, status: int, payload: bytes, location: str = "") -> None:
        self.send_response(status)
        if location:
            self.send_header("Location", location)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _handle(self) -> None:
        body = self._read_body()
        if self.path.startswith("/redirect/"):
            status = int(self.path[len("/redirect/") :])
            self._send(status, b"", location="/echo")
            return
        payload = json.dumps(
            {
                "method": self.command,
                "body": body.decode("latin-1"),
                "headers": dict(self.headers.items()),
            }
        ).encode("utf-8")
        self._send(200, payload)

    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle

    def log_message(self, format: str, *args: Any) -> None:
        pass


class _RedirectServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        # Skip HTTPServer.server_bind()'s socket.getfqdn() reverse DNS lookup,
        # which can stall for tens of seconds on some CI hosts.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


@pytest.fixture
def redirect_server() -> Iterator[http.server.ThreadingHTTPServer]:
    server = _RedirectServer(("127.0.0.1", 0), _RedirectHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _base_url(server: http.server.ThreadingHTTPServer) -> str:
    host, port = server.server_address[:2]
    return f"http://{host}:{port}"


def _echoed(data: bytes) -> Dict[str, Any]:
    echoed: Dict[str, Any] = json.loads(data.decode("utf-8"))
    echoed["headers"] = {k.lower(): v for k, v in echoed["headers"].items()}
    return echoed


def _assert_lost_body(echoed: Dict[str, Any]) -> None:
    assert echoed["method"] == "GET"
    assert echoed["body"] == ""
    for header in CONTENT_SPECIFIC_HEADERS:
        assert header.lower() not in echoed["headers"]


def test_prepare_for_method_change_strips_content_headers() -> None:
    headers = HTTPHeaderDict(
        {
            "content-encoding": "gzip",
            "CONTENT-LANGUAGE": "en",
            "Content-Location": "/somewhere",
            "Content-Type": "application/x-www-form-urlencoded",
            "Content-Length": "29",
            "Digest": "sha-256=abc",
            "Last-Modified": "Wed, 21 Oct 2015 07:28:00 GMT",
            "Authorization": "Bearer token",
            "X-Custom": "kept",
        }
    )

    result = headers._prepare_for_method_change()

    assert result is headers
    for header in CONTENT_SPECIFIC_HEADERS:
        assert header not in headers
    assert headers["Authorization"] == "Bearer token"
    assert headers["X-Custom"] == "kept"


def test_prepare_for_method_change_without_content_headers() -> None:
    headers = HTTPHeaderDict({"Accept": "*/*"})
    assert dict(headers._prepare_for_method_change()) == {"Accept": "*/*"}


def test_connectionpool_303_redirect_makes_request_lose_body(
    redirect_server: http.server.ThreadingHTTPServer,
) -> None:
    host, port = redirect_server.server_address[:2]
    with HTTPConnectionPool(host, port, timeout=10) as pool:
        response = pool.urlopen(
            "POST",
            "/redirect/303",
            body=SECRET_BODY,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Content-Language": "en",
                "X-Custom": "kept",
            },
            redirect=True,
        )
        assert response.status == 200
        echoed = _echoed(response.data)

    _assert_lost_body(echoed)
    assert SECRET_BODY not in json.dumps(echoed)
    assert echoed["headers"]["x-custom"] == "kept"


def test_connectionpool_303_redirect_with_fields_loses_body(
    redirect_server: http.server.ThreadingHTTPServer,
) -> None:
    host, port = redirect_server.server_address[:2]
    with HTTPConnectionPool(host, port, timeout=10) as pool:
        response = pool.request("POST", "/redirect/303", fields={"password": "hunter2"})
        assert response.status == 200
        echoed = _echoed(response.data)

    _assert_lost_body(echoed)
    assert "hunter2" not in json.dumps(echoed)


def test_poolmanager_303_redirect_makes_request_lose_body(
    redirect_server: http.server.ThreadingHTTPServer,
) -> None:
    with PoolManager(timeout=10) as manager:
        response = manager.request(
            "POST",
            f"{_base_url(redirect_server)}/redirect/303",
            body=SECRET_BODY,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "X-Custom": "kept",
            },
        )
        assert response.status == 200
        echoed = _echoed(response.data)

    _assert_lost_body(echoed)
    assert SECRET_BODY not in json.dumps(echoed)
    assert echoed["headers"]["x-custom"] == "kept"


def test_poolmanager_303_redirect_with_fields_loses_body(
    redirect_server: http.server.ThreadingHTTPServer,
) -> None:
    with PoolManager(timeout=10) as manager:
        response = manager.request(
            "PUT",
            f"{_base_url(redirect_server)}/redirect/303",
            fields={"password": "hunter2"},
        )
        assert response.status == 200
        echoed = _echoed(response.data)

    _assert_lost_body(echoed)
    assert "hunter2" not in json.dumps(echoed)


@pytest.mark.parametrize("status", [307, 308])
def test_poolmanager_body_preserving_redirect_keeps_body(
    redirect_server: http.server.ThreadingHTTPServer, status: int
) -> None:
    with PoolManager(timeout=10) as manager:
        response = manager.request(
            "POST",
            f"{_base_url(redirect_server)}/redirect/{status}",
            body=SECRET_BODY,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert response.status == 200
        echoed = _echoed(response.data)

    assert echoed["method"] == "POST"
    assert echoed["body"] == SECRET_BODY
    assert echoed["headers"]["content-type"] == "application/x-www-form-urlencoded"

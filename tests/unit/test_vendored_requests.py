"""Tests for the vendored requests' TLS-aware connection pool selection.

A connection established for a request sent with relaxed TLS settings (e.g.
``verify=False``) must never be reused for a later request to the same host
that asks for stricter ones: requests keys the urllib3 connection pools on the
TLS settings of each request (CVE-2024-35195).
"""

import datetime
import http.server
import ipaddress
import os
import socketserver
import ssl
import threading
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest
from pip._vendor import requests
from pip._vendor.requests.adapters import HTTPAdapter, _urllib3_request_context
from pip._vendor.urllib3.exceptions import InsecureRequestWarning

from pip._internal.network.session import PipSession

URL = "https://example.invalid/simple/"


def _prepared(url: str) -> requests.PreparedRequest:
    return requests.Request("GET", url).prepare()


def _pool_for(
    adapter: HTTPAdapter,
    verify: Any,
    cert: Any = None,
    proxies: Optional[Dict[str, str]] = None,
) -> Any:
    return adapter.get_connection_with_tls_context(
        _prepared(URL), verify, proxies=proxies, cert=cert
    )


@pytest.mark.parametrize(
    "verify, expected",
    [
        (False, {"cert_reqs": "CERT_NONE"}),
        # HTTPAdapter.cert_verify disables verification for any falsy value.
        (None, {"cert_reqs": "CERT_NONE"}),
        (True, {"cert_reqs": "CERT_REQUIRED"}),
    ],
)
def test_request_context_verify_flag(verify: Any, expected: Dict[str, str]) -> None:
    host_params, pool_kwargs = _urllib3_request_context(_prepared(URL), verify, None)

    assert host_params == {"scheme": "https", "host": "example.invalid", "port": None}
    assert pool_kwargs == expected


def test_request_context_host_params() -> None:
    request = _prepared("HTTPS://Example.Invalid:8443/simple/")

    host_params, _ = _urllib3_request_context(request, True, None)

    assert host_params == {"scheme": "https", "host": "example.invalid", "port": 8443}


def test_request_context_ca_bundle_file(tmp_path: Path) -> None:
    bundle = os.path.join(str(tmp_path), "ca.pem")
    with open(bundle, "w"):
        pass

    _, pool_kwargs = _urllib3_request_context(_prepared(URL), bundle, None)

    assert pool_kwargs == {"ca_certs": bundle, "cert_reqs": "CERT_REQUIRED"}


def test_request_context_ca_bundle_dir(tmp_path: Path) -> None:
    bundle_dir = str(tmp_path)

    _, pool_kwargs = _urllib3_request_context(_prepared(URL), bundle_dir, None)

    assert pool_kwargs == {"ca_cert_dir": bundle_dir, "cert_reqs": "CERT_REQUIRED"}


@pytest.mark.parametrize(
    "cert, expected",
    [
        (
            ("client.crt", "client.key"),
            {"cert_file": "client.crt", "key_file": "client.key"},
        ),
        (
            ["client.crt", "client.key"],
            {"cert_file": "client.crt", "key_file": "client.key"},
        ),
        ("client.pem", {"cert_file": "client.pem"}),
        (None, {}),
    ],
)
def test_request_context_client_cert(cert: Any, expected: Dict[str, str]) -> None:
    _, pool_kwargs = _urllib3_request_context(_prepared(URL), True, cert)

    assert pool_kwargs == dict(expected, cert_reqs="CERT_REQUIRED")


def test_tls_settings_select_distinct_pools(tmp_path: Path) -> None:
    bundle = os.path.join(str(tmp_path), "ca.pem")
    with open(bundle, "w"):
        pass
    adapter = HTTPAdapter()

    insecure = _pool_for(adapter, False)
    verified = _pool_for(adapter, True)
    custom_ca = _pool_for(adapter, bundle)
    client_cert = _pool_for(adapter, True, cert=("client.crt", "client.key"))

    pools = [insecure, verified, custom_ca, client_cert]
    assert len({id(pool) for pool in pools}) == len(pools)
    assert insecure.cert_reqs == "CERT_NONE"
    assert verified.cert_reqs == "CERT_REQUIRED"
    assert verified.ca_certs is None
    assert custom_ca.cert_reqs == "CERT_REQUIRED"
    assert custom_ca.ca_certs == bundle
    assert client_cert.cert_file == "client.crt"
    assert client_cert.key_file == "client.key"

    # Requests with identical TLS settings keep sharing their pool.
    assert _pool_for(adapter, False) is insecure
    assert _pool_for(adapter, True) is verified
    assert _pool_for(adapter, bundle) is custom_ca


def test_tls_settings_select_distinct_pools_through_proxy() -> None:
    adapter = HTTPAdapter()
    proxies = {"https": "http://proxy.invalid:3128"}

    insecure = _pool_for(adapter, False, proxies=proxies)
    verified = _pool_for(adapter, True, proxies=proxies)

    assert insecure is not verified
    assert insecure.cert_reqs == "CERT_NONE"
    assert verified.cert_reqs == "CERT_REQUIRED"
    assert verified.proxy.host == "proxy.invalid"
    assert _pool_for(adapter, True, proxies=proxies) is verified


class _StopSend(Exception):
    pass


def test_send_selects_pool_from_request_tls_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = HTTPAdapter()
    request = _prepared(URL)
    calls: List[Tuple[Any, ...]] = []

    def get_connection_with_tls_context(
        request: Any, verify: Any, proxies: Any = None, cert: Any = None
    ) -> Any:
        calls.append((request, verify, proxies, cert))
        raise _StopSend()

    monkeypatch.setattr(
        adapter, "get_connection_with_tls_context", get_connection_with_tls_context
    )

    with pytest.raises(_StopSend):
        adapter.send(request, verify="ca.pem", cert="client.pem", proxies={})

    assert calls == [(request, "ca.pem", {}, "client.pem")]


class _OkHandler(http.server.BaseHTTPRequestHandler):
    # HTTP/1.1 keeps the TLS connection open so that the client pools it and
    # may reuse it for the next request to the same host.
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


class _TLSServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Number of TLS connections whose handshake succeeded.
        self.connections = 0
        super().__init__(*args, **kwargs)

    def server_bind(self) -> None:
        # Skip HTTPServer.server_bind()'s socket.getfqdn() reverse DNS lookup,
        # which can stall for tens of seconds on some CI hosts.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    def get_request(self) -> Any:
        # The TLS handshake happens on accept(); a client rejecting the
        # server certificate makes it raise before the connection is counted.
        request = super().get_request()
        self.connections += 1
        return request


@pytest.fixture(scope="module")
def tls_cert(tmp_path_factory: pytest.TempPathFactory) -> Tuple[str, str]:
    """Returns the paths of a self-signed certificate and its private key."""
    # Delay the import requiring cryptography, as tests/conftest.py does.
    from cryptography import x509
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(
        public_exponent=65537, key_size=2048, backend=default_backend()
    )
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=10))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256(), default_backend())
    )

    directory = str(tmp_path_factory.mktemp("tls"))
    cert_path = os.path.join(directory, "cert.pem")
    key_path = os.path.join(directory, "key.pem")
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(key_path, "wb") as f:
        f.write(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
    return cert_path, key_path


@pytest.fixture
def tls_server(tls_cert: Tuple[str, str]) -> Iterator[_TLSServer]:
    cert_path, key_path = tls_cert
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)

    server = _TLSServer(("127.0.0.1", 0), _OkHandler)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _url(server: _TLSServer) -> str:
    host, port = server.server_address[:2]
    return f"https://{host}:{port}/simple/"


@pytest.fixture
def session() -> Iterator[requests.Session]:
    with requests.Session() as session:
        # Keep proxy and CA bundle environment variables out of the way.
        session.trust_env = False
        yield session


def _get_unverified(session: requests.Session, url: str) -> requests.Response:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InsecureRequestWarning)
        return session.get(url, verify=False, timeout=10)


def test_identical_tls_settings_reuse_connection(
    tls_server: _TLSServer, tls_cert: Tuple[str, str], session: requests.Session
) -> None:
    url = _url(tls_server)
    cert_path, _ = tls_cert

    assert _get_unverified(session, url).status_code == 200
    assert _get_unverified(session, url).status_code == 200
    assert tls_server.connections == 1

    assert session.get(url, verify=cert_path, timeout=10).status_code == 200
    assert session.get(url, verify=cert_path, timeout=10).status_code == 200
    assert tls_server.connections == 2


def test_unverified_connection_not_reused_for_verified_request(
    tls_server: _TLSServer, session: requests.Session
) -> None:
    url = _url(tls_server)

    assert _get_unverified(session, url).status_code == 200

    # The self-signed certificate must be rejected rather than the request
    # riding on the connection pooled by the verify=False request.
    with pytest.raises(requests.exceptions.SSLError):
        session.get(url, timeout=10)
    assert tls_server.connections == 1


def test_custom_ca_connection_not_reused_for_default_trust_store(
    tls_server: _TLSServer, tls_cert: Tuple[str, str], session: requests.Session
) -> None:
    url = _url(tls_server)
    cert_path, _ = tls_cert

    assert session.get(url, verify=cert_path, timeout=10).status_code == 200

    # A connection verified against a caller-supplied CA bundle must not be
    # reused for a request that relies on the default trust store.
    with pytest.raises(requests.exceptions.SSLError):
        session.get(url, timeout=10)
    assert tls_server.connections == 1


def test_pip_trusted_host_adapter_still_skips_verification(
    tls_server: _TLSServer,
) -> None:
    host, port = tls_server.server_address[:2]
    session = PipSession(trusted_hosts=[f"{host}:{port}"])
    session.trust_env = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InsecureRequestWarning)
            response = session.get(_url(tls_server), timeout=10)
    finally:
        session.close()

    assert response.status_code == 200

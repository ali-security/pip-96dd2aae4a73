"""Tests for the CA bundle shipped with pip's vendored certifi."""

import hashlib
import os
import ssl
from typing import List

from pip._vendor import certifi

# SHA-256 fingerprint of "GLOBALTRUST 2020", removed from the bundle
# (CVE-2024-39689, certifi 2024.7.4).
GLOBALTRUST_2020_SHA256 = (
    "9a296a5182d1d451a2e37f439b74daafa267523329f90f9a0d2007c334e23c9a"
)

# Number of certificates in the certifi 2023.7.22 bundle, minus the removed root.
EXPECTED_CERT_COUNT = 141 - 1


def _bundle_der_certs() -> List[bytes]:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(cafile=certifi.where())
    return ctx.get_ca_certs(binary_form=True)


def test_globaltrust_2020_removed() -> None:
    fingerprints = {hashlib.sha256(der).hexdigest() for der in _bundle_der_certs()}
    assert GLOBALTRUST_2020_SHA256 not in fingerprints


def test_bundle_loads_with_expected_cert_count() -> None:
    assert len(_bundle_der_certs()) == EXPECTED_CERT_COUNT


def test_pem_cert_count_matches_loaded_count() -> None:
    content = certifi.contents()
    assert "GLOBALTRUST 2020" not in content
    assert content.count("-----BEGIN CERTIFICATE-----") == EXPECTED_CERT_COUNT


# Ported from upstream certifi/tests/test_certify.py (pip does not vendor
# certifi's tests).
def test_cabundle_exists() -> None:
    assert os.path.exists(certifi.where())


def test_read_contents() -> None:
    content = certifi.contents()
    assert "-----BEGIN CERTIFICATE-----" in content

"""ProviderProfile.fetch_models must decode a gzipped catalog body.

Kimi Coding's ``/models`` endpoint answers with ``Content-Encoding: gzip``. The fetch used
to call ``resp.read().decode()`` on the compressed bytes, which raised UnicodeDecodeError;
the exception was swallowed and the caller silently fell back to a stale static catalog
instead of the live one. Decoding is driven by the RESPONSE header, so a server that
compresses without being asked still parses.
"""

import gzip
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread

from providers.base import ProviderProfile


class _GzipModelHandler(BaseHTTPRequestHandler):
    """Serves /models as a gzipped JSON body."""

    models = [{"id": "k3"}, {"id": "k3.1-pro"}]

    def do_GET(self):
        if self.path.rstrip("/") == "/models":
            body = gzip.compress(json.dumps({"data": self.models}).encode())
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # suppress noise


class _PlainModelHandler(_GzipModelHandler):
    """Same catalog, uncompressed body and no Content-Encoding header."""

    def do_GET(self):
        if self.path.rstrip("/") == "/models":
            body = json.dumps({"data": self.models}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


def _start_plain_server():
    server = HTTPServer(("127.0.0.1", 0), _PlainModelHandler)
    port = server.server_address[1]
    Thread(target=server.serve_forever, daemon=True).start()
    return server, port


def _start_server():
    server = HTTPServer(("127.0.0.1", 0), _GzipModelHandler)
    port = server.server_address[1]
    Thread(target=server.serve_forever, daemon=True).start()
    return server, port


class TestFetchModelsGzip:
    def test_gzipped_catalog_is_decoded(self):
        server, port = _start_server()
        try:
            profile = ProviderProfile(name="kimi-test", base_url=f"http://127.0.0.1:{port}")
            result = profile.fetch_models(api_key="test-key")
        finally:
            server.shutdown()
        assert result == ["k3", "k3.1-pro"]

    def test_plain_catalog_still_parses(self):
        """The decode path must not break a body that is NOT compressed."""
        server, port = _start_plain_server()
        try:
            profile = ProviderProfile(name="kimi-test", base_url=f"http://127.0.0.1:{port}")
            result = profile.fetch_models(api_key="test-key")
        finally:
            server.shutdown()
        assert result == ["k3", "k3.1-pro"]

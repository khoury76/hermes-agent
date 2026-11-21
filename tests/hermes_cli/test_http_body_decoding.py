"""Response-body decoding must follow the RESPONSE ``Content-Encoding`` header.

The generic catalog fetcher used to decompress only when the REQUEST had asked for gzip
(``Accept-Encoding: gzip``) AND the server said gzip -- so a server that compresses
unasked (or a request that never advertised gzip) fed compressed bytes to json.loads and
lost the whole catalog.
"""

import gzip
import zlib

from hermes_cli.http_body import decode_response_body
from hermes_cli.models import _get_json


class _Resp:
    def __init__(self, body, headers):
        self._body = body
        self.headers = headers

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestDecodeResponseBody:
    def test_gzip(self):
        payload = b'{"data": []}'
        assert decode_response_body(gzip.compress(payload), {"Content-Encoding": "gzip"}) == payload

    def test_deflate(self):
        payload = b'{"data": []}'
        assert decode_response_body(zlib.compress(payload), {"Content-Encoding": "deflate"}) == payload

    def test_plain_passes_through(self):
        payload = b'{"data": []}'
        assert decode_response_body(payload, {"Content-Type": "application/json"}) == payload

    def test_corrupt_gzip_is_returned_untouched(self):
        """A broken payload must not raise here -- the caller decides what to do."""
        assert decode_response_body(b"not-gzip", {"Content-Encoding": "gzip"}) == b"not-gzip"


class TestGetJsonGzip:
    def test_decodes_gzip_even_without_request_header(self):
        payload = b'{"data": [{"id": "k3.1-pro"}]}'
        body = gzip.compress(payload)

        def opener(req, **kwargs):
            return _Resp(body, {"Content-Encoding": "gzip"})

        out = _get_json("https://example.invalid/models", timeout=5, opener=opener)
        assert out == {"data": [{"id": "k3.1-pro"}]}

    def test_plain_json(self):
        payload = b'{"data": [{"id": "k3"}]}'

        def opener(req, **kwargs):
            return _Resp(payload, {"Content-Type": "application/json"})

        out = _get_json("https://example.invalid/models", timeout=5, opener=opener)
        assert out == {"data": [{"id": "k3"}]}

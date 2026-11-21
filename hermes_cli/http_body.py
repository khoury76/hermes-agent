"""Shared decoding of HTTP response bodies for the model-catalog fetchers.

The RESPONSE's ``Content-Encoding`` header is authoritative. urllib never decompresses for
us, and a server may gzip a body even when the client never asked for it -- so deciding
from the request's ``Accept-Encoding`` (as the generic catalog fetcher used to) silently
lost whole live catalogs. Kimi Coding answers its ``/models`` endpoint gzipped: the fetch
raised ``UnicodeDecodeError``, the exception was swallowed, and the picker fell back to a
stale static list instead of the live one.
"""

from __future__ import annotations

import gzip
import zlib
from typing import Any


def decode_response_body(body: bytes, headers: Any) -> bytes:
    """Return *body* decoded per the response ``Content-Encoding`` header.

    A missing or unrecognised encoding returns the body untouched, and a corrupt payload is
    returned as-is rather than raising -- the caller decides whether it can still be parsed.
    """
    encoding = ""
    try:
        encoding = (headers.get("Content-Encoding") or "").strip().lower()
    except Exception:
        encoding = ""
    if encoding == "gzip":
        try:
            return gzip.decompress(body)
        except Exception:
            return body
    if encoding == "deflate":
        try:
            return zlib.decompress(body)
        except Exception:
            try:
                return zlib.decompress(body, -zlib.MAX_WBITS)
            except Exception:
                return body
    return body

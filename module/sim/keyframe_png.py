"""Minimal stdlib-only RGB PNG encoder for diagnostic simulation keyframes."""

from __future__ import annotations

import struct
import zlib


def encode_rgb_png(width: int, height: int, rgb_rows: list[bytes]) -> bytes:
    """Encode raw 8-bit RGB scanlines into a standards-compliant PNG byte string."""

    if width <= 0 or height <= 0 or len(rgb_rows) != height:
        raise ValueError("invalid PNG dimensions or row count")
    raw = bytearray()
    for row in rgb_rows:
        if len(row) != width * 3:
            raise ValueError("each RGB row must have length width * 3")
        raw.append(0)  # filter type 0 (None)
        raw.extend(row)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


__all__ = ["encode_rgb_png"]

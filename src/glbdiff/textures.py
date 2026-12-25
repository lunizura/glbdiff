from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass


def sniff_image_header(data: bytes) -> tuple[str, int | None, int | None]:
    """Sniff MIME type and pixel dimensions (width, height) from image header bytes."""
    n = len(data)

    # PNG: 8-byte signature + length(4) + "IHDR"(4) + width(4) + height(4)
    if n >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack_from(">II", data, 16)
        return ("image/png", w, h)

    # JPEG: SOI 0xFF 0xD8 followed by marker segments until SOF0..SOF3 or SOS
    if n >= 4 and data[:2] == b"\xff\xd8":
        pos = 2
        while pos + 2 <= n:
            if data[pos] != 0xFF:
                break
            while pos < n and data[pos] == 0xFF:
                pos += 1
            if pos >= n:
                break
            mk = data[pos]
            pos += 1
            if mk in (0xD8, 0xD9) or (0xD0 <= mk <= 0xD7) or mk == 0x01:
                continue
            if mk == 0xDA:
                break
            if pos + 2 > n:
                break
            seg_len = struct.unpack_from(">H", data, pos)[0]
            if seg_len < 2 or pos + seg_len > n:
                break
            if mk in (0xC0, 0xC1, 0xC2, 0xC3) and seg_len >= 7:
                h, w = struct.unpack_from(">HH", data, pos + 3)
                return ("image/jpeg", w, h)
            pos += seg_len
        return ("image/jpeg", None, None)

    # WebP: RIFF....WEBP + VP8X / VP8L / VP8
    if n >= 16 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk_fourcc = data[12:16]
        if chunk_fourcc == b"VP8X" and n >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return ("image/webp", w, h)
        if chunk_fourcc == b"VP8L" and n >= 25 and data[20] == 0x2F:
            bits = struct.unpack_from("<I", data, 21)[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return ("image/webp", w, h)
        if chunk_fourcc == b"VP8 " and n >= 30 and data[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack_from("<HH", data, 26)
            return ("image/webp", w & 0x3FFF, h & 0x3FFF)
        return ("image/webp", None, None)

    # KTX2: 12-byte magic + vkFormat(4) + typeSize(4) + pixelWidth(4) + pixelHeight(4)
    if n >= 28 and data[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
        w, h = struct.unpack_from("<II", data, 20)
        return ("image/ktx2", w, h)

    return ("application/octet-stream", None, None)


def estimate_vram_bytes(width: int | None, height: int | None) -> int | None:
    """RGBA8 footprint with a full mip chain (4/3x), or None if dims unknown."""
    if not width or not height or width < 0 or height < 0:
        return None
    if width > 65536 or height > 65536:
        return None
    return (width * height * 4 * 4) // 3


def perceptual_hash(data: bytes, mime_type: str) -> str | None:
    """64-bit average hash (16 hex chars) for decodable images, else None.

    PNG is decoded with the standard library only (zlib inflate + unfilter),
    bounded so a crafted header cannot force a huge allocation. Other
    formats return None rather than a misleading byte-level hash.
    """
    if mime_type != "image/png":
        return None
    gray = _decode_png_gray(data)
    if gray is None:
        return None
    width, height, pixels = gray
    # Box-average down to 8x8.
    cells: list[float] = []
    for cy in range(8):
        y0 = cy * height // 8
        y1 = max(y0 + 1, (cy + 1) * height // 8)
        for cx in range(8):
            x0 = cx * width // 8
            x1 = max(x0 + 1, (cx + 1) * width // 8)
            total = 0
            count = 0
            for y in range(y0, min(y1, height)):
                row = pixels[y * width : (y + 1) * width]
                total += sum(row[x0:x1])
                count += x1 - x0
            cells.append(total / count if count else 0.0)
    mean = sum(cells) / len(cells)
    bits = 0
    for i, value in enumerate(cells):
        if value >= mean:
            bits |= 1 << (63 - i)
    return f"{bits:016x}"


def hash_distance(a: str | None, b: str | None) -> int | None:
    """Hamming distance between two perceptual hashes (0..64)."""
    if not a or not b:
        return None
    try:
        return bin(int(a, 16) ^ int(b, 16)).count("1")
    except ValueError:
        return None


_MAX_PNG_PIXELS = 64 * 1024 * 1024
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


@dataclass(frozen=True)
class _PngScanlines:
    """Inflated but still filtered PNG image data."""

    width: int
    height: int
    bit_depth: int
    color_type: int
    palette: bytes
    transparency: bytes
    raw: bytes


def _read_png(data: bytes) -> _PngScanlines | None:
    """Inflate a non-interlaced PNG. None if unsupported or malformed."""
    if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    width = height = 0
    bit_depth = color_type = interlace = None
    palette = transparency = b""
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack_from(">I", data, pos)[0]
        chunk_type = data[pos + 4 : pos + 8]
        start = pos + 8
        if length > len(data) or start + length > len(data):
            return None
        chunk = data[start : start + length]
        if chunk_type == b"IHDR" and length >= 13:
            width, height = struct.unpack_from(">II", chunk, 0)
            bit_depth, color_type = chunk[8], chunk[9]
            interlace = chunk[12]
        elif chunk_type == b"PLTE":
            palette = chunk
        elif chunk_type == b"tRNS":
            transparency = chunk
        elif chunk_type == b"IDAT":
            idat.extend(chunk)
            if len(idat) > 256 * 1024 * 1024:
                return None
        elif chunk_type == b"IEND":
            break
        pos = start + length + 4  # skip CRC
    if (
        not width
        or not height
        or width * height > _MAX_PNG_PIXELS
        or interlace != 0
        or bit_depth not in (8, 16)
        or color_type not in _PNG_CHANNELS
        or (color_type == 3 and bit_depth != 8)
        or not idat
    ):
        return None
    stride = width * _PNG_CHANNELS[color_type] * (bit_depth // 8)
    # Cap decompressed size to the exact expected scanline payload so a
    # zip-bomb IDAT cannot expand unboundedly.
    expected = (stride + 1) * height
    try:
        raw = zlib.decompressobj().decompress(bytes(idat), expected + 1)
    except zlib.error:
        return None
    if len(raw) != expected:
        return None
    return _PngScanlines(width, height, bit_depth, color_type, palette, transparency, raw)


def same_png_pixels(a: bytes, b: bytes) -> bool:
    """True when two PNGs differ only in compression or metadata.

    Compares inflated scanlines, so it is fast but may miss images that
    were re-filtered; perceptual_hash() handles those.
    """
    first = _read_png(a)
    return first is not None and first == _read_png(b)


def _unfilter_row(filter_type: int, row: bytes, prev: bytes, bpp: int) -> bytes | None:
    if filter_type == 0:
        return row
    if filter_type == 2:
        return bytes([(x + up) & 0xFF for x, up in zip(row, prev)])
    if filter_type not in (1, 3, 4):
        return None
    # The rest depend on the pixel to the left: handle each byte lane alone.
    out = bytearray(len(row))
    for lane in range(bpp):
        values = []
        push = values.append
        left = 0
        if filter_type == 1:
            for x in row[lane::bpp]:
                left = (x + left) & 0xFF
                push(left)
        elif filter_type == 3:
            for x, up in zip(row[lane::bpp], prev[lane::bpp]):
                left = (x + ((left + up) >> 1)) & 0xFF
                push(left)
        else:
            corner = 0
            for x, up in zip(row[lane::bpp], prev[lane::bpp]):
                pa = up - corner
                pb = left - corner
                pc = pa + pb
                if pa < 0:
                    pa = -pa
                if pb < 0:
                    pb = -pb
                if pc < 0:
                    pc = -pc
                if pa > pb or pa > pc:
                    left = up if pb <= pc else corner
                left = (x + left) & 0xFF
                corner = up
                push(left)
        out[lane::bpp] = bytes(values)
    return bytes(out)


def _decode_png_gray(data: bytes) -> tuple[int, int, bytes] | None:
    """Decode a non-interlaced PNG to 8-bit grayscale. None if unsupported."""
    png = _read_png(data)
    if png is None:
        return None
    sample = png.bit_depth // 8
    bpp = _PNG_CHANNELS[png.color_type] * sample
    stride = png.width * bpp
    palette_gray = bytes(
        (r * 299 + g * 587 + b * 114) // 1000
        for r, g, b in zip(png.palette[0::3], png.palette[1::3], png.palette[2::3])
    )[:256].ljust(256, b"\0")
    gray = bytearray()
    prev = bytes(stride)
    for offset in range(0, len(png.raw), stride + 1):
        row = _unfilter_row(
            png.raw[offset], png.raw[offset + 1 : offset + 1 + stride], prev, bpp
        )
        if row is None:
            return None
        prev = row
        # High byte for 16-bit samples; palette lookup for colour type 3.
        if png.color_type in (0, 4):
            gray += row[::bpp]
        elif png.color_type == 3:
            gray += row[::bpp].translate(palette_gray)
        else:
            gray += bytes([
                (r * 299 + g * 587 + b * 114) // 1000
                for r, g, b in zip(row[::bpp], row[sample::bpp], row[2 * sample :: bpp])
            ])
    return png.width, png.height, bytes(gray)

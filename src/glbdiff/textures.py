from __future__ import annotations

import struct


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


def _decode_png_gray(data: bytes) -> tuple[int, int, bytes] | None:
    """Decode a non-interlaced PNG to 8-bit grayscale. None if unsupported."""
    import zlib

    if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    width = height = 0
    bit_depth = color_type = interlace = None
    palette: bytes = b""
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
        or color_type not in (0, 2, 3, 4, 6)
        or not idat
    ):
        return None
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    bytes_per_sample = 2 if bit_depth == 16 else 1
    bpp = channels * bytes_per_sample
    stride = width * bpp
    try:
        # Cap decompressed size to the exact expected scanline payload so a
        # zip-bomb IDAT cannot expand unboundedly.
        expected = (stride + 1) * height
        raw = zlib.decompressobj().decompress(bytes(idat), expected + 1)
        if len(raw) > expected:
            return None
    except zlib.error:
        return None
    if len(raw) < (stride + 1) * height:
        return None
    # Unfilter scanlines.
    out_rows: list[bytes] = []
    prev = bytearray(stride)
    offset = 0
    for _y in range(height):
        filter_type = raw[offset]
        offset += 1
        row = bytearray(raw[offset : offset + stride])
        offset += stride
        if filter_type == 0:
            pass
        elif filter_type == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif filter_type == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif filter_type == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pred) & 0xFF
        else:
            return None
        out_rows.append(bytes(row))
        prev = row
    # Convert to grayscale (high byte for 16-bit; palette lookup for type 3).
    gray = bytearray(width * height)
    step = bpp
    for y, row in enumerate(out_rows):
        base = y * width
        if color_type == 0 or color_type == 4:
            for x in range(width):
                gray[base + x] = row[x * step]
        elif color_type == 3:
            for x in range(width):
                idx = row[x] * 3
                if idx + 2 < len(palette):
                    r, g, b = palette[idx], palette[idx + 1], palette[idx + 2]
                    gray[base + x] = (r * 299 + g * 587 + b * 114) // 1000
        else:
            for x in range(width):
                i = x * step
                r, g, b = row[i], row[i + bytes_per_sample], row[i + 2 * bytes_per_sample]
                gray[base + x] = (r * 299 + g * 587 + b * 114) // 1000
    return width, height, bytes(gray)

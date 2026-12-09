from __future__ import annotations

import unicodedata

# C0/C1 controls (incl. ESC, BEL, DEL) and bidi/format overrides that can
# smuggle terminal escape sequences (OSC-8 hyperlinks, title sets) or spoof
# rendered text when untrusted glTF names reach a terminal, textconv output,
# Markdown, or an HTML page.
_DANGEROUS = frozenset(
    list(range(0x00, 0x20))
    + [0x7F]
    + list(range(0x80, 0xA0))
    + [0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069, 0xFEFF]
)


def clean_text(value: object, *, max_len: int = 512) -> str:
    """Return *value* as display-safe text: control/format chars stripped.

    Tab/newline/carriage-return become single spaces so a crafted name cannot
    forge extra textconv lines or Markdown structure. Length is capped so a
    megabyte-long name cannot flood a report.
    """
    text = value if isinstance(value, str) else str(value)
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if code in _DANGEROUS:
            if ch in "\t\n\r":
                out.append(" ")
            continue
        if unicodedata.category(ch) == "Cf" and code not in (0x200C, 0x200D):
            continue
        out.append(ch)
    cleaned = "".join(out).replace("`", "'")
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1] + "…"
    return cleaned


def md_code(value: object) -> str:
    """Render *value* inside a Markdown code span that cannot break out.

    Backticks are removed (a name containing ``` would otherwise close a
    fence / code span and inject headings or links), and newlines/controls
    are stripped by :func:`clean_text`.
    """
    return "`" + clean_text(value).replace("`", "'") + "`"


def md_text(value: object) -> str:
    """Escape *value* for plain Markdown text (no link/heading injection)."""
    text = clean_text(value)
    for ch in ("\\", "`", "*", "_", "[", "]", "<", ">", "|"):
        text = text.replace(ch, "\\" + ch)
    if text.startswith("#"):
        text = "\\" + text
    return text

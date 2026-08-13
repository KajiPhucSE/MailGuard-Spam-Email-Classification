"""Robust parsing utilities for raw RFC/MIME emails.

The parser intentionally keeps structural information separate from model text.
This lets later feature pipelines use headers and HTML without teaching the text
model corpus-specific transport headers such as ``Received``.
"""

from __future__ import annotations

from dataclasses import dataclass
from email import policy
from email.header import decode_header, make_header
from email.message import Message
from email.parser import BytesParser, Parser
from typing import Mapping

from bs4 import BeautifulSoup


@dataclass(frozen=True)
class ParsedEmail:
    """Serializable fields extracted from one email."""

    subject: str
    plain_body: str
    html_body: str
    body: str
    from_header: str
    to_header: str
    reply_to: str
    return_path: str
    message_id: str
    date: str
    content_type: str
    is_multipart: bool
    attachment_names: tuple[str, ...]
    headers: Mapping[str, tuple[str, ...]]


def html_to_text(text: object) -> str:
    """Convert HTML to visible text while dropping executable/style content."""

    soup = BeautifulSoup(str(text or ""), "lxml")
    for tag in soup(["script", "style", "head", "meta", "noscript"]):
        tag.decompose()
    return " ".join(soup.stripped_strings)


def _parse_message(raw_email: str | bytes) -> Message:
    if isinstance(raw_email, bytes):
        try:
            decoded = raw_email.decode("utf-8-sig")
        except UnicodeDecodeError:
            return BytesParser(policy=policy.compat32).parsebytes(raw_email)
        return Parser(policy=policy.compat32).parsestr(decoded)
    return Parser(policy=policy.compat32).parsestr(str(raw_email or ""))


def _header(message: Message, name: str) -> str:
    value = message.get(name, "")
    try:
        value = str(make_header(decode_header(str(value or ""))))
    except (LookupError, UnicodeDecodeError):
        value = str(value or "")
    return " ".join(value.split())


def _decode_text_part(part: Message) -> str:
    """Decode a MIME text part without allowing one bad charset to fail parsing."""

    raw_payload = part.get_payload()
    transfer_encoding = str(part.get("Content-Transfer-Encoding", "")).lower()
    if isinstance(raw_payload, str) and transfer_encoding not in {
        "base64",
        "quoted-printable",
    }:
        return raw_payload

    payload = part.get_payload(decode=True)
    if isinstance(payload, bytes):
        candidates = [part.get_content_charset(), "utf-8", "latin-1"]
        for charset in candidates:
            if not charset:
                continue
            try:
                return payload.decode(charset)
            except (LookupError, UnicodeDecodeError):
                continue
        return payload.decode("utf-8", errors="replace")

    return raw_payload if isinstance(raw_payload, str) else ""


def _join_unique(parts: list[str]) -> str:
    output: list[str] = []
    seen: set[str] = set()
    for part in parts:
        value = part.strip()
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return "\n\n".join(output)


def parse_email(raw_email: str | bytes) -> ParsedEmail:
    """Parse raw email or ordinary text into stable, model-ready components."""

    message = _parse_message(raw_email)
    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachment_names: list[str] = []

    parts = message.walk() if message.is_multipart() else (message,)
    for part in parts:
        if part.is_multipart():
            continue

        filename = part.get_filename()
        disposition = (part.get_content_disposition() or "").lower()
        if filename:
            attachment_names.append(" ".join(str(filename).split()))
        if disposition == "attachment":
            continue

        content_type = part.get_content_type().lower()
        if content_type == "text/plain":
            plain_parts.append(_decode_text_part(part))
        elif content_type == "text/html":
            html_parts.append(_decode_text_part(part))

    plain_body = _join_unique(plain_parts)
    html_body = _join_unique(html_parts)
    preferred_body = plain_body or html_to_text(html_body)

    grouped_headers: dict[str, list[str]] = {}
    for name, value in message.items():
        grouped_headers.setdefault(name.lower(), []).append(
            " ".join(str(value).split())
        )

    return ParsedEmail(
        subject=_header(message, "Subject"),
        plain_body=plain_body,
        html_body=html_body,
        body=preferred_body,
        from_header=_header(message, "From"),
        to_header=_header(message, "To"),
        reply_to=_header(message, "Reply-To"),
        return_path=_header(message, "Return-Path"),
        message_id=_header(message, "Message-ID").lower(),
        date=_header(message, "Date"),
        content_type=message.get_content_type().lower(),
        is_multipart=message.is_multipart(),
        attachment_names=tuple(attachment_names),
        headers={name: tuple(values) for name, values in grouped_headers.items()},
    )

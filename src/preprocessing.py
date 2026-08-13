"""One preprocessing source of truth for training and inference."""

from __future__ import annotations

from dataclasses import dataclass
import email
from email import policy
import re
import unicodedata

from .email_parser import ParsedEmail, html_to_text, parse_email


RAW_EMAIL_HEADER_RE = re.compile(
    r"^(From|Subject|Return-Path|Received):", re.MULTILINE
)
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
NUMBER_RE = re.compile(r"\d+")
LONG_TOKEN_RE = re.compile(r"[a-z0-9]{20,}")
NON_ASCII_LETTER_RE = re.compile(r"[^a-z\s]")
WHITESPACE_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
REPLY_MARKER_RE = re.compile(
    r"^(?:(?:[-_=*][ \t]*){2,}(?:original message|forwarded (?:message|by))\b.*|"
    r"begin forwarded message|on .{0,200} wrote:)\s*$",
    re.IGNORECASE,
)
SPACE_BEFORE_PUNCTUATION_RE = re.compile(r"\s+([,.;:!?])")
# Keep this pattern linear-time.  The former nested ``\s*`` form could
# catastrophically backtrack on Enron lines such as
# ``- - - ... forwarded by ...`` when ``fullmatch`` ultimately failed.
REPEATED_SEPARATOR_RE = re.compile(r"[-_=*](?:[ \t]*[-_=*]){3,}")


@dataclass(frozen=True)
class EmailViews:
    """Parallel text views consumed by different model families."""

    parsed: ParsedEmail
    legacy_text: str
    semantic_text: str
    character_text: str


@dataclass(frozen=True)
class RobustEmailViews:
    """Domain-normalized text and structural views for mixed-corpus models."""

    word_text: str
    character_text: str
    visible_chars: int
    subject_chars: int
    body_chars: int
    metadata_text: str


def _legacy_read_email(raw_email: object):
    try:
        return email.message_from_string(str(raw_email))
    except Exception:
        return email.message_from_string(str(raw_email), policy=policy.default)


def _legacy_extract_content(message) -> tuple[str, str]:
    """Preserve the exact extraction behavior used to train legacy artifacts."""

    subject = message.get("Subject", "")
    body = ""

    if message.is_multipart():
        for part in message.walk():
            if part.get_content_type() == "text/plain":
                try:
                    payload = part.get_payload(decode=True)
                    if payload:
                        body = payload.decode(
                            part.get_content_charset() or "utf-8", errors="ignore"
                        )
                except Exception:
                    body = str(part.get_payload())
                if body:
                    break

        if not body:
            for part in message.walk():
                if part.get_content_type() == "text/html":
                    try:
                        payload = part.get_payload(decode=True)
                        if payload:
                            body = payload.decode(
                                part.get_content_charset() or "utf-8", errors="ignore"
                            )
                    except Exception:
                        body = str(part.get_payload())
                    if body:
                        break
    else:
        try:
            payload = message.get_payload(decode=True)
            if payload:
                body = payload.decode(
                    message.get_content_charset() or "utf-8", errors="ignore"
                )
            else:
                body = str(message.get_payload())
        except Exception:
            body = str(message.get_payload())

    return str(subject or ""), body


def legacy_clean_email_text(text: object) -> str:
    """Exact cleaner used by the existing TF-IDF and pickle models."""

    cleaned = html_to_text(text)
    cleaned = cleaned.lower()
    cleaned = EMAIL_RE.sub(" escapeemail ", cleaned)
    cleaned = URL_RE.sub(" escapeurl ", cleaned)
    cleaned = NUMBER_RE.sub(" escapenumber ", cleaned)
    cleaned = LONG_TOKEN_RE.sub(" escapelong ", cleaned)
    cleaned = NON_ASCII_LETTER_RE.sub(" ", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def looks_like_raw_email(text: object) -> bool:
    return bool(RAW_EMAIL_HEADER_RE.search(str(text or "")[:500]))


def prepare_legacy_text(raw_text: object) -> str:
    """Create input for existing artifacts without training-serving skew."""

    if isinstance(raw_text, bytes):
        value = raw_text.decode("utf-8", errors="replace")
    else:
        value = str(raw_text or "")
    if looks_like_raw_email(value):
        subject, body = _legacy_extract_content(_legacy_read_email(value))
        value = subject + " " + body
    return legacy_clean_email_text(value)


def normalize_semantic_text(text: object) -> str:
    """Normalize display text while retaining punctuation, case, and Unicode."""

    value = unicodedata.normalize("NFKC", str(text or ""))
    value = ZERO_WIDTH_RE.sub("", value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[^\S\n]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def normalize_character_text(text: object) -> str:
    """Normalize line endings but preserve obfuscating/invisible characters."""

    value = unicodedata.normalize("NFKC", str(text or ""))
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[^\S\n]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def truncate_text(text: object, max_chars: int, head_ratio: float = 0.65) -> str:
    """Keep the beginning and end of long mail identically in train and serve."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 < head_ratio < 1:
        raise ValueError("head_ratio must be between 0 and 1")
    value = str(text or "")
    if len(value) <= max_chars:
        return value
    marker = "\n[...TRUNCATED...]\n"
    content_budget = max(1, max_chars - len(marker))
    head_size = max(1, int(content_budget * head_ratio))
    tail_size = max(0, content_budget - head_size)
    return value[:head_size] + marker + (value[-tail_size:] if tail_size else "")


def strip_quoted_history(text: object) -> str:
    """Remove quoted replies/forwarded history that creates corpus shortcuts."""

    output: list[str] = []
    for line in normalize_semantic_text(text).splitlines():
        stripped = line.strip()
        if REPLY_MARKER_RE.match(stripped):
            break
        if stripped.startswith(">"):
            continue
        if REPEATED_SEPARATOR_RE.fullmatch(stripped):
            continue
        output.append(line)
    return "\n".join(output).strip()


def normalize_robust_character_text(text: object) -> str:
    """Normalize source formatting while retaining useful obfuscation signals."""

    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    value = ZERO_WIDTH_RE.sub(" <zero_width> ", value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = SPACE_BEFORE_PUNCTUATION_RE.sub(r"\1", value)
    value = REPEATED_SEPARATOR_RE.sub(" <separator> ", value)
    value = EMAIL_RE.sub(" <email> ", value)
    value = URL_RE.sub(" <url> ", value)
    value = NUMBER_RE.sub(" <number> ", value)
    value = LONG_TOKEN_RE.sub(" <long> ", value)
    value = re.sub(r"[^\S\n]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def structural_email_tokens(parsed: ParsedEmail, subject: str, body: str) -> tuple[str, ...]:
    """Return coarse, source-agnostic email structure indicators.

    The tokens intentionally avoid sender/domain identities and exact header values,
    which are common corpus shortcuts.  They capture only properties available at
    inference time and useful for distinguishing mailing-list/newsletter HAM from
    bulk spam.
    """

    headers = parsed.headers
    visible = f"{subject}\n{body}"
    tokens: list[str] = []
    tokens.append("meta_html" if parsed.html_body else "meta_plain")
    if parsed.plain_body and parsed.html_body:
        tokens.append("meta_multipart_alternative")
    elif parsed.is_multipart:
        tokens.append("meta_multipart")
    if parsed.attachment_names:
        tokens.append("meta_attachment")
    if "list-id" in headers:
        tokens.append("meta_list_id")
    if "list-unsubscribe" in headers:
        tokens.append("meta_list_unsubscribe")
    precedence = " ".join(headers.get("precedence", ())).casefold()
    if any(value in precedence for value in ("bulk", "list", "junk")):
        tokens.append("meta_bulk_precedence")
    if re.match(r"^(?:re|fw|fwd)\s*:", subject, flags=re.IGNORECASE):
        tokens.append("meta_reply_or_forward")

    url_count = len(URL_RE.findall(visible))
    if url_count == 0:
        tokens.append("meta_url_none")
    elif url_count == 1:
        tokens.append("meta_url_one")
    elif url_count <= 4:
        tokens.append("meta_url_few")
    else:
        tokens.append("meta_url_many")

    visible_length = len(subject) + len(body)
    if visible_length < 80:
        tokens.append("meta_length_tiny")
    elif visible_length < 500:
        tokens.append("meta_length_short")
    elif visible_length < 5_000:
        tokens.append("meta_length_medium")
    else:
        tokens.append("meta_length_long")
    if any(ord(character) > 127 for character in visible):
        tokens.append("meta_unicode")
    return tuple(tokens)


def build_robust_email_views(raw_text: str | bytes) -> RobustEmailViews:
    """Build case/format-normalized v3 views from visible message content."""

    parsed = parse_email(raw_text)
    subject = normalize_semantic_text(parsed.subject)
    body = strip_quoted_history(parsed.body)
    attachment_text = " ".join(parsed.attachment_names)
    visible = "\n".join(part for part in (subject, body, attachment_text) if part)
    metadata_tokens = structural_email_tokens(parsed, subject, body)
    metadata_text = " ".join(metadata_tokens)
    word_text = " ".join(
        part for part in (legacy_clean_email_text(visible), metadata_text) if part
    )
    character_text = normalize_robust_character_text(
        "\n".join(part for part in (subject, body, attachment_text, metadata_text) if part)
    )
    return RobustEmailViews(
        word_text=word_text,
        character_text=character_text,
        visible_chars=len(subject) + len(body),
        subject_chars=len(subject),
        body_chars=len(body),
        metadata_text=metadata_text,
    )


def build_email_views(raw_text: str | bytes) -> EmailViews:
    """Build consistent views for legacy, TF-IDF-char, and Transformer models."""

    parsed = parse_email(raw_text)
    subject = normalize_semantic_text(parsed.subject)
    body = normalize_semantic_text(parsed.body)
    semantic_text = f"[SUBJECT]\n{subject}\n[BODY]\n{body}".strip()

    character_body = parsed.plain_body or parsed.html_body
    character_text = normalize_character_text(
        f"Subject: {parsed.subject}\n\n{character_body}"
    )

    return EmailViews(
        parsed=parsed,
        legacy_text=prepare_legacy_text(raw_text),
        semantic_text=semantic_text,
        character_text=character_text,
    )

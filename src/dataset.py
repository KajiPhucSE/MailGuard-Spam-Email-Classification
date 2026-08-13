"""Dataset auditing, duplicate grouping, and leakage-safe temporal splits."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import unicodedata
import zlib
from typing import Iterator

from .email_parser import ParsedEmail, parse_email


CSV_FIELD_LIMIT = min(sys.maxsize, 2_147_483_647)
EMPTY_SIGNATURE_VALUE = (1 << 64) - 1
URL_RE = re.compile(r"https?://[^\s<>]+|www\.[^\s<>]+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+'-]+@[\w.-]+\.\w+\b", re.UNICODE)
NUMBER_RE = re.compile(r"\d+")
LONG_TOKEN_RE = re.compile(r"\b[a-z0-9]{20,}\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"<(?:url|email|number|long)>|[\w]+", re.UNICODE)
MESSAGE_ID_RE = re.compile(r"<[^<>\s]+>")
WHITESPACE_RE = re.compile(r"\s+")


def _file_sha256(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    """Return the byte-level digest used to bind a manifest to its input CSV."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ManifestRecord:
    row_id: str
    source: str
    source_row: int
    csv_row: int
    label: int
    origin_chars: int
    subject_chars: int
    body_chars: int
    content_type: str
    has_html: int
    is_multipart: int
    url_count: int
    attachment_count: int
    message_id_hash: str
    thread_id_hash: str
    raw_hash: str
    visible_hash: str
    template_hash: str
    token_count: int
    parsed_date: str
    text_empty: int
    parse_error: str = ""
    duplicate_group_id: str = ""
    duplicate_group_size: int = 1
    is_duplicate_canonical: int = 1
    duplicate_label_conflict: int = 0
    initial_split: str = ""
    split: str = ""
    exclusion_reason: str = ""
    signature: tuple[int, ...] = field(default_factory=tuple, repr=False)

    def manifest_dict(self) -> dict[str, object]:
        values = asdict(self)
        values.pop("signature")
        return values


@dataclass(frozen=True)
class DatasetExample:
    row_id: str
    source_row: int
    label: int
    origin: str


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> bool:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return False
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1
        return True


def _digest(value: str, length: int = 24) -> str:
    if not value:
        return ""
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:length]


def _normalize_visible(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    return WHITESPACE_RE.sub(" ", value).strip()


def template_tokens(subject: str, body: str) -> list[str]:
    """Normalize volatile values while retaining the lexical template."""

    value = unicodedata.normalize("NFKC", f"{subject}\n{body}").casefold()
    value = EMAIL_RE.sub(" <email> ", value)
    value = URL_RE.sub(" <url> ", value)
    value = LONG_TOKEN_RE.sub(" <long> ", value)
    value = NUMBER_RE.sub(" <number> ", value)
    return TOKEN_RE.findall(value)


def _stable_hash64(value: str) -> int:
    encoded = value.encode("utf-8", errors="replace")
    low = zlib.crc32(encoded) & 0xFFFFFFFF
    high = zlib.crc32(encoded, 0x9E3779B9) & 0xFFFFFFFF
    return (high << 32) | low


def one_permutation_signature(
    tokens: list[str], num_bins: int = 32, max_tokens: int = 384
) -> tuple[int, ...]:
    """Compact deterministic MinHash-style signature for near duplicates."""

    if num_bins <= 0 or num_bins & (num_bins - 1):
        raise ValueError("num_bins must be a positive power of two")
    if len(tokens) > max_tokens:
        half = max_tokens // 2
        tokens = tokens[:half] + tokens[-half:]

    width = 4 if len(tokens) >= 4 else 1
    shingles = {
        "\x1f".join(tokens[index : index + width])
        for index in range(max(1, len(tokens) - width + 1))
        if tokens[index : index + width]
    }
    signature = [EMPTY_SIGNATURE_VALUE] * num_bins
    mask = num_bins - 1
    shift = num_bins.bit_length() - 1
    for shingle in shingles:
        hashed = _stable_hash64(shingle)
        bucket = hashed & mask
        value = hashed >> shift
        if value < signature[bucket]:
            signature[bucket] = value
    return tuple(signature)


def signature_similarity(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    if len(left) != len(right):
        raise ValueError("signatures must have equal length")
    comparable = 0
    matches = 0
    for left_value, right_value in zip(left, right, strict=True):
        if left_value == EMPTY_SIGNATURE_VALUE and right_value == EMPTY_SIGNATURE_VALUE:
            continue
        comparable += 1
        if left_value == right_value and left_value != EMPTY_SIGNATURE_VALUE:
            matches += 1
    return matches / comparable if comparable else 0.0


def _band_keys(signature: tuple[int, ...], band_size: int = 4):
    if len(signature) % band_size:
        raise ValueError("signature length must be divisible by band_size")
    for start in range(0, len(signature), band_size):
        band = signature[start : start + band_size]
        if EMPTY_SIGNATURE_VALUE not in band:
            yield (start // band_size, *band)


def _message_ids(values: tuple[str, ...]) -> list[str]:
    output: list[str] = []
    for value in values:
        matches = MESSAGE_ID_RE.findall(value)
        if matches:
            output.extend(item.casefold() for item in matches)
        elif value.strip():
            output.append(value.strip().casefold())
    return output


def _thread_key(parsed: ParsedEmail) -> str:
    references = _message_ids(parsed.headers.get("references", ()))
    if references:
        return references[0]
    replies = _message_ids(parsed.headers.get("in-reply-to", ()))
    if replies:
        return replies[0]
    return parsed.message_id


def _parsed_date(value: str) -> str:
    if not value:
        return ""
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return ""
    if parsed is None:
        return ""
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.isoformat()


def _build_record(
    source: str, source_row: int, label: int, origin: str
) -> ManifestRecord:
    parse_error = ""
    try:
        parsed = parse_email(origin)
    except Exception as exc:  # Defensive fallback for malformed real-world MIME.
        parse_error = f"{type(exc).__name__}: {str(exc)[:160]}"
        parsed = parse_email("")

    visible = f"{parsed.subject}\n{parsed.body}"
    normalized_visible = _normalize_visible(visible)
    tokens = template_tokens(parsed.subject, parsed.body)
    message_id_hash = _digest(parsed.message_id)
    thread_id_hash = _digest(_thread_key(parsed))
    url_material = f"{parsed.subject}\n{parsed.plain_body}\n{parsed.html_body}"

    return ManifestRecord(
        row_id=f"{source}-{source_row:06d}",
        source=source,
        source_row=source_row,
        csv_row=source_row + 1,
        label=label,
        origin_chars=len(origin),
        subject_chars=len(parsed.subject),
        body_chars=len(parsed.body),
        content_type=parsed.content_type,
        has_html=int(bool(parsed.html_body)),
        is_multipart=int(parsed.is_multipart),
        url_count=len(URL_RE.findall(url_material)),
        attachment_count=len(parsed.attachment_names),
        message_id_hash=message_id_hash,
        thread_id_hash=thread_id_hash,
        raw_hash=_digest(origin),
        visible_hash=_digest(normalized_visible),
        template_hash=_digest(" ".join(tokens)),
        token_count=len(tokens),
        parsed_date=_parsed_date(parsed.date),
        text_empty=int(not normalized_visible),
        parse_error=parse_error,
        signature=one_permutation_signature(tokens),
    )


def _union_exact_duplicates(
    records: list[ManifestRecord], union_find: UnionFind
) -> Counter:
    reason_counts: Counter = Counter()
    for field_name in ("message_id_hash", "raw_hash", "visible_hash"):
        seen: dict[str, int] = {}
        for index, record in enumerate(records):
            key = getattr(record, field_name)
            if not key:
                continue
            previous = seen.get(key)
            if previous is None:
                seen[key] = index
            elif union_find.union(previous, index):
                reason_counts[field_name] += 1
    return reason_counts


def _union_near_duplicates(
    records: list[ManifestRecord],
    union_find: UnionFind,
    threshold: float,
    min_tokens: int,
) -> int:
    buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
    union_count = 0

    for index, record in enumerate(records):
        if record.token_count < min_tokens:
            continue
        candidate_indexes: set[int] = set()
        keys = list(_band_keys(record.signature))
        for key in keys:
            candidate_indexes.update(buckets.get(key, ()))

        representatives: dict[int, int] = {}
        for candidate in candidate_indexes:
            representatives.setdefault(union_find.find(candidate), candidate)

        for candidate in sorted(representatives.values()):
            other = records[candidate]
            length_ratio = min(record.token_count, other.token_count) / max(
                record.token_count, other.token_count
            )
            if length_ratio < 0.85:
                continue
            if signature_similarity(record.signature, other.signature) >= threshold:
                if union_find.union(candidate, index):
                    union_count += 1

        for key in keys:
            buckets[key].append(index)

    return union_count


def _annotate_duplicate_groups(
    records: list[ManifestRecord], union_find: UnionFind
) -> dict[str, int]:
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        groups[union_find.find(index)].append(index)

    conflict_groups = 0
    duplicate_rows = 0
    max_group_size = 1
    for indexes in groups.values():
        indexes.sort(key=lambda index: records[index].source_row)
        canonical_index = indexes[0]
        group_id = "dup-" + _digest(records[canonical_index].row_id, length=16)
        labels = {records[index].label for index in indexes}
        conflict = len(labels) > 1
        conflict_groups += int(conflict)
        duplicate_rows += len(indexes) - 1
        max_group_size = max(max_group_size, len(indexes))

        for index in indexes:
            records[index].duplicate_group_id = group_id
            records[index].duplicate_group_size = len(indexes)
            records[index].is_duplicate_canonical = int(index == canonical_index)
            records[index].duplicate_label_conflict = int(conflict)

    return {
        "groups": len(groups),
        "duplicate_rows": duplicate_rows,
        "conflict_groups": conflict_groups,
        "max_group_size": max_group_size,
    }


def assign_temporal_splits(
    records: list[ManifestRecord],
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> dict[str, int]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 < validation_ratio < 1 - train_ratio:
        raise ValueError("validation_ratio leaves no test partition")

    eligible = [
        record
        for record in records
        if record.is_duplicate_canonical
        and not record.duplicate_label_conflict
        and not record.text_empty
        and not record.parse_error
    ]
    eligible.sort(key=lambda record: record.source_row)
    train_end = int(len(eligible) * train_ratio)
    validation_end = int(len(eligible) * (train_ratio + validation_ratio))

    for position, record in enumerate(eligible):
        if position < train_end:
            record.initial_split = "train"
        elif position < validation_end:
            record.initial_split = "validation"
        else:
            record.initial_split = "test"
        record.split = record.initial_split

    for record in records:
        if record.initial_split:
            continue
        record.split = "excluded"
        if record.parse_error:
            record.exclusion_reason = "parse_error"
        elif record.duplicate_label_conflict:
            record.exclusion_reason = "duplicate_label_conflict"
        elif not record.is_duplicate_canonical:
            record.exclusion_reason = "duplicate"
        elif record.text_empty:
            record.exclusion_reason = "text_empty"
        else:
            record.exclusion_reason = "not_eligible"

    split_rank = {"train": 0, "validation": 1, "test": 2}
    thread_groups: dict[str, list[ManifestRecord]] = defaultdict(list)
    for record in eligible:
        if record.thread_id_hash:
            thread_groups[record.thread_id_hash].append(record)

    excluded_cross_thread = 0
    crossing_threads = 0
    for thread_records in thread_groups.values():
        ranks = {split_rank[record.initial_split] for record in thread_records}
        if len(ranks) <= 1:
            continue
        crossing_threads += 1
        earliest_rank = min(ranks)
        for record in thread_records:
            if split_rank[record.initial_split] > earliest_rank:
                record.split = "excluded"
                record.exclusion_reason = "cross_split_thread"
                excluded_cross_thread += 1

    return {
        "eligible_before_thread_guard": len(eligible),
        "crossing_threads": crossing_threads,
        "excluded_cross_split_thread": excluded_cross_thread,
    }


def _split_counts(records: list[ManifestRecord]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        counts[record.split][str(record.label)] += 1
    return {
        split: {
            "total": sum(labels.values()),
            "ham": labels["0"],
            "spam": labels["1"],
        }
        for split, labels in sorted(counts.items())
    }


def _write_outputs(
    records: list[ManifestRecord], output_dir: Path, summary: dict[str, object]
) -> None:
    processed_dir = output_dir / "processed"
    splits_dir = output_dir / "splits"
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = processed_dir / "email_manifest.csv"
    fieldnames = list(records[0].manifest_dict()) if records else []
    with manifest_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record.manifest_dict())

    for split in ("train", "validation", "test"):
        ids = [record.row_id for record in records if record.split == split]
        (splits_dir / f"{split}_ids.txt").write_text(
            "\n".join(ids) + ("\n" if ids else ""), encoding="utf-8"
        )

    (processed_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def prepare_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    source: str = "trec07p",
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    near_duplicate_threshold: float = 0.95,
    min_near_duplicate_tokens: int = 20,
    progress_every: int = 5_000,
) -> dict[str, object]:
    """Audit a raw CSV and generate a privacy-safe split manifest."""

    started = time.perf_counter()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    source = re.sub(r"[^a-zA-Z0-9_-]+", "-", source).strip("-").lower()
    if not source:
        raise ValueError("source must contain at least one safe character")

    csv.field_size_limit(CSV_FIELD_LIMIT)
    records: list[ManifestRecord] = []
    dataset_digest = hashlib.sha256()
    label_counts: Counter = Counter()

    with input_path.open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        if not reader.fieldnames or not {"label", "origin"}.issubset(reader.fieldnames):
            raise ValueError("input CSV must contain label and origin columns")

        for source_row, row in enumerate(reader, start=1):
            raw_label = str(row.get("label", "")).strip()
            if raw_label not in {"0", "1"}:
                raise ValueError(f"invalid label {raw_label!r} at source row {source_row}")
            origin = row.get("origin", "") or ""
            label = int(raw_label)
            record = _build_record(source, source_row, label, origin)
            records.append(record)
            label_counts[raw_label] += 1
            dataset_digest.update(f"{label}:{record.raw_hash}\n".encode("ascii"))

            if progress_every and source_row % progress_every == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"parsed={source_row} elapsed_s={elapsed:.1f}",
                    flush=True,
                )

    union_find = UnionFind(len(records))
    exact_reasons = _union_exact_duplicates(records, union_find)
    near_unions = _union_near_duplicates(
        records,
        union_find,
        threshold=near_duplicate_threshold,
        min_tokens=min_near_duplicate_tokens,
    )
    duplicate_summary = _annotate_duplicate_groups(records, union_find)
    split_guard_summary = assign_temporal_splits(
        records,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
    )

    summary: dict[str, object] = {
        "schema_version": 1,
        "source": source,
        "input_sha256": _file_sha256(input_path),
        "input_file": input_path.name,
        "dataset_digest": dataset_digest.hexdigest(),
        "rows": len(records),
        "labels": {"ham": label_counts["0"], "spam": label_counts["1"]},
        "parse_errors": sum(bool(record.parse_error) for record in records),
        "empty_text": sum(record.text_empty for record in records),
        "exact_duplicate_unions": dict(exact_reasons),
        "near_duplicate_unions": near_unions,
        "duplicate_groups": duplicate_summary,
        "split_guard": split_guard_summary,
        "split_counts": _split_counts(records),
        "exclusion_reasons": dict(
            Counter(
                record.exclusion_reason
                for record in records
                if record.exclusion_reason
            )
        ),
        "config": {
            "train_ratio": train_ratio,
            "validation_ratio": validation_ratio,
            "test_ratio": 1 - train_ratio - validation_ratio,
            "near_duplicate_threshold": near_duplicate_threshold,
            "min_near_duplicate_tokens": min_near_duplicate_tokens,
            "signature_bins": 32,
            "signature_shingle_words": 4,
            "signature_max_tokens": 384,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    _write_outputs(records, output_dir, summary)
    return summary


def iter_split_examples(
    input_path: str | Path,
    manifest_path: str | Path,
    split: str,
) -> Iterator[DatasetExample]:
    """Stream raw messages belonging to one generated split."""

    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")

    selected: dict[int, tuple[str, int]] = {}
    with Path(manifest_path).open("r", encoding="utf-8", newline="") as manifest_file:
        for row in csv.DictReader(manifest_file):
            if row["split"] == split:
                selected[int(row["source_row"])] = (row["row_id"], int(row["label"]))

    csv.field_size_limit(CSV_FIELD_LIMIT)
    with Path(input_path).open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        for source_row, row in enumerate(reader, start=1):
            selected_value = selected.get(source_row)
            if selected_value is None:
                continue
            row_id, expected_label = selected_value
            label = int(row["label"])
            if label != expected_label:
                raise ValueError(f"label mismatch for {row_id}")
            yield DatasetExample(
                row_id=row_id,
                source_row=source_row,
                label=label,
                origin=row["origin"],
            )

"""Deterministic, leakage-safe training for the website LR/NB classifiers.

This module is the source of truth for the three legacy-compatible files loaded
by :class:`src.inference.LegacySpamPredictor`.  Hyperparameters are selected on
the validation split.  The test split is transformed and scored only after the
configuration has been locked and the final models have been refit on
train+validation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
import gc
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence
import uuid
import zipfile

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB

from .dataset import CSV_FIELD_LIMIT
from .dataset import prepare_dataset
from .inference import LegacySpamPredictor
from .preprocessing import prepare_legacy_text


SEED = 42
TARGET_VALIDATION_FPR = 0.01
MIN_VALIDATION_SPAM_RECALL = 0.90
MAX_PER_DOMAIN_VALIDATION_FPR = 0.05
MIN_PER_DOMAIN_SPAM_RECALL = 0.80
MAX_SHORT_HAM_VALIDATION_FPR = 0.08
SHORT_EMAIL_MAX_TOKENS = 18
SHORT_HAM_WEIGHT_MULTIPLIER = 2.0
EXTERNAL_VALIDATION_RATIO = 0.20
DEFAULT_DEVELOPMENT_CORPORA = ("enron", "spamassassin", "lingspam")
ALLOWED_DEVELOPMENT_CORPORA = frozenset(DEFAULT_DEVELOPMENT_CORPORA)
SPAMASSASSIN_ARCHIVES = {
    "20030228_easy_ham.tar.bz2": {"label": 0, "root": "easy_ham", "source": "spamassassin_easy_ham", "count": 2500, "sha256": "2b7b65904bcfcc31d2b5f51946f2d261370b257402cbbd62930b46ab83367438"},
    "20030228_easy_ham_2.tar.bz2": {"label": 0, "root": "easy_ham_2", "source": "spamassassin_easy_ham_2", "count": 1400, "sha256": "b4bd3dc5ae5b40f38e99a0e41ad7d16b428b56e818e3a6ffa07330d62004dd38"},
    "20030228_hard_ham.tar.bz2": {"label": 0, "root": "hard_ham", "source": "spamassassin_hard_ham", "count": 250, "sha256": "ce2ce67880643dbde65ea7f85bffbfe4417349c4bd80b6b0de56262ae6b0a9c9"},
    "20030228_spam.tar.bz2": {"label": 1, "root": "spam", "source": "spamassassin_spam", "count": 500, "sha256": "c08debc32413804949a866be45ef78195cec2cbafd1da744ed76cdb860589743"},
    "20050311_spam_2.tar.bz2": {"label": 1, "root": "spam_2", "source": "spamassassin_spam_2", "count": 1396, "sha256": "44280a0e28bf7645b2279e8e42659271ad82c6f40bf8d364dbda7f1df344a765"},
}
SPAMASSASSIN_MESSAGE_RE = re.compile(r"^\d{5}\.[0-9a-f]{32}$")
LINGSPAM_ARCHIVE_SHA256 = "e3a0bb61dff2f1e47c368d1c376c27f79319cd600a8784ea3872e4b77d22c148"
LINGSPAM_EXPECTED_PART_COUNTS = {
    1: (241, 48), 2: (241, 48), 3: (241, 48), 4: (241, 48), 5: (242, 48),
    6: (241, 48), 7: (241, 48), 8: (241, 48), 9: (241, 48), 10: (242, 49),
}
LINGSPAM_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.txt$")
LINGSPAM_MAX_MESSAGE_BYTES = 1_048_576
COURSEWORK_ACCEPTANCE_THRESHOLDS = {
    "minimum_precision_spam": 0.97,
    "minimum_recall_spam": 0.95,
    "minimum_f1_spam": 0.95,
    "minimum_macro_f1": 0.95,
    "maximum_fpr": 0.02,
}
LR_C_VALUES = (0.25, 0.5, 1.0, 2.0, 4.0)
LR_CLASS_WEIGHTS: tuple[None | str, ...] = (None, "balanced")
NB_ALPHA_VALUES = (0.01, 0.05, 0.1, 0.5, 1.0)
MODEL_FILENAMES = (
    "tfidf_vectorizer.pkl",
    "logistic_spam_model.pkl",
    "naive_bayes_spam_model.pkl",
)
METRICS_FILENAME = "spam_classifier_lr_nb_metrics.json"
COMPARISON_FILENAME = "spam_classifier_lr_nb_comparison.csv"
LEAKAGE_KEYS = (
    "duplicate_group_id",
    "raw_hash",
    "visible_hash",
    "message_id_hash",
    "thread_id_hash",
)
TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "max_features": 100_000,
    "min_df": 2,
    "max_df": 0.98,
    "stop_words": "english",
    "strip_accents": "unicode",
    "sublinear_tf": True,
    "dtype": np.float64,
}

# These messages are never added to a training split.  They are an independent,
# deterministic serving regression check for the most visible failure mode of
# corpus-trained spam filters: marking a short, ordinary reply as SPAM.
SHORT_HAM_REGRESSION_EMAILS = (
    "Subject: Thanks\n\nThanks for your help.",
    "Subject: Meeting\n\nCan we meet at 10 tomorrow?",
    "Subject: Re: project\n\nLooks good to me.",
    "Subject: Lunch\n\nAre you free for lunch today?",
    "Subject: Document\n\nI attached the revised document.",
    "Subject: Call\n\nPlease call me when you are available.",
    "Subject: Schedule\n\nTuesday afternoon works for me.",
    "Subject: Update\n\nThe task is complete.",
    "Subject: Question\n\nCould you review this when you have time?",
    "Subject: Reminder\n\nThe class starts at nine.",
    "Subject: Re: agenda\n\nConfirmed, see you there.",
    "Subject: Notes\n\nHere are the meeting notes.",
    "Subject: Approval\n\nI approve the latest version.",
    "Subject: Team\n\nGood work everyone.",
    "Subject: Tomorrow\n\nI will send it tomorrow.",
)
SPAM_REGRESSION_EMAILS = (
    "Subject: Claim your prize now\n\nClick here to receive your free reward.",
    "Subject: Urgent winner notice\n\nYou won cash. Claim immediately.",
    "Subject: Limited offer\n\nBuy now and save 90 percent today only.",
    "Subject: Account suspended\n\nVerify your password at this link now.",
    "Subject: Free gift card\n\nComplete this survey to collect your gift.",
    "Subject: Congratulations\n\nYou were selected for an exclusive reward.",
    "Subject: Make money fast\n\nEarn thousands from home with no experience.",
    "Subject: Cheap medicine\n\nOrder discount pills without a prescription.",
    "Subject: Lottery payment\n\nSend your bank details to release the funds.",
    "Subject: Final warning\n\nOpen the attachment and confirm your account.",
)


@dataclass(frozen=True)
class TrainingPaths:
    """Resolved filesystem contract for one training run."""

    project_dir: Path
    input_path: Path
    manifest_path: Path
    summary_path: Path
    splits_dir: Path
    reports_dir: Path

    @classmethod
    def from_project(cls, project_dir: str | Path) -> "TrainingPaths":
        root = Path(project_dir).resolve()
        return cls(
            project_dir=root,
            input_path=root / "email_origin.csv",
            manifest_path=root / "data" / "processed" / "email_manifest.csv",
            summary_path=root / "data" / "processed" / "dataset_summary.json",
            splits_dir=root / "data" / "splits",
            reports_dir=root / "reports",
        )


@dataclass(frozen=True)
class ActiveManifestRow:
    row_id: str
    source_row: int
    label: int
    split: str


@dataclass
class DatasetContract:
    """Validated manifest metadata; row identifiers never enter reports."""

    active_rows: tuple[ActiveManifestRow, ...]
    expected_input_sha256: str
    summary: dict[str, Any]
    audit: dict[str, Any]


@dataclass
class PreprocessedSplits:
    texts: dict[str, list[str]]
    labels: dict[str, np.ndarray]
    audit: dict[str, Any]
    sources: dict[str, list[str]] | None = None


@dataclass(frozen=True)
class DevelopmentRecord:
    """One cleaned external message before global deduplication and splitting."""

    source: str
    record_id: str
    label: int
    text: str
    text_hash: str
    group_id: str
    order_key: str
    split_hint: str | None = None


@dataclass
class MixedDevelopmentData:
    """TREC07 fixed splits plus external train/validation-only corpora."""

    texts: dict[str, list[str]]
    labels: dict[str, np.ndarray]
    sources: dict[str, list[str]]
    audit: dict[str, Any]


class DatasetContractError(ValueError):
    """Raised when the dataset, manifest, or split files no longer agree."""


class PublicationError(RuntimeError):
    """Raised when a model triplet cannot be safely published or restored."""


class _HashingReader(io.RawIOBase):
    """Hash raw CSV bytes while TextIOWrapper performs the only data scan."""

    def __init__(self, raw: io.BufferedReader, digest: Any):
        self.raw = raw
        self.digest = digest

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray) -> int:
        count = self.raw.readinto(buffer)
        if count:
            self.digest.update(memoryview(buffer)[:count])
        return count

    def close(self) -> None:
        try:
            self.raw.close()
        finally:
            super().close()


def file_sha256(path: str | Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {description}: {path}")


def _load_summary(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetContractError(f"Summary JSON không hợp lệ: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetContractError("Dataset summary phải là một JSON object")
    expected = value.get("input_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise DatasetContractError(
            "dataset_summary.json thiếu input_sha256; hãy chạy lại prepare_dataset"
        )
    return value


def _read_split_ids(splits_dir: Path) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    seen: set[str] = set()
    for split in ("train", "validation", "test"):
        path = splits_dir / f"{split}_ids.txt"
        _require_file(path, f"danh sách ID của split {split}")
        values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        values = [value for value in values if value]
        if len(values) != len(set(values)):
            raise DatasetContractError(f"{path.name} chứa row_id trùng lặp")
        overlap = seen.intersection(values)
        if overlap:
            raise DatasetContractError(
                f"row_id xuất hiện trong nhiều split ({len(overlap)} trường hợp)"
            )
        seen.update(values)
        result[split] = values
    return result


def validate_dataset_contract(
    paths: TrainingPaths, *, verify_input_sha256: bool = True
) -> DatasetContract:
    """Validate SHA, manifest/split consistency, and cross-split leakage guards."""

    for path, description in (
        (paths.input_path, "email_origin.csv"),
        (paths.manifest_path, "email_manifest.csv"),
        (paths.summary_path, "dataset_summary.json"),
    ):
        _require_file(path, description)

    summary = _load_summary(paths.summary_path)
    expected_sha = str(summary["input_sha256"]).lower()
    if summary.get("input_file") not in (None, paths.input_path.name):
        raise DatasetContractError("Tên CSV trong summary không khớp input hiện tại")

    split_file_ids = _read_split_ids(paths.splits_dir)
    manifest_split_ids: dict[str, list[str]] = defaultdict(list)
    active_rows: list[ActiveManifestRow] = []
    all_row_ids: set[str] = set()
    all_source_rows: set[int] = set()
    manifest_counts: Counter[tuple[str, int]] = Counter()
    leakage_owners: dict[str, dict[str, str]] = {
        key: {} for key in LEAKAGE_KEYS
    }
    crossing_counts: Counter[str] = Counter()
    manifest_total = 0

    with paths.manifest_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"row_id", "source_row", "label", "split", *LEAKAGE_KEYS}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise DatasetContractError(
                f"Manifest thiếu cột bắt buộc: {', '.join(sorted(missing))}"
            )
        for manifest_total, row in enumerate(reader, start=1):
            row_id = str(row["row_id"])
            if not row_id or row_id in all_row_ids:
                raise DatasetContractError("Manifest có row_id rỗng hoặc trùng lặp")
            all_row_ids.add(row_id)
            try:
                source_row = int(row["source_row"])
                label = int(row["label"])
            except (TypeError, ValueError) as exc:
                raise DatasetContractError("source_row/label trong manifest không hợp lệ") from exc
            if source_row <= 0 or source_row in all_source_rows:
                raise DatasetContractError("Manifest có source_row không hợp lệ hoặc trùng lặp")
            all_source_rows.add(source_row)
            if label not in (0, 1):
                raise DatasetContractError("Manifest chỉ chấp nhận label 0 hoặc 1")
            split = str(row["split"])
            if split not in {"train", "validation", "test", "excluded"}:
                raise DatasetContractError(f"Split không hợp lệ: {split!r}")
            manifest_counts[(split, label)] += 1
            if split not in {"train", "validation", "test"}:
                continue

            active_rows.append(ActiveManifestRow(row_id, source_row, label, split))
            manifest_split_ids[split].append(row_id)
            for key in LEAKAGE_KEYS:
                value = str(row.get(key, "")).strip()
                if not value:
                    continue
                previous = leakage_owners[key].get(value)
                if previous is not None and previous != split:
                    crossing_counts[key] += 1
                else:
                    leakage_owners[key][value] = split

    expected_rows = summary.get("rows")
    if expected_rows is not None and int(expected_rows) != manifest_total:
        raise DatasetContractError(
            f"Summary ghi {expected_rows} dòng nhưng manifest có {manifest_total} dòng"
        )
    for split in ("train", "validation", "test"):
        if manifest_split_ids[split] != split_file_ids[split]:
            raise DatasetContractError(
                f"{split}_ids.txt không khớp thứ tự/nội dung trong manifest"
            )
        labels = {row.label for row in active_rows if row.split == split}
        if labels != {0, 1}:
            raise DatasetContractError(f"Split {split} phải chứa cả HAM và SPAM")
    if crossing_counts:
        detail = ", ".join(
            f"{key}={count}" for key, count in sorted(crossing_counts.items())
        )
        raise DatasetContractError(f"Phát hiện leakage giữa các split: {detail}")

    actual_sha: str | None = None
    if verify_input_sha256:
        actual_sha = file_sha256(paths.input_path)
        if actual_sha.lower() != expected_sha:
            raise DatasetContractError(
                "SHA-256 của email_origin.csv không khớp dataset_summary.json"
            )

    counts = {
        split: {
            "total": manifest_counts[(split, 0)] + manifest_counts[(split, 1)],
            "ham": manifest_counts[(split, 0)],
            "spam": manifest_counts[(split, 1)],
        }
        for split in ("train", "validation", "test", "excluded")
    }
    audit = {
        "manifest_rows": manifest_total,
        "active_rows": len(active_rows),
        "split_counts": counts,
        "split_id_files_match": True,
        "cross_split_leakage_count": 0,
        "leakage_keys_checked": list(LEAKAGE_KEYS),
        "input_sha256_verified": verify_input_sha256,
        "input_sha256": actual_sha or expected_sha,
        "manifest_sha256": file_sha256(paths.manifest_path),
        "summary_sha256": file_sha256(paths.summary_path),
    }
    return DatasetContract(tuple(active_rows), expected_sha, summary, audit)


def load_preprocessed_splits(
    input_path: str | Path,
    contract: DatasetContract,
    *,
    progress_every: int = 5_000,
) -> PreprocessedSplits:
    """Read the CSV once, retain only cleaned active text, and verify its SHA."""

    input_path = Path(input_path)
    selected = {row.source_row: row for row in contract.active_rows}
    texts = {split: [] for split in ("train", "validation", "test")}
    label_lists: dict[str, list[int]] = {
        split: [] for split in ("train", "validation", "test")
    }
    empty_after_clean: Counter[str] = Counter()
    raw_over_100k: Counter[str] = Counter()
    cleaned_chars: Counter[str] = Counter()
    fingerprints = {
        split: hashlib.sha256() for split in ("train", "validation", "test")
    }
    found = 0
    csv_rows = 0
    csv_labels: Counter[int] = Counter()
    digest = hashlib.sha256()
    csv.field_size_limit(CSV_FIELD_LIMIT)

    raw_file = input_path.open("rb")
    hashing_raw = _HashingReader(raw_file, digest)
    with io.BufferedReader(hashing_raw, buffer_size=16 * 1024 * 1024) as binary:
        with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not {"label", "origin"}.issubset(reader.fieldnames):
                raise DatasetContractError("CSV phải có hai cột label và origin")
            for source_row, row in enumerate(reader, start=1):
                csv_rows = source_row
                raw_label = str(row.get("label", "")).strip()
                if raw_label not in {"0", "1"}:
                    raise DatasetContractError(f"Label không hợp lệ tại dòng dữ liệu {source_row}")
                label = int(raw_label)
                csv_labels[label] += 1
                metadata = selected.get(source_row)
                if metadata is None:
                    continue
                if label != metadata.label:
                    raise DatasetContractError(
                        f"Label CSV/manifest không khớp tại source_row {source_row}"
                    )
                origin = row.get("origin", "") or ""
                if len(origin) > 100_000:
                    raw_over_100k[metadata.split] += 1
                cleaned = prepare_legacy_text(origin)
                if not cleaned:
                    empty_after_clean[metadata.split] += 1
                texts[metadata.split].append(cleaned)
                label_lists[metadata.split].append(label)
                cleaned_chars[metadata.split] += len(cleaned)
                cleaned_hash = hashlib.sha256(
                    cleaned.encode("utf-8", errors="replace")
                ).hexdigest()
                fingerprints[metadata.split].update(
                    f"{metadata.row_id}:{label}:{cleaned_hash}\n".encode("ascii")
                )
                found += 1
                if progress_every and found % progress_every == 0:
                    print(f"Đã tiền xử lý {found:,}/{len(selected):,} email...", flush=True)

    actual_sha = digest.hexdigest()
    if actual_sha.lower() != contract.expected_input_sha256.lower():
        raise DatasetContractError(
            "SHA-256 của email_origin.csv không khớp summary; dừng trước khi huấn luyện"
        )
    if found != len(selected):
        raise DatasetContractError(
            f"Chỉ tìm thấy {found}/{len(selected)} dòng active trong CSV"
        )
    summary_rows = contract.summary.get("rows")
    if summary_rows is not None and int(summary_rows) != csv_rows:
        raise DatasetContractError(
            f"CSV có {csv_rows} dòng, không khớp summary ({summary_rows})"
        )
    expected_labels = contract.summary.get("labels", {})
    if expected_labels:
        if int(expected_labels.get("ham", -1)) != csv_labels[0] or int(
            expected_labels.get("spam", -1)
        ) != csv_labels[1]:
            raise DatasetContractError("Phân bố label của CSV không khớp summary")

    labels = {
        split: np.asarray(label_lists[split], dtype=np.int8)
        for split in ("train", "validation", "test")
    }
    trec_source = str(contract.summary.get("source") or "trec07p").strip().lower()
    sources = {
        split: [trec_source] * len(texts[split])
        for split in ("train", "validation", "test")
    }
    audit = {
        "input_sha256_verified": True,
        "input_sha256": actual_sha,
        "csv_rows": csv_rows,
        "active_rows": found,
        "raw_over_100k_chars": {
            split: raw_over_100k[split]
            for split in ("train", "validation", "test")
        },
        "empty_after_clean": {
            split: empty_after_clean[split]
            for split in ("train", "validation", "test")
        },
        "cleaned_characters": {
            split: cleaned_chars[split]
            for split in ("train", "validation", "test")
        },
        "cleaned_split_fingerprints": {
            split: fingerprints[split].hexdigest()
            for split in ("train", "validation", "test")
        },
    }
    return PreprocessedSplits(
        texts=texts,
        labels=labels,
        audit=audit,
        sources=sources,
    )


_REPLY_SUBJECT_RE = re.compile(r"^(?:(?:re|fw|fwd)\s*:\s*)+", re.IGNORECASE)


def _cleaned_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _private_id(*parts: object) -> str:
    value = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def _corpus_family(source: object) -> str:
    value = str(source)
    if value.startswith("spamassassin_"):
        return "spamassassin"
    if value.startswith("lingspam_"):
        return "lingspam"
    return value


def _thread_group(source: str, subject: object, text_hash: str) -> str:
    normalized = _REPLY_SUBJECT_RE.sub("", str(subject or "").strip())
    normalized = prepare_legacy_text(normalized)
    # Empty and one-character subjects are not reliable thread identifiers.
    key = normalized if len(normalized) >= 2 else text_hash
    return _private_id(source, "thread", key)


def iter_spamassassin_messages(
    archive_paths: Iterable[str | Path],
) -> Iterable[dict[str, object]]:
    """Safely stream the checksum-pinned SpamAssassin archives."""

    for archive_path in archive_paths:
        path = Path(archive_path)
        metadata = SPAMASSASSIN_ARCHIVES.get(path.name)
        if metadata is None:
            raise ValueError(f"unrecognized SpamAssassin archive: {path.name}")
        actual = file_sha256(path)
        if actual != metadata["sha256"]:
            raise ValueError(f"checksum mismatch for {path.name}: {actual}")
        seen = 0
        seen_names: set[str] = set()
        expected_root = str(metadata["root"])
        with tarfile.open(path, mode="r:bz2") as archive:
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if not member.isfile():
                    continue
                if parts == (expected_root, "cmds"):
                    continue
                if (
                    len(parts) != 2
                    or parts[0] != expected_root
                    or not SPAMASSASSIN_MESSAGE_RE.fullmatch(parts[1])
                ):
                    raise ValueError(f"unexpected regular member in {path.name}: {member.name}")
                basename = parts[1]
                if basename in seen_names:
                    raise ValueError(f"duplicate message member in {path.name}: {basename}")
                seen_names.add(basename)
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"cannot read regular member {member.name}")
                seen += 1
                yield {
                    "row_id": f"{metadata['source']}-{seen:05d}",
                    "source": metadata["source"],
                    "source_row": seen,
                    "label": int(metadata["label"]),
                    "origin": stream.read(),
                }
        if seen != metadata["count"]:
            raise ValueError(f"expected {metadata['count']} messages in {path.name}, got {seen}")


def _lingspam_member_identity(member_name: str) -> tuple[int, str] | None:
    if "\\" in member_name or "\x00" in member_name:
        return None
    parts = PurePosixPath(member_name).parts
    if len(parts) < 2 or parts[:2] != ("lingspam_public", "bare"):
        return None
    if (
        len(parts) != 4
        or not re.fullmatch(r"part(?:10|[1-9])", parts[2])
        or not LINGSPAM_FILENAME_RE.fullmatch(parts[3])
    ):
        raise ValueError(f"unexpected regular member in Ling-Spam bare corpus: {member_name}")
    return int(parts[2][4:]), parts[3]


def iter_lingspam_messages(archive_path: str | Path) -> Iterable[dict[str, object]]:
    """Safely stream the checksum-pinned Ling-Spam bare corpus."""

    path = Path(archive_path)
    actual = file_sha256(path)
    if actual != LINGSPAM_ARCHIVE_SHA256:
        raise ValueError(f"checksum mismatch for {path.name}: {actual}")
    with tarfile.open(path, mode="r:gz") as archive:
        selected: list[tuple[int, str, tarfile.TarInfo]] = []
        selected_names: set[str] = set()
        for member in archive.getmembers():
            if not member.isfile():
                continue
            identity = _lingspam_member_identity(member.name)
            if identity is None:
                continue
            part, basename = identity
            if member.name in selected_names:
                raise ValueError(f"duplicate Ling-Spam member: {member.name}")
            if member.size < 0 or member.size > LINGSPAM_MAX_MESSAGE_BYTES:
                raise ValueError(f"unsafe Ling-Spam message size for {member.name}: {member.size}")
            selected_names.add(member.name)
            selected.append((part, basename, member))

        selected.sort(key=lambda item: (item[0], item[1].casefold(), item[1]))
        part_counts = {part: [0, 0] for part in LINGSPAM_EXPECTED_PART_COUNTS}
        for part, basename, _ in selected:
            part_counts[part][int(basename.startswith("spmsg"))] += 1
        actual_counts = {part: tuple(counts) for part, counts in part_counts.items()}
        if actual_counts != LINGSPAM_EXPECTED_PART_COUNTS:
            raise ValueError(f"Ling-Spam per-part class counts do not match: {actual_counts}")

        order_by_part = {part: 0 for part in LINGSPAM_EXPECTED_PART_COUNTS}
        for source_row, (part, basename, member) in enumerate(selected, start=1):
            order_by_part[part] += 1
            order = order_by_part[part]
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"cannot read regular Ling-Spam member {member.name}")
            raw = stream.read(LINGSPAM_MAX_MESSAGE_BYTES + 1)
            if len(raw) != member.size:
                raise ValueError(f"size mismatch while reading Ling-Spam member {member.name}")
            yield {
                "row_id": f"lingspam-part{part:02d}-{order:04d}",
                "source": "lingspam",
                "source_row": source_row,
                "label": int(basename.startswith("spmsg")),
                "origin": raw,
                "part": part,
                "order": order,
            }


def _archive_inventory(project_dir: Path) -> dict[str, dict[str, Any]]:
    """Validate local development archives without ever considering TREC06."""

    raw_dir = project_dir / "data" / "raw"
    enron = raw_dir / "enron_spam_data.zip"
    ling = raw_dir / "lingspam_public.tar.gz"
    spam_dir = raw_dir / "spamassassin"
    spam_names = tuple(SPAMASSASSIN_ARCHIVES)
    result: dict[str, dict[str, Any]] = {}

    def failed(name: str, reason: str) -> None:
        result[name] = {"available": False, "verified": False, "reason": reason}

    if not enron.is_file():
        failed("enron", f"missing:{enron.relative_to(project_dir)}")
    else:
        try:
            with zipfile.ZipFile(enron) as archive:
                if "enron_spam_data.csv" not in archive.namelist():
                    raise ValueError("missing enron_spam_data.csv")
                corrupt = archive.testzip()
                if corrupt is not None:
                    raise ValueError(f"corrupt member: {corrupt}")
            result["enron"] = {
                "available": True,
                "verified": True,
                "files": [{"name": enron.name, "sha256": file_sha256(enron)}],
            }
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            failed("enron", f"invalid:{type(exc).__name__}:{exc}")

    missing_spam = [name for name in spam_names if not (spam_dir / name).is_file()]
    if missing_spam:
        failed("spamassassin", "missing:" + ",".join(missing_spam))
    else:
        try:
            files: list[dict[str, str]] = []
            for name in spam_names:
                path = spam_dir / name
                expected = str(SPAMASSASSIN_ARCHIVES[name]["sha256"])
                actual = file_sha256(path)
                if actual != expected:
                    raise ValueError(f"checksum mismatch for {name}: {actual}")
                files.append({"name": name, "sha256": file_sha256(path)})
            result["spamassassin"] = {
                "available": True,
                "verified": True,
                "files": files,
            }
        except (OSError, ValueError, tarfile.TarError) as exc:
            failed("spamassassin", f"invalid:{type(exc).__name__}:{exc}")

    if not ling.is_file():
        failed("lingspam", f"missing:{ling.relative_to(project_dir)}")
    else:
        try:
            actual = file_sha256(ling)
            if actual != LINGSPAM_ARCHIVE_SHA256:
                raise ValueError(f"checksum mismatch: {actual}")
            result["lingspam"] = {
                "available": True,
                "verified": True,
                "files": [{"name": ling.name, "sha256": file_sha256(ling)}],
            }
        except (OSError, ValueError, tarfile.TarError) as exc:
            failed("lingspam", f"invalid:{type(exc).__name__}:{exc}")
    return result


def resolve_development_corpora(
    project_dir: str | Path,
    requested: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], dict[str, dict[str, Any]]]:
    """Resolve an explicit list or auto-enable every verified local corpus."""

    root = Path(project_dir).resolve()
    inventory = _archive_inventory(root)
    auto = requested is None or tuple(requested) in {(), ("auto",)}
    if auto:
        if not inventory["enron"]["verified"]:
            raise FileNotFoundError(
                "Enron là development corpus bắt buộc nhưng archive không hợp lệ: "
                f"{inventory['enron']['reason']}"
            )
        selected = tuple(
            name
            for name in DEFAULT_DEVELOPMENT_CORPORA
            if inventory[name]["verified"]
        )
    else:
        normalized = tuple(dict.fromkeys(str(name).strip().lower() for name in requested))
        unknown = set(normalized) - ALLOWED_DEVELOPMENT_CORPORA
        if unknown:
            raise ValueError(
                "Development corpus không hợp lệ: " + ", ".join(sorted(unknown))
            )
        if "enron" not in normalized:
            raise ValueError("Pipeline hỗn hợp bắt buộc phải chứa Enron")
        unavailable = [name for name in normalized if not inventory[name]["verified"]]
        if unavailable:
            detail = "; ".join(
                f"{name}={inventory[name].get('reason')}" for name in unavailable
            )
            raise FileNotFoundError(f"Development archive không dùng được: {detail}")
        selected = normalized
    return selected, inventory


def _development_record(
    *,
    source: str,
    record_id: object,
    label: int,
    raw: str | bytes,
    subject: object,
    order_key: object,
    split_hint: str | None = None,
) -> DevelopmentRecord | None:
    text = prepare_legacy_text(raw)
    if not text:
        return None
    text_hash = _cleaned_hash(text)
    return DevelopmentRecord(
        source=source,
        record_id=_private_id(source, record_id),
        label=int(label),
        text=text,
        text_hash=text_hash,
        group_id=_thread_group(source, subject, text_hash),
        order_key=str(order_key or ""),
        split_hint=split_hint,
    )


def _load_enron_records(path: Path) -> tuple[list[DevelopmentRecord], dict[str, Any]]:
    records: list[DevelopmentRecord] = []
    skipped_empty = 0
    invalid_labels = 0
    csv.field_size_limit(CSV_FIELD_LIMIT)
    with zipfile.ZipFile(path) as archive:
        with archive.open("enron_spam_data.csv") as binary:
            stream = io.TextIOWrapper(binary, encoding="utf-8-sig", errors="replace", newline="")
            reader = csv.DictReader(stream)
            required = {"Message ID", "Subject", "Message", "Spam/Ham", "Date"}
            if not required.issubset(reader.fieldnames or ()):
                raise DatasetContractError("Enron CSV thiếu cột bắt buộc")
            for row_number, row in enumerate(reader, start=1):
                raw_label = str(row.get("Spam/Ham") or "").strip().lower()
                if raw_label not in {"ham", "spam"}:
                    invalid_labels += 1
                    continue
                subject = row.get("Subject") or ""
                body = row.get("Message") or ""
                record = _development_record(
                    source="enron",
                    record_id=row.get("Message ID") or row_number,
                    label=1 if raw_label == "spam" else 0,
                    raw=f"Subject: {subject}\n\n{body}",
                    subject=subject,
                    order_key=f"{row.get('Date') or '0000-00-00'}:{row_number:08d}",
                )
                if record is None:
                    skipped_empty += 1
                else:
                    records.append(record)
    return records, {
        "raw_rows": len(records) + skipped_empty + invalid_labels,
        "clean_rows": len(records),
        "skipped_empty": skipped_empty,
        "invalid_labels": invalid_labels,
        "split_policy": "latest_thread_groups_to_validation",
    }


def _message_subject(raw: bytes) -> str:
    try:
        message = BytesParser(policy=policy.default).parsebytes(raw, headersonly=True)
        return str(message.get("Subject") or "")
    except Exception:
        return ""


def _load_spamassassin_records(
    directory: Path,
) -> tuple[list[DevelopmentRecord], dict[str, Any]]:
    records: list[DevelopmentRecord] = []
    skipped_empty = 0
    raw_rows = 0
    paths = [directory / name for name in SPAMASSASSIN_ARCHIVES]
    for row in iter_spamassassin_messages(paths):
        raw_rows += 1
        raw = row["origin"]
        if not isinstance(raw, bytes):
            raw = str(raw).encode("utf-8", errors="replace")
        slice_source = str(row["source"])
        record = _development_record(
            source=slice_source,
            record_id=row["row_id"],
            label=int(row["label"]),
            raw=raw,
            subject=_message_subject(raw),
            order_key=f"{int(row['source_row']):08d}",
            split_hint=None,
        )
        if record is None:
            skipped_empty += 1
        else:
            records.append(record)
    return records, {
        "raw_rows": raw_rows,
        "clean_rows": len(records),
        "skipped_empty": skipped_empty,
        "invalid_labels": 0,
        "split_policy": "stable_group_hash_80_20_within_every_risk_slice",
        "risk_slices": sorted({row.source for row in records}),
    }


def _load_lingspam_records(
    path: Path,
) -> tuple[list[DevelopmentRecord], dict[str, Any]]:
    records: list[DevelopmentRecord] = []
    skipped_empty = 0
    raw_rows = 0
    for row in iter_lingspam_messages(path):
        raw_rows += 1
        raw = row["origin"]
        if not isinstance(raw, bytes):
            raw = str(raw).encode("utf-8", errors="replace")
        part = int(row["part"])
        record = _development_record(
            source=f"lingspam_part{part:02d}",
            record_id=row["row_id"],
            label=int(row["label"]),
            raw=raw,
            subject=_message_subject(raw),
            order_key=f"{int(row['order']):05d}",
            split_hint=None,
        )
        if record is None:
            skipped_empty += 1
        else:
            records.append(record)
    return records, {
        "raw_rows": raw_rows,
        "clean_rows": len(records),
        "skipped_empty": skipped_empty,
        "invalid_labels": 0,
        "split_policy": "stable_group_hash_80_20_within_every_part",
        "representation": "bare_only",
        "risk_slices": sorted({row.source for row in records}),
    }


def _assign_external_splits(
    records: Sequence[DevelopmentRecord],
) -> dict[str, list[DevelopmentRecord]]:
    """Assign whole subject-thread groups to development train or validation."""

    output = {"train": [], "validation": []}
    by_source: dict[str, list[DevelopmentRecord]] = defaultdict(list)
    for record in records:
        by_source[record.source].append(record)

    for source, source_records in sorted(by_source.items()):
        groups: dict[str, list[DevelopmentRecord]] = defaultdict(list)
        for record in source_records:
            groups[record.group_id].append(record)

        group_split: dict[str, str] = {}
        if source == "enron":
            totals = Counter(record.label for record in source_records)
            targets = {
                label: max(1, int(np.ceil(count * EXTERNAL_VALIDATION_RATIO)))
                for label, count in totals.items()
            }
            selected = Counter()
            ordered_groups = sorted(
                groups.items(),
                key=lambda item: (max(row.order_key for row in item[1]), item[0]),
                reverse=True,
            )
            for group_id, rows in ordered_groups:
                group_counts = Counter(row.label for row in rows)
                use_validation = any(
                    selected[label] < targets[label] for label in group_counts
                )
                split = "validation" if use_validation else "train"
                group_split[group_id] = split
                if use_validation:
                    selected.update(group_counts)
        else:
            # Each risk slice is independently represented in validation.  The
            # keyed hash is deterministic and whole thread groups never cross.
            by_label: dict[int, list[tuple[str, list[DevelopmentRecord]]]] = defaultdict(list)
            for group_id, rows in groups.items():
                by_label[int(rows[0].label)].append((group_id, rows))
            for label, label_groups in by_label.items():
                ordered = sorted(
                    label_groups,
                    key=lambda item: (_private_id(SEED, source, item[0]), item[0]),
                )
                validation_count = max(
                    1,
                    int(np.ceil(len(ordered) * EXTERNAL_VALIDATION_RATIO)),
                )
                validation_ids = {
                    group_id for group_id, _ in ordered[:validation_count]
                }
                for group_id, _ in ordered:
                    group_split[group_id] = (
                        "validation" if group_id in validation_ids else "train"
                    )

        for group_id, rows in groups.items():
            output[group_split[group_id]].extend(
                sorted(rows, key=lambda row: (row.order_key, row.record_id))
            )
    return output


def build_mixed_development_data(
    paths: TrainingPaths,
    trec: PreprocessedSplits,
    *,
    development_corpora: Sequence[str] | None = None,
) -> MixedDevelopmentData:
    """Load, globally deduplicate, and append external development corpora."""

    selected, inventory = resolve_development_corpora(
        paths.project_dir, development_corpora
    )
    raw_dir = paths.project_dir / "data" / "raw"
    loaded: list[DevelopmentRecord] = []
    loader_audit: dict[str, Any] = {}
    for corpus in selected:
        if corpus == "enron":
            rows, audit = _load_enron_records(raw_dir / "enron_spam_data.zip")
        elif corpus == "spamassassin":
            rows, audit = _load_spamassassin_records(raw_dir / "spamassassin")
        elif corpus == "lingspam":
            rows, audit = _load_lingspam_records(raw_dir / "lingspam_public.tar.gz")
        else:  # pragma: no cover - protected by resolver
            raise AssertionError(corpus)
        loaded.extend(rows)
        loader_audit[corpus] = audit

    trec_hash_labels: dict[str, set[int]] = defaultdict(set)
    for split in ("train", "validation", "test"):
        for text, label in zip(trec.texts[split], trec.labels[split], strict=True):
            trec_hash_labels[_cleaned_hash(text)].add(int(label))

    external_groups: dict[str, list[DevelopmentRecord]] = defaultdict(list)
    for record in loaded:
        external_groups[record.text_hash].append(record)
    source_priority = {name: index for index, name in enumerate(selected)}
    deduplicated: list[DevelopmentRecord] = []
    duplicate_audit: Counter[str] = Counter()
    per_source_dropped: Counter[str] = Counter()
    for text_hash, rows in external_groups.items():
        if text_hash in trec_hash_labels:
            reason = (
                "label_conflict_with_trec07"
                if any(row.label not in trec_hash_labels[text_hash] for row in rows)
                else "duplicate_of_trec07"
            )
            duplicate_audit[reason] += len(rows)
            per_source_dropped.update(row.source for row in rows)
            continue
        labels = {row.label for row in rows}
        if len(labels) != 1:
            duplicate_audit["external_label_conflict"] += len(rows)
            per_source_dropped.update(row.source for row in rows)
            continue
        ordered = sorted(
            rows,
            key=lambda row: (source_priority[_corpus_family(row.source)], row.record_id),
        )
        deduplicated.append(ordered[0])
        if len(ordered) > 1:
            duplicate_audit["external_duplicate"] += len(ordered) - 1
            per_source_dropped.update(row.source for row in ordered[1:])

    external = _assign_external_splits(deduplicated)
    texts = {split: list(trec.texts[split]) for split in ("train", "validation", "test")}
    labels_list = {
        split: [int(value) for value in trec.labels[split]]
        for split in ("train", "validation", "test")
    }
    trec_sources = trec.sources or {
        split: ["trec07p"] * len(trec.texts[split])
        for split in ("train", "validation", "test")
    }
    sources = {split: list(trec_sources[split]) for split in ("train", "validation", "test")}
    for split in ("train", "validation"):
        for record in external[split]:
            texts[split].append(record.text)
            labels_list[split].append(record.label)
            sources[split].append(record.source)

    # The fixed TREC07 test is the only final holdout. External rows can never enter it.
    if set(sources["test"]) - {str(next(iter(sources["test"]), "trec07p"))}:
        raise DatasetContractError("External corpus xuất hiện trong final test")
    group_owners: dict[tuple[str, str], str] = {}
    crossing_groups = 0
    for split in ("train", "validation"):
        for row in external[split]:
            key = (row.source, row.group_id)
            previous = group_owners.setdefault(key, split)
            crossing_groups += int(previous != split)
    if crossing_groups:
        raise DatasetContractError("Thread group external bị cắt qua train/validation")

    counts: dict[str, dict[str, dict[str, int]]] = {}
    coarse_counts: dict[str, dict[str, dict[str, int]]] = {}
    for split in ("train", "validation", "test"):
        cells: Counter[tuple[str, int]] = Counter(zip(sources[split], labels_list[split]))
        counts[split] = {
            source: {
                "ham": cells[(source, 0)],
                "spam": cells[(source, 1)],
                "total": cells[(source, 0)] + cells[(source, 1)],
            }
            for source in sorted(set(sources[split]))
        }
        coarse_cells: Counter[tuple[str, int]] = Counter(
            (_corpus_family(source), label)
            for source, label in zip(sources[split], labels_list[split], strict=True)
        )
        coarse_counts[split] = {
            source: {
                "ham": coarse_cells[(source, 0)],
                "spam": coarse_cells[(source, 1)],
                "total": coarse_cells[(source, 0)] + coarse_cells[(source, 1)],
            }
            for source in sorted({_corpus_family(value) for value in sources[split]})
        }
    audit = {
        "selected_corpora": list(selected),
        "auto_mode": development_corpora is None or tuple(development_corpora) in {(), ("auto",)},
        "prohibited_corpora": ["trec06"],
        "trec06_used": False,
        "archive_inventory": inventory,
        "loaders": loader_audit,
        "global_dedup": {
            "canonical_view": "prepare_legacy_text_sha256",
            "trec07_hashes_registered": len(trec_hash_labels),
            "external_rows_before": len(loaded),
            "external_rows_after": len(deduplicated),
            "dropped_by_reason": dict(sorted(duplicate_audit.items())),
            "dropped_by_source": dict(sorted(per_source_dropped.items())),
        },
        "split_policy": {
            "trec07": "fixed_manifest_train_validation_test",
            "external": "train_validation_only_whole_thread_groups",
            "final_test": "trec07_only",
            "cross_split_external_thread_groups": crossing_groups,
        },
        "source_label_counts": counts,
        "coarse_source_label_counts": coarse_counts,
    }
    return MixedDevelopmentData(
        texts=texts,
        labels={
            split: np.asarray(labels_list[split], dtype=np.int8)
            for split in ("train", "validation", "test")
        },
        sources=sources,
        audit=audit,
    )


def source_label_sample_weights(
    texts: Sequence[str],
    labels: Sequence[int] | np.ndarray,
    sources: Sequence[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Equalize source×label mass, then emphasize short HAM within each cell."""

    truth = np.asarray(labels, dtype=np.int8)
    if len(texts) != len(truth) or len(sources) != len(truth) or len(truth) == 0:
        raise ValueError("texts, labels và sources phải cùng độ dài và không rỗng")
    cells: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, (source, label) in enumerate(zip(sources, truth, strict=True)):
        cells[(_corpus_family(source), int(label))].append(index)
    target_mass = len(truth) / len(cells)
    weights = np.zeros(len(truth), dtype=np.float64)
    short_ham_count = 0
    for (source, label), indices in cells.items():
        local = np.ones(len(indices), dtype=np.float64)
        if label == 0:
            for local_index, row_index in enumerate(indices):
                if len(str(texts[row_index]).split()) <= SHORT_EMAIL_MAX_TOKENS:
                    local[local_index] = SHORT_HAM_WEIGHT_MULTIPLIER
                    short_ham_count += 1
        local *= target_mass / float(local.sum())
        weights[np.asarray(indices, dtype=np.int64)] = local
    # Every cell has the same total mass; total weight therefore equals N.
    cell_audit = {
        f"{source}:{'spam' if label else 'ham'}": {
            "samples": len(indices),
            "weight_total": float(weights[np.asarray(indices)].sum()),
            "weight_mean": float(weights[np.asarray(indices)].mean()),
        }
        for (source, label), indices in sorted(cells.items())
    }
    return weights, {
        "strategy": "equal_source_label_mass_within_cell_short_ham_boost",
        "short_email_max_tokens": SHORT_EMAIL_MAX_TOKENS,
        "short_ham_multiplier": SHORT_HAM_WEIGHT_MULTIPLIER,
        "short_ham_samples": short_ham_count,
        "target_mass_per_source_label_cell": target_mass,
        "total_weight": float(weights.sum()),
        "minimum_weight": float(weights.min()),
        "maximum_weight": float(weights.max()),
        "cells": cell_audit,
    }


def build_vectorizer() -> TfidfVectorizer:
    """Return the sole TF-IDF family permitted for the web classifiers."""

    return TfidfVectorizer(**TFIDF_PARAMS)


def build_logistic_regression(
    *, C: float, class_weight: None | str
) -> LogisticRegression:
    if C not in LR_C_VALUES or class_weight not in LR_CLASS_WEIGHTS:
        raise ValueError("C/class_weight nằm ngoài grid LR đã khóa")
    return LogisticRegression(
        C=float(C),
        class_weight=class_weight,
        solver="liblinear",
        max_iter=2_000,
        random_state=SEED,
    )


def build_naive_bayes(*, alpha: float) -> MultinomialNB:
    if alpha not in NB_ALPHA_VALUES:
        raise ValueError("alpha nằm ngoài grid Naive Bayes đã khóa")
    return MultinomialNB(alpha=float(alpha))


def classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    spam_probability: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Binary HAM/SPAM metrics with an explicit, stable confusion-matrix schema."""

    truth = np.asarray(y_true, dtype=np.int8)
    predicted = np.asarray(y_pred, dtype=np.int8)
    if truth.ndim != 1 or predicted.ndim != 1 or len(truth) != len(predicted):
        raise ValueError("y_true và y_pred phải là vector cùng độ dài")
    if len(truth) == 0 or not set(np.unique(truth)).issubset({0, 1}):
        raise ValueError("y_true phải chứa nhãn nhị phân và không được rỗng")
    if not set(np.unique(predicted)).issubset({0, 1}):
        raise ValueError("y_pred chỉ được chứa nhãn 0 hoặc 1")

    tn, fp, fn, tp = (
        int(value) for value in confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    )
    ham_total = tn + fp
    spam_total = tp + fn
    has_both_classes = ham_total > 0 and spam_total > 0
    metrics: dict[str, Any] = {
        "samples": int(len(truth)),
        "ham_support": ham_total,
        "spam_support": spam_total,
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(truth, predicted))
            if has_both_classes
            else None
        ),
        "precision_spam": float(precision_score(truth, predicted, zero_division=0)),
        "recall_spam": (
            float(recall_score(truth, predicted, zero_division=0))
            if spam_total
            else None
        ),
        "f1_spam": float(f1_score(truth, predicted, zero_division=0)),
        "macro_f1": (
            float(f1_score(truth, predicted, average="macro", zero_division=0))
            if has_both_classes
            else None
        ),
        "fpr": float(fp / ham_total) if ham_total else None,
        "specificity": float(tn / ham_total) if ham_total else None,
        "fnr": float(fn / spam_total) if spam_total else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if spam_probability is not None:
        probability = np.asarray(spam_probability, dtype=np.float64)
        if probability.shape != truth.shape or not np.isfinite(probability).all():
            raise ValueError("spam_probability phải hữu hạn và cùng độ dài y_true")
        if ((probability < 0) | (probability > 1)).any():
            raise ValueError("spam_probability phải nằm trong [0, 1]")
        metrics["brier_score"] = float(brier_score_loss(truth, probability))
        if len(np.unique(truth)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(truth, probability))
            metrics["average_precision"] = float(
                average_precision_score(truth, probability)
            )
        else:
            metrics["roc_auc"] = None
            metrics["average_precision"] = None
    return metrics


def prediction_agreement(
    logistic_prediction: Sequence[int] | np.ndarray,
    naive_bayes_prediction: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Summarize LR/NB agreement without retaining any message identifiers."""

    lr = np.asarray(logistic_prediction, dtype=np.int8)
    nb = np.asarray(naive_bayes_prediction, dtype=np.int8)
    if lr.ndim != 1 or nb.ndim != 1 or lr.shape != nb.shape or len(lr) == 0:
        raise ValueError("Hai vector dự đoán phải một chiều, cùng độ dài và không rỗng")
    if not set(np.unique(lr)).issubset({0, 1}) or not set(np.unique(nb)).issubset(
        {0, 1}
    ):
        raise ValueError("Dự đoán LR/NB chỉ được chứa nhãn 0 hoặc 1")
    counts = {
        "lr_ham_nb_ham": int(np.sum((lr == 0) & (nb == 0))),
        "lr_ham_nb_spam": int(np.sum((lr == 0) & (nb == 1))),
        "lr_spam_nb_ham": int(np.sum((lr == 1) & (nb == 0))),
        "lr_spam_nb_spam": int(np.sum((lr == 1) & (nb == 1))),
    }
    agreement_rows = counts["lr_ham_nb_ham"] + counts["lr_spam_nb_spam"]
    total = int(len(lr))
    return {
        "samples": total,
        "agreement_rows": agreement_rows,
        "disagreement_rows": total - agreement_rows,
        "agreement_rate": float(agreement_rows / total),
        "prediction_pair_counts": counts,
    }


def metrics_by_source(
    labels: Sequence[int] | np.ndarray,
    predictions: Sequence[int] | np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    sources: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Return the same metric schema independently for each source domain."""

    truth = np.asarray(labels, dtype=np.int8)
    predicted = np.asarray(predictions, dtype=np.int8)
    probability = np.asarray(probabilities, dtype=np.float64)
    if not (
        len(truth) == len(predicted) == len(probability) == len(sources)
    ):
        raise ValueError("labels/predictions/probabilities/sources không cùng độ dài")
    result: dict[str, dict[str, Any]] = {}
    source_array = np.asarray([str(value) for value in sources], dtype=object)
    for source in sorted(set(source_array.tolist())):
        mask = source_array == source
        result[source] = classification_metrics(
            truth[mask], predicted[mask], probability[mask]
        )
    return result


def _domain_balanced_metrics(
    per_source: Mapping[str, Mapping[str, Any]],
) -> dict[str, float]:
    if not per_source:
        raise ValueError("Không có domain metrics")
    result: dict[str, float] = {}
    for key in (
        "accuracy",
        "balanced_accuracy",
        "precision_spam",
        "recall_spam",
        "f1_spam",
        "macro_f1",
        "fpr",
        "specificity",
        "fnr",
        "roc_auc",
        "average_precision",
        "brier_score",
    ):
        values = [
            float(metrics[key])
            for metrics in per_source.values()
            if metrics.get(key) is not None
        ]
        result[key] = float(np.mean(values)) if values else float("nan")
    return result


def _coarse_domain_safety_checks(
    per_source: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, bool | None]]:
    """Apply only the safety checks supported by each domain's labels."""

    return {
        source: {
            "fpr": (
                float(metrics["fpr"]) <= MAX_PER_DOMAIN_VALIDATION_FPR
                if int(metrics["ham_support"]) > 0 and metrics.get("fpr") is not None
                else None
            ),
            "recall_spam": (
                float(metrics["recall_spam"]) >= MIN_PER_DOMAIN_SPAM_RECALL
                if int(metrics["spam_support"]) > 0
                and metrics.get("recall_spam") is not None
                else None
            ),
        }
        for source, metrics in per_source.items()
    }


def validation_safety_profile(
    labels: Sequence[int] | np.ndarray,
    predictions: Sequence[int] | np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    sources: Sequence[str],
    texts: Sequence[str],
) -> dict[str, Any]:
    """Domain-balanced selection metrics and explicit operational gate checks."""

    truth = np.asarray(labels, dtype=np.int8)
    predicted = np.asarray(predictions, dtype=np.int8)
    per_slice = metrics_by_source(truth, predicted, probabilities, sources)
    coarse_sources = [_corpus_family(source) for source in sources]
    per_source = metrics_by_source(
        truth, predicted, probabilities, coarse_sources
    )
    balanced = _domain_balanced_metrics(per_source)
    short_ham_mask = np.asarray(
        [
            int(label) == 0 and len(str(text).split()) <= SHORT_EMAIL_MAX_TOKENS
            for text, label in zip(texts, truth, strict=True)
        ],
        dtype=bool,
    )
    short_ham_samples = int(short_ham_mask.sum())
    short_ham_false_positives = int(np.sum(predicted[short_ham_mask] == 1))
    short_ham_fpr = (
        float(short_ham_false_positives / short_ham_samples)
        if short_ham_samples
        else None
    )
    slice_checks: dict[str, dict[str, bool | None]] = {}
    for source, metrics in per_slice.items():
        has_ham = int(metrics["ham_support"]) > 0
        has_spam = int(metrics["spam_support"]) > 0
        slice_checks[source] = {
            "fpr": (
                float(metrics["fpr"]) <= MAX_PER_DOMAIN_VALIDATION_FPR
                if has_ham and metrics.get("fpr") is not None
                else None
            ),
            "recall_spam": (
                float(metrics["recall_spam"]) >= MIN_PER_DOMAIN_SPAM_RECALL
                if has_spam
                else None
            ),
        }
    slice_safety_passed = all(
        any(value is not None for value in checks.values())
        and all(value for value in checks.values() if value is not None)
        for checks in slice_checks.values()
    )
    coarse_checks = _coarse_domain_safety_checks(per_source)
    coarse_safety_passed = all(
        any(value is not None for value in domain.values())
        and all(value for value in domain.values() if value is not None)
        for domain in coarse_checks.values()
    )
    checks = {
        "coarse_domain_fpr_and_recall": coarse_safety_passed,
        "risk_slice_fpr_and_recall": slice_safety_passed,
        "short_ham_fpr": short_ham_fpr is not None
        and short_ham_fpr <= MAX_SHORT_HAM_VALIDATION_FPR,
    }
    return {
        "per_source": per_source,
        "per_risk_slice": per_slice,
        "domain_balanced": balanced,
        "short_ham": {
            "maximum_tokens": SHORT_EMAIL_MAX_TOKENS,
            "samples": short_ham_samples,
            "false_positives": short_ham_false_positives,
            "fpr": short_ham_fpr,
        },
        "thresholds": {
            "maximum_per_domain_fpr": MAX_PER_DOMAIN_VALIDATION_FPR,
            "minimum_per_domain_spam_recall": MIN_PER_DOMAIN_SPAM_RECALL,
            "maximum_short_ham_fpr": MAX_SHORT_HAM_VALIDATION_FPR,
        },
        "risk_slice_checks": slice_checks,
        "coarse_domain_checks": coarse_checks,
        "checks": checks,
        "passed": all(checks.values()),
    }


def evaluate_serving_regression_suite(
    vectorizer: TfidfVectorizer,
    logistic_model: LogisticRegression,
    naive_bayes_model: MultinomialNB,
) -> dict[str, Any]:
    """Evaluate fixed, out-of-training short-HAM and obvious-SPAM examples."""

    raw_messages = SHORT_HAM_REGRESSION_EMAILS + SPAM_REGRESSION_EMAILS
    texts = [prepare_legacy_text(message) for message in raw_messages]
    matrix = vectorizer.transform(texts)
    truth = np.asarray(
        [0] * len(SHORT_HAM_REGRESSION_EMAILS)
        + [1] * len(SPAM_REGRESSION_EMAILS),
        dtype=np.int8,
    )
    models = {
        "logistic_regression": logistic_model,
        "naive_bayes": naive_bayes_model,
    }
    results: dict[str, Any] = {}
    for name, estimator in models.items():
        probability = estimator.predict_proba(matrix)[:, 1]
        prediction = (probability >= 0.5).astype(np.int8)
        ham_prediction = prediction[: len(SHORT_HAM_REGRESSION_EMAILS)]
        spam_prediction = prediction[len(SHORT_HAM_REGRESSION_EMAILS) :]
        results[name] = {
            "metrics": classification_metrics(truth, prediction, probability),
            "short_ham": {
                "samples": len(SHORT_HAM_REGRESSION_EMAILS),
                "false_positives": int(np.sum(ham_prediction == 1)),
                "correct": int(np.sum(ham_prediction == 0)),
            },
            "obvious_spam": {
                "samples": len(SPAM_REGRESSION_EMAILS),
                "true_positives": int(np.sum(spam_prediction == 1)),
                "correct": int(np.sum(spam_prediction == 1)),
            },
        }
    lr = results["logistic_regression"]
    nb = results["naive_bayes"]
    checks = {
        "short_ham_false_positives": lr["short_ham"]["false_positives"] <= 1,
        "obvious_spam_true_positives": lr["obvious_spam"]["true_positives"] >= 9,
        "nb_short_ham_catastrophe_guard": nb["short_ham"]["false_positives"] <= 3,
        "nb_obvious_spam_catastrophe_guard": nb["obvious_spam"]["true_positives"] >= 8,
    }
    return {
        "scope": "fixed_out_of_training_serving_regression",
        "messages_are_training_data": False,
        "thresholds": {
            "maximum_short_ham_false_positives": 1,
            "minimum_obvious_spam_true_positives": 9,
            "maximum_nb_short_ham_false_positives": 3,
            "minimum_nb_obvious_spam_true_positives": 8,
            "short_ham_samples": len(SHORT_HAM_REGRESSION_EMAILS),
            "obvious_spam_samples": len(SPAM_REGRESSION_EMAILS),
        },
        "models": results,
        "primary_model_checks": checks,
        "passed": all(checks.values()),
    }


def publication_gate(
    coursework: Mapping[str, Any],
    selected_lr: Mapping[str, Any],
    regression: Mapping[str, Any],
    post_refit_development: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed gate for replacing the three website model files."""

    safety = selected_lr.get("validation_safety", {})
    post_refit_checks = (
        post_refit_development.get("coarse_domain_checks", {})
        if isinstance(post_refit_development, Mapping)
        else {}
    )
    post_refit_passed = bool(post_refit_checks) and all(
        any(value is not None for value in domain.values())
        and all(value for value in domain.values() if value is not None)
        for domain in post_refit_checks.values()
    )
    checks = {
        "coursework_test_acceptance": bool(coursework.get("passed")),
        "mixed_validation_operational_gate": bool(selected_lr.get("eligible")),
        "per_domain_validation_safety": bool(safety.get("passed")),
        "post_refit_development_safety": post_refit_passed,
        "serving_regression_suite": bool(regression.get("passed")),
    }
    return {
        "mode": "fail_closed_no_override",
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "passed": all(checks.values()),
    }


def coursework_acceptance(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Apply transparent, pre-declared suitability thresholds to primary LR."""

    thresholds = dict(COURSEWORK_ACCEPTANCE_THRESHOLDS)
    checks = {
        "precision_spam": float(metrics["precision_spam"])
        >= thresholds["minimum_precision_spam"],
        "recall_spam": float(metrics["recall_spam"])
        >= thresholds["minimum_recall_spam"],
        "f1_spam": float(metrics["f1_spam"])
        >= thresholds["minimum_f1_spam"],
        "macro_f1": float(metrics["macro_f1"])
        >= thresholds["minimum_macro_f1"],
        "fpr": metrics.get("fpr") is not None
        and float(metrics["fpr"]) <= thresholds["maximum_fpr"],
    }
    return {
        "scope": "coursework_demo_primary_logistic_regression",
        "thresholds": thresholds,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _selection_key(candidate: Mapping[str, Any]) -> tuple[float, float, float]:
    metrics = candidate.get("selection_metrics", candidate["metrics"])
    fpr = metrics.get("fpr")
    return (
        float(metrics["f1_spam"]),
        float(metrics["macro_f1"]),
        -float(fpr if fpr is not None else 1.0),
    )


def select_lr_candidate(
    candidates: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], bool]:
    """Apply the operational gate, then F1/macro-F1/lower-FPR ordering."""

    if not candidates:
        raise ValueError("Không có candidate Logistic Regression")
    eligible = []
    for candidate in candidates:
        if "validation_safety" in candidate:
            passed = bool(candidate.get("eligible"))
        else:
            passed = (
                candidate["metrics"].get("fpr") is not None
                and float(candidate["metrics"]["fpr"]) <= TARGET_VALIDATION_FPR
                and float(candidate["metrics"]["recall_spam"])
                >= MIN_VALIDATION_SPAM_RECALL
            )
        if passed:
            eligible.append(candidate)
    gate_passed = bool(eligible)
    pool = eligible if eligible else list(candidates)
    return max(pool, key=_selection_key), gate_passed


def select_nb_candidate(
    candidates: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    """Select the NB comparator by F1/macro-F1/lower-FPR on validation."""

    if not candidates:
        raise ValueError("Không có candidate Naive Bayes")
    return max(candidates, key=_selection_key)


def _candidate_public(candidate: Mapping[str, Any], selected: bool) -> dict[str, Any]:
    value = {
        "model": candidate["model"],
        "params": dict(candidate["params"]),
        "selected": bool(selected),
        "eligible": bool(candidate.get("eligible", True)),
        "metrics": dict(candidate["metrics"]),
    }
    if "selection_metrics" in candidate:
        value["selection_metrics"] = dict(candidate["selection_metrics"])
    if "validation_safety" in candidate:
        value["validation_safety"] = dict(candidate["validation_safety"])
    return value


def tune_on_validation(
    train_matrix: Any,
    train_labels: np.ndarray,
    validation_matrix: Any,
    validation_labels: np.ndarray,
    *,
    train_sample_weight: np.ndarray | None = None,
    validation_sources: Sequence[str] | None = None,
    validation_texts: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], Mapping[str, Any], bool, list[dict[str, Any]], Mapping[str, Any]]:
    """Evaluate the fixed LR/NB grids without retaining candidate estimators."""

    lr_candidates: list[dict[str, Any]] = []
    if train_sample_weight is not None and len(train_sample_weight) != len(train_labels):
        raise ValueError("train_sample_weight không cùng độ dài train_labels")
    profile_enabled = validation_sources is not None and validation_texts is not None
    if profile_enabled and not (
        len(validation_sources) == len(validation_texts) == len(validation_labels)
    ):
        raise ValueError("validation sources/texts/labels không cùng độ dài")
    for class_weight in LR_CLASS_WEIGHTS:
        for C in LR_C_VALUES:
            estimator = build_logistic_regression(C=C, class_weight=class_weight)
            estimator.fit(
                train_matrix,
                train_labels,
                sample_weight=train_sample_weight,
            )
            probability = estimator.predict_proba(validation_matrix)[:, 1]
            prediction = (probability >= 0.5).astype(np.int8)
            metrics = classification_metrics(validation_labels, prediction, probability)
            safety = (
                validation_safety_profile(
                    validation_labels,
                    prediction,
                    probability,
                    validation_sources or (),
                    validation_texts or (),
                )
                if profile_enabled
                else None
            )
            operational_pass = bool(
                metrics["fpr"] is not None
                and metrics["fpr"] <= TARGET_VALIDATION_FPR
                and metrics["recall_spam"] >= MIN_VALIDATION_SPAM_RECALL
                and (safety is None or safety["passed"])
            )
            lr_candidates.append(
                {
                    "model": "logistic_regression",
                    "params": {"C": C, "class_weight": class_weight},
                    "metrics": metrics,
                    "selection_metrics": (
                        safety["domain_balanced"] if safety is not None else metrics
                    ),
                    "validation_safety": safety,
                    "eligible": operational_pass,
                }
            )
            del estimator

    selected_lr, lr_gate_passed = select_lr_candidate(lr_candidates)
    nb_candidates: list[dict[str, Any]] = []
    for alpha in NB_ALPHA_VALUES:
        estimator = build_naive_bayes(alpha=alpha)
        estimator.fit(
            train_matrix,
            train_labels,
            sample_weight=train_sample_weight,
        )
        probability = estimator.predict_proba(validation_matrix)[:, 1]
        prediction = (probability >= 0.5).astype(np.int8)
        metrics = classification_metrics(validation_labels, prediction, probability)
        safety = (
            validation_safety_profile(
                validation_labels,
                prediction,
                probability,
                validation_sources or (),
                validation_texts or (),
            )
            if profile_enabled
            else None
        )
        nb_candidates.append(
            {
                "model": "naive_bayes",
                "params": {"alpha": alpha},
                "metrics": metrics,
                "selection_metrics": (
                    safety["domain_balanced"] if safety is not None else metrics
                ),
                "validation_safety": safety,
                "eligible": True,
            }
        )
        del estimator
    selected_nb = select_nb_candidate(nb_candidates)
    return lr_candidates, selected_lr, lr_gate_passed, nb_candidates, selected_nb


def _validate_deployed_params(predictor: LegacySpamPredictor) -> None:
    params = predictor.vectorizer.get_params(deep=False)
    for key, expected in TFIDF_PARAMS.items():
        actual = params.get(key)
        if key == "dtype":
            if np.dtype(actual) != np.dtype(expected):
                raise ValueError(f"Vectorizer sai cấu hình {key}")
        elif actual != expected:
            raise ValueError(
                f"Vectorizer sai cấu hình {key}: {actual!r} != {expected!r}"
            )
    lr_params = predictor.logistic_model.get_params(deep=False)
    if lr_params.get("C") not in LR_C_VALUES:
        raise ValueError("C của Logistic Regression nằm ngoài grid chuẩn")
    if lr_params.get("class_weight") not in LR_CLASS_WEIGHTS:
        raise ValueError("class_weight của Logistic Regression nằm ngoài grid chuẩn")
    if lr_params.get("solver") != "liblinear" or lr_params.get("max_iter") != 2_000:
        raise ValueError("Cấu hình nền của Logistic Regression không đúng")
    nb_params = predictor.naive_bayes_model.get_params(deep=False)
    if nb_params.get("alpha") not in NB_ALPHA_VALUES:
        raise ValueError("alpha của Naive Bayes nằm ngoài grid chuẩn")


def check_deployment(model_dir: str | Path) -> dict[str, Any]:
    """Reload and smoke-test the exact model triplet used by the website."""

    directory = Path(model_dir)
    for filename in MODEL_FILENAMES:
        _require_file(directory / filename, f"model {filename}")
    predictor = LegacySpamPredictor.load(directory)
    _validate_deployed_params(predictor)
    smoke_samples = (
        (
            "Subject: project meeting\nPlease review the attached agenda.",
            "HAM",
        ),
        (
            "Subject: claim prize now\nClick this free offer immediately.",
            "SPAM",
        ),
    )
    smoke_results: list[dict[str, Any]] = []
    for sample, expected_label in smoke_samples:
        result = predictor.predict(sample)
        item_results: dict[str, str] = {}
        for key in ("logistic_regression", "naive_bayes"):
            item = result.get(key, {})
            if item.get("label") not in {"HAM", "SPAM"}:
                raise ValueError(f"Smoke test thiếu nhãn hợp lệ cho {key}")
            if item["label"] != expected_label:
                raise ValueError(
                    f"Smoke test semantic cho {key} cần {expected_label} "
                    f"nhưng nhận {item['label']}"
                )
            probability = item.get("probability")
            if not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
                raise ValueError(f"Smoke test có xác suất không hợp lệ cho {key}")
            item_results[key] = str(item["label"])
        smoke_results.append(
            {"expected_label": expected_label, "predictions": item_results}
        )
    return {
        "status": "ok",
        "feature_count": len(predictor.vectorizer.vocabulary_),
        "model_files": {
            filename: {"sha256": file_sha256(directory / filename)}
            for filename in MODEL_FILENAMES
        },
        "logistic_regression_params": {
            "C": float(predictor.logistic_model.C),
            "class_weight": predictor.logistic_model.class_weight,
        },
        "naive_bayes_params": {"alpha": float(predictor.naive_bayes_model.alpha)},
        "semantic_smoke_test": {
            "passed": True,
            "samples": smoke_results,
        },
    }


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def publish_models(
    project_dir: str | Path,
    vectorizer: TfidfVectorizer,
    logistic_model: LogisticRegression,
    naive_bayes_model: MultinomialNB,
    *,
    gate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage, reload, back up, atomically replace, and verify a model triplet."""

    if gate is None:
        raise PublicationError(
            "Publish bị chặn: bắt buộc cung cấp publication gate fail-closed"
        )
    if not bool(gate.get("passed")):
        failed = ", ".join(str(value) for value in gate.get("failed_checks", ()))
        raise PublicationError(
            "Publish bị chặn trước khi thay file vì gate fail-closed không đạt"
            + (f": {failed}" if failed else "")
        )
    root = Path(project_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = root / "artifacts" / "backups" / f"lr_nb_{timestamp}_{uuid.uuid4().hex[:8]}"
    old_present = {filename: (root / filename).is_file() for filename in MODEL_FILENAMES}

    with tempfile.TemporaryDirectory(prefix=".lr-nb-stage-", dir=root) as stage_name:
        stage = Path(stage_name)
        objects = {
            MODEL_FILENAMES[0]: vectorizer,
            MODEL_FILENAMES[1]: logistic_model,
            MODEL_FILENAMES[2]: naive_bayes_model,
        }
        for filename, value in objects.items():
            joblib.dump(value, stage / filename, compress=3)
        staged_check = check_deployment(stage)

        backup_dir.mkdir(parents=True, exist_ok=False)
        for filename, existed in old_present.items():
            if existed:
                shutil.copy2(root / filename, backup_dir / filename)
        backup_metadata = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "files": {
                filename: {
                    "existed": existed,
                    "sha256": (
                        file_sha256(backup_dir / filename) if existed else None
                    ),
                }
                for filename, existed in old_present.items()
            },
        }
        _atomic_write_text(
            backup_dir / "backup_manifest.json",
            json.dumps(backup_metadata, ensure_ascii=False, indent=2) + "\n",
        )

        installed: list[str] = []
        try:
            for filename in MODEL_FILENAMES:
                os.replace(stage / filename, root / filename)
                installed.append(filename)
            deployed_check = check_deployment(root)
        except Exception as exc:
            restore_errors: list[str] = []
            for filename in reversed(installed):
                target = root / filename
                try:
                    if old_present[filename]:
                        restore_temp = stage / f"restore-{filename}"
                        shutil.copy2(backup_dir / filename, restore_temp)
                        os.replace(restore_temp, target)
                    else:
                        target.unlink(missing_ok=True)
                except Exception as restore_exc:  # pragma: no cover - disk failure
                    restore_errors.append(f"{filename}: {restore_exc}")
            detail = f"; rollback lỗi: {restore_errors}" if restore_errors else ""
            raise PublicationError(f"Publish thất bại, đã rollback{detail}") from exc

    return {
        "published": True,
        "backup_directory": str(backup_dir.relative_to(root)),
        "staging_validation": staged_check,
        "deployment_validation": deployed_check,
    }


def _csv_rows(
    lr_candidates: Sequence[Mapping[str, Any]],
    selected_lr: Mapping[str, Any],
    lr_gate_passed: bool,
    nb_candidates: Sequence[Mapping[str, Any]],
    selected_nb: Mapping[str, Any],
    test_results: Mapping[str, Mapping[str, Any]],
) -> str:
    fieldnames = [
        "phase",
        "model",
        "selected",
        "gate_passed",
        "C",
        "class_weight",
        "alpha",
        "samples",
        "accuracy",
        "balanced_accuracy",
        "precision_spam",
        "recall_spam",
        "f1_spam",
        "macro_f1",
        "fpr",
        "specificity",
        "fnr",
        "roc_auc",
        "average_precision",
        "brier_score",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()

    def write_row(
        phase: str,
        model: str,
        params: Mapping[str, Any],
        metrics: Mapping[str, Any],
        *,
        selected: bool,
        gate_passed: bool | None,
    ) -> None:
        matrix = metrics.get("confusion_matrix", {})
        row: dict[str, Any] = {
            "phase": phase,
            "model": model,
            "selected": selected,
            "gate_passed": "" if gate_passed is None else gate_passed,
            "C": params.get("C", ""),
            "class_weight": (
                "none" if "class_weight" in params and params["class_weight"] is None
                else params.get("class_weight", "")
            ),
            "alpha": params.get("alpha", ""),
            **{key: metrics.get(key, "") for key in fieldnames[7:20]},
            **{key: matrix.get(key, "") for key in ("tn", "fp", "fn", "tp")},
        }
        writer.writerow(row)

    for candidate in lr_candidates:
        write_row(
            "validation",
            "logistic_regression",
            candidate["params"],
            candidate["metrics"],
            selected=candidate is selected_lr,
            gate_passed=bool(candidate["eligible"]),
        )
    for candidate in nb_candidates:
        write_row(
            "validation",
            "naive_bayes",
            candidate["params"],
            candidate["metrics"],
            selected=candidate is selected_nb,
            gate_passed=None,
        )
    final_params = {
        "dummy_most_frequent": {},
        "logistic_regression": selected_lr["params"],
        "naive_bayes": selected_nb["params"],
    }
    for model, metrics in test_results.items():
        write_row(
            "test",
            model,
            final_params[model],
            metrics,
            selected=model == "logistic_regression",
            gate_passed=lr_gate_passed if model == "logistic_regression" else None,
        )
    return output.getvalue()


def train_and_evaluate(
    paths: TrainingPaths,
    *,
    publish: bool = False,
    force_preprocess: bool = False,
    progress_every: int = 5_000,
    development_corpora: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Train on leakage-safe mixed development data; test only on fixed TREC07."""

    np.random.seed(SEED)
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc)

    if force_preprocess:
        config_path = paths.project_dir / "configs" / "data.json"
        _require_file(config_path, "configs/data.json")
        try:
            dataset_config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DatasetContractError(f"configs/data.json không hợp lệ: {exc}") from exc
        if not isinstance(dataset_config, dict):
            raise DatasetContractError("configs/data.json phải là một JSON object")
        dataset_config = dict(dataset_config)
        input_config = Path(str(dataset_config.get("input_path", "email_origin.csv")))
        output_config = Path(str(dataset_config.get("output_dir", "data")))
        if not input_config.is_absolute():
            input_config = paths.project_dir / input_config
        if not output_config.is_absolute():
            output_config = paths.project_dir / output_config
        dataset_config["input_path"] = input_config
        dataset_config["output_dir"] = output_config
        print(
            "Đang tạo lại manifest/split leakage-safe từ configs/data.json...",
            flush=True,
        )
        prepare_dataset(**dataset_config)
        print("✓ Đã tạo lại manifest, summary và ba file split.", flush=True)

    # SHA is calculated during the only CSV preprocessing scan below.
    contract = validate_dataset_contract(paths, verify_input_sha256=False)
    print("✓ Manifest và split không có leakage chéo.", flush=True)
    split_data = load_preprocessed_splits(
        paths.input_path, contract, progress_every=progress_every
    )
    contract.audit["input_sha256_verified"] = True
    contract.audit["input_sha256"] = split_data.audit["input_sha256"]
    print("✓ SHA-256 và tiền xử lý chung đã được xác minh.", flush=True)

    mixed = build_mixed_development_data(
        paths,
        split_data,
        development_corpora=development_corpora,
    )
    print(
        "✓ Development hỗn hợp: "
        + ", ".join(mixed.audit["selected_corpora"])
        + "; TREC07 test vẫn được giữ nguyên.",
        flush=True,
    )

    train_text = mixed.texts["train"]
    validation_text = mixed.texts["validation"]
    test_text = mixed.texts["test"]
    y_train = mixed.labels["train"]
    y_validation = mixed.labels["validation"]
    y_test = mixed.labels["test"]
    train_sources = mixed.sources["train"]
    validation_sources = mixed.sources["validation"]
    test_sources = mixed.sources["test"]
    train_weight, train_weight_audit = source_label_sample_weights(
        train_text, y_train, train_sources
    )

    selection_vectorizer = build_vectorizer()
    train_matrix = selection_vectorizer.fit_transform(train_text)
    validation_matrix = selection_vectorizer.transform(validation_text)
    selection_feature_count = len(selection_vectorizer.vocabulary_)
    print(f"✓ TF-IDF selection: {selection_feature_count:,} đặc trưng.", flush=True)
    (
        lr_candidates,
        selected_lr,
        lr_gate_passed,
        nb_candidates,
        selected_nb,
    ) = tune_on_validation(
        train_matrix,
        y_train,
        validation_matrix,
        y_validation,
        train_sample_weight=train_weight,
        validation_sources=validation_sources,
        validation_texts=validation_text,
    )
    print(
        "✓ Đã khóa siêu tham số bằng validation; test chưa được dùng để chọn model.",
        flush=True,
    )
    del train_matrix, validation_matrix, selection_vectorizer
    gc.collect()

    development_text = train_text + validation_text
    y_development = np.concatenate([y_train, y_validation])
    development_sources = train_sources + validation_sources
    development_weight, development_weight_audit = source_label_sample_weights(
        development_text, y_development, development_sources
    )
    final_vectorizer = build_vectorizer()
    development_matrix = final_vectorizer.fit_transform(development_text)
    final_lr = build_logistic_regression(**selected_lr["params"])
    final_nb = build_naive_bayes(**selected_nb["params"])
    dummy = DummyClassifier(strategy="most_frequent", random_state=SEED)
    final_lr.fit(
        development_matrix,
        y_development,
        sample_weight=development_weight,
    )
    final_nb.fit(
        development_matrix,
        y_development,
        sample_weight=development_weight,
    )
    dummy.fit(development_matrix, y_development)
    final_feature_count = len(final_vectorizer.vocabulary_)

    # First and only access to the test feature matrix and test metrics.
    test_matrix = final_vectorizer.transform(test_text)
    lr_probability = final_lr.predict_proba(test_matrix)[:, 1]
    nb_probability = final_nb.predict_proba(test_matrix)[:, 1]
    lr_prediction = (lr_probability >= 0.5).astype(np.int8)
    nb_prediction = (nb_probability >= 0.5).astype(np.int8)
    dummy_probability_matrix = dummy.predict_proba(test_matrix)
    dummy_spam_index = list(dummy.classes_).index(1)
    dummy_probability = dummy_probability_matrix[:, dummy_spam_index]
    test_results = {
        "dummy_most_frequent": classification_metrics(
            y_test, dummy.predict(test_matrix), dummy_probability
        ),
        "logistic_regression": classification_metrics(
            y_test, lr_prediction, lr_probability
        ),
        "naive_bayes": classification_metrics(
            y_test, nb_prediction, nb_probability
        ),
    }
    agreement = prediction_agreement(lr_prediction, nb_prediction)
    acceptance = coursework_acceptance(test_results["logistic_regression"])
    test_by_source = {
        "logistic_regression": metrics_by_source(
            y_test, lr_prediction, lr_probability, test_sources
        ),
        "naive_bayes": metrics_by_source(
            y_test, nb_prediction, nb_probability, test_sources
        ),
    }
    final_development_matrix = final_vectorizer.transform(validation_text)
    final_development_by_source: dict[str, Any] = {}
    for name, estimator in (
        ("logistic_regression", final_lr),
        ("naive_bayes", final_nb),
    ):
        probability = estimator.predict_proba(final_development_matrix)[:, 1]
        prediction = (probability >= 0.5).astype(np.int8)
        coarse_sources = [_corpus_family(source) for source in validation_sources]
        per_source = metrics_by_source(
            y_validation, prediction, probability, coarse_sources
        )
        final_development_by_source[name] = {
            "per_source": per_source,
            "coarse_domain_checks": _coarse_domain_safety_checks(per_source),
        }
    regression = evaluate_serving_regression_suite(
        final_vectorizer, final_lr, final_nb
    )
    publish_gate = publication_gate(
        acceptance,
        selected_lr,
        regression,
        final_development_by_source["logistic_regression"],
    )
    print("✓ Đã đánh giá test đúng một lần sau khi refit train+validation.", flush=True)

    publication: dict[str, Any] = {
        "requested": bool(publish),
        "published": False,
        "gate": publish_gate,
        "blocked_reason": (
            None
            if publish_gate["passed"]
            else "Không đạt: " + ", ".join(publish_gate["failed_checks"])
        ),
    }
    if publish and publish_gate["passed"]:
        deployed = publish_models(
            paths.project_dir,
            final_vectorizer,
            final_lr,
            final_nb,
            gate=publish_gate,
        )
        publication = {
            **deployed,
            "requested": True,
            "gate": publish_gate,
            "blocked_reason": None,
        }
        print("✓ Đã publish và reload thành công bộ model website.", flush=True)
    elif publish:
        print(
            "✗ Publish bị chặn (fail-closed): "
            + ", ".join(publish_gate["failed_checks"]),
            flush=True,
        )

    completed_at = datetime.now(timezone.utc)
    report: dict[str, Any] = {
        "schema_version": 2,
        "experiment": "spam-classifier-lr-nb-mixed-domain",
        "run": {
            "seed": SEED,
            "started_at_utc": started_at.isoformat(),
            "completed_at_utc": completed_at.isoformat(),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "force_preprocess": bool(force_preprocess),
            "published": bool(publication["published"]),
        },
        "dataset": {
            "input_file": paths.input_path.name,
            "source": contract.summary.get("source"),
            "dataset_digest": contract.summary.get("dataset_digest"),
            "exclusion_reasons": contract.summary.get("exclusion_reasons", {}),
            **contract.audit,
            "preprocessing_audit": split_data.audit,
            "mixed_development": mixed.audit,
        },
        "preprocessing": {
            "function": "src.preprocessing.prepare_legacy_text",
            "training_serving_parity": True,
            "raw_text_in_report": False,
        },
        "feature_extraction": {
            "class": "sklearn.feature_extraction.text.TfidfVectorizer",
            "params": {
                **{
                    key: value
                    for key, value in TFIDF_PARAMS.items()
                    if key != "dtype"
                },
                "ngram_range": list(TFIDF_PARAMS["ngram_range"]),
                "dtype": "float64",
            },
            "selection_vocabulary_size": selection_feature_count,
            "final_vocabulary_size": final_feature_count,
        },
        "selection": {
            "split": "validation",
            "test_used_for_selection": False,
            "decision_threshold": 0.5,
            "sample_weighting": train_weight_audit,
            "logistic_regression_gate": {
                "maximum_fpr": TARGET_VALIDATION_FPR,
                "minimum_spam_recall": MIN_VALIDATION_SPAM_RECALL,
                "passed_by_at_least_one_candidate": lr_gate_passed,
                "fallback_used": not lr_gate_passed,
                "ordering": ["max_f1_spam", "max_macro_f1", "min_fpr"],
            },
            "logistic_regression": {
                "base_params": {
                    "solver": "liblinear",
                    "max_iter": 2_000,
                    "random_state": SEED,
                },
                "selected_params": dict(selected_lr["params"]),
                "validation_metrics": dict(selected_lr["metrics"]),
                "domain_balanced_validation_metrics": dict(
                    selected_lr["selection_metrics"]
                ),
                "validation_safety": dict(selected_lr["validation_safety"]),
                "candidates": [
                    _candidate_public(candidate, candidate is selected_lr)
                    for candidate in lr_candidates
                ],
            },
            "naive_bayes": {
                "role": "comparator",
                "selected_params": dict(selected_nb["params"]),
                "validation_metrics": dict(selected_nb["metrics"]),
                "domain_balanced_validation_metrics": dict(
                    selected_nb["selection_metrics"]
                ),
                "validation_safety": dict(selected_nb["validation_safety"]),
                "candidates": [
                    _candidate_public(candidate, candidate is selected_nb)
                    for candidate in nb_candidates
                ],
            },
        },
        "final_training": {
            "fit_split": "train+validation",
            "development_corpora": list(mixed.audit["selected_corpora"]),
            "sample_weighting": development_weight_audit,
            "test_evaluated_after_lock": True,
            "test_evaluation_count": 1,
            "post_refit_development_diagnostic": final_development_by_source,
        },
        "test_evaluation": {
            "primary_model": "logistic_regression",
            "comparator_model": "naive_bayes",
            "baseline_model": "dummy_most_frequent",
            "models": test_results,
            "per_source": test_by_source,
            "lr_nb_agreement": agreement,
        },
        "serving_regression_suite": regression,
        "coursework_acceptance": acceptance,
        "publication": publication,
    }

    report_json = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    comparison_csv = _csv_rows(
        lr_candidates,
        selected_lr,
        lr_gate_passed,
        nb_candidates,
        selected_nb,
        test_results,
    )
    _atomic_write_text(paths.reports_dir / METRICS_FILENAME, report_json)
    _atomic_write_text(paths.reports_dir / COMPARISON_FILENAME, comparison_csv)
    print(
        f"✓ Báo cáo: {paths.reports_dir / METRICS_FILENAME}\n"
        f"✓ So sánh: {paths.reports_dir / COMPARISON_FILENAME}",
        flush=True,
    )
    if publish and not publish_gate["passed"]:
        raise PublicationError(
            "Không thay model website vì publication gate không đạt: "
            + ", ".join(publish_gate["failed_checks"])
        )
    return report


def check_training_inputs_and_deployment(
    paths: TrainingPaths,
    *,
    development_corpora: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read-only preflight used by the CLI's ``--check-only`` mode."""

    contract = validate_dataset_contract(paths, verify_input_sha256=True)
    selected, inventory = resolve_development_corpora(
        paths.project_dir, development_corpora
    )
    deployment = check_deployment(paths.project_dir)
    return {
        "status": "ok",
        "dataset": contract.audit,
        "development_corpora": {
            "selected": list(selected),
            "archive_inventory": inventory,
            "trec06_used": False,
        },
        "deployment": deployment,
    }

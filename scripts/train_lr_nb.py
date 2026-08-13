"""CLI for the canonical TF-IDF + Logistic Regression/Naive Bayes pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


# Windows/VS Code can inherit CP1252 although the CLI intentionally speaks
# Vietnamese.  Do this before argparse writes help or error output.
for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if callable(_reconfigure):
        _reconfigure(encoding="utf-8", errors="backslashreplace")


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.training_lr_nb import (  # noqa: E402
    TrainingPaths,
    check_training_inputs_and_deployment,
    train_and_evaluate,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Huấn luyện pipeline chuẩn Word TF-IDF + Logistic Regression "
            "(chính) + Naive Bayes (đối chứng)."
        )
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=PROJECT_DIR,
        help="Thư mục gốc project (mặc định tự nhận từ vị trí script).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Chỉ kiểm tra SHA/split/leakage và bộ model đang phục vụ; không train.",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Sau khi train/test, sao lưu bộ cũ và cập nhật ba file model website.",
    )
    parser.add_argument(
        "--force-preprocess",
        action="store_true",
        help="Tạo lại manifest/split từ configs/data.json trước khi train.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5_000,
        help="In tiến độ sau mỗi N email active; dùng 0 để tắt.",
    )
    parser.add_argument(
        "--development-corpora",
        default="auto",
        help=(
            "Development corpora, mặc định auto dùng mọi archive đã pin có sẵn: "
            "enron,spamassassin,lingspam. Enron là bắt buộc; không hỗ trợ TREC06."
        ),
    )
    args = parser.parse_args(argv)
    if args.check_only and args.publish:
        parser.error("--check-only không thể dùng cùng --publish")
    if args.progress_every < 0:
        parser.error("--progress-every phải >= 0")
    raw_corpora = str(args.development_corpora).strip().lower()
    args.development_corpora = (
        None
        if raw_corpora == "auto"
        else tuple(value.strip() for value in raw_corpora.split(",") if value.strip())
    )
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = TrainingPaths.from_project(args.project_dir)
    print(f"Project: {paths.project_dir}", flush=True)
    if args.check_only:
        print("Đang kiểm tra dữ liệu, split và model website...", flush=True)
        result = check_training_inputs_and_deployment(
            paths, development_corpora=args.development_corpora
        )
        print("✓ Dữ liệu khớp SHA; manifest/split không có leakage.")
        print("✓ Ba file TF-IDF/LR/NB tải và dự đoán thử thành công.")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.publish:
        print(
            "Chế độ PUBLISH: chỉ cập nhật website sau khi selection, refit, test "
            "và reload staging đều thành công.",
            flush=True,
        )
    else:
        print(
            "Chế độ REPORT-ONLY: huấn luyện và đánh giá nhưng không thay model website.",
            flush=True,
        )
    report = train_and_evaluate(
        paths,
        publish=args.publish,
        force_preprocess=args.force_preprocess,
        progress_every=args.progress_every,
        development_corpora=args.development_corpora,
    )
    lr = report["test_evaluation"]["models"]["logistic_regression"]
    nb = report["test_evaluation"]["models"]["naive_bayes"]
    print("\nKẾT QUẢ TEST (không dùng để chọn model)")
    print(
        f"  Logistic Regression [CHÍNH]: F1={lr['f1_spam']:.4f}, "
        f"Recall={lr['recall_spam']:.4f}, FPR={lr['fpr']:.4f}"
    )
    print(
        f"  Naive Bayes [ĐỐI CHỨNG]:    F1={nb['f1_spam']:.4f}, "
        f"Recall={nb['recall_spam']:.4f}, FPR={nb['fpr']:.4f}"
    )
    if report["publication"]["published"]:
        print("✓ Website sẽ dùng bộ model mới sau khi khởi động lại Flask.")
        print(f"✓ Bộ cũ: {report['publication']['backup_directory']}")
    elif report["publication"].get("requested"):
        print(
            "✗ Website KHÔNG thay đổi vì publication gate không đạt: "
            + str(report["publication"].get("blocked_reason") or "không rõ lý do")
        )
    else:
        gate = report["publication"].get("gate", {})
        if gate.get("passed"):
            print("ℹ Report-only đã đạt gate; website chưa thay đổi vì chưa yêu cầu --publish.")
        else:
            print(
                "ℹ Report-only chưa đạt gate; website không thay đổi. Không nên publish kết quả này."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

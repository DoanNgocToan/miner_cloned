#!/usr/bin/env python3
"""
Chia MIND-small thành bốn phần cố định (báo cáo, Mục 3.2, Bảng 2).

  train : MIND train, ImpressionID % 20 != 0   (kỳ vọng 149 117 lượt)
  val   : MIND train, ImpressionID % 20 == 0   (kỳ vọng   7 848 lượt)
  dev-a : MIND dev,   ImpressionID % 2 == 0    (kỳ vọng  36 576 lượt)
  dev-b : MIND dev,   ImpressionID % 2 == 1    (kỳ vọng  36 576 lượt)

Đầu ra trong out_dir:
  train/behaviors.tsv, val/behaviors.tsv, dev-a/behaviors.tsv, dev-b/behaviors.tsv
  news.tsv       gộp train và dev, mỗi NewsID một dòng (kho bài dùng chung)
  manifest.json  số lượt, mã băm từng tệp, quy tắc chia, kết quả kiểm tra

Cách dùng:
  python split_mind.py --train_dir DIR --dev_dir DIR --out_dir DIR
  python split_mind.py --verify --out_dir DIR
"""
import argparse
import hashlib
import json
import os
import sys

PARTS = ["train", "val", "dev-a", "dev-b"]

RULES = {
    "train": "MIND train, ImpressionID % 20 != 0",
    "val": "MIND train, ImpressionID % 20 == 0",
    "dev-a": "MIND dev, ImpressionID % 2 == 0",
    "dev-b": "MIND dev, ImpressionID % 2 == 1",
}

# Số liệu của báo cáo, dùng để kiểm tra
EXPECTED_COUNTS = {"train": 149117, "val": 7848, "dev-a": 36576, "dev-b": 36576}
EXPECTED_TRAIN_TOTAL = 156965
EXPECTED_DEV_TOTAL = 73152
EXPECTED_NEWS = 65238


def assign_part(source, impression_id):
    if source == "train":
        return "val" if impression_id % 20 == 0 else "train"
    if source == "dev":
        return "dev-a" if impression_id % 2 == 0 else "dev-b"
    raise ValueError(f"Nguồn không hợp lệ: {source}")


def iter_lines(path):
    """Đọc từng dòng không rỗng, bỏ ký tự xuống dòng."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                yield line


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_behaviors(train_path, dev_path, out_dir):
    """Ghi behaviors.tsv cho bốn phần. Trả về số lượt của mỗi phần."""
    writers = {}
    for part in PARTS:
        part_dir = os.path.join(out_dir, part)
        os.makedirs(part_dir, exist_ok=True)
        writers[part] = open(
            os.path.join(part_dir, "behaviors.tsv"), "w", encoding="utf-8", newline="\n"
        )

    counts = {part: 0 for part in PARTS}
    try:
        for source, path in (("train", train_path), ("dev", dev_path)):
            seen = set()  # ImpressionID chỉ cần duy nhất trong từng tệp
            for line in iter_lines(path):
                imp_id = int(line.split("\t", 1)[0])
                if imp_id in seen:
                    raise ValueError(f"{path}: ImpressionID {imp_id} bị trùng trong cùng tệp")
                seen.add(imp_id)
                part = assign_part(source, imp_id)
                writers[part].write(line + "\n")
                counts[part] += 1
    finally:
        for w in writers.values():
            w.close()
    return counts


def build_news(train_path, dev_path, out_path):
    """Gộp news.tsv của train và dev. Mỗi NewsID giữ một dòng, đếm các NewsID bị trùng nội dung khác nhau."""
    digest_by_id = {}
    conflicts = 0
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for path in (train_path, dev_path):
            for line in iter_lines(path):
                news_id = line.split("\t", 1)[0]
                digest = hashlib.sha256(line.encode("utf-8")).digest()
                if news_id in digest_by_id:
                    if digest_by_id[news_id] != digest:
                        conflicts += 1
                    continue
                digest_by_id[news_id] = digest
                out.write(line + "\n")
    return len(digest_by_id), conflicts


def build(train_dir, dev_dir, out_dir):
    train_b = os.path.join(train_dir, "behaviors.tsv")
    train_n = os.path.join(train_dir, "news.tsv")
    dev_b = os.path.join(dev_dir, "behaviors.tsv")
    dev_n = os.path.join(dev_dir, "news.tsv")
    for path in (train_b, train_n, dev_b, dev_n):
        if not os.path.isfile(path):
            sys.exit(f"Thiếu tệp: {path}")

    os.makedirs(out_dir, exist_ok=True)
    counts = split_behaviors(train_b, dev_b, out_dir)
    num_news, conflicts = build_news(train_n, dev_n, os.path.join(out_dir, "news.tsv"))

    manifest = {
        "rules": RULES,
        "counts": counts,
        "source_sha256": {
            "train/behaviors.tsv": sha256_file(train_b),
            "train/news.tsv": sha256_file(train_n),
            "dev/behaviors.tsv": sha256_file(dev_b),
            "dev/news.tsv": sha256_file(dev_n),
        },
        "parts": {
            part: {"behaviors_sha256": sha256_file(os.path.join(out_dir, part, "behaviors.tsv"))}
            for part in PARTS
        },
        "news": {
            "num_articles": num_news,
            "id_conflicts": conflicts,
            "sha256": sha256_file(os.path.join(out_dir, "news.tsv")),
        },
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def check_against_report(manifest):
    """Trả về danh sách các chỗ không khớp với báo cáo. Danh sách rỗng nghĩa là khớp."""
    problems = []
    counts = manifest["counts"]
    for part, expected in {"train": 149117, "val": 7848, "dev-a": 36576, "dev-b": 36576}.items():
        if counts[part] != expected:
            problems.append(f"{part}: {counts[part]} lượt (báo cáo: {expected})")
    if counts["train"] + counts["val"] != EXPECTED_TRAIN_TOTAL:
        problems.append(
            f"tổng train: {counts['train'] + counts['val']} (báo cáo: {EXPECTED_TRAIN_TOTAL})"
        )
    if counts["dev-a"] + counts["dev-b"] != EXPECTED_DEV_TOTAL:
        problems.append(
            f"tổng dev: {counts['dev-a'] + counts['dev-b']} (báo cáo: {EXPECTED_DEV_TOTAL})"
        )
    news = manifest["news"]
    if news["num_articles"] != EXPECTED_NEWS:
        problems.append(f"số bài viết: {news['num_articles']} (báo cáo: {EXPECTED_NEWS})")
    if news["id_conflicts"] != 0:
        problems.append(f"{news['id_conflicts']} NewsID có nội dung khác nhau giữa train và dev")
    return problems


def verify(out_dir):
    """Tính lại mã băm của các tệp đầu ra và so với manifest. Trả về danh sách lỗi."""
    with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    bad = []
    for part in PARTS:
        path = os.path.join(out_dir, part, "behaviors.tsv")
        if not os.path.isfile(path):
            bad.append(f"thiếu {part}/behaviors.tsv")
        elif sha256_file(path) != manifest["parts"][part]["behaviors_sha256"]:
            bad.append(f"{part}/behaviors.tsv đã bị thay đổi")
    news_path = os.path.join(out_dir, "news.tsv")
    if not os.path.isfile(news_path):
        bad.append("thiếu news.tsv")
    elif sha256_file(news_path) != manifest["news"]["sha256"]:
        bad.append("news.tsv đã bị thay đổi")
    return bad


def main():
    ap = argparse.ArgumentParser(description="Chia MIND-small theo Bảng 2 của báo cáo")
    ap.add_argument("--train_dir", help="Thư mục chứa behaviors.tsv và news.tsv của MIND train")
    ap.add_argument("--dev_dir", help="Thư mục chứa behaviors.tsv và news.tsv của MIND dev")
    ap.add_argument("--out_dir", required=True, help="Thư mục đầu ra")
    ap.add_argument("--verify", action="store_true", help="Chỉ kiểm tra lại mã băm trong out_dir")
    ap.add_argument(
        "--allow_mismatch", action="store_true",
        help="Không dừng khi số lượt khác báo cáo (chỉ dùng để chẩn đoán)",
    )
    args = ap.parse_args()

    if args.verify:
        bad = verify(args.out_dir)
        if bad:
            print("KHÔNG KHỚP:")
            for b in bad:
                print("  -", b)
            sys.exit(1)
        print("OK: mọi tệp khớp manifest")
        return

    if not args.train_dir or not args.dev_dir:
        ap.error("cần --train_dir và --dev_dir (hoặc --verify)")

    manifest = build(args.train_dir, args.dev_dir, args.out_dir)

    print("Số lượt từng phần:")
    for part in PARTS:
        print(f"  {part:6s} {manifest['counts'][part]:>8,d}   ({RULES[part]})")
    print(f"  Số bài viết: {manifest['news']['num_articles']:,d}")

    problems = check_against_report(manifest)
    if problems:
        print("\nKHÔNG KHỚP VỚI BÁO CÁO:")
        for p in problems:
            print("  -", p)
        if not args.allow_mismatch:
            print("Dừng. Đầu ra đã ghi nhưng không nên dùng. Xem manifest.json.")
            sys.exit(1)
    else:
        print("\nKhớp hoàn toàn với Bảng 2 và số liệu MIND-small của báo cáo.")
    print(f"Đã ghi manifest: {os.path.join(args.out_dir, 'manifest.json')}")


if __name__ == "__main__":
    main()
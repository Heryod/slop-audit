"""Interactive CLI utility for stratified manual ground-truth labeling."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from reelscope.config import configure_logging, load_config
from reelscope.models import VALID_AI_LABELS, AILabel, GroundTruthLabel, ReelRecord
from reelscope.storage.db import Database
from reelscope.utils import utc_now_iso

LABEL_SHORTCUTS: dict[str, AILabel] = {
    "1": "human",
    "2": "ai_full_video",
    "3": "ai_hybrid",
    "4": "ai_slideshow",
    "5": "uncertain",
}

CSV_FIELDNAMES = ["reel_id", "human_label", "notes", "labeled_at"]


def read_existing_csv_ids(csv_path: Path) -> set[str]:
    """Return all reel_ids already recorded in the ground-truth CSV."""
    if not csv_path.exists():
        return set()
    ids: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rid = (row.get("reel_id") or "").strip()
            if rid:
                ids.add(rid)
    return ids


def import_ground_truth_csv(db: Database, csv_path: Path) -> int:
    """Import labels from manual_labels.csv into SQLite ground_truth table."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Ground-truth CSV not found: {csv_path}")

    imported = 0
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            reel_id = (row.get("reel_id") or "").strip()
            label_raw = (row.get("human_label") or "").strip()
            if not reel_id or label_raw not in VALID_AI_LABELS:
                continue
            if not db.reel_exists(reel_id):
                continue
            notes = (row.get("notes") or "").strip()
            labeled_at = (row.get("labeled_at") or "").strip() or utc_now_iso()
            db.upsert_ground_truth(
                GroundTruthLabel(
                    reel_id=reel_id,
                    human_label=label_raw,  # type: ignore[arg-type]
                    notes=notes,
                    labeled_at=labeled_at,
                )
            )
            imported += 1
    return imported


def export_ground_truth_csv(db: Database, csv_path: Path) -> int:
    """Atomically write all SQLite ground_truth labels to manual_labels.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    labels = db.list_ground_truth()
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for item in labels:
            writer.writerow(
                {
                    "reel_id": item.reel_id,
                    "human_label": item.human_label,
                    "notes": item.notes,
                    "labeled_at": item.labeled_at,
                }
            )
    tmp_path.replace(csv_path)
    return len(labels)


def select_sample_reels(
    db: Database,
    count: int,
    detector_version: str | None = None,
    strategy: str = "stratified",
    seed: int = 42,
    excluded_ids: set[str] | None = None,
) -> list[ReelRecord]:
    """Select unlabeled Reels using stratified round-robin across (source, predicted_label)."""
    if count <= 0:
        return []

    already_labeled = {g.reel_id for g in db.list_ground_truth()}
    if excluded_ids:
        already_labeled |= excluded_ids

    assessments = {
        a.reel_id: a.final_label for a in db.list_assessments(detector_version=detector_version)
    }
    candidates = [
        r
        for r in db.list_reels()
        if r.reel_id not in already_labeled and r.availability not in ("deleted", "private")
    ]
    if not candidates:
        return []

    rng = random.Random(seed)
    if strategy == "random":
        shuffled = list(candidates)
        rng.shuffle(shuffled)
        return shuffled[:count]

    # Stratified round-robin over (source, final_label or "unassessed")
    buckets: dict[tuple[str, str], list[ReelRecord]] = defaultdict(list)
    for reel in candidates:
        pred_label = assessments.get(reel.reel_id, "unassessed")
        buckets[(reel.source, pred_label)].append(reel)

    bucket_keys = sorted(buckets.keys())
    for key in bucket_keys:
        rng.shuffle(buckets[key])

    selected: list[ReelRecord] = []
    while len(selected) < count:
        progressed = False
        for key in bucket_keys:
            if buckets[key] and len(selected) < count:
                selected.append(buckets[key].pop())
                progressed = True
        if not progressed:
            break
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stratified manual ground-truth labeling helper for ReelScope."
    )
    parser.add_argument("--count", type=int, default=50, help="Number of Reels to sample.")
    parser.add_argument("--config", type=Path, default=None, help="Path to default.toml.")
    parser.add_argument("--db", type=Path, default=None, help="Override SQLite DB path.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to manual_labels.csv.")
    parser.add_argument("--detector-version", type=str, default=None)
    parser.add_argument(
        "--strategy",
        choices=["stratified", "random"],
        default="stratified",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--import-csv",
        type=Path,
        default=None,
        help="Import an existing manual_labels.csv directly into SQLite and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(config_path=args.config)
    configure_logging(cfg.log_level)

    db_path = args.db or cfg.paths.db_path
    csv_path = args.csv or cfg.paths.ground_truth_csv

    with Database(db_path) as db:
        db.init_schema()

        if args.import_csv is not None:
            imported = import_ground_truth_csv(db, args.import_csv)
            sys.stdout.write(f"Imported {imported} ground-truth labels from {args.import_csv}\n")
            return 0

        excluded = read_existing_csv_ids(csv_path)
        sample = select_sample_reels(
            db,
            count=args.count,
            detector_version=args.detector_version,
            strategy=args.strategy,
            seed=args.seed,
            excluded_ids=excluded,
        )
        if not sample:
            sys.stdout.write("No unlabeled Reels available to sample.\n")
            return 0

        labeled_this_session = 0
        sys.stdout.write(
            f"Loaded {len(sample)} unlabeled Reels (blind review: model predictions hidden).\n"
        )
        try:
            for idx, reel in enumerate(sample, start=1):
                caption_preview = (reel.caption or "N/A").replace("\n", " ")[:160]
                sys.stdout.write(
                    f"\n--- [{idx}/{len(sample)}] Reel {reel.reel_id} ({reel.source}) ---\n"
                    f"URL:      {reel.url}\n"
                    f"Author:   {reel.author_handle or 'unknown'}\n"
                    f"Caption:  {caption_preview}\n"
                    f"Video:    {reel.video_path or 'not downloaded'}\n"
                    f"Frames:   {reel.frames_dir or 'not extracted'}\n"
                )
                while True:
                    choice = (
                        input(
                            "[1] human  [2] ai_full_video  [3] ai_hybrid  [4] ai_slideshow  "
                            "[5] uncertain  [s] skip  [q] quit > "
                        )
                        .strip()
                        .lower()
                    )
                    if choice == "q":
                        raise KeyboardInterrupt
                    if choice == "s":
                        break
                    if choice in LABEL_SHORTCUTS:
                        notes = input("Optional notes (Enter to skip) > ").strip()
                        db.upsert_ground_truth(
                            GroundTruthLabel(
                                reel_id=reel.reel_id,
                                human_label=LABEL_SHORTCUTS[choice],
                                notes=notes,
                                labeled_at=utc_now_iso(),
                            )
                        )
                        export_ground_truth_csv(db, csv_path)
                        labeled_this_session += 1
                        break
                    sys.stdout.write("Invalid choice. Enter 1-5, s, or q.\n")
        except KeyboardInterrupt:
            sys.stdout.write("\nSession ended early; all saved labels are persisted.\n")

        sys.stdout.write(
            f"Labeled {labeled_this_session} Reels this session. CSV saved at {csv_path}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

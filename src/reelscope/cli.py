"""Thin stdlib argparse CLI entrypoint for ReelScope."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from reelscope.collectors.dm_downloader import download_dm_reels
from reelscope.collectors.dm_export import ingest_dm_export
from reelscope.collectors.feed_playwright import capture_feed_reels
from reelscope.collectors.media_prep import prepare_media_batch
from reelscope.config import AppConfig, configure_logging, load_config
from reelscope.detectors.ensemble import run_detection_pipeline
from reelscope.reporting.builder import build_report
from reelscope.storage.db import Database

logger = logging.getLogger(__name__)


def _make_common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to pipeline TOML configuration (default: configs/default.toml).",
    )
    common.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Override SQLite database path.",
    )
    common.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override logging verbosity.",
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ReelScope CLI parser with all subcommands."""
    common = _make_common_parser()
    parser = argparse.ArgumentParser(
        prog="reelscope",
        description="Local-first Instagram Reels DM & Feed auditing pipeline.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", parents=[common], help="Initialize the SQLite database schema.")

    p_ingest = sub.add_parser(
        "ingest-dm",
        parents=[common],
        help="Parse Meta Accounts Center DM JSON exports into SQLite.",
    )
    p_ingest.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Path to extracted Instagram JSON export directory.",
    )
    p_ingest.add_argument(
        "--my-username",
        type=str,
        default=None,
        help="Your Instagram display name as shown in DM export JSON for is_from_me.",
    )

    p_fetch = sub.add_parser(
        "fetch-dm-media",
        parents=[common],
        help="Fetch metadata and optional .mp4 videos for pending DM Reels via yt-dlp.",
    )
    p_fetch.add_argument("--limit", type=int, default=None, help="Max DM Reels to process.")
    p_fetch.add_argument(
        "--metadata-only",
        action="store_true",
        help="Fetch metadata without downloading video files.",
    )
    p_fetch.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch previously processed DM Reels.",
    )

    p_feed = sub.add_parser(
        "capture-feed",
        parents=[common],
        help="Capture Reels from your Instagram Feed using Playwright API interception.",
    )
    p_feed.add_argument("--limit", type=int, default=None, help="Max Reels to capture.")
    p_feed.add_argument(
        "--download-video",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Download .mp4 video clips during feed capture.",
    )
    p_feed.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run Chromium headless (use --no-headless for initial login).",
    )
    p_feed.add_argument(
        "--force",
        action="store_true",
        help="Re-capture Reels already present in the Feed cohort.",
    )

    p_prep = sub.add_parser(
        "prep-media",
        parents=[common],
        help="Extract evenly spaced keyframes and 16kHz mono WAV audio via FFmpeg.",
    )
    p_prep.add_argument("--limit", type=int, default=None, help="Max videos to process.")
    p_prep.add_argument(
        "--source",
        choices=["dm", "feed", "all"],
        default="all",
        help="Filter Reels by cohort source.",
    )
    p_prep.add_argument(
        "--force",
        action="store_true",
        help="Re-extract frames/audio for already prepared Reels.",
    )

    p_detect = sub.add_parser(
        "detect",
        parents=[common],
        help="Prepare pending media and run multi-signal AI detection.",
    )
    p_detect.add_argument("--batch-size", type=int, default=None, help="Max Reels to classify.")
    p_detect.add_argument(
        "--source",
        choices=["dm", "feed", "all"],
        default="all",
        help="Filter Reels by cohort source.",
    )
    p_detect.add_argument(
        "--skip-prep",
        action="store_true",
        help="Skip FFmpeg media preparation before running detectors.",
    )
    p_detect.add_argument(
        "--force",
        action="store_true",
        help="Re-run detection for Reels already assessed under the current detector_version.",
    )

    p_report = sub.add_parser(
        "report",
        parents=[common],
        help="Generate charts and compile Markdown/HTML audit reports.",
    )
    p_report.add_argument(
        "--output",
        type=Path,
        default=Path("reports/final_report.md"),
        help="Output report path (stem used for both .md and .html when --format both).",
    )
    p_report.add_argument(
        "--format",
        choices=["md", "html", "both"],
        default=None,
        help="Report format(s) to render.",
    )
    p_report.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Directory for generated PNG/SVG figures.",
    )
    p_report.add_argument(
        "--detector-version",
        type=str,
        default=None,
        help="Specific detector_version to report on (defaults to latest in DB).",
    )

    sub.add_parser("status", parents=[common], help="Show pipeline counts across SQLite tables.")
    return parser


def _write_stdout(text: str) -> None:
    sys.stdout.write(text + "\n")


def _dispatch(args: argparse.Namespace, cfg: AppConfig, db: Database) -> int:
    cmd = args.command
    if cmd == "init-db":
        _write_stdout(f"Initialized database at {cfg.paths.db_path}")
        return 0

    if cmd == "ingest-dm":
        export_dir = args.export_dir or cfg.paths.ig_export_dir
        my_name = args.my_username or cfg.ig_display_name
        summary = ingest_dm_export(db, export_dir=export_dir, my_display_name=my_name)
        _write_stdout(
            f"DM ingest complete: files={summary.files_scanned} threads={summary.threads_processed} "
            f"messages={summary.messages_scanned} events_inserted={summary.dm_events_inserted} "
            f"unique_reels={summary.unique_reels_upserted} warnings={summary.warnings}"
        )
        return 0

    if cmd == "fetch-dm-media":
        summary = download_dm_reels(
            db,
            cfg,
            limit=args.limit,
            metadata_only=args.metadata_only,
            force=args.force,
        )
        _write_stdout(
            f"DM media fetch complete: attempted={summary.attempted} downloaded={summary.downloaded} "
            f"deleted={summary.deleted} private={summary.private} failed={summary.failed}"
        )
        return 0

    if cmd == "capture-feed":
        summary = capture_feed_reels(
            db,
            cfg,
            limit=args.limit,
            download_videos=args.download_video,
            headless=args.headless,
            force=args.force,
        )
        _write_stdout(
            f"Feed capture {summary.status}: session={summary.session_id} captured={summary.captured} "
            f"skipped={summary.skipped_existing} videos={summary.videos_downloaded}"
        )
        return 0

    if cmd == "prep-media":
        summary = prepare_media_batch(
            db,
            cfg,
            source=args.source,
            limit=args.limit,
            force=args.force,
        )
        _write_stdout(
            f"Media prep complete: attempted={summary.attempted} processed={summary.processed} "
            f"skipped={summary.skipped} failed={summary.failed}"
        )
        return 0

    if cmd == "detect":
        if not args.skip_prep:
            prep_summary = prepare_media_batch(
                db,
                cfg,
                source=args.source,
                limit=args.batch_size,
                force=False,
            )
            if prep_summary.attempted > 0:
                _write_stdout(
                    f"Media prep: processed={prep_summary.processed} failed={prep_summary.failed}"
                )
        det_summary = run_detection_pipeline(
            db,
            cfg,
            source=args.source,
            batch_size=args.batch_size,
            force=args.force,
        )
        _write_stdout(
            f"Detection complete ({det_summary.detector_version}): attempted={det_summary.attempted} "
            f"assessed={det_summary.assessed} failed={det_summary.failed} labels={det_summary.label_counts}"
        )
        return 0

    if cmd == "report":
        fmt = args.format or cfg.reporting.default_format
        figures_dir = args.figures_dir or cfg.paths.figures_dir
        written = build_report(
            db=db,
            config=cfg,
            output_path=args.output,
            report_format=fmt,
            figures_dir=figures_dir,
            detector_version=args.detector_version,
        )
        for path in written:
            _write_stdout(f"Report written: {path}")
        return 0

    if cmd == "status":
        st = db.get_pipeline_status()
        lines = [
            f"ReelScope Pipeline Status ({cfg.paths.db_path})",
            f"  Total Reels:           {st['total_reels']} (by source: {st['reels_by_source']})",
            f"  Availability:          {st['reels_by_availability']}",
            f"  Videos Downloaded:     {st['videos_downloaded']}",
            f"  Keyframes Extracted:   {st['frames_extracted']}",
            f"  Audio Extracted:       {st['audio_extracted']}",
            f"  DM Share Events:       {st['dm_events']}",
            f"  Feed Sessions:         {st['feed_sessions']}",
            f"  AI Assessments:        {st['assessments_by_version']}",
            f"  Ground-Truth Labels:   {st['ground_truth_labels']}",
        ]
        _write_stdout("\n".join(lines))
        return 0

    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(config_path=args.config)
        log_level = args.log_level or cfg.log_level
        configure_logging(log_level)
        if args.db is not None:
            cfg.paths.db_path = args.db

        with Database(cfg.paths.db_path) as db:
            db.init_schema()
            return _dispatch(args, cfg, db)
    except Exception as exc:
        if getattr(args, "log_level", None) == "DEBUG":
            logger.exception("ReelScope command '%s' failed", getattr(args, "command", "?"))
        else:
            logger.error("Error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

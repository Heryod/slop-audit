"""Unit tests for M6: chart generation (PNG+SVG) and Jinja2 Markdown/HTML reporting."""

from __future__ import annotations

from pathlib import Path

from reelscope.analytics.ai_stats import compute_ai_analytics
from reelscope.analytics.comparison import compute_feed_vs_dm_comparison
from reelscope.analytics.dm_stats import compute_dm_analytics
from reelscope.config import load_config
from reelscope.models import AIDetectionResult, DMShareEvent, GroundTruthLabel, ReelRecord
from reelscope.reporting.builder import build_report
from reelscope.reporting.charts import generate_all_charts
from reelscope.storage.db import Database


def _seed_full_db(db: Database) -> None:
    db.init_schema()
    for rid, src, dur in (
        ("F1", "feed", 10.0),
        ("F2", "feed", 12.0),
        ("B1", "both", 14.0),
        ("D1", "dm", 20.0),
    ):
        db.upsert_reel(
            ReelRecord(
                reel_id=rid,
                url=f"https://www.instagram.com/reel/{rid}/",
                source=src,  # type: ignore[arg-type]
                author_handle="demo_author",
                duration_sec=dur,
                availability="available",
            )
        )
    db.insert_dm_event(
        DMShareEvent("e1", "D1", "t1", "Alex", "Alex", 1735732800000, 2, "[]", False)
    )
    db.insert_dm_event(DMShareEvent("e2", "B1", "t1", "Alex", "Me", 1738411200000, 1, "[]", True))
    db.upsert_ai_assessment(
        AIDetectionResult("F1", "v1.0.0", "ai_full_video", 0.91, visual_score=0.91)
    )
    db.upsert_ai_assessment(
        AIDetectionResult("F2", "v1.0.0", "ai_slideshow", 0.84, visual_score=0.85)
    )
    db.upsert_ai_assessment(
        AIDetectionResult("B1", "v1.0.0", "ai_hybrid", 0.77, visual_score=0.25, audio_score=0.82)
    )
    db.upsert_ai_assessment(AIDetectionResult("D1", "v1.0.0", "human", 0.90, visual_score=0.10))
    db.upsert_ground_truth(GroundTruthLabel("F1", "ai_full_video"))
    db.upsert_ground_truth(GroundTruthLabel("D1", "human"))


def test_generate_all_charts_full_and_empty(tmp_path: Path) -> None:
    # Full DB produces all 7 chart pairs (PNG + SVG)
    with Database(":memory:") as db:
        _seed_full_db(db)
        dm = compute_dm_analytics(db)
        ai = compute_ai_analytics(db)
        comp = compute_feed_vs_dm_comparison(db)
        figs = generate_all_charts(dm, ai, comp, tmp_path / "figs_full", dpi=72)
        assert len(figs) == 7
        for art in figs:
            assert art.png_path.exists() and art.png_path.stat().st_size > 0
            assert art.svg_path.exists() and art.svg_path.stat().st_size > 0

    # Empty DB gracefully skips all 7 charts without errors
    with Database(":memory:") as empty_db:
        empty_db.init_schema()
        dm_e = compute_dm_analytics(empty_db)
        ai_e = compute_ai_analytics(empty_db)
        comp_e = compute_feed_vs_dm_comparison(empty_db)
        figs_e = generate_all_charts(dm_e, ai_e, comp_e, tmp_path / "figs_empty", dpi=72)
        assert figs_e == []


def test_build_report_renders_markdown_and_html(tmp_path: Path) -> None:
    cfg = load_config(load_env=False)
    cfg.reporting.chart_dpi = 72
    out_md = tmp_path / "reports" / "final_report.md"
    figs_dir = tmp_path / "reports" / "figures"

    with Database(":memory:") as db:
        _seed_full_db(db)
        paths = build_report(
            db=db,
            config=cfg,
            output_path=out_md,
            report_format="both",
            figures_dir=figs_dir,
        )
        assert len(paths) == 2
        md_file, html_file = paths
        assert md_file.suffix == ".md" and md_file.exists()
        assert html_file.suffix == ".html" and html_file.exists()

        md_text = md_file.read_text(encoding="utf-8")
        assert "# ReelScope Audit Report" in md_text
        assert "v1.0.0" in md_text
        assert "figures/feed_vs_dm_ai_share.png" in md_text
        assert "Rogan-Gladen" in md_text

        html_text = html_file.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in html_text
        assert "figures/feed_vs_dm_ai_share.svg" in html_text
        assert "v1.0.0" in html_text

"""Jinja2 Markdown and HTML report builder."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from jinja2 import Environment, FileSystemLoader, select_autoescape

from reelscope.analytics.ai_stats import AIAnalyticsResult, compute_ai_analytics
from reelscope.analytics.comparison import FeedVsDMComparison, compute_feed_vs_dm_comparison
from reelscope.analytics.dm_stats import DMAnalyticsResult, compute_dm_analytics
from reelscope.config import AppConfig
from reelscope.reporting.charts import ChartArtifact, generate_all_charts
from reelscope.storage.db import Database
from reelscope.utils import utc_now_iso

logger = logging.getLogger(__name__)

_TEMPLATES_DIR = Path(__file__).with_name("templates")


@dataclass(slots=True)
class ReportContext:
    """Typed context object rendered into Markdown and HTML report templates."""

    generated_at: str
    detector_version: str
    pipeline_status: dict[str, Any]
    dm_stats: DMAnalyticsResult
    ai_stats: AIAnalyticsResult
    comparison: FeedVsDMComparison
    charts: dict[str, ChartArtifact]
    relative_figures_prefix: str


def _create_jinja_env(autoescape_html: bool) -> Environment:
    return Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]) if autoescape_html else False,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def build_report(
    db: Database,
    config: AppConfig,
    output_path: Path,
    report_format: Literal["md", "html", "both"] = "both",
    figures_dir: Path | None = None,
    detector_version: str | None = None,
) -> list[Path]:
    """Compute analytics, generate charts, and render Markdown and/or HTML reports."""
    resolved_figures_dir = figures_dir or config.paths.figures_dir
    output_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_figures_dir.mkdir(parents=True, exist_ok=True)

    dm_stats = compute_dm_analytics(
        db,
        top_n_threads=config.reporting.top_n_threads,
        top_n_creators=config.reporting.top_n_creators,
    )
    ai_stats = compute_ai_analytics(db, detector_version=detector_version)
    comparison = compute_feed_vs_dm_comparison(db, detector_version=ai_stats.detector_version)
    pipeline_status = db.get_pipeline_status()

    chart_list = generate_all_charts(
        dm_stats=dm_stats,
        ai_stats=ai_stats,
        comparison=comparison,
        figures_dir=resolved_figures_dir,
        dpi=config.reporting.chart_dpi,
        style=config.reporting.chart_style,
    )
    charts_by_id = {c.chart_id: c for c in chart_list}

    rel_prefix = os.path.relpath(resolved_figures_dir, output_path.parent).replace("\\", "/")

    context = ReportContext(
        generated_at=utc_now_iso(),
        detector_version=ai_stats.detector_version or config.rubric.detector_version,
        pipeline_status=pipeline_status,
        dm_stats=dm_stats,
        ai_stats=ai_stats,
        comparison=comparison,
        charts=charts_by_id,
        relative_figures_prefix=rel_prefix,
    )

    stem_path = output_path.with_suffix("")
    written: list[Path] = []

    if report_format in ("md", "both"):
        md_path = stem_path.with_suffix(".md")
        md_env = _create_jinja_env(autoescape_html=False)
        md_rendered = md_env.get_template("report.md.j2").render(ctx=context)
        md_path.write_text(md_rendered, encoding="utf-8")
        written.append(md_path)
        logger.info("Rendered Markdown report to %s", md_path)

    if report_format in ("html", "both"):
        html_path = stem_path.with_suffix(".html")
        html_env = _create_jinja_env(autoescape_html=True)
        html_rendered = html_env.get_template("report.html.j2").render(ctx=context)
        html_path.write_text(html_rendered, encoding="utf-8")
        written.append(html_path)
        logger.info("Rendered HTML report to %s", html_path)

    return written

"""Publication-ready chart generation (PNG @ 300 DPI + SVG) with headless Agg backend."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from reelscope.analytics.ai_stats import AIAnalyticsResult
from reelscope.analytics.comparison import FeedVsDMComparison
from reelscope.analytics.dm_stats import DMAnalyticsResult
from reelscope.models import VALID_AI_LABELS

logger = logging.getLogger(__name__)

LABEL_PALETTE: dict[str, str] = {
    "human": "#2A9D8F",
    "ai_full_video": "#E76F51",
    "ai_hybrid": "#F4A261",
    "ai_slideshow": "#9B5DE5",
    "uncertain": "#8D99AE",
}

WEEKDAY_LABELS: list[str] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@dataclass(slots=True)
class ChartArtifact:
    """Metadata for a generated figure pair (PNG + SVG)."""

    chart_id: str
    title: str
    png_path: Path
    svg_path: Path
    caption: str


def _save_figure(
    fig: plt.Figure,
    figures_dir: Path,
    chart_id: str,
    title: str,
    caption: str,
    dpi: int,
) -> ChartArtifact:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{chart_id}.png"
    svg_path = figures_dir / f"{chart_id}.svg"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    return ChartArtifact(
        chart_id=chart_id,
        title=title,
        png_path=png_path,
        svg_path=svg_path,
        caption=caption,
    )


def _plot_dm_activity_heatmap(
    dm_stats: DMAnalyticsResult,
    figures_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if dm_stats.total_events <= 0:
        logger.info("Skipping dm_activity_heatmap (no DM events).")
        return None
    fig, ax = plt.subplots(figsize=(12, 4.5))
    try:
        matrix = dm_stats.hourly_weekday_matrix.copy()
        matrix.index = WEEKDAY_LABELS
        sns.heatmap(
            matrix,
            cmap="YlGnBu",
            linewidths=0.3,
            linecolor="#EAEAEA",
            cbar_kws={"label": "Reels Shared"},
            ax=ax,
        )
        ax.set_title(
            "DM Reel Sharing Activity (Weekday x UTC Hour)", fontsize=13, fontweight="bold"
        )
        ax.set_xlabel("Hour of Day (UTC)")
        ax.set_ylabel("Day of Week")
        return _save_figure(
            fig,
            figures_dir,
            "dm_activity_heatmap",
            "DM Activity Heatmap",
            "Distribution of Instagram Reels exchanged in DMs by day of week and hour (UTC).",
            dpi,
        )
    finally:
        plt.close(fig)


def _plot_dm_monthly_volume(
    dm_stats: DMAnalyticsResult,
    figures_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if dm_stats.monthly_volume.empty:
        logger.info("Skipping dm_monthly_volume (no monthly data).")
        return None
    df = dm_stats.monthly_volume
    fig, ax = plt.subplots(figsize=(10, 4.5))
    try:
        x = np.arange(len(df))
        ax.plot(x, df["total_events"], marker="o", linewidth=2.2, color="#264653", label="Total")
        ax.fill_between(x, df["total_events"], alpha=0.12, color="#264653")
        ax.plot(x, df["sent_by_me"], marker="s", linewidth=1.6, color="#2A9D8F", label="Sent by me")
        ax.plot(x, df["received"], marker="^", linewidth=1.6, color="#E76F51", label="Received")
        ax.set_xticks(x)
        ax.set_xticklabels(df["year_month"], rotation=45, ha="right")
        ax.set_title("Monthly DM Reel Sharing Volume", fontsize=13, fontweight="bold")
        ax.set_xlabel("Month")
        ax.set_ylabel("DM Share Events")
        ax.legend(frameon=True)
        return _save_figure(
            fig,
            figures_dir,
            "dm_monthly_volume",
            "Monthly DM Volume",
            "Monthly count of Reels shared in DMs (total, sent by you, and received).",
            dpi,
        )
    finally:
        plt.close(fig)


def _plot_dm_top_threads_reciprocity(
    dm_stats: DMAnalyticsResult,
    figures_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if dm_stats.top_threads.empty:
        logger.info("Skipping dm_top_threads_reciprocity (no threads).")
        return None
    df = dm_stats.top_threads.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, max(3.8, 0.45 * len(df) + 1.5)))
    try:
        y = np.arange(len(df))
        ax.barh(y, df["sent_by_me"], color="#2A9D8F", label="Sent by me")
        ax.barh(y, df["received"], left=df["sent_by_me"], color="#E76F51", label="Received")
        ax.set_yticks(y)
        ax.set_yticklabels(df["thread_name"])
        ax.set_title("Top DM Threads: Sent vs. Received Reels", fontsize=13, fontweight="bold")
        ax.set_xlabel("Number of Shared Reels")
        ax.legend(frameon=True)
        return _save_figure(
            fig,
            figures_dir,
            "dm_top_threads_reciprocity",
            "Top Threads & Reciprocity",
            "Stacked comparison of Reels sent vs. received across the most active DM threads.",
            dpi,
        )
    finally:
        plt.close(fig)


def _plot_ai_class_distribution(
    ai_stats: AIAnalyticsResult,
    comparison: FeedVsDMComparison,
    figures_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if ai_stats.total_assessed <= 0:
        logger.info("Skipping ai_class_distribution (no AI assessments).")
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    try:
        labels = list(VALID_AI_LABELS)
        x = np.arange(len(labels))
        has_both_cohorts = comparison.feed_assessed_count > 0 and comparison.dm_assessed_count > 0
        if has_both_cohorts:
            cat = comparison.category_comparison.set_index("final_label")
            width = 0.36
            feed_vals = [float(cat.loc[lbl, "feed_pct"]) for lbl in labels]
            dm_vals = [float(cat.loc[lbl, "dm_pct"]) for lbl in labels]
            ax.bar(x - width / 2, feed_vals, width, label="Feed Cohort", color="#E76F51")
            ax.bar(x + width / 2, dm_vals, width, label="DM Cohort", color="#2A9D8F")
            ax.set_ylabel("Share within Cohort (%)")
            ax.set_title(
                "AI Classification Breakdown: Feed vs. DM Cohorts",
                fontsize=13,
                fontweight="bold",
            )
            ax.legend(frameon=True)
        else:
            dist = ai_stats.label_distribution.set_index("final_label")
            vals = [float(dist.loc[lbl, "pct"]) for lbl in labels]
            colors = [LABEL_PALETTE[lbl] for lbl in labels]
            ax.bar(x, vals, color=colors)
            ax.set_ylabel("Share of Assessed Reels (%)")
            ax.set_title(
                "AI Classification Distribution (5-Class Taxonomy)", fontsize=13, fontweight="bold"
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylim(0, 105)
        return _save_figure(
            fig,
            figures_dir,
            "ai_class_distribution",
            "AI Class Distribution",
            "Percentage breakdown of assessed Reels across the 5-class AI taxonomy.",
            dpi,
        )
    finally:
        plt.close(fig)


def _plot_ai_confidence_distribution(
    ai_stats: AIAnalyticsResult,
    figures_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if ai_stats.confidence_by_label.empty:
        logger.info("Skipping ai_confidence_distribution (no confidence records).")
        return None
    df = ai_stats.confidence_by_label
    present_labels = [lbl for lbl in VALID_AI_LABELS if lbl in set(df["final_label"])]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    try:
        groups = [df[df["final_label"] == lbl]["confidence"].to_numpy() for lbl in present_labels]
        bp = ax.boxplot(groups, tick_labels=present_labels, patch_artist=True)
        for patch, lbl in zip(bp["boxes"], present_labels, strict=True):
            patch.set_facecolor(LABEL_PALETTE[lbl])
            patch.set_alpha(0.75)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("Ensemble Confidence Score")
        ax.set_title(
            "Detector Confidence Distribution by Predicted Class", fontsize=13, fontweight="bold"
        )
        return _save_figure(
            fig,
            figures_dir,
            "ai_confidence_distribution",
            "Detector Confidence by Label",
            "Distribution of multi-signal ensemble confidence scores grouped by predicted class.",
            dpi,
        )
    finally:
        plt.close(fig)


def _plot_feed_vs_dm_ai_share(
    comparison: FeedVsDMComparison,
    figures_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if comparison.feed_assessed_count <= 0 and comparison.dm_assessed_count <= 0:
        logger.info("Skipping feed_vs_dm_ai_share (no assessed cohorts).")
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    try:
        cohorts: list[str] = []
        rates: list[float] = []
        err_low: list[float] = []
        err_high: list[float] = []
        colors: list[str] = []

        if comparison.feed_assessed_count > 0 and comparison.feed_ai_rate is not None:
            r = comparison.feed_ai_rate * 100.0
            lo, hi = comparison.feed_ci_95 or (comparison.feed_ai_rate, comparison.feed_ai_rate)
            cohorts.append(f"Feed\n(n={comparison.feed_assessed_count})")
            rates.append(r)
            err_low.append(max(0.0, r - lo * 100.0))
            err_high.append(max(0.0, hi * 100.0 - r))
            colors.append("#E76F51")

        if comparison.dm_assessed_count > 0 and comparison.dm_ai_rate is not None:
            r = comparison.dm_ai_rate * 100.0
            lo, hi = comparison.dm_ci_95 or (comparison.dm_ai_rate, comparison.dm_ai_rate)
            cohorts.append(f"DM\n(n={comparison.dm_assessed_count})")
            rates.append(r)
            err_low.append(max(0.0, r - lo * 100.0))
            err_high.append(max(0.0, hi * 100.0 - r))
            colors.append("#2A9D8F")

        x = np.arange(len(cohorts))
        ax.bar(
            x,
            rates,
            yerr=[err_low, err_high],
            capsize=6,
            color=colors,
            width=0.5,
            edgecolor="#222222",
            linewidth=0.8,
        )
        for xi, rate in zip(x, rates, strict=True):
            ax.text(xi, min(98.0, rate + 4.0), f"{rate:.1f}%", ha="center", fontweight="bold")

        subtitle = (
            f"Two-proportion z-test: p = {comparison.p_value:.4f}"
            if comparison.p_value is not None
            else "Single cohort assessed"
        )
        ax.set_xticks(x)
        ax.set_xticklabels(cohorts)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Estimated AI Content Share (%)")
        ax.set_title(
            f"Feed vs. DM AI Content Share (95% Wilson CI)\n{subtitle}",
            fontsize=12,
            fontweight="bold",
        )
        return _save_figure(
            fig,
            figures_dir,
            "feed_vs_dm_ai_share",
            "Feed vs. DM AI Content Share",
            "Estimated prevalence of AI-generated Reels in Feed vs. DM cohorts with 95% Wilson confidence intervals.",
            dpi,
        )
    finally:
        plt.close(fig)


def _plot_calibration_confusion_matrix(
    ai_stats: AIAnalyticsResult,
    figures_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if ai_stats.calibration is None or ai_stats.calibration.sample_size <= 0:
        logger.info("Skipping calibration_confusion_matrix (no ground-truth labels).")
        return None
    fig, ax = plt.subplots(figsize=(7.5, 6))
    try:
        cm = ai_stats.calibration.confusion_matrix
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_title(
            f"Detector Calibration Confusion Matrix (n={ai_stats.calibration.sample_size}, "
            f"Acc={ai_stats.calibration.accuracy:.1%})",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Human Ground-Truth Label")
        plt.xticks(rotation=20, ha="right")
        plt.yticks(rotation=0)
        return _save_figure(
            fig,
            figures_dir,
            "calibration_confusion_matrix",
            "Ground-Truth Confusion Matrix",
            "Confusion matrix comparing automated ensemble predictions against manually labeled Reels.",
            dpi,
        )
    finally:
        plt.close(fig)


def generate_all_charts(
    dm_stats: DMAnalyticsResult,
    ai_stats: AIAnalyticsResult,
    comparison: FeedVsDMComparison,
    figures_dir: Path,
    dpi: int = 300,
    style: str = "whitegrid",
) -> list[ChartArtifact]:
    """Generate all applicable charts in PNG and SVG format, skipping empty datasets."""
    sns.set_theme(style=style)
    figures_dir.mkdir(parents=True, exist_ok=True)

    generators = [
        _plot_dm_activity_heatmap(dm_stats, figures_dir, dpi),
        _plot_dm_monthly_volume(dm_stats, figures_dir, dpi),
        _plot_dm_top_threads_reciprocity(dm_stats, figures_dir, dpi),
        _plot_ai_class_distribution(ai_stats, comparison, figures_dir, dpi),
        _plot_ai_confidence_distribution(ai_stats, figures_dir, dpi),
        _plot_feed_vs_dm_ai_share(comparison, figures_dir, dpi),
        _plot_calibration_confusion_matrix(ai_stats, figures_dir, dpi),
    ]
    artifacts = [art for art in generators if art is not None]
    logger.info("Generated %d chart pairs in %s", len(artifacts), figures_dir)
    return artifacts

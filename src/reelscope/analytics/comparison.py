"""Feed vs. DM comparative analytics with Wilson CIs and two-proportion z-test."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from reelscope.models import AI_POSITIVE_LABELS, VALID_AI_LABELS
from reelscope.storage.db import Database

_Z_95 = 1.959963984540054


@dataclass(slots=True)
class FeedVsDMComparison:
    """Side-by-side statistical comparison between Feed and DM Reel cohorts."""

    feed_assessed_count: int
    dm_assessed_count: int
    overlap_reel_count: int
    feed_ai_count: int
    dm_ai_count: int
    feed_ai_rate: float | None
    dm_ai_rate: float | None
    feed_ci_95: tuple[float, float] | None
    dm_ci_95: tuple[float, float] | None
    rate_delta_feed_minus_dm: float | None
    z_statistic: float | None
    p_value: float | None
    statistically_significant_05: bool | None
    category_comparison: pd.DataFrame
    duration_summary: pd.DataFrame
    shared_creators: pd.DataFrame


def wilson_confidence_interval(
    successes: int,
    total: int,
    z: float = _Z_95,
) -> tuple[float, float] | None:
    """Compute a two-sided Wilson score confidence interval for a binomial proportion."""
    if total <= 0 or successes < 0 or successes > total:
        return None
    p = successes / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def two_proportion_z_test(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
) -> tuple[float | None, float | None]:
    """Two-sided pooled two-proportion z-test using stdlib math.erfc (zero scipy)."""
    if n1 <= 0 or n2 <= 0:
        return None, None
    p1 = k1 / float(n1)
    p2 = k2 / float(n2)
    pooled = (k1 + k2) / float(n1 + n2)
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
    if se <= 1e-12:
        return 0.0, 1.0
    z_stat = (p1 - p2) / se
    p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
    return round(z_stat, 4), round(p_val, 6)


def compute_feed_vs_dm_comparison(
    db: Database,
    detector_version: str | None = None,
) -> FeedVsDMComparison:
    """Compare AI prevalence, categories, durations, and creators across Feed vs. DM."""
    resolved_version = detector_version or db.get_latest_detector_version()
    assessments = db.list_assessments(detector_version=resolved_version)
    reels = db.list_reels()
    reel_by_id = {r.reel_id: r for r in reels}

    overlap_reel_count = sum(1 for r in reels if r.source == "both")

    feed_rows = []
    dm_rows = []
    for a in assessments:
        reel = reel_by_id.get(a.reel_id)
        if reel is None:
            continue
        rec = {
            "reel_id": a.reel_id,
            "final_label": a.final_label,
            "is_ai": a.final_label in AI_POSITIVE_LABELS,
            "duration_sec": reel.duration_sec,
            "author_handle": reel.author_handle,
        }
        if reel.source in ("feed", "both"):
            feed_rows.append(rec)
        if reel.source in ("dm", "both"):
            dm_rows.append(rec)

    feed_df = pd.DataFrame(feed_rows)
    dm_df = pd.DataFrame(dm_rows)

    feed_n = len(feed_df)
    dm_n = len(dm_df)
    feed_ai = int(feed_df["is_ai"].sum()) if feed_n > 0 else 0
    dm_ai = int(dm_df["is_ai"].sum()) if dm_n > 0 else 0

    feed_rate = round(feed_ai / feed_n, 4) if feed_n > 0 else None
    dm_rate = round(dm_ai / dm_n, 4) if dm_n > 0 else None
    feed_ci = wilson_confidence_interval(feed_ai, feed_n)
    dm_ci = wilson_confidence_interval(dm_ai, dm_n)

    rate_delta = (
        round(feed_rate - dm_rate, 4) if (feed_rate is not None and dm_rate is not None) else None
    )
    z_stat, p_val = two_proportion_z_test(feed_ai, feed_n, dm_ai, dm_n)
    significant = (p_val < 0.05) if p_val is not None else None

    # 5-class category comparison
    cat_rows = []
    for lbl in VALID_AI_LABELS:
        f_cnt = int((feed_df["final_label"] == lbl).sum()) if feed_n > 0 else 0
        d_cnt = int((dm_df["final_label"] == lbl).sum()) if dm_n > 0 else 0
        f_pct = round(f_cnt / feed_n * 100.0, 2) if feed_n > 0 else 0.0
        d_pct = round(d_cnt / dm_n * 100.0, 2) if dm_n > 0 else 0.0
        cat_rows.append(
            {
                "final_label": lbl,
                "feed_count": f_cnt,
                "feed_pct": f_pct,
                "dm_count": d_cnt,
                "dm_pct": d_pct,
                "delta_pct": round(f_pct - d_pct, 2),
            }
        )
    category_comparison = pd.DataFrame(cat_rows)

    # Duration summary across cohorts x is_ai
    dur_rows = []
    for src_name, cohort_df in (("feed", feed_df), ("dm", dm_df)):
        if cohort_df.empty:
            continue
        valid_dur = cohort_df.dropna(subset=["duration_sec"])
        for is_ai_flag in (False, True):
            sub = valid_dur[valid_dur["is_ai"] == is_ai_flag]
            if sub.empty:
                continue
            dur_rows.append(
                {
                    "source": src_name,
                    "is_ai": is_ai_flag,
                    "count": len(sub),
                    "mean_sec": round(float(sub["duration_sec"].mean()), 2),
                    "median_sec": round(float(sub["duration_sec"].median()), 2),
                }
            )
    duration_summary = (
        pd.DataFrame(dur_rows)
        if dur_rows
        else pd.DataFrame(columns=["source", "is_ai", "count", "mean_sec", "median_sec"])
    )

    # Shared creators across all reels (not only assessed)
    feed_creators: dict[str, int] = {}
    dm_creators: dict[str, int] = {}
    for r in reels:
        if not r.author_handle:
            continue
        if r.source in ("feed", "both"):
            feed_creators[r.author_handle] = feed_creators.get(r.author_handle, 0) + 1
        if r.source in ("dm", "both"):
            dm_creators[r.author_handle] = dm_creators.get(r.author_handle, 0) + 1

    common_handles = sorted(set(feed_creators) & set(dm_creators))
    shared_rows = [
        {
            "author_handle": handle,
            "feed_reels": feed_creators[handle],
            "dm_reels": dm_creators[handle],
        }
        for handle in common_handles
    ]
    shared_creators = (
        pd.DataFrame(shared_rows)
        .sort_values(["feed_reels", "dm_reels", "author_handle"], ascending=[False, False, True])
        .reset_index(drop=True)
        if shared_rows
        else pd.DataFrame(columns=["author_handle", "feed_reels", "dm_reels"])
    )

    return FeedVsDMComparison(
        feed_assessed_count=feed_n,
        dm_assessed_count=dm_n,
        overlap_reel_count=overlap_reel_count,
        feed_ai_count=feed_ai,
        dm_ai_count=dm_ai,
        feed_ai_rate=feed_rate,
        dm_ai_rate=dm_rate,
        feed_ci_95=feed_ci,
        dm_ci_95=dm_ci,
        rate_delta_feed_minus_dm=rate_delta,
        z_statistic=z_stat,
        p_value=p_val,
        statistically_significant_05=significant,
        category_comparison=category_comparison,
        duration_summary=duration_summary,
        shared_creators=shared_creators,
    )

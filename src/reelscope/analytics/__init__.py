"""Pure analytics layer reading from SQLite and returning structured metrics/DataFrames."""

from __future__ import annotations

from reelscope.analytics.ai_stats import (
    AIAnalyticsResult,
    CalibrationMetrics,
    compute_ai_analytics,
)
from reelscope.analytics.comparison import (
    FeedVsDMComparison,
    compute_feed_vs_dm_comparison,
    two_proportion_z_test,
    wilson_confidence_interval,
)
from reelscope.analytics.dm_stats import DMAnalyticsResult, compute_dm_analytics

__all__ = [
    "AIAnalyticsResult",
    "CalibrationMetrics",
    "DMAnalyticsResult",
    "FeedVsDMComparison",
    "compute_ai_analytics",
    "compute_dm_analytics",
    "compute_feed_vs_dm_comparison",
    "two_proportion_z_test",
    "wilson_confidence_interval",
]

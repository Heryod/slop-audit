"""Chart generation and Jinja2 Markdown/HTML report compilation."""

from __future__ import annotations

from reelscope.reporting.builder import ReportContext, build_report
from reelscope.reporting.charts import ChartArtifact, generate_all_charts

__all__ = [
    "ChartArtifact",
    "ReportContext",
    "build_report",
    "generate_all_charts",
]

"""DM Reels analytics: activity heatmaps, reciprocity, rankings, and availability."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd

from reelscope.storage.db import Database


@dataclass(slots=True)
class DMAnalyticsResult:
    """Aggregated statistics for DM-shared Reels."""

    total_events: int
    unique_reels: int
    unique_threads: int
    date_min_utc: str | None
    date_max_utc: str | None
    sent_by_me_count: int
    received_count: int
    avg_reactions_per_event: float
    availability_counts: dict[str, int]
    top_threads: pd.DataFrame
    hourly_weekday_matrix: pd.DataFrame
    monthly_volume: pd.DataFrame
    top_creators: pd.DataFrame


def _empty_hourly_matrix() -> pd.DataFrame:
    return pd.DataFrame(0, index=list(range(7)), columns=list(range(24)), dtype=int)


def compute_dm_analytics(
    db: Database,
    top_n_threads: int = 15,
    top_n_creators: int = 15,
) -> DMAnalyticsResult:
    """Compute DM sharing volume, reciprocity, temporal heatmaps, and creator rankings."""
    events = db.list_dm_events()
    dm_reels = db.list_reels(source="dm")
    reel_by_id = {r.reel_id: r for r in dm_reels}

    avail_counter = Counter(r.availability for r in dm_reels)
    availability_counts = {
        "available": avail_counter.get("available", 0),
        "deleted": avail_counter.get("deleted", 0),
        "private": avail_counter.get("private", 0),
        "unknown": avail_counter.get("unknown", 0),
    }

    if not events:
        return DMAnalyticsResult(
            total_events=0,
            unique_reels=len(dm_reels),
            unique_threads=0,
            date_min_utc=None,
            date_max_utc=None,
            sent_by_me_count=0,
            received_count=0,
            avg_reactions_per_event=0.0,
            availability_counts=availability_counts,
            top_threads=pd.DataFrame(
                columns=[
                    "thread_id",
                    "thread_name",
                    "total_events",
                    "sent_by_me",
                    "received",
                    "reciprocity_ratio",
                    "avg_reactions",
                ]
            ),
            hourly_weekday_matrix=_empty_hourly_matrix(),
            monthly_volume=pd.DataFrame(
                columns=["year_month", "total_events", "sent_by_me", "received", "unique_reels"]
            ),
            top_creators=pd.DataFrame(
                columns=["author_handle", "dm_shares", "unique_reels", "avg_reactions"]
            ),
        )

    rows = []
    for ev in events:
        dt = datetime.fromtimestamp(ev.timestamp_ms / 1000.0, tz=UTC)
        reel = reel_by_id.get(ev.reel_id)
        rows.append(
            {
                "event_id": ev.event_id,
                "reel_id": ev.reel_id,
                "thread_id": ev.thread_id,
                "thread_name": ev.thread_name,
                "sender": ev.sender,
                "timestamp_ms": ev.timestamp_ms,
                "dt": dt,
                "weekday": dt.weekday(),
                "hour": dt.hour,
                "year_month": dt.strftime("%Y-%m"),
                "reaction_count": ev.reaction_count,
                "is_from_me": int(ev.is_from_me),
                "author_handle": reel.author_handle if reel is not None else None,
            }
        )

    df = pd.DataFrame(rows)
    total_events = len(df)
    unique_reels = int(df["reel_id"].nunique())
    unique_threads = int(df["thread_id"].nunique())
    sent_by_me_count = int(df["is_from_me"].sum())
    received_count = total_events - sent_by_me_count
    avg_reactions = float(df["reaction_count"].mean())

    min_dt = df["dt"].min()
    max_dt = df["dt"].max()
    date_min_utc = min_dt.isoformat(timespec="seconds").replace("+00:00", "Z")
    date_max_utc = max_dt.isoformat(timespec="seconds").replace("+00:00", "Z")

    # Top threads & reciprocity
    thread_agg = (
        df.groupby(["thread_id", "thread_name"], as_index=False)
        .agg(
            total_events=("event_id", "count"),
            sent_by_me=("is_from_me", "sum"),
            avg_reactions=("reaction_count", "mean"),
        )
        .sort_values(["total_events", "thread_name"], ascending=[False, True])
        .head(top_n_threads)
        .reset_index(drop=True)
    )
    thread_agg["received"] = thread_agg["total_events"] - thread_agg["sent_by_me"]
    thread_agg["reciprocity_ratio"] = (thread_agg["sent_by_me"] / thread_agg["total_events"]).round(
        4
    )
    thread_agg["avg_reactions"] = thread_agg["avg_reactions"].round(3)
    top_threads = thread_agg[
        [
            "thread_id",
            "thread_name",
            "total_events",
            "sent_by_me",
            "received",
            "reciprocity_ratio",
            "avg_reactions",
        ]
    ]

    # 7x24 weekday x hour matrix
    matrix = _empty_hourly_matrix()
    counts_wh = df.groupby(["weekday", "hour"]).size()
    for (wd, hr), cnt in counts_wh.items():
        matrix.loc[int(wd), int(hr)] = int(cnt)

    # Monthly volume
    monthly = (
        df.groupby("year_month", as_index=False)
        .agg(
            total_events=("event_id", "count"),
            sent_by_me=("is_from_me", "sum"),
            unique_reels=("reel_id", "nunique"),
        )
        .sort_values("year_month", ascending=True)
        .reset_index(drop=True)
    )
    monthly["received"] = monthly["total_events"] - monthly["sent_by_me"]
    monthly_volume = monthly[
        ["year_month", "total_events", "sent_by_me", "received", "unique_reels"]
    ]

    # Top shared creators
    creators_df = df.dropna(subset=["author_handle"])
    if creators_df.empty:
        top_creators = pd.DataFrame(
            columns=["author_handle", "dm_shares", "unique_reels", "avg_reactions"]
        )
    else:
        top_creators = (
            creators_df.groupby("author_handle", as_index=False)
            .agg(
                dm_shares=("event_id", "count"),
                unique_reels=("reel_id", "nunique"),
                avg_reactions=("reaction_count", "mean"),
            )
            .sort_values(["dm_shares", "author_handle"], ascending=[False, True])
            .head(top_n_creators)
            .reset_index(drop=True)
        )
        top_creators["avg_reactions"] = top_creators["avg_reactions"].round(3)

    return DMAnalyticsResult(
        total_events=total_events,
        unique_reels=unique_reels,
        unique_threads=unique_threads,
        date_min_utc=date_min_utc,
        date_max_utc=date_max_utc,
        sent_by_me_count=sent_by_me_count,
        received_count=received_count,
        avg_reactions_per_event=round(avg_reactions, 3),
        availability_counts=availability_counts,
        top_threads=top_threads,
        hourly_weekday_matrix=matrix,
        monthly_volume=monthly_volume,
        top_creators=top_creators,
    )

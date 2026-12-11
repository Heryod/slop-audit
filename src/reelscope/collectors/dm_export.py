"""Official Meta Accounts Center Instagram DM JSON export parser."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from reelscope.models import DMIngestSummary, DMShareEvent, ReelRecord
from reelscope.storage.db import Database
from reelscope.utils import (
    canonicalize_reel_url,
    deterministic_dm_event_id,
    extract_reel_urls_from_text,
    fix_ig_encoding_recursive,
    json_dumps_canonical,
    utc_now_iso,
)

logger = logging.getLogger(__name__)


def discover_dm_message_files(export_dir: Path) -> list[Path]:
    """Locate Instagram DM message_*.json files across known Meta export layouts."""
    if not export_dir.exists():
        raise FileNotFoundError(f"Instagram export directory not found: {export_dir}")

    candidate_roots = [
        export_dir / "your_instagram_activity" / "messages" / "inbox",
        export_dir / "messages" / "inbox",
        export_dir / "inbox",
    ]
    for root in candidate_roots:
        if root.exists():
            files = sorted(root.rglob("message_*.json"))
            if files:
                logger.info("Discovered %d DM JSON files under %s", len(files), root)
                return files

    fallback_files = sorted(export_dir.rglob("message_*.json"))
    logger.info(
        "Discovered %d DM JSON files via recursive fallback under %s",
        len(fallback_files),
        export_dir,
    )
    return fallback_files


def _infer_my_display_name(thread_participants: dict[str, set[str]]) -> str | None:
    """Infer the account owner's display name if uniquely present across >= 2 threads."""
    if len(thread_participants) < 2:
        return None
    counts: Counter[str] = Counter()
    for participants in thread_participants.values():
        for name in participants:
            counts[name] += 1
    if not counts:
        return None

    most_common = counts.most_common(2)
    top_name, top_count = most_common[0]
    if top_count < 2:
        return None
    if len(most_common) > 1 and most_common[1][1] == top_count:
        return None
    return top_name


def _normalize_reactions(raw_reactions: Any) -> list[dict[str, str]]:
    if not isinstance(raw_reactions, list):
        return []
    normalized: list[dict[str, str]] = []
    for entry in raw_reactions:
        if not isinstance(entry, dict):
            continue
        actor = str(entry.get("actor") or "")
        reaction = str(entry.get("reaction") or "")
        normalized.append({"actor": actor, "reaction": reaction})
    return normalized


def ingest_dm_export(
    db: Database,
    export_dir: Path,
    my_display_name: str | None = None,
) -> DMIngestSummary:
    """Parse Meta DM JSON exports and idempotently persist Reels and DMShareEvents."""
    summary = DMIngestSummary()
    message_files = discover_dm_message_files(export_dir)
    if not message_files:
        logger.warning("No message_*.json files found under %s", export_dir)
        return summary

    parsed_files: list[tuple[Path, dict[str, Any]]] = []
    thread_participants: dict[str, set[str]] = {}

    for path in message_files:
        summary.files_scanned += 1
        try:
            raw_data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse DM JSON file %s: %s", path, exc)
            summary.warnings += 1
            continue

        if not isinstance(raw_data, dict):
            logger.warning("Unexpected JSON root type in %s (expected dict)", path)
            summary.warnings += 1
            continue

        fixed_data: dict[str, Any] = fix_ig_encoding_recursive(raw_data)
        parsed_files.append((path, fixed_data))

        thread_id = path.parent.name
        participants = fixed_data.get("participants")
        if isinstance(participants, list):
            names = {
                str(p.get("name")).strip()
                for p in participants
                if isinstance(p, dict) and p.get("name")
            }
            thread_participants.setdefault(thread_id, set()).update(names)

    resolved_my_name: str | None = (
        my_display_name.strip() if my_display_name and my_display_name.strip() else None
    )
    if resolved_my_name is None:
        inferred = _infer_my_display_name(thread_participants)
        if inferred is not None:
            resolved_my_name = inferred
            logger.warning(
                "IG_DISPLAY_NAME not provided; inferred account owner display name as '%s' "
                "across %d threads.",
                resolved_my_name,
                len(thread_participants),
            )
        else:
            logger.warning(
                "IG_DISPLAY_NAME not provided and could not be unambiguously inferred; "
                "is_from_me will default to False."
            )

    my_name_lower = resolved_my_name.lower() if resolved_my_name else None
    seen_threads: set[str] = set()
    upserted_reels: set[str] = set()

    for path, data in parsed_files:
        thread_id = path.parent.name
        thread_name = str(data.get("title") or thread_id).strip() or thread_id
        messages = data.get("messages")
        if not isinstance(messages, list):
            logger.warning("Missing or non-list 'messages' field in %s", path)
            summary.warnings += 1
            continue

        seen_threads.add(thread_id)
        now = utc_now_iso()

        with db.transaction():
            for msg in messages:
                if not isinstance(msg, dict):
                    summary.warnings += 1
                    continue
                summary.messages_scanned += 1

                sender = str(msg.get("sender_name") or "unknown").strip() or "unknown"
                raw_ts = msg.get("timestamp_ms")
                try:
                    timestamp_ms = int(raw_ts) if raw_ts is not None else 0
                except (TypeError, ValueError):
                    logger.warning("Invalid timestamp_ms %r in %s", raw_ts, path)
                    summary.warnings += 1
                    timestamp_ms = 0

                reel_links: list[tuple[str, str]] = []
                seen_in_msg: set[str] = set()

                share = msg.get("share")
                author_handle: str | None = None
                caption: str | None = None
                if isinstance(share, dict):
                    share_link = share.get("link")
                    if isinstance(share_link, str):
                        canonical = canonicalize_reel_url(share_link)
                        if canonical and canonical[0] not in seen_in_msg:
                            seen_in_msg.add(canonical[0])
                            reel_links.append(canonical)
                    raw_owner = share.get("original_content_owner")
                    if isinstance(raw_owner, str) and raw_owner.strip():
                        author_handle = raw_owner.strip().lstrip("@")
                    raw_text = share.get("share_text")
                    if isinstance(raw_text, str) and raw_text.strip():
                        caption = raw_text.strip()

                content = msg.get("content")
                if isinstance(content, str):
                    for reel_id, canonical_url in extract_reel_urls_from_text(content):
                        if reel_id not in seen_in_msg:
                            seen_in_msg.add(reel_id)
                            reel_links.append((reel_id, canonical_url))

                if not reel_links:
                    continue

                reactions = _normalize_reactions(msg.get("reactions"))
                reactions_json = json_dumps_canonical(reactions)
                is_from_me = my_name_lower is not None and sender.lower() == my_name_lower

                for reel_id, canonical_url in reel_links:
                    db.upsert_reel(
                        ReelRecord(
                            reel_id=reel_id,
                            url=canonical_url,
                            source="dm",
                            author_handle=author_handle,
                            caption=caption,
                            availability="unknown",
                            captured_at=now,
                            updated_at=now,
                        ),
                        commit=False,
                    )
                    upserted_reels.add(reel_id)

                    event = DMShareEvent(
                        event_id=deterministic_dm_event_id(
                            thread_id, sender, timestamp_ms, reel_id
                        ),
                        reel_id=reel_id,
                        thread_id=thread_id,
                        thread_name=thread_name,
                        sender=sender,
                        timestamp_ms=timestamp_ms,
                        reaction_count=len(reactions),
                        reactions_json=reactions_json,
                        is_from_me=is_from_me,
                    )
                    if db.insert_dm_event(event, commit=False):
                        summary.dm_events_inserted += 1

    summary.threads_processed = len(seen_threads)
    summary.unique_reels_upserted = len(upserted_reels)
    logger.info(
        "DM ingest complete: files=%d threads=%d messages=%d events_inserted=%d unique_reels=%d",
        summary.files_scanned,
        summary.threads_processed,
        summary.messages_scanned,
        summary.dm_events_inserted,
        summary.unique_reels_upserted,
    )
    return summary

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reels (
    reel_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('dm', 'feed', 'both')),
    author_handle TEXT,
    caption TEXT,
    duration_sec REAL,
    ig_ai_label INTEGER CHECK (ig_ai_label IN (0, 1) OR ig_ai_label IS NULL),
    availability TEXT NOT NULL DEFAULT 'unknown'
        CHECK (availability IN ('available', 'deleted', 'private', 'unknown')),
    video_path TEXT,
    frames_dir TEXT,
    audio_path TEXT,
    raw_metadata_json TEXT,
    captured_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dm_events (
    event_id TEXT PRIMARY KEY,
    reel_id TEXT NOT NULL REFERENCES reels(reel_id) ON DELETE CASCADE,
    thread_id TEXT NOT NULL,
    thread_name TEXT NOT NULL,
    sender TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    reaction_count INTEGER NOT NULL DEFAULT 0,
    reactions_json TEXT NOT NULL DEFAULT '[]',
    is_from_me INTEGER NOT NULL DEFAULT 0 CHECK (is_from_me IN (0, 1))
);

CREATE TABLE IF NOT EXISTS ai_assessments (
    assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id TEXT NOT NULL REFERENCES reels(reel_id) ON DELETE CASCADE,
    detector_version TEXT NOT NULL,
    final_label TEXT NOT NULL
        CHECK (final_label IN ('human', 'ai_full_video', 'ai_hybrid', 'ai_slideshow', 'uncertain')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    visual_score REAL CHECK (visual_score IS NULL OR (visual_score >= 0.0 AND visual_score <= 1.0)),
    audio_score REAL CHECK (audio_score IS NULL OR (audio_score >= 0.0 AND audio_score <= 1.0)),
    metadata_flag INTEGER NOT NULL DEFAULT 0 CHECK (metadata_flag IN (0, 1)),
    signals_json TEXT NOT NULL DEFAULT '{}',
    evidence_json TEXT NOT NULL DEFAULT '[]',
    assessed_at TEXT NOT NULL,
    UNIQUE (reel_id, detector_version)
);

CREATE TABLE IF NOT EXISTS feed_sessions (
    session_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    target_limit INTEGER NOT NULL DEFAULT 0,
    captured_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'interrupted', 'failed')),
    raw_dump_path TEXT
);

CREATE TABLE IF NOT EXISTS ground_truth (
    reel_id TEXT PRIMARY KEY REFERENCES reels(reel_id) ON DELETE CASCADE,
    human_label TEXT NOT NULL
        CHECK (human_label IN ('human', 'ai_full_video', 'ai_hybrid', 'ai_slideshow', 'uncertain')),
    notes TEXT NOT NULL DEFAULT '',
    labeled_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reels_source ON reels(source);
CREATE INDEX IF NOT EXISTS idx_reels_availability ON reels(availability);
CREATE INDEX IF NOT EXISTS idx_dm_events_reel_id ON dm_events(reel_id);
CREATE INDEX IF NOT EXISTS idx_dm_events_thread_id ON dm_events(thread_id);
CREATE INDEX IF NOT EXISTS idx_dm_events_timestamp_ms ON dm_events(timestamp_ms);
CREATE INDEX IF NOT EXISTS idx_ai_assessments_version_label
    ON ai_assessments(detector_version, final_label);

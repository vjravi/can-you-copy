CREATE TABLE characters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    color TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    consent INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE sets (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    language TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('record', 'upload')),
    created_at TEXT NOT NULL
);
CREATE TABLE clips (
    id TEXT PRIMARY KEY,
    set_id TEXT NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    transcript TEXT NOT NULL,
    path TEXT NOT NULL,
    path_16k TEXT NOT NULL,
    duration_s REAL NOT NULL,
    sample_rate INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (set_id, position)
);
CREATE TABLE models (
    id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    data TEXT NOT NULL,
    origin TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    set_id TEXT NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    language TEXT NOT NULL,
    language_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    snapshot TEXT NOT NULL,
    system TEXT NOT NULL,
    revealed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    task TEXT NOT NULL,
    position INTEGER NOT NULL,
    status TEXT NOT NULL,
    stage TEXT,
    progress REAL,
    message TEXT,
    model TEXT NOT NULL,
    metrics TEXT,
    result TEXT,
    started_at TEXT,
    finished_at TEXT
);
CREATE TABLE clones (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    path TEXT NOT NULL,
    text TEXT NOT NULL,
    duration_s REAL,
    similarity REAL,
    misheard INTEGER,
    like_me INTEGER,
    natural INTEGER,
    overall INTEGER,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE INDEX idx_jobs_run ON jobs(run_id, position);
CREATE INDEX idx_clones_run ON clones(run_id);

CREATE TABLE IF NOT EXISTS state_items (
    id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL CHECK (length(trim(user_id)) > 0),
    field TEXT NOT NULL CHECK (
        field IN (
            'answer_length',
            'knowledge_level',
            'example_style',
            'language',
            'urgency',
            'current_goal'
        )
    ),
    value TEXT NOT NULL CHECK (length(trim(value)) > 0),
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    source TEXT NOT NULL CHECK (source IN ('explicit', 'inferred', 'feedback')),
    timestamp TIMESTAMPTZ NOT NULL,
    scope TEXT NOT NULL CHECK (scope IN ('long_term', 'temporary')),
    priority INTEGER NOT NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE state_items
    ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS idx_state_items_user_active
    ON state_items (user_id, active);

CREATE INDEX IF NOT EXISTS idx_state_items_user_field_scope
    ON state_items (user_id, field, scope);

CREATE TABLE IF NOT EXISTS state_history (
    id BIGSERIAL PRIMARY KEY,
    state_item_id BIGINT NOT NULL REFERENCES state_items(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL CHECK (length(trim(user_id)) > 0),
    version INTEGER NOT NULL CHECK (version >= 1),
    action TEXT NOT NULL CHECK (action IN ('created', 'updated', 'deactivated')),
    previous_state JSONB,
    new_state JSONB,
    changed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_state_history_item_version UNIQUE (state_item_id, version)
);

CREATE INDEX IF NOT EXISTS idx_state_history_user_changed
    ON state_history (user_id, changed_at DESC);

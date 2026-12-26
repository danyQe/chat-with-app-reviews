-- Safe to run repeatedly: every object is created only if missing.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS sources (
    source_id  smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name       text NOT NULL UNIQUE,
    url        text,
    licence    text
);

CREATE TABLE IF NOT EXISTS products (
    product_id smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name       text NOT NULL UNIQUE
);

-- One row per execution of load.py.
CREATE TABLE IF NOT EXISTS load_runs (
    run_id           integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id        smallint NOT NULL REFERENCES sources,
    file_name        text NOT NULL,
    loaded_at        timestamptz NOT NULL DEFAULT now(),
    rows_read        integer NOT NULL,
    rows_inserted    integer NOT NULL DEFAULT 0,
    rows_existing    integer NOT NULL DEFAULT 0,
    rows_quarantined integer NOT NULL DEFAULT 0
);

-- One row per valid review or survey response, in the shared schema.
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id        text PRIMARY KEY,          -- generated, stable across reloads
    source_id          smallint NOT NULL REFERENCES sources,
    product_id         smallint NOT NULL REFERENCES products,
    run_id             integer  NOT NULL REFERENCES load_runs,
    created_on         date     NOT NULL,
    rating             numeric,
    rating_min         numeric  NOT NULL,
    rating_max         numeric  NOT NULL,
    rating_norm        numeric GENERATED ALWAYS AS
                       ((rating - rating_min) / (rating_max - rating_min)) STORED,
    body               text,                      -- NULL for rating-only feedback
    language           text     NOT NULL,         -- declared by the adapter
    word_count         integer  NOT NULL,
    is_low_detail      boolean  NOT NULL,         -- keep for ratings, skip as evidence
    possibly_truncated boolean  NOT NULL,
    metadata           jsonb    NOT NULL DEFAULT '{}',
    CHECK (rating_max > rating_min),
    CHECK (rating BETWEEN rating_min AND rating_max),
    CHECK (rating IS NOT NULL OR body IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS feedback_product_date_idx ON feedback (product_id, created_on);

-- Rejected rows, kept with the original values and every reason.
CREATE TABLE IF NOT EXISTS quarantine (
    quarantine_id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id        integer  NOT NULL REFERENCES load_runs,
    source_id     smallint NOT NULL REFERENCES sources,
    row_number    integer  NOT NULL,              -- data row in the file, header excluded
    reasons       text[]   NOT NULL,
    raw           jsonb    NOT NULL,
    raw_hash      text     NOT NULL,
    UNIQUE (source_id, raw_hash)
);

-- Filled by classify.py (themes, embeddings) and summarise.py (summaries).
CREATE TABLE IF NOT EXISTS themes (
    theme_id smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name     text NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS feedback_themes (
    feedback_id   text     NOT NULL REFERENCES feedback ON DELETE CASCADE,
    theme_id      smallint NOT NULL REFERENCES themes,
    model_version text     NOT NULL,
    confidence    real     NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    PRIMARY KEY (feedback_id, theme_id, model_version)
);

CREATE TABLE IF NOT EXISTS feedback_embeddings (
    feedback_id text NOT NULL REFERENCES feedback ON DELETE CASCADE,
    model_name  text NOT NULL,
    embedding   vector(384) NOT NULL,             -- must match the embedding model's size
    PRIMARY KEY (feedback_id, model_name)
);

CREATE TABLE IF NOT EXISTS summaries (
    summary_id     integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    product_id     smallint NOT NULL REFERENCES products,
    period_start   date NOT NULL,
    period_end     date NOT NULL,
    prompt_version text NOT NULL,
    model_name     text NOT NULL,
    feedback_count integer NOT NULL,              -- compare with today's count to judge staleness
    body           text NOT NULL,
    cited_ids      text[] NOT NULL,
    input_tokens   integer,
    output_tokens  integer,
    created_at     timestamptz NOT NULL DEFAULT now()
);

-- Added later: each summary covers one theme.
ALTER TABLE summaries ADD COLUMN IF NOT EXISTS theme_id smallint REFERENCES themes;

-- Monthly figures per product. Filter on is_complete_month for trends.
CREATE OR REPLACE VIEW monthly_ratings AS
WITH coverage AS (
    SELECT source_id, min(created_on) AS first_day, max(created_on) AS last_day
    FROM feedback
    GROUP BY source_id
)
SELECT
    p.name                                          AS product,
    s.name                                          AS source,
    date_trunc('month', f.created_on)::date         AS month,
    count(*)                                        AS reviews,
    round(avg(f.rating), 2)                         AS avg_rating,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY f.word_count) AS median_words,
    date_trunc('month', f.created_on)::date >= c.first_day
      AND (date_trunc('month', f.created_on) + interval '1 month - 1 day')::date <= c.last_day
                                                    AS is_complete_month
FROM feedback f
JOIN products p USING (product_id)
JOIN sources  s USING (source_id)
JOIN coverage c USING (source_id)
GROUP BY p.name, s.name, date_trunc('month', f.created_on), c.first_day, c.last_day;

-- fraudshield schema. Business rules live in the database too, not only in application code.

CREATE TABLE transactions (
    txn_id       text PRIMARY KEY,
    card_id      text NOT NULL,
    merchant_id  text NOT NULL,
    mcc          integer NOT NULL,
    amount       numeric(14, 2) NOT NULL CHECK (amount > 0),
    channel      text NOT NULL CHECK (channel IN ('pos', 'online', 'atm')),
    country      char(2) NOT NULL,
    lat          double precision NOT NULL CHECK (lat BETWEEN -90 AND 90),
    lon          double precision NOT NULL CHECK (lon BETWEEN -180 AND 180),
    ts           timestamptz NOT NULL,
    ingested_at  timestamptz NOT NULL DEFAULT now()
);

-- Append-heavy, naturally time-ordered table: a BRIN index is ~1000x smaller than a B-tree and good enough for range scans.
CREATE INDEX transactions_ts_brin ON transactions USING brin (ts) WITH (pages_per_range = 32);
-- "last N transactions of this card" for the analyst's case view.
CREATE INDEX transactions_card_ts ON transactions (card_id, ts DESC);

CREATE TABLE decisions (
    txn_id         text PRIMARY KEY REFERENCES transactions (txn_id) ON DELETE CASCADE,
    decision       text NOT NULL CHECK (decision IN ('approve', 'review', 'decline')),
    score          real NOT NULL CHECK (score BETWEEN 0 AND 1),
    reasons        text[] NOT NULL DEFAULT '{}',
    rule_hits      jsonb NOT NULL DEFAULT '[]',
    features       jsonb NOT NULL,
    contributions  jsonb NOT NULL DEFAULT '{}',
    model_version  text NOT NULL,
    latency_ms     real NOT NULL CHECK (latency_ms >= 0),
    decided_at     timestamptz NOT NULL DEFAULT now(),
    -- a non-approved decision must say why (auditability)
    CONSTRAINT decisions_non_approve_has_reason CHECK (decision = 'approve' OR cardinality(reasons) > 0)
);
CREATE INDEX decisions_decision_time ON decisions (decision, decided_at DESC);

-- Decisions are an audit record: never edited, never deleted by the application role.
CREATE FUNCTION forbid_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% on % is not allowed: the table is append-only', TG_OP, TG_TABLE_NAME USING ERRCODE = 'integrity_constraint_violation';
END $$;
CREATE TRIGGER decisions_append_only BEFORE UPDATE ON decisions FOR EACH ROW EXECUTE FUNCTION forbid_change();

CREATE TABLE cases (
    id               bigserial PRIMARY KEY,
    txn_id           text NOT NULL UNIQUE REFERENCES decisions (txn_id),
    status           text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'confirmed_fraud', 'legit')),
    priority         real NOT NULL,
    claimed_by       text,
    lease_until      timestamptz,
    analyst          text,
    analyst_note     text,
    summary          text,
    summary_source   text,
    version          integer NOT NULL DEFAULT 1,
    created_at       timestamptz NOT NULL DEFAULT now(),
    resolved_at      timestamptz,
    CONSTRAINT cases_resolution_consistent CHECK (
        (status = 'open') = (resolved_at IS NULL AND analyst IS NULL)
    ),
    CONSTRAINT cases_lease_consistent CHECK ((claimed_by IS NULL) = (lease_until IS NULL))
);

-- The work queue: only open cases, highest risk first. The index is tiny because resolved cases are not in it.
CREATE INDEX cases_open_queue ON cases (priority DESC, created_at) WHERE status = 'open';

-- A decision of 'review' opens a case automatically, atomically with the decision insert.
CREATE FUNCTION open_case_for_review() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO cases (txn_id, priority) VALUES (NEW.txn_id, NEW.score) ON CONFLICT (txn_id) DO NOTHING;
    RETURN NEW;
END $$;
CREATE TRIGGER decisions_open_case AFTER INSERT ON decisions
    FOR EACH ROW WHEN (NEW.decision = 'review') EXECUTE FUNCTION open_case_for_review();

-- A resolved case is final: the analyst's verdict is the training label of the future.
CREATE FUNCTION protect_resolved_case() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.status <> 'open' THEN
        RAISE EXCEPTION 'case % is already resolved (%)', OLD.id, OLD.status USING ERRCODE = 'integrity_constraint_violation';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER cases_resolved_is_final BEFORE UPDATE ON cases FOR EACH ROW EXECUTE FUNCTION protect_resolved_case();

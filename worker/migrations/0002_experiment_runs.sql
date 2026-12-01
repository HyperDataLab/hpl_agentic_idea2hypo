-- Stage 2 (docs/stage2-experiments.md): an experiment run tests one hypothesis of a completed stage-1 run.
-- kind: research (stage 1) | experiment (stage 2). parent_run_id is the stage-1 run's platform id.
ALTER TABLE runs ADD COLUMN kind TEXT NOT NULL DEFAULT 'research';
ALTER TABLE runs ADD COLUMN parent_run_id TEXT;
ALTER TABLE runs ADD COLUMN hypothesis_id TEXT;
CREATE INDEX runs_parent ON runs(parent_run_id);

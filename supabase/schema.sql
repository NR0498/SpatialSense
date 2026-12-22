-- SpatialSense Cloud Product Database Schema (PostgreSQL / Supabase / Neon)
-- Follows Postgres & Supabase best practices:
--   * BIGINT GENERATED ALWAYS AS IDENTITY primary keys
--   * TIMESTAMPTZ timestamps with B-tree indexes for recency queries
--   * Row-Level Security (RLS) enabled on all exposed public tables

CREATE TABLE IF NOT EXISTS public.vision_inspections (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  image_name TEXT NOT NULL,
  prompt TEXT NOT NULL,
  robot_type TEXT NOT NULL DEFAULT 'so101',
  depth_mode TEXT NOT NULL DEFAULT 'rgbd_calibrated',
  detected_label TEXT NOT NULL,
  confidence DOUBLE PRECISION NOT NULL,
  raw_z_m DOUBLE PRECISION NOT NULL,
  calibrated_z_m DOUBLE PRECISION NOT NULL,
  est_x_m DOUBLE PRECISION NOT NULL,
  est_y_m DOUBLE PRECISION NOT NULL,
  est_z_m DOUBLE PRECISION NOT NULL,
  span_cm DOUBLE PRECISION NOT NULL,
  reach_prob DOUBLE PRECISION NOT NULL,
  success_prob DOUBLE PRECISION NOT NULL,
  verdict TEXT NOT NULL,
  details_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_vision_inspections_created_at
  ON public.vision_inspections (created_at DESC);

CREATE TABLE IF NOT EXISTS public.sim_trials (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  robot_type TEXT NOT NULL,
  prompt TEXT NOT NULL,
  depth_mode TEXT NOT NULL,
  compound_jaw BOOLEAN NOT NULL DEFAULT true,
  box_gate BOOLEAN NOT NULL DEFAULT true,
  target_err_mm DOUBLE PRECISION,
  reach_prob DOUBLE PRECISION,
  success_prob DOUBLE PRECISION,
  outcome TEXT NOT NULL,
  passed BOOLEAN NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sim_trials_created_at
  ON public.sim_trials (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_sim_trials_robot_type
  ON public.sim_trials (robot_type);

CREATE TABLE IF NOT EXISTS public.robot_sessions (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  robot_type TEXT NOT NULL,
  protocol TEXT NOT NULL,
  endpoint TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL,
  telemetry_hz DOUBLE PRECISION NOT NULL DEFAULT 60.0,
  latency_ms DOUBLE PRECISION NOT NULL DEFAULT 1.2,
  notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_robot_sessions_created_at
  ON public.robot_sessions (created_at DESC);

-- Enable Row-Level Security (RLS) on all public tables
ALTER TABLE public.vision_inspections ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.sim_trials ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.robot_sessions ENABLE ROW LEVEL SECURITY;

-- Public demo policies (read + insert for anonymous/authenticated product visitors; no destructive deletes)
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'vision_inspections' AND policyname = 'allow_public_read_inspections') THEN
    CREATE POLICY allow_public_read_inspections ON public.vision_inspections FOR SELECT TO anon, authenticated USING (true);
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'vision_inspections' AND policyname = 'allow_public_insert_inspections') THEN
    CREATE POLICY allow_public_insert_inspections ON public.vision_inspections FOR INSERT TO anon, authenticated WITH CHECK (true);
  END IF;

  IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'sim_trials' AND policyname = 'allow_public_read_trials') THEN
    CREATE POLICY allow_public_read_trials ON public.sim_trials FOR SELECT TO anon, authenticated USING (true);
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'sim_trials' AND policyname = 'allow_public_insert_trials') THEN
    CREATE POLICY allow_public_insert_trials ON public.sim_trials FOR INSERT TO anon, authenticated WITH CHECK (true);
  END IF;

  IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'robot_sessions' AND policyname = 'allow_public_read_sessions') THEN
    CREATE POLICY allow_public_read_sessions ON public.robot_sessions FOR SELECT TO anon, authenticated USING (true);
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'robot_sessions' AND policyname = 'allow_public_insert_sessions') THEN
    CREATE POLICY allow_public_insert_sessions ON public.robot_sessions FOR INSERT TO anon, authenticated WITH CHECK (true);
  END IF;
END $$;

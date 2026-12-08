-- v14e.100 — Supabase Disk IO budget alert (2026-12-08)
-- kol_scorer.compute_kol_scores() filters token_snapshots on
-- top_kols NOT NULL AND any did_2x_* NOT NULL, ordered by (snapshot_at, id).
-- Only ~3.5% of the 90d window matches → idx_snapshots_at walked every row
-- (page at offset 9000: 20.3 s, 156k buffers) → 57014 timeout on EVERY attempt
-- since 2026-07-05 → no cache → retried every cycle (1.66M calls, 5.3B blocks).
-- With this partial index: 1.5 s cold, 9.7k buffers, no sort. Applied live.
-- Predicate must stay IDENTICAL to the PostgREST filter in kol_scorer.py.
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_snapshots_kol_labeled
  ON public.token_snapshots (snapshot_at, id)
  WHERE top_kols IS NOT NULL
    AND (did_2x_12h IS NOT NULL OR did_2x_24h IS NOT NULL OR did_2x_48h IS NOT NULL
         OR did_2x_72h IS NOT NULL OR did_2x_7d IS NOT NULL);

export const API = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

export type Hit = { rule_id: string; description: string; severity: 'soft' | 'hard' };
export type Case = {
  id: number; txn_id: string; status: 'open' | 'confirmed_fraud' | 'legit'; priority: number; decision: string; score: number;
  reasons: string[]; rule_hits: Hit[]; features: Record<string, number>; contributions: Record<string, number>; model_version: string;
  transaction: { card_id: string; merchant_id: string; mcc: number; amount: number; channel: string; country: string; ts: string };
  summary: string | null; summary_source: string | null; analyst: string | null; analyst_note: string | null; version: number;
  created_at: string; resolved_at: string | null;
  card_history: { txn_id: string; merchant_id: string; amount: number; channel: string; country: string; ts: string }[];
};
export type DecisionRow = {
  txn_id: string; decision: 'approve' | 'review' | 'decline'; score: number; reasons: string[]; latency_ms: number; card_id: string;
  merchant_id: string; amount: number; channel: string; country: string; decided_at: string;
};
export type Stats = {
  decisions: Record<string, number>;
  latency_ms: { p50: number | null; p95: number | null; p99: number | null; max: number | null };
  latency_sample: number; latency_budget_ms: number;
  cases: { open: number; confirmed_fraud: number; legit: number };
  review_precision: number | null;
  stream: { queued: number; pending: number; dead_letters: number };
  model_version: string;
};
export type PolicyReport = {
  transactions: number; fraud: number; recall_flagged: number; recall_declined: number; precision_declined: number;
  false_decline_rate: number; review_rate: number; flagged_rate: number; recall_by_scenario: Record<string, number>;
};
export type ModelCard = {
  version: string; model: string; thresholds: { review: number; decline: number };
  test_metrics: { roc_auc: number; pr_auc: number; base_rate: number; policies: Record<'rules_only' | 'model_only' | 'hybrid', PolicyReport> };
  training_data: { rows: Record<string, number>; split: string };
  feature_importance_gain: Record<string, number>; limitations: string[];
};

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, { ...init, headers: { 'content-type': 'application/json', ...(init?.headers ?? {}) }, cache: 'no-store' });
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { detail?: string };
    throw new Error(body.detail ?? `${res.status} ${res.statusText}`);
  }
  return (await res.json()) as T;
}

export const api = {
  stats: () => call<Stats>('/v1/stats'),
  model: () => call<ModelCard>('/v1/model'),
  cases: (status = 'open') => call<Case[]>(`/v1/cases?status=${status}&limit=100`),
  caseById: (id: number) => call<Case>(`/v1/cases/${id}`),
  claim: (analyst: string) => call<Case>('/v1/cases/claim', { method: 'POST', body: JSON.stringify({ analyst }) }),
  resolve: (id: number, analyst: string, verdict: string, note: string, version: number) =>
    call<Case>(`/v1/cases/${id}/resolve`, { method: 'POST', body: JSON.stringify({ analyst, verdict, note: note || null, version }) }),
  decisions: (decision?: string) => call<DecisionRow[]>(`/v1/decisions?limit=60${decision ? `&decision=${decision}` : ''}`),
  simulate: (count: number, fraud_share: number) => call<{ enqueued: number; injected_fraud: number }>('/v1/simulate', { method: 'POST', body: JSON.stringify({ count, fraud_share }) }),
};

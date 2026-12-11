'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import { api, type Case, type DecisionRow, type ModelCard, type PolicyReport, type Stats } from '../lib/api';

const ANALYST = 'analyst-1';
const REFRESH_MS = 2500;
const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;
const money = (x: number) => x.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const ms = (x: number | null | undefined) => (x == null ? '–' : `${x.toFixed(x < 10 ? 2 : 1)} ms`);
const maskCard = (id: string) => `····${id.slice(-4)}`;

function StatCards({ s }: { s: Stats | null }) {
  if (!s) return <div className="stats" />;
  const p99 = s.latency_ms.p99 ?? 0;
  return (
    <div className="stats">
      <div className="stat"><div className="l">Approved</div><div className="v approve">{s.decisions.approve ?? 0}</div></div>
      <div className="stat"><div className="l">Sent to review</div><div className="v review">{s.decisions.review ?? 0}</div></div>
      <div className="stat"><div className="l">Declined</div><div className="v decline">{s.decisions.decline ?? 0}</div></div>
      <div className="stat">
        <div className="l">Decision latency p99 (budget {s.latency_budget_ms} ms)</div>
        <div className="v">{ms(s.latency_ms.p99)}</div>
        <div className="l">p50 {ms(s.latency_ms.p50)} · p95 {ms(s.latency_ms.p95)} · last {s.latency_sample} decisions</div>
        <div className="budget"><i style={{ width: `${Math.min(100, (p99 / s.latency_budget_ms) * 100)}%` }} /></div>
      </div>
      <div className="stat">
        <div className="l">Redis stream</div>
        <div className="v">{s.stream.queued}<span className="muted" style={{ fontSize: 14 }}> events</span></div>
        <div className="l">{s.stream.pending} pending · {s.stream.dead_letters} dead-lettered · {s.cases.open} open cases</div>
        <div className="l">review precision {s.review_precision == null ? '–' : pct(s.review_precision, 0)}</div>
      </div>
    </div>
  );
}

function Contributions({ c }: { c: Record<string, number> }) {
  const rows = Object.entries(c).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 8);
  const max = Math.max(1, ...rows.map(([, v]) => Math.abs(v)));
  return (
    <div>
      {rows.map(([name, v]) => (
        <div className="contrib" key={name}>
          <span className="muted">{name}</span>
          <span className="track">
            <span className="mid" />
            <i className={v >= 0 ? 'pos' : 'neg'} style={v >= 0 ? { left: '50%', width: `${(v / max) * 50}%` } : { right: '50%', width: `${(-v / max) * 50}%` }} />
          </span>
          <span className="num">{v > 0 ? '+' : ''}{v.toFixed(2)}</span>
        </div>
      ))}
    </div>
  );
}

function CaseDetail({ c, onResolved, onError }: { c: Case; onResolved: () => void; onError: (m: string) => void }) {
  const [note, setNote] = useState('');
  const t = c.transaction;
  const f = c.features;
  const act = async (verdict: 'confirmed_fraud' | 'legit') => {
    try { await api.resolve(c.id, ANALYST, verdict, note, c.version); setNote(''); onResolved(); } catch (e) { onError((e as Error).message); }
  };
  return (
    <div className="card" data-testid="case-detail">
      <h3>
        <span className="mono">{c.txn_id}</span> · {money(t.amount)} TRY · {t.channel} · {t.country}
        <span className={`score ${c.decision}`} style={{ float: 'right' }}>score {c.score.toFixed(3)}</span>
      </h3>
      <div className="muted" style={{ marginBottom: 10 }}>card {maskCard(t.card_id)} · merchant {t.merchant_id} · MCC {t.mcc} · {new Date(t.ts).toLocaleString()}</div>
      <div className="summary">
        <div className="muted" style={{ fontSize: 11, marginBottom: 4 }}>CASE SUMMARY <span className="pill src">{c.summary_source ?? '…'}</span></div>
        {c.summary ?? 'Generating…'}
      </div>
      <div className="cols">
        <div>
          <h2>Why it was flagged</h2>
          {c.rule_hits.map((h) => <div key={h.rule_id}><span className={`pill ${h.severity}`}>{h.severity}</span><b className="mono">{h.rule_id}</b> <span className="muted">{h.description}</span></div>)}
          {c.rule_hits.length === 0 && <div className="muted">No rule fired; the model score alone crossed the review line.</div>}
          <h2 style={{ marginTop: 14 }}>Model drivers (TreeSHAP, log-odds)</h2>
          <Contributions c={c.contributions} />
        </div>
        <div>
          <h2>Card activity at decision time</h2>
          <table><tbody>
            <tr><td>transactions last hour / 24 h</td><td className="num">{f.txn_count_1h} / {f.txn_count_24h}</td></tr>
            <tr><td>tiny online charges last hour</td><td className="num">{f.small_txn_count_1h}</td></tr>
            <tr><td>distinct merchants last hour</td><td className="num">{f.distinct_merchants_1h}</td></tr>
            <tr><td>amount vs. card average</td><td className="num">{f.amount_vs_avg_ratio?.toFixed(1)}×</td></tr>
            <tr><td>distance from previous txn</td><td className="num">{Math.round(f.distance_from_last_km ?? 0)} km ({Math.round(f.implied_speed_kmh ?? 0)} km/h)</td></tr>
            <tr><td>new merchant · night · foreign</td><td className="num">{f.is_new_merchant ? 'yes' : 'no'} · {f.is_night ? 'yes' : 'no'} · {f.is_foreign ? 'yes' : 'no'}</td></tr>
          </tbody></table>
          <h2 style={{ marginTop: 14 }}>Previous transactions on this card</h2>
          <table><tbody>
            {c.card_history.map((h) => <tr key={h.txn_id}><td>{new Date(h.ts).toLocaleString()}</td><td>{h.merchant_id}</td><td className="num">{money(h.amount)}</td><td>{h.channel}·{h.country}</td></tr>)}
            {c.card_history.length === 0 && <tr><td className="muted">no earlier transactions</td></tr>}
          </tbody></table>
        </div>
      </div>
      {c.status === 'open' ? (
        <div style={{ marginTop: 14 }}>
          <textarea placeholder="Analyst note (optional)" value={note} onChange={(e) => setNote(e.target.value)} aria-label="analyst note" />
          <div className="verdict">
            <button className="act danger" onClick={() => act('confirmed_fraud')}>Confirm fraud</button>
            <button className="act" onClick={() => act('legit')}>Mark legitimate</button>
            <span className="muted">resolving as {ANALYST} · case version {c.version}</span>
          </div>
        </div>
      ) : (
        <div className="banner" style={{ borderColor: 'var(--ok)', background: '#12261a', marginTop: 14 }}>Resolved as <b>{c.status}</b> by {c.analyst}{c.analyst_note ? ` — “${c.analyst_note}”` : ''}</div>
      )}
    </div>
  );
}

function Queue({ onError }: { onError: (m: string) => void }) {
  const [cases, setCases] = useState<Case[]>([]);
  const [sel, setSel] = useState<Case | null>(null);
  const load = useCallback(async () => { try { setCases(await api.cases('open')); } catch (e) { onError((e as Error).message); } }, [onError]);
  useEffect(() => { void load(); const t = setInterval(load, REFRESH_MS); return () => clearInterval(t); }, [load]);
  const open = async (id: number) => { try { setSel(await api.caseById(id)); } catch (e) { onError((e as Error).message); } };
  const claim = async () => { try { const c = await api.claim(ANALYST); setSel(c); void load(); } catch (e) { onError((e as Error).message); } };
  return (
    <div className="layout">
      <div>
        <div className="controls" style={{ marginBottom: 10 }}>
          <button className="act" onClick={claim}>Claim next case</button>
          <span className="muted">{cases.length} open · riskiest first</span>
        </div>
        <ul className="queue" data-testid="queue">
          {cases.map((c) => (
            <li key={c.id} className={sel?.id === c.id ? 'sel' : ''} onClick={() => open(c.id)}>
              <span className="amt">{money(c.transaction.amount)} TRY <span className="muted">· {c.transaction.channel} · {c.transaction.country}</span></span>
              <span className={`score ${c.decision}`}>{c.score.toFixed(2)}</span>
              <span className="muted mono">{maskCard(c.transaction.card_id)} · {c.reasons.join(', ') || '—'}</span>
              <span />
            </li>
          ))}
          {cases.length === 0 && <li className="empty">Queue is empty. Simulate traffic to fill it.</li>}
        </ul>
      </div>
      <div>{sel ? <CaseDetail key={sel.id + ':' + sel.status} c={sel} onResolved={() => { void open(sel.id); void load(); }} onError={onError} /> : <div className="card empty">Pick a case, or claim the next one.</div>}</div>
    </div>
  );
}

function Feed() {
  const [rows, setRows] = useState<DecisionRow[]>([]);
  const [filter, setFilter] = useState('');
  useEffect(() => {
    const load = async () => { try { setRows(await api.decisions(filter || undefined)); } catch { /* shown by the banner elsewhere */ } };
    void load();
    const t = setInterval(load, REFRESH_MS);
    return () => clearInterval(t);
  }, [filter]);
  return (
    <div className="card">
      <div className="controls" style={{ marginBottom: 10 }}>
        <h2 style={{ margin: 0 }}>Live decisions</h2>
        <select value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="decision filter">
          <option value="">all</option><option value="decline">decline</option><option value="review">review</option><option value="approve">approve</option>
        </select>
      </div>
      <table>
        <thead><tr><th>decision</th><th>transaction</th><th>card</th><th>merchant</th><th className="num">amount</th><th>channel</th><th className="num">score</th><th className="num">latency</th><th>reasons</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.txn_id}>
              <td className={r.decision}><b>{r.decision}</b></td><td className="mono">{r.txn_id}</td><td className="mono">{maskCard(r.card_id)}</td><td>{r.merchant_id}</td>
              <td className="num">{money(r.amount)}</td><td>{r.channel}·{r.country}</td><td className="num">{r.score.toFixed(3)}</td><td className="num">{ms(r.latency_ms)}</td>
              <td className="mono muted">{r.reasons.join(' ')}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length === 0 && <div className="empty">No decisions yet.</div>}
    </div>
  );
}

function PolicyTable({ card }: { card: ModelCard }) {
  const rows: [string, PolicyReport][] = [['rules only', card.test_metrics.policies.rules_only], ['model only', card.test_metrics.policies.model_only], ['hybrid (shipped)', card.test_metrics.policies.hybrid]];
  return (
    <table>
      <thead><tr><th>policy (held-out last 20% of time)</th><th className="num">fraud caught (flagged)</th><th className="num">auto-declined</th><th className="num">decline precision</th><th className="num">false declines</th><th className="num">review rate</th></tr></thead>
      <tbody>{rows.map(([n, p]) => <tr key={n}><td><b>{n}</b></td><td className="num">{pct(p.recall_flagged)}</td><td className="num">{pct(p.recall_declined)}</td><td className="num">{pct(p.precision_declined)}</td><td className="num">{pct(p.false_decline_rate, 2)}</td><td className="num">{pct(p.review_rate, 2)}</td></tr>)}</tbody>
    </table>
  );
}

function Model() {
  const [card, setCard] = useState<ModelCard | null>(null);
  useEffect(() => { api.model().then(setCard).catch(() => setCard(null)); }, []);
  const imp = useMemo(() => Object.entries(card?.feature_importance_gain ?? {}).sort((a, b) => b[1] - a[1]).slice(0, 10), [card]);
  if (!card?.test_metrics) return <div className="card empty">Model card not available.</div>;
  const h = card.test_metrics.policies.hybrid;
  return (
    <div className="cols">
      <div>
        <div className="card">
          <h2>Model {card.version}</h2>
          <p style={{ marginTop: 0 }}>{card.model}. ROC-AUC <b>{card.test_metrics.roc_auc.toFixed(4)}</b> · PR-AUC <b>{card.test_metrics.pr_auc.toFixed(3)}</b> (base rate {pct(card.test_metrics.base_rate)}). Thresholds: review ≥ {card.thresholds.review.toFixed(3)}, decline ≥ {card.thresholds.decline.toFixed(3)}.</p>
          <PolicyTable card={card} />
        </div>
        <div className="card">
          <h2>Recall by fraud scenario (hybrid)</h2>
          <div className="bars">{Object.entries(h.recall_by_scenario).map(([k, v]) => <div className="row" key={k}><span className="muted">{k}</span><span className="t"><i style={{ width: pct(v, 0) }} /></span><span className="num">{pct(v, 0)}</span></div>)}</div>
        </div>
      </div>
      <div>
        <div className="card">
          <h2>Feature importance (gain)</h2>
          <div className="bars">{imp.map(([k, v]) => <div className="row" key={k}><span className="muted">{k}</span><span className="t"><i style={{ width: `${v * 100 * 2.2}%` }} /></span><span className="num">{pct(v, 1)}</span></div>)}</div>
        </div>
        <div className="card">
          <h2>Limitations (from the model card)</h2>
          <ul style={{ margin: 0, paddingLeft: 18 }}>{card.limitations.map((l) => <li key={l}>{l}</li>)}</ul>
        </div>
      </div>
    </div>
  );
}

export default function Page() {
  const [tab, setTab] = useState<'queue' | 'feed' | 'model'>('queue');
  const [stats, setStats] = useState<Stats | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [count, setCount] = useState(300);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const load = async () => { try { setStats(await api.stats()); setErr(null); } catch (e) { setErr((e as Error).message); } };
    void load();
    const t = setInterval(load, REFRESH_MS);
    return () => clearInterval(t);
  }, []);
  const simulate = async () => {
    setBusy(true);
    try { await api.simulate(count, 0.3); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  return (
    <main>
      <header>
        <h1>fraudshield</h1>
        <span className="muted">real-time card fraud scoring · analyst console</span>
        <span className="spacer controls">
          <select value={count} onChange={(e) => setCount(Number(e.target.value))} aria-label="simulation size">
            {[100, 300, 1000, 3000].map((n) => <option key={n} value={n}>{n} transactions</option>)}
          </select>
          <button className="act" onClick={simulate} disabled={busy}>{busy ? 'Publishing…' : 'Simulate traffic'}</button>
        </span>
      </header>
      {err && <div className="banner">{err}</div>}
      <StatCards s={stats} />
      <div className="tabs">
        {([['queue', `Review queue${stats ? ` (${stats.cases.open})` : ''}`], ['feed', 'Live decisions'], ['model', 'Model card']] as const).map(([k, label]) => (
          <button key={k} className={`tab ${tab === k ? 'on' : ''}`} onClick={() => setTab(k)}>{label}</button>
        ))}
      </div>
      {tab === 'queue' && <Queue onError={setErr} />}
      {tab === 'feed' && <Feed />}
      {tab === 'model' && <Model />}
    </main>
  );
}

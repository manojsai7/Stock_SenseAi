import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts';
import {
  AlertCircle,
  Award,
  CheckCircle2,
  Cpu,
  Lock,
  RefreshCw,
  Search,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
  XCircle,
} from 'lucide-react';
import HelpTooltip from './common/HelpTooltip';
import { triggerHaptic } from '../lib/haptics';
import CountUp from './reactbits/CountUp';
import PillSegmentedControl from './reactbits/PillSegmentedControl';
import ShinyBadge from './reactbits/ShinyBadge';
import SpotlightCard from './reactbits/SpotlightCard';
import './VerificationLedgerPanel.css';

const WINDOW_OPTIONS = [
  { label: '15D', value: 15 },
  { label: '30D', value: 30 },
  { label: '45D', value: 45 },
  { label: 'All Post-Cutoff', value: 180 },
];

function formatInr(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
  return `₹${Number(value).toLocaleString('en-IN', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function ReliabilityGauge({ scoreObj }) {
  const score = Number(scoreObj?.overall_score ?? 0);
  const clamped = Math.max(0, Math.min(100, Number.isFinite(score) ? score : 0));
  const radius = 50;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (clamped / 100) * circumference;
  const strokeColor = scoreObj?.color || '#117A56';

  return (
    <div className="reliability-gauge-wrap">
      <svg
        width="132"
        height="132"
        viewBox="0 0 132 132"
        className="reliability-ring-svg"
        role="img"
        aria-label={`Model reliability score ${clamped.toFixed(0)} out of 100`}
      >
        <circle
          cx="66"
          cy="66"
          r={radius}
          fill="none"
          stroke="#E4EAE6"
          strokeWidth="10"
        />
        <circle
          cx="66"
          cy="66"
          r={radius}
          fill="none"
          stroke={strokeColor}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          transform="rotate(-90 66 66)"
          className="reliability-ring-progress"
        />
        <text x="66" y="61" textAnchor="middle" className="gauge-score-text" fill="#151C18">
          {scoreObj?.overall_score != null ? Math.round(clamped) : '—'}
        </text>
        <text x="66" y="79" textAnchor="middle" className="gauge-sub-text" fill="#59645D">
          / 100 TRUST
        </text>
        <text x="66" y="96" textAnchor="middle" className="gauge-grade-text" fill={strokeColor}>
          GRADE {scoreObj?.grade || 'N/A'}
        </text>
      </svg>
    </div>
  );
}

function VerificationChartTooltip({ active, payload, label, currency = '₹', modelFocus = 'v3' }) {
  if (!active || !payload || !payload.length) return null;
  const row = payload[0]?.payload;
  if (!row) return null;
  const isV3 = modelFocus === 'v3' && row.v3_predicted != null;
  const hit = isV3 ? row.v3_direction_correct : row.direction_correct;
  const pred = isV3 ? row.v3_predicted : row.predicted;
  const err = isV3 ? row.v3_abs_error : row.abs_error;

  return (
    <div className="verify-tooltip">
      <div className="verify-tooltip-head">
        <span>Session {label}</span>
        <span className={`verify-dir-badge ${hit ? 'is-hit' : 'is-miss'}`}>
          {hit ? 'Direction Hit ✓' : 'Direction Miss'}
        </span>
      </div>
      <div className="verify-tooltip-rows">
        <div>
          <span>Actual Close</span>
          <strong style={{ color: '#117A56' }}>{currency}{Number(row.actual).toFixed(2)}</strong>
        </div>
        {row.v3_predicted != null && (
          <div>
            <span>V3 Attentive Ensemble</span>
            <strong style={{ color: '#0284C7' }}>{currency}{Number(row.v3_predicted).toFixed(2)}</strong>
          </div>
        )}
        <div>
          <span>V1 CNN-LSTM Prod</span>
          <strong style={{ color: '#7C3AED' }}>{currency}{Number(row.predicted).toFixed(2)}</strong>
        </div>
        {row.naive !== undefined && (
          <div>
            <span>Naive Persistence</span>
            <strong>{currency}{Number(row.naive).toFixed(2)}</strong>
          </div>
        )}
        <div className="verify-tooltip-divider">
          <span>Active Error ({isV3 ? 'V3' : 'V1'})</span>
          <strong>
            {currency}{Number(err ?? 0).toFixed(2)} ({pred && row.actual ? ((Math.abs(pred - row.actual) / row.actual) * 100).toFixed(2) : '0.00'}%)
          </strong>
        </div>
      </div>
    </div>
  );
}

export default function VerificationLedgerPanel({
  symbol,
  verification,
  loading = false,
  error = null,
  limit = 45,
  onLimitChange,
  onRetry,
}) {
  const [modelFocus, setModelFocus] = useState('v3'); // 'v3' | 'v1'
  const [chartView, setChartView] = useState('trajectory'); // 'trajectory' | 'error'
  const [showNaiveLine, setShowNaiveLine] = useState(true);
  const [rowFilter, setRowFilter] = useState('ALL'); // 'ALL' | 'HITS' | 'BEATS_NAIVE' | 'MISSED'
  const [searchDate, setSearchDate] = useState('');

  const hasV3 = Boolean(verification?.v3_available && verification?.v3_model_metrics);
  const effectiveFocus = hasV3 && modelFocus === 'v3' ? 'v3' : 'v1';

  const records = verification?.records || [];
  const chartSeries = verification?.chart_series || [];
  const metrics = (effectiveFocus === 'v3' ? verification?.v3_model_metrics : verification?.model_metrics) || {};
  const naive = verification?.naive_metrics || {};
  const reliability = (effectiveFocus === 'v3' ? verification?.v3_reliability_score : verification?.reliability_score) || null;
  const comparisonList = verification?.models_comparison || [];

  const isHitRow = (r) => (effectiveFocus === 'v3' && r.v3_direction_correct != null ? r.v3_direction_correct : r.direction_correct);
  const isBeatsNaiveRow = (r) => (effectiveFocus === 'v3' && r.v3_beats_naive != null ? r.v3_beats_naive : r.beats_naive);

  const filteredRecords = useMemo(() => {
    let items = records;
    if (rowFilter === 'HITS') {
      items = items.filter(isHitRow);
    } else if (rowFilter === 'BEATS_NAIVE') {
      items = items.filter(isBeatsNaiveRow);
    } else if (rowFilter === 'MISSED') {
      items = items.filter((r) => !isHitRow(r));
    }
    if (searchDate.trim()) {
      const q = searchDate.trim().toLowerCase();
      items = items.filter(
        (r) =>
          (r.target_date || '').toLowerCase().includes(q) ||
          (r.input_cutoff_date || '').toLowerCase().includes(q)
      );
    }
    return items;
  }, [records, rowFilter, searchDate, effectiveFocus]);

  if (loading && !verification) {
    return (
      <section className="fintech-card verification-card" id="verification-ledger" aria-busy="true">
        <div className="verification-header">
          <div>
            <span className="section-index">OUT-OF-TIME VERIFICATION & CREDIBILITY</span>
            <h2>Previous Predictions & Model Reliability</h2>
          </div>
        </div>
        <div className="verification-skeleton-grid">
          <div className="skeleton-shimmer verify-skel-box" />
          <div className="skeleton-shimmer verify-skel-box" />
        </div>
      </section>
    );
  }

  if (error && !verification) {
    return (
      <section className="fintech-card verification-card" id="verification-ledger" role="alert">
        <div className="verification-error-box">
          <AlertCircle size={20} color="var(--accent-red)" />
          <div>
            <strong>Verification Ledger Unavailable for {symbol}</strong>
            <p>{error}</p>
          </div>
          {onRetry && (
            <button
              type="button"
              className="btn-secondary"
              onClick={() => {
                triggerHaptic('selection');
                onRetry();
              }}
            >
              <RefreshCw size={14} /> Retry
            </button>
          )}
        </div>
      </section>
    );
  }

  if (verification && verification.supported === false) {
    return (
      <section className="fintech-card verification-card" id="verification-ledger">
        <div className="verification-unsupported">
          <Lock size={22} color="var(--accent-amber)" />
          <div>
            <strong>Out-of-Time Verification Unavailable for {symbol}</strong>
            <p>{verification.message}</p>
          </div>
        </div>
      </section>
    );
  }

  if (!verification) return null;

  const naiveEdgeInr = round2((naive.mae || 0) - (metrics.mae || 0));
  const beatsNaiveOverall = (metrics.mae || 0) < (naive.mae || 0);

  return (
    <section
      className="fintech-card verification-card"
      id="verification-ledger"
      aria-labelledby="verification-heading"
    >
      {/* Header & Window Controls */}
      <div className="verification-header">
        <div>
          <div className="verify-eyebrow-row">
            <span className="section-index">OUT-OF-TIME TRACK RECORD · {symbol.replace('.NS', '')}</span>
            <ShinyBadge tone="emerald" icon={ShieldCheck}>
              Unseen Sessions After {verification.training_cutoff}
            </ShinyBadge>
          </div>
          <h2 id="verification-heading">Verified Prediction History & Trust Score</h2>
          <p className="verification-sub">
            Every prediction below ran on strictly causal 30-day windows with frozen weights, then scored against realized NSE closes ({verification.sample_count} sessions: {verification.date_range?.start} → {verification.date_range?.end}).
          </p>
        </div>

        <div className="verification-controls">
          {hasV3 && (
            <PillSegmentedControl
              compact
              layoutGroup="verify-model-focus"
              ariaLabel="Select Model to Inspect"
              activeId={effectiveFocus}
              onChange={(id) => setModelFocus(id)}
              items={[
                { id: 'v3', label: 'V3 Ensemble', icon: Cpu },
                { id: 'v1', label: 'V1 CNN-LSTM', icon: ShieldCheck },
              ]}
            />
          )}

          <div className="verify-window-pills" role="group" aria-label="Verification session window">
            {WINDOW_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                className={`verify-pill-btn ${limit === opt.value ? 'is-active' : ''}`}
                onClick={() => {
                  triggerHaptic('selection');
                  onLimitChange?.(opt.value);
                }}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {onRetry && (
            <button
              type="button"
              className="btn-secondary"
              onClick={() => {
                triggerHaptic('selection');
                onRetry();
              }}
              disabled={loading}
              aria-label="Refresh verification ledger"
            >
              <RefreshCw size={13} className={loading ? 'verify-spinning' : ''} />
              <span>Refresh</span>
            </button>
          )}
        </div>
      </div>

      {/* Reliability Score & Clean 2x2 Bento KPIs */}
      {reliability && (
        <div className="reliability-hero-grid">
          <SpotlightCard className="reliability-card">
            <div className="reliability-card-top">
              <div className="reliability-title-wrap">
                <Award size={16} color={reliability.color} />
                <h3>{effectiveFocus === 'v3' ? 'V3 Ensemble' : 'V1 Production'} Trust Score</h3>
                <HelpTooltip
                  title="How Trust Score is Calculated"
                  text="Objective 0–100 score computed strictly on post-cutoff unseen market closes: Price MAE vs Naive (30), Directional Win Rate (25), MCC & Recall Balance (20), ≤2% Error Stability (15), and Audit Depth (10)."
                />
              </div>
              <span
                className="reliability-tier-pill"
                style={{
                  color: reliability.color,
                  borderColor: `${reliability.color}40`,
                  backgroundColor: `${reliability.color}12`,
                }}
              >
                {String(reliability.tier || '').replaceAll('_', ' ')}
              </span>
            </div>

            <div className="reliability-body">
              <ReliabilityGauge scoreObj={reliability} />
              <div className="reliability-pillars">
                {(reliability.pillars || []).map((p) => {
                  const pct = Math.min(100, Math.round((p.score / p.max_score) * 100));
                  return (
                    <div className="pillar-row" key={p.key}>
                      <div className="pillar-meta">
                        <span className="pillar-label">{p.label}</span>
                        <span className="pillar-score tabular-num">
                          <strong>{p.score}</strong>/{p.max_score}
                        </span>
                      </div>
                      <div className="pillar-track">
                        <div
                          className="pillar-fill"
                          style={{ width: `${pct}%`, backgroundColor: reliability.color }}
                        />
                      </div>
                      <small className="pillar-detail">{p.detail}</small>
                    </div>
                  );
                })}
              </div>
            </div>

            <p className="reliability-summary">{reliability.summary}</p>
          </SpotlightCard>

          <div className="verify-kpi-grid">
            <SpotlightCard className="verify-kpi-tile">
              <div className="kpi-head">
                <span>Average Price Error (MAE)</span>
                <HelpTooltip term="mae" />
              </div>
              <strong className="tabular-num">
                <CountUp value={metrics.mae} prefix="₹" decimals={2} />
              </strong>
              <div className="kpi-meta-row">
                <span>Naive baseline: {formatInr(naive.mae)}</span>
                <span className={`edge-chip ${beatsNaiveOverall ? 'is-beat' : 'is-trail'}`}>
                  {beatsNaiveOverall
                    ? `Beats Naive by ₹${Math.abs(naiveEdgeInr).toFixed(2)}`
                    : `Within ₹${Math.abs(naiveEdgeInr).toFixed(2)} of Naive`}
                </span>
              </div>
            </SpotlightCard>

            <SpotlightCard className="verify-kpi-tile">
              <div className="kpi-head">
                <span>Directional Win Rate</span>
                <HelpTooltip term="win_rate" />
              </div>
              <strong
                className="tabular-num"
                style={{
                  color:
                    (metrics.directional_accuracy_pct || 0) >= 50
                      ? 'var(--primary-green)'
                      : 'var(--accent-amber)',
                }}
              >
                <CountUp value={metrics.directional_accuracy_pct} suffix="%" decimals={1} />
              </strong>
              <div className="kpi-meta-row">
                <span>
                  {metrics.correct_directions} / {metrics.sample_count} sessions correct
                </span>
                <span>
                  Up Recall {metrics.up_recall_pct ?? '—'}% · Down {metrics.down_recall_pct ?? '—'}%
                </span>
              </div>
            </SpotlightCard>

            <SpotlightCard className="verify-kpi-tile">
              <div className="kpi-head">
                <span>Within ±2% Band</span>
                <HelpTooltip
                  title="±2% Accuracy Band"
                  text="Share of unseen sessions where the predicted closing price landed within ±2% of the actual market close."
                />
              </div>
              <strong className="tabular-num">
                <CountUp value={metrics.within_2pct_rate} suffix="%" decimals={1} />
              </strong>
              <div className="kpi-meta-row">
                <span>Mean MAPE: {metrics.mape}%</span>
                <span>Tight ±1% hits: {metrics.within_1pct_rate}%</span>
              </div>
            </SpotlightCard>

            <SpotlightCard className="verify-kpi-tile">
              <div className="kpi-head">
                <span>RMSE & Tail Spread</span>
                <HelpTooltip term="rmse" />
              </div>
              <strong className="tabular-num">
                <CountUp value={metrics.rmse} prefix="₹" decimals={2} />
              </strong>
              <div className="kpi-meta-row">
                <span>
                  Mean bias: {metrics.mean_bias >= 0 ? '+' : ''}
                  ₹{Number(metrics.mean_bias || 0).toFixed(2)}
                </span>
                <span>Worst single miss: {formatInr(metrics.max_error)}</span>
              </div>
            </SpotlightCard>
          </div>
        </div>
      )}

      {/* Multi-Model Head-to-Head Leaderboard (ALL 5 NSE STOCKS) */}
      {comparisonList.length > 0 && (
        <div className="verify-leaderboard-box">
          <div className="leaderboard-head">
            <div>
              <h3>Head-to-Head Model Benchmark ({symbol.replace('.NS', '')})</h3>
              <p>Identical {verification.sample_count}-day unseen post-cutoff window comparing V3 Ensemble, Production V1, and Naive Persistence.</p>
            </div>
          </div>
          <div className="leaderboard-cards-grid">
            {comparisonList.map((m) => {
              const mm = m.metrics || {};
              const rel = m.reliability_score;
              return (
                <div
                  key={m.id}
                  className={`leaderboard-card ${
                    (effectiveFocus === 'v3' && m.id === 'v3_ensemble') ||
                    (effectiveFocus === 'v1' && m.id === 'v1_stationary')
                      ? 'is-selected'
                      : ''
                  }`}
                >
                  <div className="lb-card-top">
                    <span className="lb-badge" style={{ color: m.color, borderColor: `${m.color}40`, backgroundColor: `${m.color}12` }}>
                      {m.badge}
                    </span>
                    {rel?.grade && (
                      <strong className="lb-score-pill" style={{ color: rel.color }}>
                        {Math.round(rel.overall_score)}/100 ({rel.grade})
                      </strong>
                    )}
                  </div>
                  <h4 className="lb-name">{m.name}</h4>
                  <small className="lb-arch">{m.architecture} · {m.features_count} features</small>
                  <div className="lb-stats-row">
                    <div>
                      <span>MAE Error</span>
                      <strong className="tabular-num">{formatInr(mm.mae)}</strong>
                    </div>
                    <div>
                      <span>Win Rate</span>
                      <strong className="tabular-num">{mm.directional_accuracy_pct}%</strong>
                    </div>
                    <div>
                      <span>MCC</span>
                      <strong className="tabular-num">
                        {mm.mcc != null ? (mm.mcc >= 0 ? `+${mm.mcc.toFixed(2)}` : mm.mcc.toFixed(2)) : '—'}
                      </strong>
                    </div>
                    <div>
                      <span>Within ±2%</span>
                      <strong className="tabular-num">{mm.within_2pct_rate ?? '—'}%</strong>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Interactive Predicted vs Actual Chart */}
      {chartSeries.length > 0 && (
        <div className="verify-chart-section">
          <div className="verify-chart-toolbar">
            <div>
              <h3>Predicted vs. Actual Closing Price Trajectory</h3>
              <p>Visualizing real NSE settlement closes against out-of-time neural model predictions.</p>
            </div>
            <div className="verify-chart-actions">
              <div className="verify-mode-group" role="group" aria-label="Verification chart view">
                <button
                  type="button"
                  className={`verify-pill-btn ${chartView === 'trajectory' ? 'is-active' : ''}`}
                  onClick={() => {
                    triggerHaptic('selection');
                    setChartView('trajectory');
                  }}
                >
                  Price Comparison
                </button>
                <button
                  type="button"
                  className={`verify-pill-btn ${chartView === 'error' ? 'is-active' : ''}`}
                  onClick={() => {
                    triggerHaptic('selection');
                    setChartView('error');
                  }}
                >
                  Daily Error (₹)
                </button>
              </div>

              {chartView === 'trajectory' && (
                <button
                  type="button"
                  className={`verify-toggle-naive ${showNaiveLine ? 'is-on' : ''}`}
                  onClick={() => {
                    triggerHaptic('subtle');
                    setShowNaiveLine((v) => !v);
                  }}
                >
                  <span className="naive-swatch" />
                  <span>Naive Baseline</span>
                </button>
              )}
            </div>
          </div>

          <div className="verify-chart-box">
            <ResponsiveContainer width="100%" height={290}>
              {chartView === 'trajectory' ? (
                <LineChart data={chartSeries} margin={{ top: 12, right: 18, left: 6, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E4EAE6" />
                  <XAxis dataKey="date" stroke="#59645D" tick={{ fontSize: 11 }} minTickGap={24} />
                  <YAxis
                    domain={['auto', 'auto']}
                    stroke="#59645D"
                    tick={{ fontSize: 11 }}
                    width={64}
                    orientation="right"
                    tickFormatter={(v) => `₹${Number(v).toLocaleString('en-IN')}`}
                  />
                  <Tooltip content={<VerificationChartTooltip modelFocus={effectiveFocus} />} />
                  <Line
                    type="monotone"
                    dataKey="actual"
                    name="Actual Close"
                    stroke="#117A56"
                    strokeWidth={2.5}
                    dot={{ r: 3, fill: '#117A56', strokeWidth: 0 }}
                    activeDot={{ r: 6 }}
                    isAnimationActive={false}
                  />
                  {hasV3 && (
                    <Line
                      type="monotone"
                      dataKey="v3_predicted"
                      name="V3 Attentive Ensemble"
                      stroke="#0284C7"
                      strokeWidth={effectiveFocus === 'v3' ? 2.2 : 1.5}
                      dot={effectiveFocus === 'v3' ? { r: 2.5, fill: '#0284C7' } : false}
                      activeDot={{ r: 5 }}
                      isAnimationActive={false}
                    />
                  )}
                  <Line
                    type="monotone"
                    dataKey="predicted"
                    name="V1 CNN-LSTM Prod"
                    stroke="#7C3AED"
                    strokeWidth={effectiveFocus === 'v1' ? 2.2 : 1.5}
                    strokeDasharray={effectiveFocus === 'v3' ? '3 3' : undefined}
                    dot={effectiveFocus === 'v1' ? { r: 2.5, fill: '#7C3AED' } : false}
                    activeDot={{ r: 5 }}
                    isAnimationActive={false}
                  />
                  {showNaiveLine && (
                    <Line
                      type="monotone"
                      dataKey="naive"
                      name="Naive Baseline"
                      stroke="#94A3B8"
                      strokeWidth={1.5}
                      strokeDasharray="4 4"
                      dot={false}
                      isAnimationActive={false}
                    />
                  )}
                </LineChart>
              ) : (
                <BarChart data={chartSeries} margin={{ top: 12, right: 18, left: 6, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E4EAE6" />
                  <XAxis dataKey="date" stroke="#59645D" tick={{ fontSize: 11 }} minTickGap={24} />
                  <YAxis
                    stroke="#59645D"
                    tick={{ fontSize: 11 }}
                    width={56}
                    orientation="right"
                    tickFormatter={(v) => `₹${v}`}
                  />
                  <Tooltip content={<VerificationChartTooltip modelFocus={effectiveFocus} />} />
                  <Bar
                    dataKey={effectiveFocus === 'v3' ? 'v3_abs_error' : 'abs_error'}
                    name={effectiveFocus === 'v3' ? 'V3 Error (₹)' : 'V1 Error (₹)'}
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={false}
                  >
                    {chartSeries.map((entry, idx) => {
                      const hit = effectiveFocus === 'v3' ? entry.v3_direction_correct : entry.direction_correct;
                      return (
                        <Cell
                          key={`err-${entry.date}-${idx}`}
                          fill={hit ? '#16A36F' : '#D97706'}
                        />
                      );
                    })}
                  </Bar>
                </BarChart>
              )}
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Session-by-Session Verification Ledger Table */}
      <div className="verify-table-section">
        <div className="verify-table-toolbar">
          <div>
            <h3>Session-by-Session Verification Ledger</h3>
            <p>
              Showing {filteredRecords.length} of {records.length} sessions · Naive beat rate: {metrics.beats_naive_count}/{metrics.sample_count}
            </p>
          </div>

          <div className="verify-table-filters">
            <div className="verify-filter-pills">
              {[
                { key: 'ALL', label: `All (${records.length})` },
                { key: 'HITS', label: 'Dir Hits ✓' },
                { key: 'BEATS_NAIVE', label: 'Beats Naive' },
                { key: 'MISSED', label: 'Missed' },
              ].map((f) => (
                <button
                  key={f.key}
                  type="button"
                  className={`verify-pill-btn ${rowFilter === f.key ? 'is-active' : ''}`}
                  onClick={() => {
                    triggerHaptic('selection');
                    setRowFilter(f.key);
                  }}
                >
                  {f.label}
                </button>
              ))}
            </div>

            <div className="verify-search-box">
              <Search size={13} />
              <input
                type="text"
                placeholder="Filter date (e.g. 2026-12)"
                value={searchDate}
                onChange={(e) => setSearchDate(e.target.value)}
                aria-label="Filter verification ledger by date"
              />
            </div>
          </div>
        </div>

        <div className="verify-table-scroll" role="region" aria-label="Previous predicted vs actual verification table" tabIndex={0}>
          <table className="verify-table">
            <thead>
              <tr>
                <th>Target Date</th>
                <th>Prev Close</th>
                {hasV3 && <th>V3 Attentive</th>}
                <th>V1 CNN-LSTM</th>
                <th>Actual Close</th>
                <th>{effectiveFocus === 'v3' ? 'V3 Error' : 'V1 Error'}</th>
                <th>Naive Error</th>
                <th>vs Naive</th>
                <th>{effectiveFocus === 'v3' ? 'V3 Call' : 'V1 Call'}</th>
                <th>Actual Move</th>
                <th>Outcome</th>
              </tr>
            </thead>
            <tbody>
              {filteredRecords.map((r) => {
                const useV3 = effectiveFocus === 'v3' && r.v3_predicted_close != null;
                const activeErr = useV3 ? r.v3_absolute_error : r.absolute_error;
                const activePct = useV3 ? r.v3_percentage_error : r.percentage_error;
                const activeDir = useV3 ? r.v3_predicted_direction : r.predicted_direction;
                const activeHit = useV3 ? r.v3_direction_correct : r.direction_correct;
                const activeBeat = useV3 ? r.v3_beats_naive : r.beats_naive;
                return (
                  <tr key={r.target_date} className={r.prospective_logged ? 'is-prospective' : ''}>
                    <td className="tabular-num">
                      <strong>{r.target_date}</strong>
                      {r.prospective_logged && (
                        <span className="prospective-mini-tag" title="Also locked pre-session in EXP-06">
                          LOCKED
                        </span>
                      )}
                    </td>
                    <td className="tabular-num">{formatInr(r.previous_close)}</td>
                    {hasV3 && (
                      <td className="tabular-num" style={{ color: '#0284C7', fontWeight: 700 }}>
                        {formatInr(r.v3_predicted_close)}
                      </td>
                    )}
                    <td className="tabular-num" style={{ color: '#7C3AED', fontWeight: 600 }}>
                      {formatInr(r.predicted_close)}
                    </td>
                    <td className="tabular-num" style={{ color: '#117A56', fontWeight: 700 }}>
                      {formatInr(r.actual_close)}
                    </td>
                    <td className="tabular-num">
                      <strong>₹{Number(activeErr).toFixed(2)}</strong>
                      <span className="sub-pct"> ({Number(activePct).toFixed(2)}%)</span>
                    </td>
                    <td className="tabular-num muted-col">₹{r.naive_absolute_error.toFixed(2)}</td>
                    <td>
                      <span className={`edge-chip ${activeBeat ? 'is-beat' : 'is-trail'}`}>
                        {activeBeat ? 'Lower Err ✓' : 'Higher Err'}
                      </span>
                    </td>
                    <td>
                      <span className={`dir-pill-mini ${String(activeDir).toLowerCase()}`}>
                        {activeDir === 'BULLISH' ? <TrendingUp size={11} /> : <TrendingDown size={11} />}
                        {activeDir}
                      </span>
                    </td>
                    <td>
                      <span className={`dir-pill-mini ${r.actual_direction.toLowerCase()}`}>
                        {r.actual_direction} ({r.actual_return_pct >= 0 ? '+' : ''}{r.actual_return_pct.toFixed(2)}%)
                      </span>
                    </td>
                    <td>
                      {activeHit ? (
                        <span className="hit-chip is-hit">
                          <CheckCircle2 size={12} /> HIT
                        </span>
                      ) : (
                        <span className="hit-chip is-miss">
                          <XCircle size={12} /> MISS
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
              {filteredRecords.length === 0 && (
                <tr>
                  <td colSpan={hasV3 ? 11 : 10} className="verify-empty-row">
                    No sessions match the selected filter criteria.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <p className="verify-footnote">
        <strong>Scientific Integrity Guarantee:</strong> {verification.methodology_note}
      </p>
    </section>
  );
}

function round2(v) {
  return Math.round(Number(v || 0) * 100) / 100;
}

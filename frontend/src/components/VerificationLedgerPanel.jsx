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

function VerificationChartTooltip({ active, payload, label, currency = '₹' }) {
  if (!active || !payload || !payload.length) return null;
  const row = payload[0]?.payload;
  if (!row) return null;

  return (
    <div className="verify-tooltip">
      <div className="verify-tooltip-head">
        <span>Session {label}</span>
        <span className={`verify-dir-badge ${row.direction_correct ? 'is-hit' : 'is-miss'}`}>
          {row.direction_correct ? 'Direction Hit ✓' : 'Direction Miss'}
        </span>
      </div>
      <div className="verify-tooltip-rows">
        <div>
          <span>Actual Close</span>
          <strong style={{ color: '#117A56' }}>{currency}{Number(row.actual).toFixed(2)}</strong>
        </div>
        <div>
          <span>AI Predicted</span>
          <strong style={{ color: '#0284C7' }}>{currency}{Number(row.predicted).toFixed(2)}</strong>
        </div>
        {row.naive !== undefined && (
          <div>
            <span>Naive Persistence</span>
            <strong>{currency}{Number(row.naive).toFixed(2)}</strong>
          </div>
        )}
        <div className="verify-tooltip-divider">
          <span>AI Error</span>
          <strong>
            {currency}{Number(row.abs_error).toFixed(2)} ({Number(row.pct_error).toFixed(2)}%)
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
  const [chartView, setChartView] = useState('trajectory'); // 'trajectory' | 'error'
  const [showNaiveLine, setShowNaiveLine] = useState(true);
  const [rowFilter, setRowFilter] = useState('ALL'); // 'ALL' | 'HITS' | 'BEATS_NAIVE' | 'MISSED'
  const [searchDate, setSearchDate] = useState('');

  const records = verification?.records || [];
  const chartSeries = verification?.chart_series || [];
  const metrics = verification?.model_metrics || {};
  const naive = verification?.naive_metrics || {};
  const reliability = verification?.reliability_score || null;

  const filteredRecords = useMemo(() => {
    let items = records;
    if (rowFilter === 'HITS') {
      items = items.filter((r) => r.direction_correct);
    } else if (rowFilter === 'BEATS_NAIVE') {
      items = items.filter((r) => r.beats_naive);
    } else if (rowFilter === 'MISSED') {
      items = items.filter((r) => !r.direction_correct);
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
  }, [records, rowFilter, searchDate]);

  if (loading && !verification) {
    return (
      <section className="fintech-card verification-card" id="verification-ledger" aria-busy="true">
        <div className="verification-header">
          <div>
            <span className="section-index">03 / OUT-OF-TIME VERIFICATION & TRUST</span>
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

  return (
    <section
      className="fintech-card verification-card"
      id="verification-ledger"
      aria-labelledby="verification-heading"
    >
      {/* Header */}
      <div className="verification-header">
        <div>
          <div className="verify-eyebrow-row">
            <span className="section-index">03 / OUT-OF-TIME VERIFICATION & CREDIBILITY</span>
            <span className="verify-pill-verified">
              <ShieldCheck size={12} />
              Post-Cutoff Unseen Sessions · Cutoff {verification.training_cutoff}
            </span>
          </div>
          <h2 id="verification-heading">Previous Predicted Results & Reliability Score</h2>
          <p className="verification-sub">
            Comparing the frozen CNN-LSTM model’s past predictions directly against realized NSE settlement closes and Naive persistence ({verification.sample_count} verified sessions: {verification.date_range?.start} → {verification.date_range?.end}).
          </p>
        </div>

        <div className="verification-controls">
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

      {/* Reliability Score & Pillar Breakdown + KPI Summary */}
      {reliability && (
        <div className="reliability-hero-grid">
          <div className="reliability-card">
            <div className="reliability-card-top">
              <div className="reliability-title-wrap">
                <Award size={16} color={reliability.color} />
                <h3>Audited Model Reliability Score</h3>
                <HelpTooltip
                  title="How Reliability Score is Calculated"
                  text="Computed strictly from post-training unseen market sessions using 5 weighted pillars: Price MAE vs Naive (30), Directional Win Rate (25), MCC & Recall Balance (20), ≤2% Error Stability (15), and SHA-256 & Sample Depth (10)."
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
          </div>

          <div className="verify-kpi-grid">
            <div className="verify-kpi-tile">
              <div className="kpi-head">
                <span>AI MAE vs Naive</span>
                <HelpTooltip term="mae" />
              </div>
              <strong className="tabular-num">{formatInr(metrics.mae)}</strong>
              <div className="kpi-meta-row">
                <span>Naive: {formatInr(naive.mae)}</span>
                <span className={`edge-chip ${naive.beats_naive_mae ? 'is-beat' : 'is-trail'}`}>
                  {naive.beats_naive_mae
                    ? `Beats by ₹${Math.abs(naive.mae_edge_inr).toFixed(2)}`
                    : `Trails by ₹${Math.abs(naive.mae_edge_inr).toFixed(2)}`}
                </span>
              </div>
            </div>

            <div className="verify-kpi-tile">
              <div className="kpi-head">
                <span>Directional Hit Rate</span>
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
                {metrics.directional_accuracy_pct}%
              </strong>
              <div className="kpi-meta-row">
                <span>
                  {metrics.correct_directions} / {metrics.sample_count} sessions
                </span>
                <span>
                  UP {metrics.up_recall_pct ?? '—'}% · DN {metrics.down_recall_pct ?? '—'}%
                </span>
              </div>
            </div>

            <div className="verify-kpi-tile">
              <div className="kpi-head">
                <span>Within ±2% Band</span>
                <HelpTooltip
                  title="±2% Accuracy Band"
                  text="Share of unseen sessions where the predicted closing price landed within 2% of the actual exchange close."
                />
              </div>
              <strong className="tabular-num">{metrics.within_2pct_rate}%</strong>
              <div className="kpi-meta-row">
                <span>Mean MAPE: {metrics.mape}%</span>
                <span>Within ±1%: {metrics.within_1pct_rate}%</span>
              </div>
            </div>

            <div className="verify-kpi-tile">
              <div className="kpi-head">
                <span>RMSE & Mean Bias</span>
                <HelpTooltip term="rmse" />
              </div>
              <strong className="tabular-num">{formatInr(metrics.rmse)}</strong>
              <div className="kpi-meta-row">
                <span>
                  Bias: {metrics.mean_bias >= 0 ? '+' : ''}
                  ₹{Number(metrics.mean_bias || 0).toFixed(2)}
                </span>
                <span>Max Miss: {formatInr(metrics.max_error)}</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Interactive Predicted vs Actual Chart */}
      {chartSeries.length > 0 && (
        <div className="verify-chart-section">
          <div className="verify-chart-toolbar">
            <div>
              <h3>Predicted vs. Actual Closing Price Verification</h3>
              <p>Visual check comparing CNN-LSTM out-of-time predictions against actual market closes.</p>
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
                  <Tooltip content={<VerificationChartTooltip />} />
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
                  <Line
                    type="monotone"
                    dataKey="predicted"
                    name="AI Predicted Close"
                    stroke="#0284C7"
                    strokeWidth={2}
                    dot={{ r: 2.5, fill: '#0284C7' }}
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
                  <Tooltip content={<VerificationChartTooltip />} />
                  <Bar dataKey="abs_error" name="AI Error (₹)" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                    {chartSeries.map((entry, idx) => (
                      <Cell
                        key={`err-${entry.date}-${idx}`}
                        fill={entry.direction_correct ? '#16A36F' : '#D97706'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              )}
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Detailed Verification Ledger Table */}
      <div className="verify-table-section">
        <div className="verify-table-toolbar">
          <div>
            <h3>Session-by-Session Verification Ledger</h3>
            <p>
              Showing {filteredRecords.length} of {records.length} post-cutoff sessions · Naive beat rate: {metrics.beats_naive_count}/{metrics.sample_count}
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
                <th>Input Cutoff</th>
                <th>Prev Close</th>
                <th>AI Predicted</th>
                <th>Actual Close</th>
                <th>AI Error</th>
                <th>Naive Error</th>
                <th>vs Naive</th>
                <th>AI Call</th>
                <th>Actual Move</th>
                <th>Outcome</th>
              </tr>
            </thead>
            <tbody>
              {filteredRecords.map((r) => (
                <tr key={r.target_date} className={r.prospective_logged ? 'is-prospective' : ''}>
                  <td className="tabular-num">
                    <strong>{r.target_date}</strong>
                    {r.prospective_logged && (
                      <span className="prospective-mini-tag" title="Also locked pre-session in EXP-06">
                        LOCKED
                      </span>
                    )}
                  </td>
                  <td className="tabular-num muted-col">{r.input_cutoff_date}</td>
                  <td className="tabular-num">{formatInr(r.previous_close)}</td>
                  <td className="tabular-num" style={{ color: '#0284C7', fontWeight: 650 }}>
                    {formatInr(r.predicted_close)}
                  </td>
                  <td className="tabular-num" style={{ color: '#117A56', fontWeight: 700 }}>
                    {formatInr(r.actual_close)}
                  </td>
                  <td className="tabular-num">
                    <strong>₹{r.absolute_error.toFixed(2)}</strong>
                    <span className="sub-pct"> ({r.percentage_error.toFixed(2)}%)</span>
                  </td>
                  <td className="tabular-num muted-col">₹{r.naive_absolute_error.toFixed(2)}</td>
                  <td>
                    <span className={`edge-chip ${r.beats_naive ? 'is-beat' : 'is-trail'}`}>
                      {r.beats_naive ? 'Lower Err ✓' : 'Higher Err'}
                    </span>
                  </td>
                  <td>
                    <span className={`dir-pill-mini ${r.predicted_direction.toLowerCase()}`}>
                      {r.predicted_direction === 'BULLISH' ? <TrendingUp size={11} /> : <TrendingDown size={11} />}
                      {r.predicted_direction}
                    </span>
                  </td>
                  <td>
                    <span className={`dir-pill-mini ${r.actual_direction.toLowerCase()}`}>
                      {r.actual_direction} ({r.actual_return_pct >= 0 ? '+' : ''}{r.actual_return_pct.toFixed(2)}%)
                    </span>
                  </td>
                  <td>
                    {r.direction_correct ? (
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
              ))}
              {filteredRecords.length === 0 && (
                <tr>
                  <td colSpan="11" className="verify-empty-row">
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

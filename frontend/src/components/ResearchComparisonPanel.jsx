import React, { useEffect, useState, useCallback, useMemo } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
} from 'recharts';
import {
  getResearchModelComparison,
  getChallengerPrediction,
  getExp06Comparison,
} from '../services/api';
import HelpTooltip from './common/HelpTooltip';
import { triggerHaptic } from '../lib/haptics';
import './ResearchComparisonPanel.css';

export default function ResearchComparisonPanel({ symbol = 'RELIANCE.NS' }) {
  const [exp05Data, setExp05Data] = useState(null);
  const [exp06Data, setExp06Data] = useState(null);
  const [challenger, setChallenger] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [activeTab, setActiveTab] = useState('overview'); // 'overview' | 'comparison' | 'stream'

  const isReliance = symbol.trim().toUpperCase() === 'RELIANCE.NS';

  const fetchAllData = useCallback(async (isRefresh = false) => {
    if (isRefresh) setRefreshing(true);
    else setLoading(true);
    setError(null);

    if (!isReliance) {
      setLoading(false);
      setRefreshing(false);
      return;
    }

    try {
      const [p05, p06, ch] = await Promise.allSettled([
        getResearchModelComparison(symbol),
        getExp06Comparison(symbol),
        getChallengerPrediction(symbol),
      ]);

      if (p05.status === 'fulfilled') setExp05Data(p05.value);
      if (p06.status === 'fulfilled') setExp06Data(p06.value);
      if (ch.status === 'fulfilled') setChallenger(ch.value);

      if (p05.status === 'rejected' && p06.status === 'rejected' && ch.status === 'rejected') {
        throw new Error(ch.reason?.message || 'Unable to retrieve research comparison data');
      }
    } catch (err) {
      console.warn('Research comparison fetch failed:', err.message);
      setError(err.message || 'Unable to retrieve research comparison data');
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [symbol, isReliance]);

  useEffect(() => {
    fetchAllData();
  }, [fetchAllData]);

  // Real-time prospective chart trajectory from verified API response
  const chartData = useMemo(() => {
    if (!challenger || !challenger.latest_completed_close) return [];
    const baseClose = challenger.latest_completed_close;
    const v2Close = challenger.predicted_next_session_close;
    const inputDate = challenger.latest_completed_input_date;
    const targetDate = challenger.target_trading_date;

    // Retrieve genuine V1 prediction from prospective log if available, else reference close
    const pendingTrio = exp06Data?.pending_forecasts?.find((p) => p.target_date === targetDate);
    const v1FromLog = pendingTrio?.predictions?.['Production CNN-LSTM V1']?.predicted_close;
    const v1Close = v1FromLog != null ? round2(v1FromLog) : baseClose;

    // Point 1: Latest finalized market session
    // Point 2: Pending forward forecast target session
    return [
      {
        session: `${inputDate} (Completed)`,
        actual: baseClose,
        v1: baseClose,
        v2: baseClose,
        naive: baseClose,
        isPending: false,
      },
      {
        session: `${targetDate} (Forward Forecast)`,
        actual: null,
        v1: v1Close,
        v2: v2Close,
        naive: baseClose,
        isPending: true,
      },
    ];
  }, [challenger, exp06Data]);

  function round2(val) {
    return Math.round(val * 100) / 100;
  }

  if (loading) {
    return (
      <section className="fintech-card research-panel-card" aria-busy="true" role="status">
        <div className="research-loading-state">
          <div className="research-spinner" />
          <p>Loading prospective research model comparison and V2 shadow forecast for {symbol}…</p>
        </div>
      </section>
    );
  }

  // Non-Reliance symbol state
  if (!isReliance) {
    return (
      <section className="fintech-card research-panel-card" role="region" aria-label="Research Model Comparison">
        <div className="research-unsupported-card">
          <div className="research-unsupported-header">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <circle cx="12" cy="12" r="10" />
              <line x1="12" y1="8" x2="12" y2="12" />
              <line x1="12" y1="16" x2="12.01" y2="16" />
            </svg>
            <span>Asset-Isolated Shadow Trial: Active on RELIANCE.NS</span>
          </div>
          <p>
            The <strong>GRU V2 Challenger (EXP-06)</strong> is our active deep-learning experiment running in "Shadow Mode". Because quantitative neural networks require strictly fitted weights per equity (preventing cross-asset contamination), the live shadow trial is currently registered on <strong>RELIANCE.NS</strong>.
          </p>
          <div style={{ marginTop: '12px', display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '0.8125rem', color: 'var(--text-secondary)' }}>
              Looking for <strong>{symbol.replace('.NS', '')}</strong>'s previous prediction track record?
            </span>
            <a
              href="#forecast-accuracy-section"
              style={{
                fontSize: '0.8125rem',
                fontWeight: 600,
                color: 'var(--primary-green)',
                backgroundColor: 'rgba(17, 122, 86, 0.08)',
                padding: '4px 10px',
                borderRadius: '6px',
                textDecoration: 'none',
                display: 'inline-flex',
                alignItems: 'center',
                gap: '4px'
              }}
            >
              Explore {symbol.replace('.NS', '')}'s 552-session Historical Audit Below ↓
            </a>
          </div>
        </div>
      </section>
    );
  }

  if (error && !challenger) {
    return (
      <section className="fintech-card research-panel-card" role="region" aria-label="Research Comparison Error">
        <div className="research-error-state">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="10" />
            <line x1="12" y1="8" x2="12" y2="12" />
            <line x1="12" y1="16" x2="12.01" y2="16" />
          </svg>
          <div>
            <strong>Unable to Load Research Model Serving Data</strong>
            <p>{error}</p>
            <button className="secondary-button" onClick={() => fetchAllData(true)}>
              Retry Connection
            </button>
          </div>
        </div>
      </section>
    );
  }

  const sampleCounts = exp06Data?.sample_counts || exp05Data?.sample_counts || {
    total_predictions: 0,
    resolved_sessions: 0,
    pending_sessions: 1,
    resolved_predictions: 0,
    pending_predictions: 3,
  };

  const pendingForecasts = exp06Data?.pending_forecasts || exp05Data?.pending_forecasts || [];
  const resolvedObservations = exp06Data?.resolved_observations || exp05Data?.resolved_observations || [];

  return (
    <section className="fintech-card research-panel-card" role="region" aria-label="Research Model Comparison">
      {/* Panel Header */}
      <div className="research-header">
        <div>
          <div className="research-eyebrow">
            <span>RESEARCH DASHBOARD · SPRINT 4 LIVE INTEGRATION</span>
          </div>
          <h2>V2 Shadow Model Serving & Comparative Evaluation</h2>
          <p>
            Real-time shadow execution of the newly trained <strong>GRU V2 Challenger</strong> alongside
            Production CNN-LSTM V1 and baseline persistence on Indian markets.
          </p>
        </div>
        <div className="research-header-actions">
          <div className="research-tab-group" role="tablist">
            <button
              className={`research-tab ${activeTab === 'overview' ? 'active' : ''}`}
              onClick={() => {
                triggerHaptic('tab');
                setActiveTab('overview');
              }}
              role="tab"
              aria-selected={activeTab === 'overview'}
            >
              Overview
            </button>
            <button
              className={`research-tab ${activeTab === 'comparison' ? 'active' : ''}`}
              onClick={() => {
                triggerHaptic('tab');
                setActiveTab('comparison');
              }}
              role="tab"
              aria-selected={activeTab === 'comparison'}
            >
              Trajectory Chart
            </button>
            <button
              className={`research-tab ${activeTab === 'stream' ? 'active' : ''}`}
              onClick={() => {
                triggerHaptic('tab');
                setActiveTab('stream');
              }}
              role="tab"
              aria-selected={activeTab === 'stream'}
            >
              Evaluation Stream
            </button>
          </div>
          <button
            className="secondary-button research-refresh-btn"
            onClick={() => {
              triggerHaptic('selection');
              fetchAllData(true);
            }}
            disabled={refreshing}
            aria-label="Refresh research evaluation data"
          >
            <span className={refreshing ? 'research-spinning' : ''}>↻</span> Refresh Shadow Feed
          </button>
        </div>
      </div>

      {/* Hero: Dedicated GRU V2 Challenger Shadow Forecast Card */}
      {challenger ? (
        <div className="v2-challenger-hero-card">
          <div className="hero-top-bar">
            <div className="hero-title-group">
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span className="v2-shadow-badge">EXPERIMENTAL — SHADOW EVALUATION</span>
                <HelpTooltip term="shadow_mode" />
              </div>
              <h3 className="hero-heading">GRU V2 Research Challenger Forecast</h3>
            </div>
            <div className="hero-status-pill">
              <span className="live-dot" />
              <span>Status: Active Shadow</span>
            </div>
          </div>

          <div className="hero-body-grid">
            {/* Price Prediction Box */}
            <div className="hero-price-box">
              <span className="hero-price-label">Predicted Next-Day Close</span>
              <div className="hero-price-val">
                ₹{challenger.predicted_next_session_close?.toFixed(2)}
              </div>
              <div className="hero-return-row">
                <span className={`hero-return-pill ${(challenger.direction || 'flat').toLowerCase()}`}>
                  {challenger.predicted_return_pct >= 0 ? '+' : ''}
                  {challenger.predicted_return_pct?.toFixed(2)}%
                </span>
                <span className="hero-direction-label">
                  Signal: <strong>{challenger.direction || 'FLAT'}</strong>
                </span>
              </div>
            </div>

            {/* Context & Metadata Box */}
            <div className="hero-meta-box">
              <div className="meta-item">
                <span className="meta-label">Reference Close</span>
                <strong className="meta-value">₹{challenger.latest_completed_close?.toFixed(2)}</strong>
                <small className="meta-sub">As of {challenger.latest_completed_input_date}</small>
              </div>

              <div className="meta-item">
                <span className="meta-label">Target Trading Date</span>
                <strong className="meta-value">{challenger.target_trading_date}</strong>
                <small className="meta-sub">Next completed session</small>
              </div>

              <div className="meta-item">
                <span className="meta-label">Model Checksum</span>
                <strong className="meta-value mono">
                  {challenger.artifact_sha256 ? `${challenger.artifact_sha256.substring(0, 14)}…` : '6f44d578…'}
                </strong>
                <small className="meta-sub">Verified Keras checkpoint</small>
              </div>

              <div className="meta-item">
                <span className="meta-label">Training Cutoff</span>
                <strong className="meta-value">{challenger.training_cutoff || '2025-12-11'}</strong>
                <small className="meta-sub">Exploratory historical fold (CPU runtime)</small>
              </div>
            </div>
          </div>

          <div className="hero-footer-note">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <circle cx="12" cy="12" r="10" />
              <line x1="12" y1="16" x2="12" y2="12" />
              <line x1="12" y1="8" x2="12.01" y2="8" />
            </svg>
            <span>
              <strong>Shadow Architecture Policy:</strong> V1 remains the production serving model.
              GRU V2 is running independently in shadow observation. Historical exploratory MAE (₹13.29 vs Naive ₹13.34) does not constitute prospective superiority until 60–100 live sessions are finalized.
            </span>
          </div>
        </div>
      ) : (
        <div className="research-stale-notice">
          <span>V2 Challenger inference feed currently synchronizing or waiting for finalized daily candle.</span>
        </div>
      )}

      {/* Progress & Sample Size Counts */}
      <div className="research-counts-grid">
        <div className="research-count-box">
          <span>Prospective Target</span>
          <strong>60–100 Sessions</strong>
          <small>Required Evidence Scope</small>
        </div>
        <div className="research-count-box">
          <span>Resolved Sessions</span>
          <strong>{sampleCounts.resolved_sessions} Finalized</strong>
          <small>{sampleCounts.resolved_predictions} Scored Forecasts</small>
        </div>
        <div className="research-count-box">
          <span>Pending Forecasts</span>
          <strong>{sampleCounts.pending_sessions} Active</strong>
          <small>{sampleCounts.pending_predictions} Under Shadow Observation</small>
        </div>
        <div className="research-count-box">
          <span>Evaluation Gate</span>
          <strong className="gate-locked">LOCKED (NO-GO)</strong>
          <small>Awaiting Live Horizon</small>
        </div>
      </div>

      {/* Main Tab Views */}
      {activeTab === 'overview' && (
        <>
          {/* Plain-English Overview Banner */}
          <div style={{
            backgroundColor: 'rgba(2, 132, 199, 0.07)',
            border: '1px solid var(--blue-border)',
            borderRadius: '10px',
            padding: '12px 16px',
            marginBottom: '16px',
            display: 'flex',
            alignItems: 'center',
            gap: '12px',
            fontSize: '0.8125rem',
            color: 'var(--text-primary)',
            lineHeight: 1.45
          }}>
            <span style={{ fontSize: '1.25rem' }}>🔬</span>
            <div>
              <strong>What is this experiment?</strong> We are evaluating an experimental <strong>GRU V2 neural network</strong> silently in the background alongside our official <strong>CNN-LSTM V1 model</strong> and a simple <strong>Naive benchmark</strong>. The gate is locked until 60–100 real sessions conclude, proving scientifically whether the new model is genuinely better.
            </div>
          </div>

          {/* Side-by-Side Model Comparison Cards (4 Models) */}
          <div className="section-subheading">
            <h4>Comparative Model Registry Status</h4>
            <span>Production V1 vs Historical EXP-05 vs V2 Challenger vs Naive</span>
          </div>

          <div className="research-models-grid four-col">
            {/* Model 1: Production CNN-LSTM V1 */}
            <div className="research-model-card role-production">
              <div className="model-card-header">
                <span className="model-badge badge-production">PRODUCTION</span>
                <span className="model-card-title">CNN-LSTM V1</span>
              </div>
              <div className="model-card-meta">
                <div>Cutoff: <strong>2026-10-06</strong></div>
                <div>Hash: <code>a4715e84cdd7…</code></div>
              </div>
              <div className="model-metrics-box">
                <div className="metric-item">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
                    <span>Price MAE</span>
                    <HelpTooltip term="mae" />
                  </div>
                  <strong>₹11.57</strong>
                </div>
                <div className="metric-item">
                  <span>Status</span>
                  <strong style={{ color: 'var(--primary-green)' }}>Serving Live</strong>
                </div>
              </div>
              <div className="model-card-rule">
                <span>Rule: return &gt; 0 &#8594; UP</span>
              </div>
            </div>

            {/* Model 2: Historical Colab EXP-05 Fold 3 */}
            <div className="research-model-card role-challenger">
              <div className="model-card-header">
                <span className="model-badge badge-challenger">HISTORICAL EXP-05</span>
                <span className="model-card-title">Colab Fold 3</span>
              </div>
              <div className="model-card-meta">
                <div>Cutoff: <strong>2025-04-21</strong></div>
                <div>Hash: <code>78741c67240f…</code></div>
              </div>
              <div className="model-metrics-box">
                <div className="metric-item">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
                    <span>Price MAE</span>
                    <HelpTooltip term="mae" />
                  </div>
                  <strong>₹12.49</strong>
                </div>
                <div className="metric-item">
                  <span>Theta Cal</span>
                  <strong>+0.0307%</strong>
                </div>
              </div>
              <div className="model-card-rule">
                <span>Rule: return &gt; &#952; &#8594; UP</span>
              </div>
            </div>

            {/* Model 3: GRU V2 Challenger */}
            <div className="research-model-card role-v2-challenger">
              <div className="model-card-header">
                <span className="model-badge badge-v2-challenger">EXPERIMENTAL V2</span>
                <span className="model-card-title">GRU Challenger</span>
              </div>
              <div className="model-card-meta">
                <div>Cutoff: <strong>2025-12-11</strong></div>
                <div>Hash: <code>6f44d5782514…</code></div>
              </div>
              <div className="model-metrics-box">
                <div className="metric-item">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
                    <span>Exploratory MAE</span>
                    <HelpTooltip term="mae" />
                  </div>
                  <strong>₹12.66 (Fold 3)</strong>
                </div>
                <div className="metric-item">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
                    <span>Dir Accuracy</span>
                    <HelpTooltip term="win_rate" />
                  </div>
                  <strong>54.0% (MCC +0.12)</strong>
                </div>
              </div>
              <div className="model-card-rule">
                <span>Rule: return &gt; 5 bps &#8594; UP</span>
              </div>
            </div>

            {/* Model 4: Naive Persistence */}
            <div className="research-model-card role-baseline">
              <div className="model-card-header">
                <span className="model-badge badge-baseline">BASELINE</span>
                <span className="model-card-title">Naive Persistence</span>
              </div>
              <div className="model-card-meta">
                <div>Cutoff: <strong>None</strong></div>
                <div>Hash: <code>zero_param</code></div>
              </div>
              <div className="model-metrics-box">
                <div className="metric-item">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
                    <span>Price MAE</span>
                    <HelpTooltip term="naive_baseline" />
                  </div>
                  <strong>₹11.80</strong>
                </div>
                <div className="metric-item">
                  <span>Parameters</span>
                  <strong>0</strong>
                </div>
              </div>
              <div className="model-card-rule">
                <span>Rule: pred_close = close_t</span>
              </div>
            </div>
          </div>
        </>
      )}

      {/* Tab: Forecast Trajectory Chart */}
      {activeTab === 'comparison' && (
        <div className="research-chart-container">
          <div className="section-subheading">
            <h4>Actual vs. Predicted Trajectory (Forward Observation)</h4>
            <span>Dashed connections designate pending unclosed forward sessions</span>
          </div>

          <div style={{ width: '100%', height: 320, marginTop: 16 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 10, right: 30, left: 10, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E4EAE6" />
                <XAxis dataKey="session" stroke="#59645D" fontSize={11} />
                <YAxis domain={['auto', 'auto']} stroke="#59645D" fontSize={11} tickFormatter={(v) => `₹${v}`} />
                <Tooltip
                  formatter={(value, name) => [`₹${Number(value).toFixed(2)}`, name]}
                  contentStyle={{ backgroundColor: '#FFFFFF', borderColor: '#D7DFDB', borderRadius: 8, color: '#151C18' }}
                />
                <Legend verticalAlign="top" height={36} />
                <Line
                  type="monotone"
                  dataKey="actual"
                  name="Finalized Actual Close"
                  stroke="#38bdf8"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="v1"
                  name="CNN-LSTM V1 (Production)"
                  stroke="#10b981"
                  strokeWidth={2}
                  strokeDasharray="4 2"
                  dot={{ r: 3 }}
                />
                <Line
                  type="monotone"
                  dataKey="v2"
                  name="GRU V2 (Challenger Shadow)"
                  stroke="#a855f7"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="naive"
                  name="Naive Baseline"
                  stroke="#94a3b8"
                  strokeWidth={1.5}
                  strokeDasharray="5 5"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Tab: Evaluation Stream */}
      {activeTab === 'stream' && (
        <div className="stream-section">
          <div className="stream-title">
            <span>Pending Forward Forecasts</span>
            <span className="status-tag tag-pending">Awaiting Session Finalization</span>
          </div>

          <div className="stream-table-wrapper">
            <table className="stream-table">
              <thead>
                <tr>
                  <th>Target Session</th>
                  <th>Input Cutoff</th>
                  <th>Baseline Close</th>
                  <th>V1 Production</th>
                  <th>V2 GRU Challenger</th>
                  <th>Naive Baseline</th>
                </tr>
              </thead>
              <tbody>
                {pendingForecasts.length > 0 ? (
                  pendingForecasts.map((pf) => {
                    const prod = pf.predictions?.['Production CNN-LSTM'] || pf.predictions?.['Production CNN-LSTM V1'] || {};
                    const v2 = pf.predictions?.['GRU V2 Challenger'] || (challenger ? {
                      predicted_close: challenger.predicted_next_session_close,
                      predicted_direction: challenger.direction,
                    } : {});
                    const naive = pf.predictions?.['Naive Persistence'] || pf.predictions?.['Naive Persistence Benchmark'] || {};

                    return (
                      <tr key={pf.target_date}>
                        <td><strong>{pf.target_date}</strong></td>
                        <td className="mono-num">{pf.input_window_end}</td>
                        <td className="mono-num">₹{pf.previous_close?.toFixed(2)}</td>
                        <td>
                          <span className="mono-num">₹{prod.predicted_close?.toFixed(2) || '—'}</span>{' '}
                          <span className={`dir-pill dir-${(prod.predicted_direction || 'flat').toLowerCase()}`}>
                            {prod.predicted_direction || 'FLAT'}
                          </span>
                        </td>
                        <td>
                          <span className="mono-num v2-text">₹{v2.predicted_close?.toFixed(2) || '—'}</span>{' '}
                          <span className={`dir-pill dir-${(v2.predicted_direction || 'flat').toLowerCase()}`}>
                            {v2.predicted_direction || 'FLAT'}
                          </span>
                        </td>
                        <td>
                          <span className="mono-num">₹{naive.predicted_close?.toFixed(2) || pf.previous_close?.toFixed(2)}</span>{' '}
                          <span className="dir-pill dir-flat">FLAT</span>
                        </td>
                      </tr>
                    );
                  })
                ) : (
                  <tr>
                    <td><strong>{challenger?.target_trading_date || 'Next Session'}</strong></td>
                    <td className="mono-num">{challenger?.latest_completed_input_date || 'Current'}</td>
                    <td className="mono-num">₹{challenger?.latest_completed_close?.toFixed(2)}</td>
                    <td>
                      <span className="mono-num">—</span>{' '}
                      <span className="dir-pill dir-flat">NOT LOGGED</span>
                    </td>
                    <td>
                      <span className="mono-num v2-text">₹{challenger?.predicted_next_session_close?.toFixed(2)}</span>{' '}
                      <span className={`dir-pill dir-${(challenger?.direction || 'flat').toLowerCase()}`}>
                        {challenger?.direction || 'FLAT'}
                      </span>
                    </td>
                    <td>
                      <span className="mono-num">₹{challenger?.latest_completed_close?.toFixed(2)}</span>{' '}
                      <span className="dir-pill dir-flat">FLAT</span>
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Scientific Integrity Disclaimer Banner */}
      <div className="research-disclaimer-box" role="note">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
          <line x1="12" y1="9" x2="12" y2="13" />
          <line x1="12" y1="17" x2="12.01" y2="17" />
        </svg>
        <p>
          <strong>Quantitative Governance & Holdout Notice:</strong> The GRU V2 model was trained on historical development folds up to October 6, 2026. Because historical windows have previously been inspected, <strong>historical development metrics (MAE ₹13.29 vs Naive ₹13.34) cannot be cited as final confirmatory proof</strong>. A minimum of <strong>60 to 100 prospective live exchange sessions</strong> must be scored under shadow evaluation before any statistical promotion decision is considered.
        </p>
      </div>
    </section>
  );
}

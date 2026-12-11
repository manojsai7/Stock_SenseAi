import React, { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { motion } from 'motion/react';
import { animate, createScope } from 'animejs';
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CandlestickChart as ChartIcon,
  ChevronDown,
  ChevronUp,
  History,
  RefreshCw,
  ShieldCheck,
} from 'lucide-react';
import Navbar from './components/Navbar';
import StockHeader from './components/StockHeader';
import ForecastPanel from './components/ForecastPanel';
import ErrorBoundary from './components/ErrorBoundary';
import PillSegmentedControl from './components/reactbits/PillSegmentedControl';
import { triggerHaptic } from './lib/haptics';

const StockChart = lazy(() => import('./components/StockChart'));
const VerificationLedgerPanel = lazy(() => import('./components/VerificationLedgerPanel'));
const BenchmarkMatrix = lazy(() => import('./components/BenchmarkMatrix'));
const ArchitectureModal = lazy(() => import('./components/ArchitectureModal'));
const PlainEnglishGuideModal = lazy(() => import('./components/PlainEnglishGuideModal'));
const CnnLstmExplainer = lazy(() => import('./components/CnnLstmExplainer'));
const FeatureExplainabilityPanel = lazy(() => import('./components/FeatureExplainabilityPanel'));
const ResearchComparisonPanel = lazy(() => import('./components/ResearchComparisonPanel'));
const ForecastAccuracyPanel = lazy(() => import('./components/ForecastAccuracyPanel'));
const HistoricalPredictionExplorer = lazy(() => import('./components/HistoricalPredictionExplorer'));

import {
  getSystemHealth,
  getStockInfo,
  getStockQuote,
  getStockHistory,
  getPrediction,
  getPredictionVerification,
  getModelMetrics,
} from './services/api';

const WORKSPACE_TABS = [
  {
    id: 'overview',
    label: 'Overview & Forecast',
    kicker: 'Chart + V3/V1 Consensus',
    icon: ChartIcon,
  },
  {
    id: 'track_record',
    label: 'Track Record & Proof',
    kicker: '44d Verification + Trust Score',
    icon: ShieldCheck,
  },
  {
    id: 'explainability',
    label: 'AI Brain & Architecture',
    kicker: 'Feature Drivers + CNN-LSTM',
    icon: BrainCircuit,
  },
];

export default function App() {
  const [selectedSymbol, setSelectedSymbol] = useState('TCS.NS');
  const [activeWorkspace, setActiveWorkspace] = useState('overview');
  const [showDeepArchive, setShowDeepArchive] = useState(false);
  const [backendStatus, setBackendStatus] = useState('checking'); // 'checking' | 'healthy' | 'offline'
  const [backendIssue, setBackendIssue] = useState(null);
  const [healthMarketStatus, setHealthMarketStatus] = useState(null);

  const [stockInfo, setStockInfo] = useState(null);
  const [stockQuote, setStockQuote] = useState(null);
  const [historyData, setHistoryData] = useState([]);
  const [period, setPeriod] = useState('1y');
  const [prediction, setPrediction] = useState(null);
  const [verificationData, setVerificationData] = useState(null);
  const [verifyLimit, setVerifyLimit] = useState(45);
  const [loadingVerification, setLoadingVerification] = useState(true);
  const [verificationError, setVerificationError] = useState(null);
  const [metricsData, setMetricsData] = useState(null);
  const [loadingInfo, setLoadingInfo] = useState(true);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [chartError, setChartError] = useState(null);
  const [forecastError, setForecastError] = useState(null);
  const [isArchitectureOpen, setIsArchitectureOpen] = useState(false);
  const [isGuideOpen, setIsGuideOpen] = useState(false);

  const selectedSymbolRef = useRef(selectedSymbol);
  selectedSymbolRef.current = selectedSymbol;
  const requestRef = useRef({ info: 0, history: 0, metrics: 0, prediction: 0, verification: 0 });
  const heroRef = useRef(null);

  const checkBackendHealth = useCallback(async () => {
    setBackendStatus((prev) => (prev === 'healthy' ? 'healthy' : 'checking'));
    try {
      const health = await getSystemHealth();
      setBackendStatus('healthy');
      setBackendIssue(null);
      if (health?.market_status) setHealthMarketStatus(health.market_status);
      return true;
    } catch (err) {
      setBackendStatus('offline');
      setBackendIssue({
        message: err?.message || 'Backend API is currently unreachable.',
        suspended: Boolean(err?.isBackendSuspended),
      });
      return false;
    }
  }, []);

  useEffect(() => {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return undefined;
    const scope = createScope({ root: heroRef }).add(() => {
      animate('.stock-eyebrow', {
        opacity: [0.82, 1],
        translateY: [3, 0],
        duration: 380,
        ease: 'out(3)',
      });
    });
    return () => scope.revert();
  }, [selectedSymbol]);

  const loadStockInfo = useCallback(async (symbol) => {
    const request = ++requestRef.current.info;
    setLoadingInfo(true);
    try {
      const info = await getStockInfo(symbol);
      if (requestRef.current.info === request && selectedSymbolRef.current === symbol) setStockInfo(info);
    } catch (error) {
      if (requestRef.current.info === request && selectedSymbolRef.current === symbol) setStockInfo(null);
      console.warn('Company profile unavailable:', error.message);
    } finally {
      if (requestRef.current.info === request && selectedSymbolRef.current === symbol) setLoadingInfo(false);
    }
  }, []);

  const loadStockHistory = useCallback(async (symbol, selectedPeriod) => {
    const request = ++requestRef.current.history;
    setLoadingHistory(true);
    setChartError(null);
    try {
      const response = await getStockHistory(symbol, selectedPeriod);
      if (requestRef.current.history === request && selectedSymbolRef.current === symbol) {
        setHistoryData(response.data || []);
      }
    } catch (error) {
      if (requestRef.current.history === request && selectedSymbolRef.current === symbol) {
        setChartError(error.message || 'Failed to load historical price series');
        setHistoryData([]);
      }
    } finally {
      if (requestRef.current.history === request && selectedSymbolRef.current === symbol) setLoadingHistory(false);
    }
  }, []);

  const loadModelMetrics = useCallback(async (symbol) => {
    const request = ++requestRef.current.metrics;
    try {
      const metrics = await getModelMetrics(symbol);
      if (requestRef.current.metrics === request && selectedSymbolRef.current === symbol) setMetricsData(metrics);
    } catch (error) {
      if (requestRef.current.metrics === request && selectedSymbolRef.current === symbol) setMetricsData(null);
      console.warn('Model evaluation unavailable:', error.message);
    }
  }, []);

  const loadVerification = useCallback(async (symbol, limit) => {
    const request = ++requestRef.current.verification;
    setLoadingVerification(true);
    setVerificationError(null);
    try {
      const result = await getPredictionVerification(symbol, limit);
      if (requestRef.current.verification === request && selectedSymbolRef.current === symbol) {
        setVerificationData(result);
      }
    } catch (error) {
      if (requestRef.current.verification === request && selectedSymbolRef.current === symbol) {
        setVerificationError(error.message || 'Verification unavailable');
        setVerificationData(null);
      }
    } finally {
      if (requestRef.current.verification === request && selectedSymbolRef.current === symbol) {
        setLoadingVerification(false);
      }
    }
  }, []);

  const runPrediction = useCallback(async (symbol) => {
    const request = ++requestRef.current.prediction;
    setPredicting(true);
    setForecastError(null);
    try {
      const result = await getPrediction(symbol, 'stationary-return-v1');
      if (requestRef.current.prediction === request && selectedSymbolRef.current === symbol) {
        setPrediction(result);
        return true;
      }
      return false;
    } catch (error) {
      if (requestRef.current.prediction === request && selectedSymbolRef.current === symbol) {
        setForecastError(error.message || 'Prediction unavailable');
        setPrediction(null);
      }
      return false;
    } finally {
      if (requestRef.current.prediction === request && selectedSymbolRef.current === symbol) setPredicting(false);
    }
  }, []);

  const retryAll = useCallback(async () => {
    triggerHaptic('impact');
    await checkBackendHealth();
    loadStockInfo(selectedSymbol);
    loadStockHistory(selectedSymbol, period);
    loadModelMetrics(selectedSymbol);
    runPrediction(selectedSymbol);
    loadVerification(selectedSymbol, verifyLimit);
  }, [
    checkBackendHealth,
    loadStockInfo,
    loadStockHistory,
    loadModelMetrics,
    runPrediction,
    loadVerification,
    selectedSymbol,
    period,
    verifyLimit,
  ]);

  useEffect(() => {
    checkBackendHealth();
    const healthTimer = setInterval(checkBackendHealth, 45_000);
    return () => clearInterval(healthTimer);
  }, [checkBackendHealth]);

  useEffect(() => {
    setStockInfo(null);
    setStockQuote(null);
    setMetricsData(null);
    setPrediction(null);
    setVerificationData(null);
    setVerificationError(null);
    setForecastError(null);
    setLoadingInfo(true);
    loadStockInfo(selectedSymbol);
    loadModelMetrics(selectedSymbol);
    runPrediction(selectedSymbol);
    return () => {
      requestRef.current.info += 1;
      requestRef.current.metrics += 1;
      requestRef.current.prediction += 1;
    };
  }, [selectedSymbol, loadStockInfo, loadModelMetrics, runPrediction]);

  useEffect(() => {
    setLoadingVerification(true);
    loadVerification(selectedSymbol, verifyLimit);
    return () => {
      requestRef.current.verification += 1;
    };
  }, [selectedSymbol, verifyLimit, loadVerification]);

  useEffect(() => {
    setHistoryData([]);
    setChartError(null);
    setLoadingHistory(true);
    loadStockHistory(selectedSymbol, period);
    return () => { requestRef.current.history += 1; };
  }, [selectedSymbol, period, loadStockHistory]);

  useEffect(() => {
    let active = true;
    setStockQuote(null);
    const fetchQuote = async () => {
      try {
        const quote = await getStockQuote(selectedSymbol);
        if (active && selectedSymbolRef.current === selectedSymbol) setStockQuote(quote);
      } catch (error) {
        if (active) console.warn('Quote update unavailable:', error.message);
      }
    };
    fetchQuote();
    const intervalId = setInterval(fetchQuote, 20_000);
    return () => {
      active = false;
      clearInterval(intervalId);
    };
  }, [selectedSymbol]);

  const handleSelectSymbol = (symbol) => {
    if (symbol !== selectedSymbol) {
      setStockInfo(null);
      setStockQuote(null);
      setHistoryData([]);
      setMetricsData(null);
      setPrediction(null);
      setVerificationData(null);
      setChartError(null);
      setForecastError(null);
      setVerificationError(null);
      setLoadingInfo(true);
      setLoadingHistory(true);
      setSelectedSymbol(symbol);
    }
  };

  const handlePeriodChange = (nextPeriod) => {
    if (nextPeriod === period) return;
    setHistoryData([]);
    setChartError(null);
    setLoadingHistory(true);
    setPeriod(nextPeriod);
  };

  const latestCandle = historyData.length > 0 ? historyData[historyData.length - 1] : null;
  const prevCandle = historyData.length > 1 ? historyData[historyData.length - 2] : null;
  const reliabilityObj = verificationData?.v3_reliability_score || verificationData?.reliability_score;
  const tabItemsWithBadges = WORKSPACE_TABS.map((t) =>
    t.id === 'track_record' && reliabilityObj?.overall_score != null
      ? { ...t, badge: `${Math.round(reliabilityObj.overall_score)} ${reliabilityObj.grade}` }
      : t
  );

  return (
    <div className="app-shell" id="top">
      <Navbar
        currentSymbol={selectedSymbol}
        onSelectSymbol={handleSelectSymbol}
        onOpenArchitecture={() => setIsArchitectureOpen(true)}
        onOpenGuide={() => setIsGuideOpen(true)}
        marketStatus={stockQuote?.market_status || healthMarketStatus || 'UNKNOWN'}
        backendStatus={backendStatus}
      />

      <main className="dashboard-main">
        {/* Global Backend Diagnostic Banner */}
        {backendStatus === 'offline' && (
          <div className="api-status-banner" role="alert">
            <div className="api-status-banner-copy">
              <AlertTriangle size={18} />
              <div>
                <strong>
                  {backendIssue?.suspended
                    ? 'Backend Host Suspended (HTTP 503)'
                    : 'Backend API Connection Offline'}
                </strong>
                <p>
                  {backendIssue?.message ||
                    'Unable to reach the FastAPI ML backend. Live quotes, candlestick charts, and model forecasts require an active API server.'}
                </p>
              </div>
            </div>
            <button type="button" className="btn-secondary" onClick={retryAll}>
              <RefreshCw size={14} />
              <span>Retry All Feeds</span>
            </button>
          </div>
        )}

        {/* Persistent Equity Context Hero */}
        <motion.div
          ref={heroRef}
          className="dashboard-section"
          initial={{ opacity: 1, y: 7 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.34, ease: 'easeOut' }}
          key={`hero-${selectedSymbol}`}
        >
          <StockHeader
            info={stockInfo}
            quote={stockQuote}
            latestCandle={latestCandle}
            prevCandle={prevCandle}
            symbol={selectedSymbol}
            loading={loadingInfo && !stockQuote && !latestCandle}
          />
        </motion.div>

        {/* Structured 3-Workspace ReactBits Navigation */}
        <PillSegmentedControl
          items={tabItemsWithBadges}
          activeId={activeWorkspace}
          onChange={(id) => setActiveWorkspace(id)}
          layoutGroup="main-workspace-tabs"
          ariaLabel="StockSense AI Workspaces"
        />

        {/* WORKSPACE 1: Overview, Candlestick Chart & Multi-Model Forecast */}
        {activeWorkspace === 'overview' && (
          <div className="workspace-panel" role="tabpanel" aria-label="Overview and Forecast">
            <div className="workspace-summary-strip">
              <div className="strip-left-group">
                <span className="strip-label">ACTIVE ENGINES</span>
                <strong>V3 Attentive Ensemble + Production CNN-LSTM V1 (30-Day Window → Next Close)</strong>
                {reliabilityObj?.overall_score != null && (
                  <button
                    type="button"
                    onClick={() => {
                      triggerHaptic('tab');
                      setActiveWorkspace('track_record');
                    }}
                    className="strip-trust-badge"
                    style={{
                      color: reliabilityObj.color,
                      borderColor: `${reliabilityObj.color}40`,
                      backgroundColor: `${reliabilityObj.color}14`,
                      cursor: 'pointer',
                    }}
                  >
                    <ShieldCheck size={12} />
                    Trust {Math.round(reliabilityObj.overall_score)}/100 ({reliabilityObj.grade})
                  </button>
                )}
              </div>
              <div className="strip-actions">
                <button
                  type="button"
                  className="strip-link-btn"
                  onClick={() => {
                    triggerHaptic('tab');
                    setActiveWorkspace('track_record');
                  }}
                >
                  <ShieldCheck size={13} />
                  Verify Past Results →
                </button>
                <button
                  type="button"
                  className="strip-link-btn"
                  onClick={() => {
                    triggerHaptic('tab');
                    setActiveWorkspace('explainability');
                  }}
                >
                  <Activity size={13} />
                  Feature Drivers →
                </button>
              </div>
            </div>

            <motion.div
              className="dashboard-section"
              initial={{ opacity: 0.92, y: 5 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25 }}
            >
              <Suspense
                fallback={
                  <section className="fintech-card chart-card chart-state" aria-busy="true" role="status">
                    Preparing OHLC chart…
                  </section>
                }
              >
                <StockChart
                  historyData={historyData}
                  period={period}
                  onPeriodChange={handlePeriodChange}
                  loading={loadingHistory}
                  error={chartError}
                  onRetry={() => loadStockHistory(selectedSymbol, period)}
                />
              </Suspense>
            </motion.div>

            <motion.div
              className="dashboard-section"
              initial={{ opacity: 0.92, y: 5 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.28 }}
            >
              <ForecastPanel
                prediction={prediction}
                verification={verificationData}
                onRunPrediction={() => runPrediction(selectedSymbol)}
                onOpenTrackRecord={() => setActiveWorkspace('track_record')}
                predicting={predicting}
                error={forecastError}
                onRetry={() => runPrediction(selectedSymbol)}
                symbol={selectedSymbol}
              />
            </motion.div>
          </div>
        )}

        {/* WORKSPACE 2: Unified Out-of-Time Verification, Trust Score & Research Archive */}
        {activeWorkspace === 'track_record' && (
          <div className="workspace-panel" role="tabpanel" aria-label="Track Record and Verification">
            <motion.div
              className="dashboard-section"
              initial={{ opacity: 0.94, y: 5 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.24 }}
            >
              <ErrorBoundary title="Previous Predicted Results & Reliability Ledger">
                <Suspense
                  fallback={
                    <section className="fintech-card verification-card" role="status" aria-busy="true">
                      Loading out-of-time prediction verification & reliability score…
                    </section>
                  }
                >
                  <VerificationLedgerPanel
                    symbol={selectedSymbol}
                    verification={verificationData}
                    loading={loadingVerification}
                    error={verificationError}
                    limit={verifyLimit}
                    onLimitChange={setVerifyLimit}
                    onRetry={() => loadVerification(selectedSymbol, verifyLimit)}
                  />
                </Suspense>
              </ErrorBoundary>
            </motion.div>

            {/* Collapsible Deep Research Logs (Keeps main Track Record clutter-free) */}
            <section className="fintech-card research-archive-card">
              <button
                type="button"
                className="research-archive-toggle"
                aria-expanded={showDeepArchive}
                onClick={() => {
                  triggerHaptic('selection');
                  setShowDeepArchive((prev) => !prev);
                }}
              >
                <div className="archive-toggle-copy">
                  <span className="section-index" style={{ marginBottom: '2px' }}>ACADEMIC AUDIT & HISTORICAL FOLDS</span>
                  <strong>Explore Walk-Forward Fold Archives & Legacy Validation Matrix ({selectedSymbol.replace('.NS', '')})</strong>
                  <small>Contains historical 2020–2026 walk-forward replays, 6-feature legacy benchmarks, and EXP-05/06 prospective logs.</small>
                </div>
                <span className="archive-toggle-pill">
                  <History size={14} />
                  <span>{showDeepArchive ? 'Hide Archive' : 'Open Archive'}</span>
                  {showDeepArchive ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                </span>
              </button>

              {showDeepArchive && (
                <div className="research-archive-body">
                  <div className="dashboard-section">
                    <ErrorBoundary title="Historical Walk-Forward Explorer">
                      <Suspense
                        fallback={
                          <section className="fintech-card" style={{ padding: '24px' }} role="status" aria-busy="true">
                            Loading historical walk-forward predictions…
                          </section>
                        }
                      >
                        <HistoricalPredictionExplorer symbol={selectedSymbol} />
                      </Suspense>
                    </ErrorBoundary>
                  </div>

                  <div className="dashboard-section">
                    <ErrorBoundary title="Legacy 6-Feature Held-Out Benchmark">
                      <Suspense fallback={null}>
                        <BenchmarkMatrix metricsData={metricsData} symbol={selectedSymbol} />
                      </Suspense>
                    </ErrorBoundary>
                  </div>

                  {selectedSymbol.trim().toUpperCase() === 'RELIANCE.NS' && (
                    <>
                      <div className="dashboard-section">
                        <ErrorBoundary title="Prospective EXP-05/06 Track Record">
                          <Suspense fallback={null}>
                            <ForecastAccuracyPanel symbol={selectedSymbol} />
                          </Suspense>
                        </ErrorBoundary>
                      </div>
                      <div className="dashboard-section">
                        <ErrorBoundary title="Prospective Research Model Comparison">
                          <Suspense fallback={null}>
                            <ResearchComparisonPanel symbol={selectedSymbol} />
                          </Suspense>
                        </ErrorBoundary>
                      </div>
                    </>
                  )}
                </div>
              )}
            </section>
          </div>
        )}

        {/* WORKSPACE 3: AI Brain, Live Feature Sensitivity & Paper Architecture */}
        {activeWorkspace === 'explainability' && (
          <div className="workspace-panel" role="tabpanel" aria-label="AI Brain and Explainability">
            <div className="dashboard-section">
              <ErrorBoundary title="Feature Sensitivity Analysis">
                <Suspense
                  fallback={
                    <section className="fintech-card explainability-card" role="status" aria-busy="true">
                      Preparing feature sensitivity analysis…
                    </section>
                  }
                >
                  <FeatureExplainabilityPanel symbol={selectedSymbol} />
                </Suspense>
              </ErrorBoundary>
            </div>

            <div className="dashboard-section">
              <ErrorBoundary title="Neural Architecture & Ablation Visualizer">
                <Suspense
                  fallback={
                    <section className="fintech-card cnn-lstm-explainer-card" role="status" aria-busy="true">
                      Loading neural architecture visualizer…
                    </section>
                  }
                >
                  <CnnLstmExplainer />
                </Suspense>
              </ErrorBoundary>
            </div>
          </div>
        )}
      </main>

      <footer className="site-footer">
        <div>
          <strong>StockSense AI</strong>
          <span>Academic market research · {new Date().getFullYear()}</span>
        </div>
        <div>
          <span>FastAPI research service</span>
          <span>Yahoo Finance market feed</span>
          <span>CNN–LSTM & GRU models</span>
        </div>
      </footer>

      <Suspense fallback={null}>
        <ArchitectureModal isOpen={isArchitectureOpen} onClose={() => setIsArchitectureOpen(false)} />
        <PlainEnglishGuideModal isOpen={isGuideOpen} onClose={() => setIsGuideOpen(false)} />
      </Suspense>
    </div>
  );
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '') + '/api';

export class ApiError extends Error {
  constructor(message, { status = 0, isBackendOffline = false, isBackendSuspended = false } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.isBackendOffline = isBackendOffline;
    this.isBackendSuspended = isBackendSuspended;
  }
}

/**
 * Performs a fetch with a clean timeout and normalized upstream outage detection.
 */
async function apiFetch(url, fallbackMessage, timeoutMs = 25000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res;
  try {
    res = await fetch(url, { signal: controller.signal });
  } catch (err) {
    clearTimeout(timer);
    if (err?.name === 'AbortError') {
      throw new ApiError('Request timed out while waiting for the StockSense backend API.', {
        status: 504,
        isBackendOffline: true,
      });
    }
    throw new ApiError('Unable to reach the StockSense backend API. Ensure the FastAPI server is running or hosting is active.', {
      status: 0,
      isBackendOffline: true,
    });
  } finally {
    clearTimeout(timer);
  }

  if (!res.ok) {
    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    let detail = '';
    if (contentType.includes('application/json')) {
      try {
        const data = await res.json();
        if (data?.detail) {
          detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
        } else if (data?.message) {
          detail = data.message;
        }
      } catch (_) {
        // Ignore malformed JSON
      }
    } else {
      try {
        const text = await res.text();
        if (/service suspended/i.test(text)) {
          throw new ApiError(
            'Live backend host is currently suspended (HTTP 503). Resume the Render service or run the FastAPI backend locally to restore live feeds.',
            { status: 503, isBackendOffline: true, isBackendSuspended: true }
          );
        }
        if (/just a moment|cloudflare/i.test(text) || res.status === 429) {
          throw new ApiError(
            'Upstream API gateway rate-limited or challenged the request (HTTP 429). Backend host may be inactive or throttled.',
            { status: res.status, isBackendOffline: true }
          );
        }
        if (res.status === 502 || res.status === 504) {
          throw new ApiError(
            `Backend gateway unavailable (HTTP ${res.status}). The FastAPI server may be starting up or offline.`,
            { status: res.status, isBackendOffline: true }
          );
        }
      } catch (inner) {
        if (inner instanceof ApiError) throw inner;
      }
    }
    throw new ApiError(detail || fallbackMessage || `Request failed with status ${res.status}`, {
      status: res.status,
      isBackendOffline: res.status === 502 || res.status === 504,
    });
  }

  return res.json();
}

export async function searchStocks(query = '') {
  return apiFetch(`${API_BASE}/stocks/search?q=${encodeURIComponent(query)}`, 'Unable to search equities');
}

export async function getStockInfo(symbol) {
  return apiFetch(`${API_BASE}/stocks/${encodeURIComponent(symbol)}/info`, `Failed to load company profile for ${symbol}`);
}

export async function getStockHistory(symbol, period = '1y') {
  return apiFetch(`${API_BASE}/stocks/${encodeURIComponent(symbol)}/history?period=${period}`, `Failed to load historical data for ${symbol}`);
}

export async function getPrediction(symbol, pipelineVersion = 'stationary-return-v1') {
  const queryParam = pipelineVersion ? `?pipeline_version=${encodeURIComponent(pipelineVersion)}` : '';
  return apiFetch(`${API_BASE}/predictions/${encodeURIComponent(symbol)}/latest${queryParam}`, `Inference not available for ${symbol}`);
}

export async function getPredictionVerification(symbol, limit = 45) {
  const params = limit ? `?limit=${encodeURIComponent(limit)}` : '';
  return apiFetch(`${API_BASE}/predictions/${encodeURIComponent(symbol)}/verification${params}`, `Prediction verification unavailable for ${symbol}`);
}

export async function getMultiModelComparison(symbol) {
  return apiFetch(`${API_BASE}/predictions/${encodeURIComponent(symbol)}/multi-model`, `Multi-model forecast unavailable for ${symbol}`);
}

export async function getModelMetrics(symbol) {
  return apiFetch(`${API_BASE}/models/${encodeURIComponent(symbol)}/metrics`, `Evaluation metrics not available for ${symbol}`);
}

export async function getStockQuote(symbol) {
  return apiFetch(`${API_BASE}/stocks/${encodeURIComponent(symbol)}/quote`, `Failed to fetch quote for ${symbol}`);
}

export async function getAvailableModels() {
  return apiFetch(`${API_BASE}/models`, 'Failed to fetch available models');
}

export async function getSystemHealth() {
  return apiFetch(`${API_BASE}/system/health`, 'System health check failed', 10000);
}

export async function getFeatureSensitivity(symbol) {
  return apiFetch(`${API_BASE}/models/${encodeURIComponent(symbol)}/explainability`, `Feature sensitivity unavailable for ${symbol}`);
}

export async function getResearchModelComparison(symbol = 'RELIANCE.NS') {
  return apiFetch(`${API_BASE}/research/model-comparison?symbol=${encodeURIComponent(symbol)}`, `Research model comparison unavailable for ${symbol}`);
}

export async function getChallengerPrediction(symbol = 'RELIANCE.NS') {
  return apiFetch(`${API_BASE}/research/challenger-prediction/${encodeURIComponent(symbol)}`, `V2 Challenger prediction unavailable for ${symbol}`);
}

export async function getLatestForecast(symbol = 'RELIANCE.NS') {
  return apiFetch(`${API_BASE}/research/latest-forecast?symbol=${encodeURIComponent(symbol)}`, `Latest forecast unavailable for ${symbol}`);
}

export async function getExp06Comparison(symbol = 'RELIANCE.NS') {
  return apiFetch(`${API_BASE}/research/exp06-comparison?symbol=${encodeURIComponent(symbol)}`, `EXP-06 model comparison unavailable for ${symbol}`);
}

export async function getForecastAccuracy(symbol = 'RELIANCE.NS', options = {}) {
  const { limit, includeHistorical = true } = options;
  const params = new URLSearchParams({ symbol });
  if (limit) params.set('limit', limit);
  if (includeHistorical !== undefined) params.set('include_historical', String(includeHistorical));

  return apiFetch(`${API_BASE}/research/forecast-accuracy?${params}`, `Forecast accuracy track record unavailable for ${symbol}`);
}

export async function getHistoricalPredictions(symbol = 'RELIANCE.NS', options = {}) {
  const { experiment, modelName, fold, startDate, endDate, limit } = options;
  const params = new URLSearchParams({ symbol });
  if (experiment) params.set('experiment', experiment);
  if (modelName) params.set('model_name', modelName);
  if (fold) params.set('fold', fold);
  if (startDate) params.set('start_date', startDate);
  if (endDate) params.set('end_date', endDate);
  if (limit) params.set('limit', String(limit));

  return apiFetch(`${API_BASE}/research/historical-predictions?${params}`, `Historical predictions unavailable for ${symbol}`);
}



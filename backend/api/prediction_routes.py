from fastapi import APIRouter, HTTPException, Query
from typing import List, Dict, Any, Optional
from pathlib import Path
import pandas as pd
from backend.services.prediction_service import PredictionService, StaleMarketDataError
from backend.schemas.prediction import PredictionResponse, ModelMetricsResponse
from backend.services.explainability_service import explainability_service
from backend.services.verification_service import verification_service
from backend.services import price_service as price
from backend.services import price_records
from fastapi.responses import JSONResponse
from typing import Literal

router = APIRouter(tags=["Predictions & Models"])
pred_service = PredictionService()
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_CSV = PROJECT_ROOT / "experiments" / "results.csv"
if not RESULTS_CSV.exists():
    RESULTS_CSV = Path("experiments/results.csv")

@router.get("/dashboard/{symbol}")
def dashboard(symbol: str):
    return price.dashboard(symbol.upper())


@router.get("/predict/{symbol}", response_model=PredictionResponse, summary="Predict Next Trading Day Close")
@router.get("/predictions/{symbol}/latest", response_model=PredictionResponse, summary="Latest Prediction")
@router.post("/predictions/{symbol}", response_model=PredictionResponse, summary="Execute Prediction")
def get_prediction(symbol: str, pipeline_version: Optional[str] = None):
    """
    Executes CNN-LSTM inference on the latest 30 COMPLETED trading days to forecast
    the next trading day's closing price.
    Supports versioned inference via pipeline_version parameter ('legacy' or 'stationary-return-v1').
    """
    try:
        if pipeline_version == price.VERSION:
            return JSONResponse(price.forecast(symbol.upper()))
        return pred_service.get_prediction(symbol, pipeline_version=pipeline_version)
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except FileNotFoundError as fe:
        raise HTTPException(status_code=404, detail=str(fe))
    except StaleMarketDataError as stale:
        raise HTTPException(status_code=503, detail=str(stale))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error for '{symbol}': {str(e)}")


@router.get("/predictions/{symbol}/records", summary="Pre-session price forecasts and their observed outcomes")
def prospective_records(symbol: str, inputs: bool = False):
    return price_records.history(symbol.upper(), inputs)


@router.get("/predictions/{symbol}/verification", summary="Historical evaluation by pipeline")
def get_prediction_verification(
    symbol: str,
    pipeline_version: Optional[Literal["cnn-lstm-price-v1", "stationary-return-v1"]] = None,
    limit: Optional[int] = Query(45, ge=5, le=180, description="Number of most recent post-cutoff sessions to verify")
):
    """
    Runs strictly causal rolling verification over completed sessions after the model's
    training cutoff, returning verified predicted-vs-actual closes, V3 vs V1 vs Naive comparison,
    and an auditable 0-100 Reliability & Trust Score.
    """
    try:
        if pipeline_version == price.VERSION:
            report = price.report(symbol.upper())
            return {"pipeline_version": price.VERSION, "scope":"held_out", "ledger": report["ledger"][-limit:]}
        return verification_service.get_verification_ledger(symbol, limit=limit)
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except FileNotFoundError as fe:
        raise HTTPException(status_code=404, detail=str(fe))
    except StaleMarketDataError as stale:
        raise HTTPException(status_code=503, detail=str(stale))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Verification error for '{symbol}': {str(e)}")


@router.get("/predictions/{symbol}/multi-model", summary="Compare V3 Attentive Ensemble vs Production V1 vs Naive")
def get_multi_model_forecast_comparison(symbol: str):
    """
    Returns synchronized next-session forecasts and 45-day post-cutoff benchmark summaries
    comparing StockSense V3 Attentive Ensemble, Production CNN-LSTM V1, and Naive Persistence
    for all 5 supported NSE equities (TCS, RELIANCE, INFY, HDFCBANK, ICICIBANK).
    """
    try:
        v1_pred = pred_service.get_prediction(symbol, pipeline_version="stationary-return-v1")
        ver = verification_service.get_verification_ledger(symbol, limit=45)
        if not ver.get("supported"):
            return ver
        return {
            "symbol": ver["symbol"],
            "supported": True,
            "target_date": v1_pred.get("target_date"),
            "latest_completed_session": v1_pred.get("latest_completed_session"),
            "last_close": v1_pred.get("last_close"),
            "training_cutoff": ver.get("training_cutoff"),
            "sample_count": ver.get("sample_count"),
            "v1_next_forecast": {
                "predicted_close": v1_pred.get("predicted_close"),
                "expected_change": v1_pred.get("expected_change"),
                "expected_change_pct": v1_pred.get("expected_change_pct"),
                "direction": v1_pred.get("direction"),
                "architecture": v1_pred.get("architecture"),
            },
            "v3_next_forecast": ver.get("v3_next_forecast"),
            "models_comparison": ver.get("models_comparison", []),
            "reliability_score": ver.get("reliability_score"),
            "v3_reliability_score": ver.get("v3_reliability_score"),
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except FileNotFoundError as fe:
        raise HTTPException(status_code=404, detail=str(fe))
    except StaleMarketDataError as stale:
        raise HTTPException(status_code=503, detail=str(stale))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multi-model comparison error for '{symbol}': {str(e)}")

@router.get("/models", response_model=List[Dict[str, Any]], summary="List Pretrained Model Weights")
def list_models():
    """
    List trained model versions and saved architectures across all supported large caps.
    """
    return pred_service.list_models()

@router.get("/models/{symbol}/explainability", summary="Explain current stationary model input sensitivity")
def get_model_explainability(symbol: str):
    """
    Computes live input sensitivity for the stationary model using the latest 30
    completed sessions. This is a perturbation diagnostic, not causal attribution.
    """
    try:
        return explainability_service.get_stationary_feature_sensitivity(symbol)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except FileNotFoundError as fe:
        raise HTTPException(status_code=404, detail=str(fe))
    except StaleMarketDataError as stale:
        raise HTTPException(status_code=503, detail=str(stale))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explainability error for '{symbol}': {str(e)}")

@router.get("/models/{symbol}/metrics", response_model=ModelMetricsResponse, summary="Get Model Test Metrics")
def get_model_metrics(symbol: str, pipeline_version: Optional[Literal["cnn-lstm-price-v1", "legacy"]] = None,
                      study: Literal["current", "paper"] = "current"):
    """
    Returns comparative evaluation metrics (Naive vs LSTM vs CNN-LSTM)
    and test-set actual vs predicted trajectory from offline evaluation.
    """
    if pipeline_version == price.VERSION:
        return JSONResponse(price.report(symbol.upper(), study))
    try:
        return pred_service.get_model_metrics(symbol)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/benchmark/experiments", summary="Get Full Empirical Experiment Matrix")
def get_benchmark_experiments():
    """
    Returns the systematic empirical results matrix and ablation studies from experiments/results.csv.
    """
    if not RESULTS_CSV.exists():
        return []
    try:
        df = pd.read_csv(RESULTS_CSV)
        # Clean NaN values for JSON serialization
        df = df.where(pd.notnull(df), None)
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read benchmark results: {str(e)}")


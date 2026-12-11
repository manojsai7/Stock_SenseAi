"""
Hugging Face Spaces (Gradio SDK, Free CPU Basic 16 GB RAM) Entrypoint.
Mounts a lightweight Gradio research console onto the full StockSense AI FastAPI backend
so both the HF Space UI (/) and all REST API routes (/api/*) run on port 7860 at zero cost.
"""

import os

# Keep runtime caches inside writable /tmp on sandboxed Spaces containers
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("KERAS_HOME", "/tmp/.keras")
os.environ.setdefault("PREDICTION_PIPELINE_VERSION", "stationary-return-v1")
os.environ.setdefault("ENVIRONMENT", "production")

import gradio as gr
import uvicorn

from backend.main import app as fastapi_app
from backend.core.config import settings
from backend.services.market_status_service import market_status_service
from backend.services.prediction_service import PredictionService

pred_service = PredictionService()


def quick_forecast(symbol: str) -> str:
    try:
        res = pred_service.get_prediction(symbol, pipeline_version="stationary-return-v1")
        return (
            f"Symbol: {res['symbol']}\n"
            f"Completed Session: {res['latest_completed_session']} (Close: ₹{res['last_close']:.2f})\n"
            f"Target Session: {res['target_date']}\n"
            f"Predicted Close: ₹{res['predicted_close']:.2f} ({res['expected_change_pct']:+.2f}% / {res['direction']})\n"
            f"Data Status: {res['data_status']} ({res['data_provider_source']})"
        )
    except Exception as exc:
        return f"Forecast notice for {symbol}: {exc}"


with gr.Blocks(title="StockSense AI — ML Research Backend") as demo:
    gr.Markdown(
        "# StockSense AI — Research Backend & API Server\n"
        "This Hugging Face Gradio Space hosts the FastAPI ML inference engine (`stationary-return-v1`), "
        "explainability service, and prospective research evaluation routes (`/api/*`).\n\n"
        f"- **Market Status:** `{market_status_service.get_market_status()}`\n"
        "- **Swagger API Docs:** `/docs`\n"
        "- **Health Probe:** `/api/system/health`"
    )
    with gr.Row():
        symbol_dd = gr.Dropdown(
            choices=["TCS.NS", "RELIANCE.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS"],
            value="RELIANCE.NS",
            label="NSE Equity",
        )
        run_btn = gr.Button("Run Quick Forecast Check", variant="primary")
    output_box = gr.Textbox(label="Next-Session Model Output", lines=6)
    run_btn.click(fn=quick_forecast, inputs=symbol_dd, outputs=output_box)


# Remove FastAPI's fallback JSON "/" route so Gradio owns "/" while /api/* stays intact
fastapi_app.router.routes = [
    r for r in fastapi_app.router.routes if getattr(r, "path", None) != "/"
]
app = gr.mount_gradio_app(fastapi_app, demo, path="/")


if __name__ == "__main__":
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)

"""
Hugging Face Spaces (Gradio SDK) Entrypoint.
Mounts a lightweight Gradio research console onto the full StockSense AI FastAPI backend
so both the HF Space UI (/) and all REST API routes (/api/*) run on port 7860 at zero cost.
"""

import os
from pathlib import Path

# Keep runtime caches inside writable /tmp on sandboxed Spaces containers
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("KERAS_HOME", "/tmp/.keras")
os.environ.setdefault("PREDICTION_PIPELINE_VERSION", "stationary-return-v1")
os.environ.setdefault("ENVIRONMENT", "production")
# Disable Gradio 5 Node.js SSR subprocess so Uvicorn owns port 7860 cleanly
os.environ["GRADIO_SSR_MODE"] = "False"

try:
    import spaces  # Must be imported before gradio on Hugging Face ZeroGPU Spaces
except ImportError:
    spaces = None

import gradio as gr
import uvicorn

from backend.main import app as fastapi_app
from backend.services.market_status_service import market_status_service
from backend.services.prediction_service import PredictionService


def _ensure_hf_lfs_hydrated() -> None:
    """
    In Hugging Face Spaces fast-rebuilds, Xet/LFS-tracked binaries (.keras, .pkl) can
    occasionally remain as ~130-byte pointer stubs. Hydrate any stub via huggingface_hub
    before ModelRegistry validates SHA-256 checksums.
    """
    space_id = os.getenv("SPACE_ID")
    if not space_id:
        return
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return

    project_root = Path(__file__).resolve().parent
    for folder in ("models_storage", "models_storage_stationary", "models_storage_v2", "models_storage_v3"):
        target_dir = project_root / folder
        if not target_dir.exists():
            continue
        for artifact in target_dir.rglob("*"):
            if artifact.is_file() and artifact.suffix in {".keras", ".pkl"}:
                try:
                    size = artifact.stat().st_size
                    is_stub = size < 220
                    if not is_stub and size < 2048:
                        head = artifact.read_bytes()[:32]
                        is_stub = head.startswith(b"version https://git-lfs")
                    if is_stub:
                        rel_path = artifact.relative_to(project_root).as_posix()
                        artifact.unlink(missing_ok=True)
                        hf_hub_download(
                            repo_id=space_id,
                            repo_type="space",
                            filename=rel_path,
                            local_dir=str(project_root),
                        )
                except Exception as exc:
                    print(f"[HF-HYDRATE] Notice for {artifact.name}: {exc}")


_ensure_hf_lfs_hydrated()
pred_service = PredictionService()


def _run_quick_forecast(symbol: str) -> str:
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


quick_forecast = spaces.GPU(_run_quick_forecast) if spaces is not None else _run_quick_forecast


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
    _ensure_hf_lfs_hydrated()
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)

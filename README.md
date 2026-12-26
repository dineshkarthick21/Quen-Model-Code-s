# Qwen Local Chat

A local web chat application and inference toolkit for the `Qwen/Qwen3-0.6B` model. The Python server serves the frontend and runs inference directly from `models/Qwen3-0.6B` on CUDA or CPU — no external inference API is required.

## Project Structure

- `app.py` — Local HTTP server (`127.0.0.1:8000`) serving the web UI and JSON API.
- `web/` — Frontend assets (`index.html`, `styles.css`, `app.js`).
- `download_model.py` — Downloads `Qwen/Qwen3-0.6B` from Hugging Face into `models/Qwen3-0.6B`.
- `airllm_inference.py` — Standalone CUDA inference script using AirLLM with 4-bit layer-by-layer compression.
- `start.bat` — Windows launcher for `app.py` using the local `venv`.
- `requirements.txt` — Core Python dependencies (`torch`, `transformers`).
- `LICENSE` — MIT License.

## Setup

1. Create and activate a Python virtual environment (Windows PowerShell):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. Install PyTorch appropriate for your machine (CPU or CUDA), then install the remaining dependencies:
   ```powershell
   pip install -r requirements.txt
   pip install huggingface_hub
   ```
3. Download the model weights into `models/Qwen3-0.6B` (the `models/` directory is ignored by Git):
   ```powershell
   .\venv\Scripts\python.exe download_model.py
   ```

## Run the Web Chat

Start the local server with:

```powershell
.\venv\Scripts\python.exe app.py
```

Or double-click `start.bat` on Windows. Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

- First startup loads the model into memory (GPU if CUDA is available, otherwise CPU); the UI displays when the model is ready.
- The server binds to `127.0.0.1` so it is accessible only from this machine.
- Default reply limit is `256` tokens (configurable in `web/app.js`, capped at `512` in `app.py`).
- Stop the server with `Ctrl+C`.

### Local API Endpoints

- `GET /api/status` — Returns model load status (`loading`, `ready`, or `error`), model name, device, and error details.
- `POST /api/chat` — Accepts `{ "messages": [...], "max_new_tokens": 256 }` and returns `{ "reply": "..." }`.

## AirLLM 4-Bit Inference (Optional, NVIDIA GPU)

`airllm_inference.py` demonstrates layer-by-layer 4-bit quantized inference on CUDA GPUs:

```powershell
pip install airllm bitsandbytes torch transformers accelerate
.\venv\Scripts\python.exe airllm_inference.py
```

On the first run, AirLLM splits and compresses the checkpoint into per-layer shards on disk; subsequent runs reuse those cached shards.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

# Qwen Local Chat

A small, local web chat for the downloaded `Qwen/Qwen3-0.6B` model. The Python server serves the frontend and runs inference directly from `models/Qwen3-0.6B`; it does not call a hosted inference API.

## Run on Windows

The project already has a `venv` environment. Start the server with:

```powershell
.\venv\Scripts\python.exe app.py
```

Or double-click `start.bat`. Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). The first startup loads the model and can take a little while; the page shows when it is ready. Stop the server with `Ctrl+C`.

If creating a new environment, install PyTorch appropriate for your machine first, then install `requirements.txt`. Keep the model files under `models/Qwen3-0.6B`.

The server binds to `127.0.0.1` so it is accessible only from this computer. The default generation limit is 256 tokens per reply and can be adjusted in `web/app.js`.

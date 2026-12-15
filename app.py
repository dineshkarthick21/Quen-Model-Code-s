import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"
WEB_DIR = ROOT / "web"
HOST = "127.0.0.1"
PORT = 8000
MAX_NEW_TOKENS = 512
MAX_REQUEST_BYTES = 64 * 1024

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


class ModelService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._status = "loading"
        self._error: str | None = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        try:
            if not (MODEL_DIR / "config.json").is_file() or not (
                MODEL_DIR / "model.safetensors"
            ).is_file():
                raise FileNotFoundError(
                    f"Model files were not found in {MODEL_DIR}. Run download_model.py first."
                )

            logging.info("Loading Qwen3-0.6B from %s on %s", MODEL_DIR, self._device)
            tokenizer = AutoTokenizer.from_pretrained(
                str(MODEL_DIR), local_files_only=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                str(MODEL_DIR),
                local_files_only=True,
                torch_dtype="auto",
            )
            if self._device == "cuda" and not torch.cuda.is_bf16_supported():
                model.to(self._device, dtype=torch.float16)
            else:
                model.to(self._device)
            model.eval()

            with self._state_lock:
                self._tokenizer = tokenizer
                self._model = model
                self._status = "ready"
            logging.info("Qwen3-0.6B is ready")
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            with self._state_lock:
                self._status = "error"
                self._error = message
            logging.exception("Could not load the local model")

    def status(self) -> dict[str, str | None]:
        with self._state_lock:
            return {
                "status": self._status,
                "model": "Qwen3-0.6B",
                "device": self._device,
                "error": self._error,
            }

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> str:
        with self._lock:
            with self._state_lock:
                status = self._status
                error = self._error
                model = self._model
                tokenizer = self._tokenizer

            if status != "ready" or model is None or tokenizer is None:
                detail = error or "The model is still loading."
                raise RuntimeError(detail)

            model_inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=False,
            )
            input_ids = model_inputs["input_ids"].to(self._device)

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.eos_token_id,
                )

            answer_ids = output_ids[0, input_ids.shape[-1] :]
            return tokenizer.decode(answer_ids, skip_special_tokens=True).strip()


model_service = ModelService()


class AppHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/status":
            self._send_json(200, model_service.status())
            return

        static_files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/index.html": ("index.html", "text/html; charset=utf-8"),
            "/styles.css": ("styles.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        }
        asset = static_files.get(path)
        if asset is None:
            self.send_error(404, "Not found")
            return

        file_path = WEB_DIR / asset[0]
        try:
            content = file_path.read_bytes()
        except OSError:
            logging.exception("Could not read frontend asset: %s", file_path)
            self.send_error(500, "Frontend asset could not be read")
            return

        self.send_response(200)
        self.send_header("Content-Type", asset[1])
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/chat":
            self.send_error(404, "Not found")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            self._send_json(413, {"error": "Request must be between 1 byte and 64 KB."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length))
            messages, max_new_tokens = self._validate_payload(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
            return

        try:
            answer = model_service.generate(messages, max_new_tokens)
        except RuntimeError as error:
            self._send_json(503, {"error": str(error)})
            return
        except Exception:
            logging.exception("Model generation failed")
            self._send_json(500, {"error": "Generation failed. Check the server terminal."})
            return

        self._send_json(200, {"reply": answer})

    @staticmethod
    def _validate_payload(payload: Any) -> tuple[list[dict[str, str]], int]:
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")

        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages or len(raw_messages) > 20:
            raise ValueError("Provide between 1 and 20 conversation messages.")

        messages: list[dict[str, str]] = []
        total_characters = 0
        for item in raw_messages:
            if not isinstance(item, dict):
                raise ValueError("Each message must be an object.")
            role = item.get("role")
            content = item.get("content")
            if role not in ("user", "assistant") or not isinstance(content, str):
                raise ValueError("Messages need a user/assistant role and text content.")
            content = content.strip()
            if not content:
                raise ValueError("Messages cannot be empty.")
            total_characters += len(content)
            messages.append({"role": role, "content": content})

        if messages[-1]["role"] != "user":
            raise ValueError("The latest message must be from the user.")
        if total_characters > 12_000:
            raise ValueError("Conversation is too long; start a new chat.")

        raw_limit = payload.get("max_new_tokens", 256)
        if not isinstance(raw_limit, int) or isinstance(raw_limit, bool):
            raise ValueError("max_new_tokens must be an integer.")
        max_new_tokens = max(1, min(raw_limit, MAX_NEW_TOKENS))
        return messages, max_new_tokens

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        content = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format_string: str, *args: Any) -> None:
        logging.info("%s - %s", self.address_string(), format_string % args)


def main() -> None:
    threading.Thread(target=model_service.load, name="model-loader", daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    logging.info("Open http://%s:%s in your browser", HOST, PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Shutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

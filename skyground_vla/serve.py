"""The grounding model behind a local HTTP endpoint (D4b): a simulator running in another Python environment sends a
sentence and its camera images and gets the answer back. One request at a time, batch 1, localhost only.

    python -m skyground_vla.serve --adapter runs/d3_lora_rgb/step-106 --sensors rgb --port 8765

POST /answer {"expr": str, "images": {"rgb": base64 PNG, ...}}
  -> {"raw", "pred" (boxes in pixels or null), "conf_mean", "conf_min", "seconds"}
"""

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from PIL import Image


def encode_image(image: Image.Image) -> str:
    """An image as base64 PNG, as a request carries it."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def decode(payload: dict, sensors: tuple) -> dict:
    """A request body as a sample whose sensors are images in memory."""
    missing = [s for s in sensors if s not in payload.get("images", {})]
    if missing:
        raise ValueError(f"missing images: {missing}")
    images = {s: Image.open(io.BytesIO(base64.b64decode(payload["images"][s]))).convert("RGB") for s in sensors}
    return {"expr": payload["expr"], "sensors": images}


def main():
    p = argparse.ArgumentParser(description="Serve the grounding model on localhost.")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter")
    p.add_argument("--sensors", nargs="+", default=["rgb"])
    p.add_argument("--answer", default="plain")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    from skyground_vla import inference
    from skyground_vla.metrics.selective import confidence

    model = inference.load_model(args.model, args.adapter)
    processor = inference.load_processor(args.model)
    sensors = tuple(args.sensors)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                sample = decode(json.loads(self.rfile.read(int(self.headers["Content-Length"]))), sensors)
                t0 = time.perf_counter()
                (ans,) = inference.predict(model, processor, [sample], 1, 64, args.answer, sensors=sensors)
                body = {
                    "raw": ans["raw"],
                    "pred": ans["pred"],
                    "conf_mean": confidence(ans["token_logprobs"], "mean"),
                    "conf_min": confidence(ans["token_logprobs"], "min"),
                    "seconds": time.perf_counter() - t0,
                }
                code = 200
            except (ValueError, KeyError) as e:
                body, code = {"error": str(e)}, 400
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    print(f"serving {args.adapter or args.model} ({', '.join(sensors)}) on 127.0.0.1:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

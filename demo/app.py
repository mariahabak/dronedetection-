"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

The prototype (C8): a small local web page.
    python -m demo.app --config configs/demo.json      then open http://localhost:8000

The user uploads a photo of a flying object, drags a box around it (optional), and moves a
"distance" slider: the object is shrunk to 64 ... 12 px with a TEST degradation, and the page
shows drone or bird with its confidence, what the network sees, the Grad-CAM heat map, and
the confidence curve of every loaded model against the object size.

Only the Python standard library serves the page (http.server); the models are loaded with
torch.load through NeuralTargetClassifier.load.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from dronebird.annotations import Box
from dronebird.augment import BicubicJpegDegradation
from dronebird.config import ExperimentConfig
from dronebird.crops import CropMaker
from dronebird.models import NeuralTargetClassifier
from dronebird.transforms import InputPipeline

PAGE = Path(__file__).with_name("index.html")


def image_to_data_url(array: np.ndarray, scale: int = 1) -> str:
    image = Image.fromarray(array)
    if scale > 1:
        image = image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def heat_overlay(image: torch.Tensor, heat: torch.Tensor) -> np.ndarray:
    """Blend a [0, 1] heat map (S, S) over an image (3, S, S) with a simple blue-to-red colour map."""
    red = heat.clamp(0, 1)
    colour = torch.stack([red, 1 - (2 * red - 1).abs(), 1 - red])  # (3, S, S)
    blended = 0.55 * image + 0.45 * colour
    return (blended.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()


class DroneBirdDemo:
    def __init__(self, config: ExperimentConfig) -> None:
        self._models = {label: NeuralTargetClassifier.load(path) for label, path in config.get("models").items()}
        self._main = config.get("main_model")
        self._pipelines = {label: InputPipeline(model.input_size) for label, model in self._models.items()}
        self._crop_maker = CropMaker(margin=config.get("crop_margin", 0.15), max_side=config.get("max_crop_side", 128))
        self._degradation = BicubicJpegDegradation(margin=config.get("crop_margin", 0.15),
                                                   jpeg_quality=config.get("jpeg_quality", 50))
        self._sizes: list[int] = config.get("sizes")

    def settings(self) -> dict[str, Any]:
        return {"sizes": self._sizes, "models": list(self._models), "main_model": self._main}

    def _crop(self, data_url: str, box: list[float] | None) -> tuple[torch.Tensor, float]:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as image:
            array = np.asarray(image.convert("RGB")).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()  # (3, H, W) uint8
        _, height, width = tensor.shape
        if box is None:  # no box drawn: the object fills the centre of the photo
            side = min(width, height) / (1 + 2 * self._crop_maker.margin)
            box = [(width - side) / 2, (height - side) / 2, (width + side) / 2, (height + side) / 2]
        x1, y1, x2, y2 = (float(v) for v in box)
        object_box = Box(0, max(0, x1), max(0, y1), min(width, x2), min(height, y2))
        return self._crop_maker.cut(tensor, object_box), object_box.longest_side

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        crop, native_px = self._crop(payload["image"], payload.get("box"))
        size = payload.get("size")
        size = None if size in (None, "full") or int(size) >= native_px else int(size)
        degradation = self._degradation.at_size(size)
        generator = torch.Generator().manual_seed(0)

        main_model = self._models[self._main]
        pipeline = self._pipelines[self._main]
        image = pipeline(crop, degradation, generator).unsqueeze(0)
        probabilities = main_model.predict_proba(image)[0]
        heat = main_model.explain(image)[0]
        seen = pipeline.denormalize(image[0])
        small = degradation(InputPipeline.to_float(crop), torch.Generator().manual_seed(0))

        curves: dict[str, list[dict[str, float]]] = {}
        drone = main_model.class_names.index("drone")
        for label, model in self._models.items():
            points = []
            for px in [None] + self._sizes:
                if px is not None and px >= native_px:
                    continue
                batch = self._pipelines[label](crop, self._degradation.at_size(px),
                                               torch.Generator().manual_seed(0)).unsqueeze(0)
                points.append({"size": round(native_px) if px is None else px,
                               "p_drone": float(model.predict_proba(batch)[0, drone])})
            curves[label] = points

        best = int(probabilities.argmax())
        return {
            "label": main_model.class_names[best], "confidence": float(probabilities[best]),
            "probabilities": dict(zip(main_model.class_names, map(float, probabilities))),
            "native_px": round(native_px), "shown_px": round(native_px) if size is None else size,
            "small_image": image_to_data_url((small * 255).round().to(torch.uint8).permute(1, 2, 0).numpy(),
                                             scale=max(1, 96 // max(1, small.shape[-1]))),
            "seen_image": image_to_data_url((seen * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()),
            "heat_image": image_to_data_url(heat_overlay(seen, heat)),
            "curves": curves,
        }


def make_handler(demo: DroneBirdDemo) -> type[BaseHTTPRequestHandler]:
    class DemoRequestHandler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (name required by http.server)
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/settings":
                self._send(200, json.dumps(demo.settings()).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/predict":
                self._send(404, b"not found", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length))
                body = json.dumps(demo.predict(payload)).encode()
                self._send(200, body, "application/json")
            except Exception as error:  # report the problem to the page instead of crashing the server
                self._send(400, json.dumps({"error": str(error)}).encode(), "application/json")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return DemoRequestHandler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drone-or-Bird demo web page")
    parser.add_argument("--config", default="configs/demo.json")
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_json(args.config)
    demo = DroneBirdDemo(config)
    port = config.get("port", 8000)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(demo))
    print(f"Demo running on http://localhost:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()

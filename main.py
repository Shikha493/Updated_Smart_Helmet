import asyncio
import os
import zlib
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

try:
    import torch
    _CUDA = torch.cuda.is_available()
except ImportError:
    _CUDA = False

# ───────────── CONFIG ─────────────
MODEL_WEIGHTS = "yolov8s-seg.pt"
IMGSZ = 640
CONF_THRES = 0.35
IOU_THRES = 0.50
USE_TTA = False
DEVICE = "cuda" if _CUDA else "cpu"
RETINA_MASKS = True
SMOOTH_FRAMES = 3
VOICE_COOLDOWN_SEC = 6.0
JPEG_QUALITY = 75

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
FLOWER_DIR = os.path.join(BASE_DIR, "flowers")
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(ASSETS_DIR, exist_ok=True)
os.makedirs(FLOWER_DIR, exist_ok=True)

# Flower photographs used as textures inside detected object masks.
# Keep these filenames in sync with assets/flowers/.
FLOWER_FILES = (
    "daisy.jpg",
    "hibiscus.jpg",
    "lily.jpg",
    "lotus.jpg",
    "marigold.jpg",
    "orchid.jpg",
    "rose.jpg",
    "sunflower.jpg",
    "tulip.jpg",
)

CATEGORY_GRID_COLOR = {  # BGR
    "PLASTIC": (30, 200, 80),
    "ORGANIC": (0, 200, 230),
    "GLASS": (20, 120, 255),
    "E-WASTE": (220, 60, 0),
    "PAPER": (180, 20, 220),
    "METAL": (0, 220, 200),
    "TEXTILE": (220, 160, 0),
}

WASTE_MAP = {
    "bottle": "PLASTIC", "cup": "PLASTIC", "bowl": "PLASTIC",
    "fork": "PLASTIC", "knife": "PLASTIC", "spoon": "PLASTIC",
    "banana": "ORGANIC", "apple": "ORGANIC", "orange": "ORGANIC",
    "sandwich": "ORGANIC", "hot dog": "ORGANIC", "pizza": "ORGANIC",
    "donut": "ORGANIC", "cake": "ORGANIC",
    "wine glass": "GLASS",
    "cell phone": "E-WASTE", "laptop": "E-WASTE", "keyboard": "E-WASTE",
    "mouse": "E-WASTE", "remote": "E-WASTE", "tv": "E-WASTE",
    "book": "PAPER",
    "scissors": "METAL",
    "suitcase": "TEXTILE", "handbag": "TEXTILE", "backpack": "TEXTILE",
    "umbrella": "TEXTILE",
}


# ───────────── FLOWER TEXTURES ─────────────
_img_cache: dict = {}
_cache_lock = threading.Lock()


def _read_flower_image(path):
    """Read a flower image safely, including paths containing non-ASCII chars."""
    try:
        if not os.path.isfile(path):
            return None
        image_data = np.fromfile(path, dtype=np.uint8)
        if image_data.size == 0:
            return None
        return cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error) as exc:
        print(f"[WARN] Could not load flower image '{path}': {exc}")
        return None


def _flower_index_for_label(label):
    """Return a stable flower index for a class label (same class, same flower)."""
    if not FLOWER_FILES:
        return 0
    return zlib.crc32(label.strip().lower().encode("utf-8")) % len(FLOWER_FILES)


def _load_object_image(label, category=None):
    """Load a real flower photograph to use as the detected object's texture.

    Each detected class is assigned a consistent flower. If that particular
    file is missing or unreadable, the loader tries the remaining flower files.
    It never generates or saves placeholder images.
    """
    with _cache_lock:
        if label in _img_cache:
            return _img_cache[label]

        if not FLOWER_FILES:
            print("[WARN] No flower filenames are configured in FLOWER_FILES.")
            _img_cache[label] = None
            return None

        first_index = _flower_index_for_label(label)
        image = None
        selected_name = None

        # Try the assigned flower first, then the other available flowers.
        for offset in range(len(FLOWER_FILES)):
            flower_name = FLOWER_FILES[(first_index + offset) % len(FLOWER_FILES)]
            flower_path = os.path.join(FLOWER_DIR, flower_name)
            image = _read_flower_image(flower_path)
            if image is not None:
                selected_name = flower_name
                break

        if image is None:
            print(
                f"[WARN] No readable flower images found in '{FLOWER_DIR}'. "
                "The category grid will be used until flower images are added."
            )
        else:
            print(f"[ASSET] {label} -> flowers/{selected_name}")

        # Cache successful images (and missing results) to avoid disk I/O per frame.
        _img_cache[label] = image
        return image


# ───────────── SMOOTHING + VOICE COOLDOWN (per connection) ─────────────
class LabelSmoother:
    def __init__(self, window=SMOOTH_FRAMES):
        self.window = window
        self._history = defaultdict(lambda: deque(maxlen=window))
        self._confirmed = {}

    def _nearest_key(self, cx, cy, threshold=80):
        best, best_d = None, threshold
        for (kx, ky) in list(self._history.keys()):
            d = abs(kx - cx) + abs(ky - cy)
            if d < best_d:
                best, best_d = (kx, ky), d
        return best

    def update(self, cx, cy, label, category):
        key = self._nearest_key(cx, cy) or (cx, cy)
        q = self._history[key]
        q.append((label, category))
        if len(q) == self.window and len(set(q)) == 1:
            self._confirmed[key] = (label, category)
        return self._confirmed.get(key)

    def purge_stale(self, active):
        for k in list(self._history.keys()):
            kx, ky = k
            if not any(abs(kx - ax) + abs(ky - ay) < 80 for ax, ay in active):
                self._history.pop(k, None)
                self._confirmed.pop(k, None)


class Session:
    """State that must not be shared between browser tabs."""
    def __init__(self):
        self.smoother = LabelSmoother()
        self.last_said = {}
        self.prev_t = time.time()

    def due_for_announcement(self, label):
        now = time.time()
        if now - self.last_said.get(label, 0) < VOICE_COOLDOWN_SEC:
            return False
        self.last_said[label] = now
        return True


# ───────────── DRAWING ─────────────
def _make_grid_layer(h, w, x1, y1, x2, y2, color, cell=14):
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(layer, (x1, y1), (x2, y2), tuple(c // 6 for c in color), -1)
    for gx in range(x1, x2, cell):
        cv2.line(layer, (gx, y1), (gx, y2), color, 1)
    for gy in range(y1, y2, cell):
        cv2.line(layer, (x1, gy), (x2, gy), color, 1)
    return layer


def _apply_image_to_mask(frame, mask_bool, tex):
    out = frame.copy()
    rows, cols = np.any(mask_bool, axis=1), np.any(mask_bool, axis=0)
    if not rows.any() or not cols.any():
        return out
    y1, y2 = int(np.where(rows)[0][0]), int(np.where(rows)[0][-1])
    x1, x2 = int(np.where(cols)[0][0]), int(np.where(cols)[0][-1])
    tex_resized = cv2.resize(tex, (x2 - x1 + 1, y2 - y1 + 1), interpolation=cv2.INTER_AREA)
    region = out[y1:y2 + 1, x1:x2 + 1]
    m = mask_bool[y1:y2 + 1, x1:x2 + 1, np.newaxis]
    out[y1:y2 + 1, x1:x2 + 1] = np.where(m, tex_resized, region)
    return out


def build_view(frame, detections):
    h, w = frame.shape[:2]
    out = frame.copy()
    for det in detections:
        mask_bool = det["mask"] > 0.5
        category, label, conf = det["category"], det["label"], det["conf"]
        x1, y1, x2, y2 = det["box"]
        x1c, y1c, x2c, y2c = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
        color = CATEGORY_GRID_COLOR.get(category, (200, 200, 200))

        tex = _load_object_image(label, category)
        if tex is not None:
            out = _apply_image_to_mask(out, mask_bool, tex)
        else:
            grid = _make_grid_layer(h, w, x1c, y1c, x2c, y2c, color)
            out[mask_bool] = np.where(grid[mask_bool] > 0, grid[mask_bool], out[mask_bool])

        cv2.rectangle(out, (x1c, y1c), (x2c, y2c), color, 2)
        bs = 14
        for (bx, by, dx, dy) in [(x1c, y1c, 1, 1), (x2c, y1c, -1, 1),
                                 (x1c, y2c, 1, -1), (x2c, y2c, -1, -1)]:
            cv2.line(out, (bx, by), (bx + dx * bs, by), color, 2)
            cv2.line(out, (bx, by), (bx, by + dy * bs), color, 2)

        badge = f"{category}  {label}  {conf:.0%}"
        fs, pad = 0.50, 5
        (tw, th), bl = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        lx2 = min(w - 1, x1c + tw + pad * 2)
        ly1 = max(0, y1c - th - bl - pad * 2)
        cv2.rectangle(out, (x1c, ly1), (lx2, y1c), (0, 0, 0), -1)
        cv2.rectangle(out, (x1c, ly1), (lx2, y1c), color, 1)
        cv2.putText(out, badge, (x1c + pad, y1c - bl - pad // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1, cv2.LINE_AA)
    return out


# ───────────── INFERENCE ─────────────
model: YOLO | None = None
model_lock = threading.Lock()  # one GPU/CPU model shared by all connections


def process_frame(frame, session: Session):
    fh, fw = frame.shape[:2]
    with model_lock:
        results = model(frame, imgsz=IMGSZ, conf=CONF_THRES, iou=IOU_THRES,
                        augment=USE_TTA, retina_masks=RETINA_MASKS,
                        device=DEVICE, verbose=False)[0]

    raw, active = [], []
    if results.boxes is not None:
        n_masks = len(results.masks.data) if results.masks is not None else 0
        for i, box in enumerate(results.boxes):
            label = model.names[int(box.cls[0])]
            if label not in WASTE_MAP:
                continue
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            active.append((cx, cy))
            if i < n_masks:
                m = results.masks.data[i].cpu().numpy()
                if m.shape != (fh, fw):
                    m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST)
            else:
                m = np.zeros((fh, fw), dtype=np.float32)
            raw.append({"label": label, "category": WASTE_MAP[label], "box": (x1, y1, x2, y2),
                        "conf": float(box.conf[0]), "mask": m, "cx": cx, "cy": cy})

    session.smoother.purge_stale(active)

    detections, announce = [], []
    for d in raw:
        confirmed = session.smoother.update(d["cx"], d["cy"], d["label"], d["category"])
        if confirmed:
            label, category = confirmed
            detections.append({**d, "label": label, "category": category})
            if session.due_for_announcement(label):
                announce.append({"label": label, "category": category})

    now = time.time()
    fps = 1.0 / max(1e-6, now - session.prev_t)
    session.prev_t = now

    view = build_view(frame, detections)
    ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    meta = {
        "fps": round(fps, 1),
        "detections": [{"label": d["label"], "category": d["category"],
                        "conf": round(d["conf"], 3), "box": list(d["box"])} for d in detections],
        "announce": announce,
    }
    return (buf.tobytes() if ok else b""), meta


# ───────────── APP ─────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    print(f"Loading {MODEL_WEIGHTS} on {DEVICE} (TTA={'on' if USE_TTA else 'off'})...")
    available_flowers = [
        name for name in FLOWER_FILES
        if os.path.isfile(os.path.join(FLOWER_DIR, name))
    ]
    print(f"Flower textures: {len(available_flowers)}/{len(FLOWER_FILES)} found in {FLOWER_DIR}")
    if not available_flowers:
        print("[WARN] Add the flower JPG files to assets/flowers/ to replace grid fallback textures.")
    model = YOLO(MODEL_WEIGHTS)
    # warm-up so the first real frame isn't slow
    model(np.zeros((360, 640, 3), np.uint8), imgsz=IMGSZ, device=DEVICE, verbose=False)
    yield


app = FastAPI(title="Waste Sorter", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL_WEIGHTS, "device": DEVICE}


@app.get("/api/classes")
def classes():
    colors = {k: "#%02x%02x%02x" % (v[2], v[1], v[0]) for k, v in CATEGORY_GRID_COLOR.items()}
    return {"waste_map": WASTE_MAP, "category_colors": colors}


@app.websocket("/ws")
async def ws_detect(ws: WebSocket):
    await ws.accept()
    session = Session()
    try:
        while True:
            data = await ws.receive_bytes()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            jpeg, meta = await asyncio.to_thread(process_frame, frame, session)
            await ws.send_json(meta)
            await ws.send_bytes(jpeg)
    except WebSocketDisconnect:
        pass


app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")
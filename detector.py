"""Standalone local ONNXRuntime detector for DsLMF 9-class mine safety pre-inspection.

Zero dependency on ultralytics or PyTorch; uses only numpy, opencv-python-headless,
and onnxruntime (CPUExecutionProvider).
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

DETECTOR_VERSION = "yolo11s-mine9-960-v1"
DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "mine_yolo11s_960_fp32.onnx"
DEFAULT_META_PATH = Path(__file__).parent / "models" / "mine_yolo11s_960_meta.json"

CLASS_NAMES = {
    0: "large_coal",
    1: "gp_normal",
    2: "gp_abnormal",
    3: "gp_90_abnormal",
    4: "shearer",
    5: "miner_normal",
    6: "miner_lean",
    7: "miner_tumble",
    8: "miner_climb",
}
CLASS_ZH = {
    "large_coal": "大块煤",
    "gp_normal": "护帮板正常",
    "gp_abnormal": "护帮板一般异常",
    "gp_90_abnormal": "护帮板90°异常",
    "shearer": "采煤机",
    "miner_normal": "矿工正常",
    "miner_lean": "矿工倚靠",
    "miner_tumble": "矿工摔倒",
    "miner_climb": "矿工翻越",
}
HAZARD_CLASSES = {
    "large_coal",
    "gp_abnormal",
    "gp_90_abnormal",
    "miner_lean",
    "miner_tumble",
    "miner_climb",
}
DEFAULT_THRESHOLDS = {
    "large_coal": 0.25,
    "gp_normal": 0.45,
    "gp_abnormal": 0.50,
    "gp_90_abnormal": 0.30,
    "shearer": 0.25,
    "miner_normal": 0.50,
    "miner_lean": 0.25,
    "miner_tumble": 0.30,
    "miner_climb": 0.35,
}
RISK_LEVEL = {
    "R01": "中风险",
    "R02": "高风险",
    "R03": "中风险",
    "R04": "高风险",
    "R05": "高风险",
    "R06": "中风险",
    "R07": "中风险",
    "R08": "高风险",
}
RISK_SCENE = {
    "R01": "large_coal",
    "R02": "large_coal",
    "R03": "guard_plate",
    "R04": "guard_plate",
    "R05": "guard_plate",
    "R06": "miner_behavior",
    "R07": "miner_behavior",
    "R08": "miner_behavior",
}
GREY_MIN_CONF = 0.20
CLASS_GREY_MIN = {"miner_tumble": 0.15}
MIN_KEEP_CONF = min(GREY_MIN_CONF, min(CLASS_GREY_MIN.values()))

_LOCK = threading.Lock()
_SESSION = None
_INPUT_NAME = ""
_META: dict = {}
_INIT_ERROR: str | None = None


def get_yolo_mode() -> str:
    raw = (os.getenv("MINE_YOLO_MODE") or "hybrid").strip().lower()
    if raw in ("hybrid", "yolo_only", "vlm_only"):
        return raw
    return "hybrid"


def _resolve_model_paths() -> tuple[Path, Path]:
    model_env = (os.getenv("MINE_YOLO_MODEL_PATH") or "").strip()
    meta_env = (os.getenv("MINE_YOLO_META_PATH") or "").strip()
    model_path = Path(model_env) if model_env else DEFAULT_MODEL_PATH
    meta_path = Path(meta_env) if meta_env else DEFAULT_META_PATH
    return model_path, meta_path


def _load_meta(meta_path: Path) -> dict:
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "imgsz": 960,
        "iou_thr": 0.45,
        "calibrated_thresholds": dict(DEFAULT_THRESHOLDS),
    }


def _get_thresholds(meta: dict) -> dict[int, float]:
    raw = meta.get("calibrated_thresholds") or DEFAULT_THRESHOLDS
    return {
        cid: float(raw.get(name, DEFAULT_THRESHOLDS[name]))
        for cid, name in CLASS_NAMES.items()
    }


def get_detector():
    """Lazy-load singleton ONNXRuntime session. Returns (session, input_name, meta, error)."""
    global _SESSION, _INPUT_NAME, _META, _INIT_ERROR
    if _SESSION is not None or _INIT_ERROR is not None:
        return _SESSION, _INPUT_NAME, _META, _INIT_ERROR
    with _LOCK:
        if _SESSION is not None or _INIT_ERROR is not None:
            return _SESSION, _INPUT_NAME, _META, _INIT_ERROR
        model_path, meta_path = _resolve_model_paths()
        _META = _load_meta(meta_path)
        if not model_path.is_file():
            _INIT_ERROR = f"ONNX 模型文件不存在：{model_path.name}"
            return None, "", _META, _INIT_ERROR
        try:
            import onnxruntime as ort
        except ImportError:
            _INIT_ERROR = "未安装 onnxruntime 依赖"
            return None, "", _META, _INIT_ERROR
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 4))
            sess_opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            _SESSION = sess
            _INPUT_NAME = sess.get_inputs()[0].name
            return _SESSION, _INPUT_NAME, _META, None
        except Exception as exc:
            _INIT_ERROR = f"ONNXRuntime 初始化失败：{type(exc).__name__}: {exc}"
            return None, "", _META, _INIT_ERROR


def detector_status() -> dict:
    model_path, meta_path = _resolve_model_paths()
    meta = _META if _META else _load_meta(meta_path)
    exists = model_path.is_file()
    model_mb = round(model_path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
    ort_ok = False
    ort_err = None
    try:
        import importlib.util
        ort_ok = importlib.util.find_spec("onnxruntime") is not None
    except Exception as exc:
        ort_err = str(exc)
    err = _INIT_ERROR or (None if (exists and ort_ok) else (ort_err or ("缺少模型文件" if not exists else "未安装 onnxruntime")))
    return {
        "ready": bool(exists and ort_ok and _INIT_ERROR is None),
        "model": model_path.name,
        "model_mb": model_mb,
        "imgsz": int(meta.get("imgsz") or 960),
        "version": DETECTOR_VERSION,
        "thresholds": meta.get("calibrated_thresholds") or dict(DEFAULT_THRESHOLDS),
        "mode": get_yolo_mode(),
        "error": err,
    }


def _letterbox(img: np.ndarray, new_size: int = 960, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw = (new_size - nw) / 2.0
    dh = (new_size - nh) / 2.0
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, left, top


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def _to_bbox_1000(xyxy: list[float], w0: int, h0: int) -> list[int]:
    x1, y1, x2, y2 = xyxy
    ix1 = max(0, min(1000, int(round(x1 / max(1, w0) * 1000.0))))
    iy1 = max(0, min(1000, int(round(y1 / max(1, h0) * 1000.0))))
    ix2 = max(0, min(1000, int(round(x2 / max(1, w0) * 1000.0))))
    iy2 = max(0, min(1000, int(round(y2 / max(1, h0) * 1000.0))))
    if ix2 <= ix1:
        ix2 = min(1000, ix1 + 5)
    if iy2 <= iy1:
        iy2 = min(1000, iy1 + 5)
    return [ix1, iy1, ix2, iy2]


def _build_proposed_risks(detections: list[dict]) -> list[dict]:
    by_name: dict[str, list[dict]] = {}
    for d in detections:
        by_name.setdefault(d["name"], []).append(d)

    def _mk(code: str, items: list[dict], evidence: str) -> dict:
        max_conf = max((float(x["conf"]) for x in items), default=0.0)
        return {
            "code": code,
            "evidence": evidence,
            "confidence": "high" if max_conf >= 0.55 else "medium",
            "max_conf": round(max_conf, 4),
            "bboxes": [list(x["bbox_1000"]) for x in items[:12]],
            "bbox_source": "yolo",
        }

    risks: list[dict] = []
    if by_name.get("miner_tumble"):
        items = by_name["miner_tumble"]
        mc = max(x["conf"] for x in items)
        risks.append(_mk("R08", items, f"YOLO 检出矿工摔倒 {len(items)} 处（最高置信度 {mc:.2f}）"))

    gp_a = by_name.get("gp_abnormal") or []
    gp_90 = by_name.get("gp_90_abnormal") or []
    if gp_a and gp_90:
        both = gp_a + gp_90
        mc = max(x["conf"] for x in both)
        risks.append(_mk("R05", both, f"YOLO 同时检出一般异常 {len(gp_a)} 处与 90° 异常 {len(gp_90)} 处（最高置信度 {mc:.2f}）"))
    elif gp_90:
        mc = max(x["conf"] for x in gp_90)
        risks.append(_mk("R04", gp_90, f"YOLO 检出护帮板 90° 异常 {len(gp_90)} 处（最高置信度 {mc:.2f}）"))
    elif gp_a:
        mc = max(x["conf"] for x in gp_a)
        risks.append(_mk("R03", gp_a, f"YOLO 检出护帮板一般异常 {len(gp_a)} 处（最高置信度 {mc:.2f}）"))

    if by_name.get("miner_climb"):
        items = by_name["miner_climb"]
        mc = max(x["conf"] for x in items)
        risks.append(_mk("R07", items, f"YOLO 检出矿工翻越 {len(items)} 处（最高置信度 {mc:.2f}）"))

    if by_name.get("miner_lean"):
        items = by_name["miner_lean"]
        mc = max(x["conf"] for x in items)
        risks.append(_mk("R06", items, f"YOLO 检出矿工倚靠 {len(items)} 处（最高置信度 {mc:.2f}）"))

    coal = by_name.get("large_coal") or []
    if len(coal) >= 3:
        mc = max(x["conf"] for x in coal)
        risks.append(_mk("R02", coal, f"YOLO 检出大块煤候选 {len(coal)} 处（最高置信度 {mc:.2f}）"))
    elif len(coal) >= 1:
        mc = max(x["conf"] for x in coal)
        risks.append(_mk("R01", coal, f"YOLO 检出大块煤候选 {len(coal)} 处（最高置信度 {mc:.2f}）"))

    return risks


def _infer_scene(counts: dict[str, int], detections: list[dict]) -> tuple[str, bool]:
    has_gp = any(counts.get(k, 0) > 0 for k in ("gp_normal", "gp_abnormal", "gp_90_abnormal", "shearer"))
    has_mb_hz = any(counts.get(k, 0) > 0 for k in ("miner_lean", "miner_tumble", "miner_climb"))
    miner_norm_confs = [d["conf"] for d in detections if d["name"] == "miner_normal"]
    has_mb_norm_strong = counts.get("miner_normal", 0) >= 2 or (max(miner_norm_confs, default=0.0) >= 0.60)
    has_coal = counts.get("large_coal", 0) >= 1

    if has_gp:
        return "guard_plate", True
    if has_mb_hz or has_mb_norm_strong:
        return "miner_behavior", True
    if has_coal:
        return "large_coal", False
    return "other", False


def detect_image_bytes(raw_bytes: bytes, rgb_np: np.ndarray | None = None) -> dict:
    """Run local YOLO11s ONNX pre-inspection on raw image bytes or pre-decoded RGB numpy array."""
    sess, in_name, meta, err = get_detector()
    if sess is None:
        return {
            "enabled": False,
            "version": DETECTOR_VERSION,
            "error": err or "检测器未就绪",
            "detections": [],
            "grey_detections": [],
            "counts": {},
            "inferred_scene": "other",
            "confident_scene": False,
            "proposed_risks": [],
            "latency_ms": 0.0,
        }

    if rgb_np is not None:
        img_rgb = rgb_np
    else:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return {
                "enabled": False,
                "version": DETECTOR_VERSION,
                "error": "图像解码失败",
                "detections": [],
                "grey_detections": [],
                "counts": {},
                "inferred_scene": "other",
                "confident_scene": False,
                "proposed_risks": [],
                "latency_ms": 0.0,
            }
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    imgsz = int(meta.get("imgsz") or 960)
    iou_thr = float(meta.get("iou_thr") or 0.45)
    thresholds = _get_thresholds(meta)

    t0 = time.perf_counter()
    h0, w0 = img_rgb.shape[:2]
    lb, ratio, pad_x, pad_y = _letterbox(img_rgb, imgsz)
    inp = np.transpose(lb, (2, 0, 1))[None].astype(np.float32) / 255.0
    out = sess.run(None, {in_name: inp})[0]
    preds = out[0].T
    xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    confs = cls_scores.max(axis=1)

    mask = confs >= MIN_KEEP_CONF
    all_dets: list[dict] = []
    if np.any(mask):
        xywh = xywh[mask]
        cls_ids = cls_ids[mask]
        confs = confs[mask]
        cx, cy, bw, bh = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
        x1 = np.clip((cx - bw / 2.0 - pad_x) / ratio, 0, w0)
        y1 = np.clip((cy - bh / 2.0 - pad_y) / ratio, 0, h0)
        x2 = np.clip((cx + bw / 2.0 - pad_x) / ratio, 0, w0)
        y2 = np.clip((cy + bh / 2.0 - pad_y) / ratio, 0, h0)
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        for cid in np.unique(cls_ids):
            idxs = np.where(cls_ids == cid)[0]
            kept = _nms_boxes(boxes[idxs], confs[idxs], iou_thr=iou_thr)
            cname = CLASS_NAMES[int(cid)]
            for k in kept:
                j = idxs[k]
                xyxy_f = [round(float(v), 1) for v in boxes[j]]
                all_dets.append(
                    {
                        "cls": int(cid),
                        "name": cname,
                        "conf": round(float(confs[j]), 4),
                        "xyxy": xyxy_f,
                        "bbox_1000": _to_bbox_1000(xyxy_f, w0, h0),
                    }
                )
    all_dets.sort(key=lambda d: d["conf"], reverse=True)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    detections = [d for d in all_dets if d["conf"] >= thresholds.get(d["cls"], 0.35)]
    grey_detections = [
        d
        for d in all_dets
        if d["name"] in HAZARD_CLASSES
        and CLASS_GREY_MIN.get(d["name"], GREY_MIN_CONF) <= d["conf"] < thresholds.get(d["cls"], 0.35)
    ]
    counts = dict(Counter(d["name"] for d in detections))
    inferred_scene, confident_scene = _infer_scene(counts, detections)
    proposed_risks = _build_proposed_risks(detections)

    return {
        "enabled": True,
        "version": DETECTOR_VERSION,
        "imgsz": imgsz,
        "latency_ms": latency_ms,
        "detections": detections[:24],
        "grey_detections": grey_detections[:8],
        "counts": counts,
        "inferred_scene": inferred_scene,
        "confident_scene": confident_scene,
        "proposed_risks": proposed_risks,
    }


def compact_yolo_summary(yolo_out: dict | None) -> dict | None:
    if not yolo_out:
        return None
    return {
        "enabled": bool(yolo_out.get("enabled")),
        "version": yolo_out.get("version", DETECTOR_VERSION),
        "latency_ms": yolo_out.get("latency_ms", 0.0),
        "inferred_scene": yolo_out.get("inferred_scene", "other"),
        "confident_scene": bool(yolo_out.get("confident_scene")),
        "counts": dict(yolo_out.get("counts") or {}),
        "proposed_codes": [r["code"] for r in (yolo_out.get("proposed_risks") or [])],
        "grey_count": len(yolo_out.get("grey_detections") or []),
        "error": yolo_out.get("error"),
    }


def build_yolo_only_vision(yolo_out: dict, codes: list[str]) -> dict:
    """Build standard agent1 output directly from local YOLO detections (0 VLM calls)."""
    allowed = set(codes)
    risks = [dict(r) for r in (yolo_out.get("proposed_risks") or []) if r["code"] in allowed]
    inferred_scene = yolo_out.get("inferred_scene") or "other"
    counts = yolo_out.get("counts") or {}
    grey_hazards = []
    for d in yolo_out.get("grey_detections") or []:
        if d["conf"] < 0.22:
            continue
        code_map = {
            "large_coal": "R01",
            "gp_abnormal": "R03",
            "gp_90_abnormal": "R04",
            "miner_lean": "R06",
            "miner_tumble": "R08",
            "miner_climb": "R07",
        }
        mapped = code_map.get(d["name"])
        if mapped and mapped in allowed:
            grey_hazards.append((mapped, d))

    uncertain = False
    if not risks and grey_hazards:
        uncertain = True
        top_code, top_det = grey_hazards[0]
        risks = [
            {
                "code": top_code,
                "evidence": f"YOLO 灰区疑似 {CLASS_ZH.get(top_det['name'], top_det['name'])}（置信度 {top_det['conf']:.2f}，低于阈值，建议人工确认）",
                "confidence": "low",
                "max_conf": top_det["conf"],
                "bboxes": [list(top_det["bbox_1000"])],
                "bbox_source": "yolo",
            }
        ]

    counts_txt = "，".join(f"{CLASS_ZH.get(k, k)}×{v}" for k, v in counts.items()) or "未检出明显目标"
    summary = (
        f"YOLO 灰区疑似待人工复核（{counts_txt}）"
        if uncertain
        else (f"YOLO 检出 {'/'.join(r['code'] for r in risks)}" if risks else f"YOLO 未检出违规（{counts_txt}）")
    )

    return {
        "scene_type": inferred_scene,
        "scene_route": {
            "primary_scene": inferred_scene,
            "scoped_codes": [c for c in codes if RISK_SCENE.get(c) == inferred_scene] if inferred_scene in ("large_coal", "guard_plate", "miner_behavior") else list(codes),
            "brief": f"本地 YOLO11s 预检（{yolo_out.get('latency_ms', 0)} ms）",
            "source": "yolo",
        },
        "visual_observations": f"本地 YOLO11s 检测结果：{counts_txt}",
        "risks": risks,
        "uncertain": uncertain,
        "summary": summary,
        "yolo_prior": compact_yolo_summary(yolo_out),
    }


def format_yolo_prior_text(yolo_out: dict, primary_scene: str) -> str:
    """Concise factual Chinese summary of YOLO detections for Step 1B VLM prompt injection."""
    counts = yolo_out.get("counts") or {}
    dets = yolo_out.get("detections") or []
    greys = yolo_out.get("grey_detections") or []
    if not dets and not greys:
        return f"本地 YOLO11s（场景倾向：{primary_scene}）未检出任何高于 0.20 的目标框。"

    lines = [f"检出统计：{', '.join(f'{CLASS_ZH.get(k, k)}×{v}' for k, v in counts.items()) or '无高置信度目标'}"]
    for d in dets[:10]:
        lines.append(
            f"- {CLASS_ZH.get(d['name'], d['name'])} ({d['name']}) conf={d['conf']:.2f} bbox={d['bbox_1000']}"
        )
    if greys:
        g_txt = ", ".join(f"{CLASS_ZH.get(g['name'], g['name'])}({g['conf']:.2f})" for g in greys[:5])
        lines.append(f"灰区候选（0.20–阈值）：{g_txt}")
    return "\n".join(lines)

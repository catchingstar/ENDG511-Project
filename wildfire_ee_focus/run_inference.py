# """Minimal EE-only video inference overlay."""

from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

import cv2
import torch
import torchvision.transforms as T

_PKG = Path(__file__).resolve().parent
_DEFAULT_EE_WEIGHTS = _PKG / "weights" / "final_ee_model_pruned.pt"
_FIRE_DECISION_THRESHOLD = 0.50
# If False, deep-path policy is treated as full-frame (no saliency crop).
CROP_MODE = False
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    calibrate_ee_logits,
    crop_coordinates_from_heatmap,
    ee_parts_build_kwargs_from_config,
    gap_flatten_features,
    move_parts_to_device,
)


def _default_weights_path() -> Path:
    return _DEFAULT_EE_WEIGHTS


def _make_transform(input_size: int) -> T.Compose:
    return T.Compose(
        [
            T.ToPILImage(),
            T.Resize((input_size, input_size)),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def _preprocess_frame(frame_bgr, transform: T.Compose) -> torch.Tensor:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return transform(frame_rgb)


def _dynamic_rect_crop_from_heatmap(
    heatmap: torch.Tensor,
    img_hw: tuple[int, int],
    *,
    min_hw: tuple[int, int],
    max_hw: tuple[int, int],
    pad_frac: float = 0.15,
    q_thresh: float = 0.75,
) -> tuple[int, int, int, int]:
    """Build dynamic rectangular crop box from saliency mask.

    Returns (y1, x1, y2, x2) in input tensor coordinates.
    Width and height are allowed to vary independently.
    """
    H, W = int(img_hw[0]), int(img_hw[1])
    min_h = max(1, min(int(min_hw[0]), H))
    min_w = max(1, min(int(min_hw[1]), W))
    max_h = max(min_h, min(int(max_hw[0]), H))
    max_w = max(min_w, min(int(max_hw[1]), W))

    hm = heatmap.detach().squeeze()
    if hm.dim() != 2:
        hm = hm.view(hm.shape[-2], hm.shape[-1])
    h_hm, w_hm = int(hm.shape[0]), int(hm.shape[1])

    maxv = float(hm.max().item())
    # Adaptive threshold tracks scene saliency while preventing overly tiny masks.
    thr = max(0.35, maxv * float(q_thresh))
    mask = hm >= thr

    if bool(mask.any().item()):
        ys, xs = torch.where(mask)
        y0_hm = int(ys.min().item())
        y1_hm = int(ys.max().item())
        x0_hm = int(xs.min().item())
        x1_hm = int(xs.max().item())
    else:
        # Fallback to peak-centered minimal box if mask is empty.
        idx = int(torch.argmax(hm).item())
        ypk = idx // w_hm
        xpk = idx % w_hm
        y0_hm = y1_hm = int(ypk)
        x0_hm = x1_hm = int(xpk)

    sy = float(H) / float(h_hm)
    sx = float(W) / float(w_hm)
    y0 = int(round(y0_hm * sy))
    y1 = int(round((y1_hm + 1) * sy))
    x0 = int(round(x0_hm * sx))
    x1 = int(round((x1_hm + 1) * sx))

    h_box = max(1, y1 - y0)
    w_box = max(1, x1 - x0)
    pad_y = int(round(h_box * float(pad_frac)))
    pad_x = int(round(w_box * float(pad_frac)))
    y0 = max(0, y0 - pad_y)
    x0 = max(0, x0 - pad_x)
    y1 = min(H, y1 + pad_y)
    x1 = min(W, x1 + pad_x)

    # Enforce independent min dimensions.
    h_box = y1 - y0
    w_box = x1 - x0
    if h_box < min_h:
        add = min_h - h_box
        y0 = max(0, y0 - add // 2)
        y1 = min(H, y1 + (add - add // 2))
    if w_box < min_w:
        add = min_w - w_box
        x0 = max(0, x0 - add // 2)
        x1 = min(W, x1 + (add - add // 2))

    # Enforce independent max dimensions around center.
    h_box = y1 - y0
    w_box = x1 - x0
    if h_box > max_h:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - max_h // 2)
        y1 = min(H, y0 + max_h)
        y0 = max(0, y1 - max_h)
    if w_box > max_w:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - max_w // 2)
        x1 = min(W, x0 + max_w)
        x0 = max(0, x1 - max_w)

    return int(y0), int(x0), int(y1), int(x1)


def _blend_bbox(
    prev_bbox: tuple[int, int, int, int] | None,
    new_bbox: tuple[int, int, int, int],
    *,
    alpha: float = 0.25,
) -> tuple[int, int, int, int]:
    """Exponential smoothing for bbox coordinates to reduce jitter."""
    if prev_bbox is None:
        return new_bbox
    a = float(min(max(alpha, 0.0), 1.0))
    y1 = int(round((1.0 - a) * prev_bbox[0] + a * new_bbox[0]))
    x1 = int(round((1.0 - a) * prev_bbox[1] + a * new_bbox[1]))
    y2 = int(round((1.0 - a) * prev_bbox[2] + a * new_bbox[2]))
    x2 = int(round((1.0 - a) * prev_bbox[3] + a * new_bbox[3]))
    if y2 <= y1:
        y2 = y1 + 1
    if x2 <= x1:
        x2 = x1 + 1
    return y1, x1, y2, x2


def _bbox_with_center_and_size(
    center_yx: tuple[int, int],
    hw: tuple[int, int],
    img_hw: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Create clamped bbox from center and independent (h, w)."""
    cy, cx = int(center_yx[0]), int(center_yx[1])
    bh = max(1, int(hw[0]))
    bw = max(1, int(hw[1]))
    H, W = int(img_hw[0]), int(img_hw[1])
    y1 = max(0, cy - bh // 2)
    x1 = max(0, cx - bw // 2)
    y2 = min(H, y1 + bh)
    x2 = min(W, x1 + bw)
    y1 = max(0, y2 - bh)
    x1 = max(0, x2 - bw)
    return int(y1), int(x1), int(y2), int(x2)


def _wheel_delta(flags: int) -> int:
    if hasattr(cv2, "getMouseWheelDelta"):
        return int(cv2.getMouseWheelDelta(flags))
    raw = (flags >> 16) & 0xFFFF
    return raw - 65536 if raw >= 32768 else raw


def _get_screen_size() -> tuple[int, int]:
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        return 1600, 900


def _fit_frame_to_screen(frame, *, screen_w: int, screen_h: int):
    h, w = frame.shape[:2]
    max_w = max(640, int(screen_w * 0.98))
    max_h = max(360, int(screen_h * 0.90))
    scale = min(float(max_w) / float(w), float(max_h) / float(h), 1.0)
    if scale >= 0.999:
        return frame
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _load_parts(weights_path: Path, device: torch.device):
    ckpt = None
    cfg: dict | None = None
    if weights_path.is_file():
        print(f"[inference] loading weights: {weights_path.resolve()}")
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict):
            cfg = ckpt.get("config") or {}
    else:
        print(f"[inference] weights not found: {weights_path}. Using pretrained initialization only.")

    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        **ee_parts_build_kwargs_from_config(cfg),
    )
    move_parts_to_device(parts, device)
    if isinstance(ckpt, dict):
        for name, module in parts.items():
            if name in ckpt:
                module.load_state_dict(ckpt[name])
    for module in parts.values():
        if isinstance(module, torch.nn.Module):
            module.eval()
    return parts, cfg or {}


def main(
    video_path: str = "YTDown.com_YouTube_Aerial-Tour-Bootleg-Fire_Media_PaVFgz5xx74_002_720p - Trim.mp4",
    weights_path: str | None = None,
    save_output: bool = False,
    save_output_path: str | None = None,
    preview: bool = True,
    ee_threshold: float = 0.50,
    auto_tau_ee_mode: bool = False,
    auto_tau_interval_frames: int = 50,
    auto_tau_step: float = 0.05,
    auto_tau_min: float = 0.50,
    auto_tau_max: float = 1.00,
    ee_temperature: float = 1.0,
    ee_clear_bias: float = 0.0,
    crop_mode: bool | None = None,
    store_memory_log: bool = False,
    **_unused,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    weights = Path(weights_path) if weights_path is not None else _default_weights_path()
    parts, cfg = _load_parts(weights, device)
    input_size = int(cfg.get("input_size", 128))
    transform = _make_transform(input_size)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return
    src_video_path = Path(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = None
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0.0:
        fps = 30.0
    writer = None
    out_video_path: Path | None = None
    if save_output:
        if save_output_path is None:
            out_video_path = _PKG / "artifacts" / "inference_videos" / f"{src_video_path.stem}_annotated.mp4"
        else:
            out_video_path = Path(save_output_path)
        out_video_path.parent.mkdir(parents=True, exist_ok=True)

    win = "Wildfire Guard"
    ui: dict[str, int | bool] = {
        "wheel_step": 0,
        "slider_target_idx": -1,
        "syncing_slider": False,
    }

    def _on_mouse(event, _x, _y, flags, _param):
        if event == cv2.EVENT_MOUSEWHEEL:
            ui["wheel_step"] += _wheel_delta(flags)

    if preview:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setMouseCallback(win, _on_mouse)
        if total_frames is not None and total_frames > 1:
            def _on_seek(pos: int) -> None:
                if bool(ui["syncing_slider"]):
                    return
                ui["slider_target_idx"] = int(pos)

            cv2.createTrackbar("Frame", win, 0, total_frames - 1, _on_seek)
    screen_w, screen_h = _get_screen_size()

    ret, frame = cap.read()
    if not ret:
        cap.release()
        cv2.destroyAllWindows()
        return

    frame_idx = 0
    paused = False
    last_inferred_idx: int | None = None
    wheel_seek_frames = 15
    tau_step = 0.02
    current_threshold = float(ee_threshold)
    current_temperature = max(float(ee_temperature), 1e-4)
    current_clear_bias = float(ee_clear_bias)
    tau_auto_enabled = bool(auto_tau_ee_mode)
    tau_auto_interval = max(1, int(auto_tau_interval_frames))
    tau_auto_step = max(0.0, float(auto_tau_step))
    tau_auto_min = float(auto_tau_min)
    tau_auto_max = float(auto_tau_max)
    if tau_auto_max < tau_auto_min:
        tau_auto_min, tau_auto_max = tau_auto_max, tau_auto_min
    auto_tau_counter = 0
    tau_block_value = float(current_threshold)
    tau_ping_target = "DEEP"
    tau_ping_used = False
    # Respect explicit call-time override (e.g., main(..., crop_mode=True)).
    # Fallback to module default when not provided.
    current_crop_mode = bool(CROP_MODE if crop_mode is None else crop_mode)
    focus_crop_size = int(cfg.get("crop_size", 112))
    dyn_min_crop_h = max(32, int(round(focus_crop_size * 0.50)))
    dyn_min_crop_w = max(32, int(round(focus_crop_size * 0.50)))
    dyn_max_crop_h = int(input_size)
    # Keep default width tighter than full frame to avoid overly wide boxes.
    dyn_max_crop_w = int(round(input_size * 0.80))
    # Lower alphas => more temporal smoothing (stickier, less jitter).
    heat_ema_alpha = 0.15
    bbox_ema_alpha = 0.12
    heat_ema: torch.Tensor | None = None
    bbox_ema: tuple[int, int, int, int] | None = None
    deep_prev_frame = False
    fire_lock_active = False
    lock_hw: tuple[int, int] | None = None
    clear_streak = 0
    expand_progress = 0.55
    expand_step = 0.08
    clear_release_frames = 10

    cache_pred_label = "UNKNOWN"
    cache_pred_conf = 0.0
    cache_p_clear = 0.0
    cache_p_fire = 0.0
    cache_deep_p_clear = 0.0
    cache_deep_p_fire = 0.0
    cache_mode = "DEEP"
    cache_crop_bbox: list[int] | None = None
    cache_infer_ms = 0.0
    cache_ee_ms = 0.0
    cache_deep_ms = 0.0
    cache_total_ms = 0.0
    cache_total_ms_ema = 0.0
    infer_ema_alpha = 0.15
    cache_alloc_mb = 0.0
    cache_reserved_mb = 0.0
    peak_alloc_mb = 0.0
    peak_reserved_mb = 0.0
    warmup_frames = 20
    mode_stats = {
        "EE": {"n": 0, "alloc_sum": 0.0, "reserved_sum": 0.0, "lat_sum": 0.0},
        "DEEP": {"n": 0, "alloc_sum": 0.0, "reserved_sum": 0.0, "lat_sum": 0.0},
    }
    mem_logger = None
    mem_log_path = _PKG / "artifacts" / f"inference_memory_{Path(video_path).stem}.jsonl"
    if use_cuda and store_memory_log is True:
        mem_log_path.parent.mkdir(parents=True, exist_ok=True)
        mem_logger = mem_log_path.open("w", encoding="utf-8")
        torch.cuda.reset_peak_memory_stats(device)

    while cap.isOpened():
        slider_target_idx = int(ui["slider_target_idx"])
        if slider_target_idx >= 0 and slider_target_idx != frame_idx:
            ui["slider_target_idx"] = -1
            new_idx = slider_target_idx
            if total_frames is not None:
                new_idx = max(0, min(new_idx, total_frames - 1))
            else:
                new_idx = max(0, new_idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, new_idx)
            ret_seek, frame = cap.read()
            if not ret_seek:
                break
            frame_idx = new_idx
            paused = True

        step = ui["wheel_step"]
        if step != 0:
            ui["wheel_step"] = 0
            direction = 1 if step > 0 else -1
            mag = abs(step)
            jumps = max(1, mag // 120) if mag >= 120 else 1
            new_idx = frame_idx + (direction * wheel_seek_frames * jumps)
            if total_frames is not None:
                new_idx = max(0, min(new_idx, total_frames - 1))
            else:
                new_idx = max(0, new_idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, new_idx)
            ret_seek, frame = cap.read()
            if not ret_seek:
                break
            frame_idx = new_idx
            paused = True

        if preview and total_frames is not None:
            ui["syncing_slider"] = True
            cv2.setTrackbarPos("Frame", win, frame_idx)
            ui["syncing_slider"] = False

        if last_inferred_idx != frame_idx:
            input_tensor = _preprocess_frame(frame, transform).unsqueeze(0).to(device)
            t_total0 = time.perf_counter()
            with torch.no_grad():
                t_ee0 = time.perf_counter()
                feat_glance = parts["glance_backbone"](input_tensor)
                feat_ee = parts["ee_branch_backbone"](feat_glance)
                logits_ee = parts["exit1"](feat_ee)
                logits_cal = calibrate_ee_logits(
                    logits_ee,
                    temperature=current_temperature,
                    clear_bias=current_clear_bias,
                )
                probs_ee = torch.softmax(logits_cal, dim=1)
                heatmap = torch.sigmoid(parts["saliency_head"](feat_ee))
                if heat_ema is None:
                    heat_ema = heatmap
                else:
                    heat_ema = ((1.0 - heat_ema_alpha) * heat_ema) + (heat_ema_alpha * heatmap)
            if use_cuda:
                torch.cuda.synchronize(device)
            cache_ee_ms = (time.perf_counter() - t_ee0) * 1000.0
            cache_p_clear = float(probs_ee[0, 0].item())
            cache_p_fire = float(probs_ee[0, 1].item())
            ping_now = bool(tau_auto_enabled and auto_tau_counter >= tau_auto_interval)
            # Routing threshold source:
            # - auto mode: block-managed tau
            # - manual mode: live current_threshold (adjustable via [ ])
            if tau_auto_enabled:
                current_threshold = float(tau_block_value)
            cache_mode = "EE" if cache_p_clear >= current_threshold else "DEEP"
            cache_deep_ms = 0.0
            cache_deep_p_clear = float("nan")
            cache_deep_p_fire = float("nan")
            cache_crop_bbox = None
            tau_ping_used = False

            if cache_mode == "DEEP":
                t_deep0 = time.perf_counter()
                with torch.no_grad():
                    if current_crop_mode:
                        if not deep_prev_frame and not fire_lock_active:
                            # Re-entering deep mode starts compact, then expands.
                            expand_progress = 0.55
                            bbox_ema = None
                        if not fire_lock_active:
                            expand_progress = min(1.0, expand_progress + expand_step)
                        max_h_now = max(dyn_min_crop_h, int(round(dyn_max_crop_h * expand_progress)))
                        max_w_now = max(dyn_min_crop_w, int(round(dyn_max_crop_w * expand_progress)))
                        base_bbox = _dynamic_rect_crop_from_heatmap(
                            heat_ema if heat_ema is not None else heatmap,
                            img_hw=(int(input_tensor.shape[2]), int(input_tensor.shape[3])),
                            min_hw=(dyn_min_crop_h, dyn_min_crop_w),
                            max_hw=(max_h_now, max_w_now),
                        )
                        if fire_lock_active and lock_hw is not None:
                            # Freeze dimensions once fire is confirmed; keep tracking center.
                            cy = (base_bbox[0] + base_bbox[2]) // 2
                            cx = (base_bbox[1] + base_bbox[3]) // 2
                            base_bbox = _bbox_with_center_and_size(
                                (cy, cx),
                                lock_hw,
                                (int(input_tensor.shape[2]), int(input_tensor.shape[3])),
                            )
                        y1, x1, y2, x2 = _blend_bbox(
                            bbox_ema,
                            base_bbox,
                            alpha=bbox_ema_alpha,
                        )
                        bbox_ema = (y1, x1, y2, x2)
                        # Build deep input from the original-frame ROI, then resize to model input.
                        fh, fw = frame.shape[:2]
                        sx = float(fw) / float(max(1, input_size))
                        sy = float(fh) / float(max(1, input_size))
                        ox1 = max(0, min(fw - 1, int(round(x1 * sx))))
                        oy1 = max(0, min(fh - 1, int(round(y1 * sy))))
                        ox2 = max(ox1 + 1, min(fw, int(round(x2 * sx))))
                        oy2 = max(oy1 + 1, min(fh, int(round(y2 * sy))))
                        roi_bgr = frame[oy1:oy2, ox1:ox2]
                        if roi_bgr.size > 0:
                            crop = _preprocess_frame(roi_bgr, transform).unsqueeze(0).to(device)
                        else:
                            # Fallback safety: should be rare with clamped ROI bounds.
                            crop = input_tensor[:, :, y1:y2, x1:x2]
                        cache_crop_bbox = [int(x1), int(y1), int(x2), int(y2)]
                    else:
                        bbox_ema = None
                        crop = input_tensor
                        cache_crop_bbox = [0, 0, int(input_size), int(input_size)]

                    feat_deep = parts["focus_backbone"](parts["glance_backbone"](crop))
                    logits_deep = parts["final_exit"](gap_flatten_features(feat_deep))
                    probs_deep = torch.softmax(logits_deep, dim=1)
                if use_cuda:
                    torch.cuda.synchronize(device)
                cache_deep_ms = (time.perf_counter() - t_deep0) * 1000.0
                cache_deep_p_clear = float(probs_deep[0, 0].item())
                cache_deep_p_fire = float(probs_deep[0, 1].item())
                deep_prev_frame = True
                if current_crop_mode and cache_crop_bbox is not None:
                    is_fire_deep = cache_deep_p_fire >= _FIRE_DECISION_THRESHOLD
                    if is_fire_deep:
                        fire_lock_active = True
                        clear_streak = 0
                        if lock_hw is None:
                            bh = int(cache_crop_bbox[3] - cache_crop_bbox[1])
                            bw = int(cache_crop_bbox[2] - cache_crop_bbox[0])
                            lock_hw = (max(1, bh), max(1, bw))
                    else:
                        if fire_lock_active:
                            clear_streak += 1
                            if clear_streak >= clear_release_frames:
                                fire_lock_active = False
                                lock_hw = None
                                clear_streak = 0
                                expand_progress = 0.55
                        else:
                            # No fire found in current search state: keep expanding.
                            lock_hw = None
            else:
                deep_prev_frame = False

            pred_fire_score = cache_p_fire if cache_mode == "EE" else cache_deep_p_fire
            pred_clear_score = cache_p_clear if cache_mode == "EE" else cache_deep_p_clear
            pred_is_fire = pred_fire_score >= _FIRE_DECISION_THRESHOLD
            cache_pred_label = "FIRE/SMOKE" if pred_is_fire else "CLEAR"
            cache_pred_conf = float(pred_fire_score if pred_is_fire else pred_clear_score)

            # Optional interval ping policy:
            # - hold tau_block_value for N frames
            # - at frame N, ping the opposite branch of current mode
            # - use ping prediction to shift tau_block_value for next block:
            #     FIRE -> +step, CLEAR -> -step
            if tau_auto_enabled:
                if ping_now:
                    tau_ping_target = "DEEP" if cache_mode == "EE" else "EE"
                    tau_ping_used = True
                    if tau_ping_target == "DEEP":
                        if cache_deep_p_fire != cache_deep_p_fire:  # NaN -> deep was skipped
                            with torch.no_grad():
                                feat_deep_ping = parts["focus_backbone"](
                                    parts["glance_backbone"](input_tensor)
                                )
                                logits_deep_ping = parts["final_exit"](
                                    gap_flatten_features(feat_deep_ping)
                                )
                                probs_deep_ping = torch.softmax(logits_deep_ping, dim=1)
                            if use_cuda:
                                torch.cuda.synchronize(device)
                            ping_fire_score = float(probs_deep_ping[0, 1].item())
                        else:
                            ping_fire_score = float(cache_deep_p_fire)
                    else:
                        ping_fire_score = float(cache_p_fire)
                    ping_fire = bool(ping_fire_score >= _FIRE_DECISION_THRESHOLD)
                    if ping_fire:
                        tau_block_value = min(tau_auto_max, tau_block_value + tau_auto_step)
                    else:
                        tau_block_value = max(tau_auto_min, tau_block_value - tau_auto_step)
                    current_threshold = float(tau_block_value)
                    auto_tau_counter = 0
                else:
                    auto_tau_counter += 1

            cache_total_ms = (time.perf_counter() - t_total0) * 1000.0
            cache_infer_ms = cache_total_ms
            if use_cuda:
                cache_alloc_mb = float(torch.cuda.memory_allocated(device) / (1024.0 * 1024.0))
                cache_reserved_mb = float(torch.cuda.memory_reserved(device) / (1024.0 * 1024.0))
                peak_alloc_mb = float(
                    max(peak_alloc_mb, torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
                )
                peak_reserved_mb = float(
                    max(peak_reserved_mb, torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0))
                )
                if frame_idx >= warmup_frames:
                    m = mode_stats[cache_mode]
                    m["n"] += 1
                    m["alloc_sum"] += cache_alloc_mb
                    m["reserved_sum"] += cache_reserved_mb
                    m["lat_sum"] += cache_total_ms
                    if mem_logger is not None and store_memory_log is True:
                        mem_logger.write(
                            json.dumps(
                                {
                                    "frame_idx": int(frame_idx),
                                    "mode": cache_mode,
                                    "latency_ms": float(cache_total_ms),
                                    "latency_ee_ms": float(cache_ee_ms),
                                    "latency_deep_ms": float(cache_deep_ms),
                                    "p_clear": float(cache_p_clear),
                                    "p_fire": float(cache_p_fire),
                                    "gpu_alloc_mb": float(cache_alloc_mb),
                                    "gpu_reserved_mb": float(cache_reserved_mb),
                                    "gpu_peak_alloc_mb": float(peak_alloc_mb),
                                    "gpu_peak_reserved_mb": float(peak_reserved_mb),
                                }
                            )
                            + "\n"
                        )
            if cache_total_ms_ema <= 0.0:
                cache_total_ms_ema = cache_total_ms
            else:
                cache_total_ms_ema = (
                    (infer_ema_alpha * cache_total_ms)
                    + ((1.0 - infer_ema_alpha) * cache_total_ms_ema)
                )
            last_inferred_idx = frame_idx

        display = frame.copy()
        pred_color = (0, 0, 255) if cache_pred_label == "FIRE/SMOKE" else (0, 255, 0)
        mode_color = (0, 255, 0) if cache_mode == "EE" else (0, 165, 255)
        if cache_crop_bbox is not None:
            h, w = display.shape[:2]
            scale_x = float(w) / float(max(1, input_size))
            scale_y = float(h) / float(max(1, input_size))
            bx1, by1, bx2, by2 = cache_crop_bbox
            rx1 = int(round(bx1 * scale_x))
            ry1 = int(round(by1 * scale_y))
            rx2 = int(round(bx2 * scale_x))
            ry2 = int(round(by2 * scale_y))
            cv2.rectangle(display, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)

        cv2.putText(
            display,
            f"PRED: {cache_pred_label} ({cache_pred_conf:.2f})",
            (10, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            pred_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            (
                "PATH: EARLY EXIT"
                if cache_mode == "EE"
                else f"PATH: WOULD GO DEEP ({'CROP' if current_crop_mode else 'FULL'})"
            ),
            (10, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            mode_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            f"EE: p_clear={cache_p_clear:.3f}  p_fire={cache_p_fire:.3f}  tau={current_threshold:.2f}",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0,0,0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            (
                f"DEEP: p_clear={cache_deep_p_clear:.3f}  p_fire={cache_deep_p_fire:.3f}"
                if cache_mode == "DEEP"
                else "DEEP: skipped (early exit)"
            ),
            (10, 124),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0,0,0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            (
                f"lat_total={cache_total_ms:.1f} ms  avg={cache_total_ms_ema:.1f} ms  "
                f"ee={cache_ee_ms:.1f} ms  deep={cache_deep_ms:.1f} ms"
            ),
            (10, 148),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0,0,0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            (
                f"CROP_MODE={'ON' if current_crop_mode else 'OFF'}  "
                f"dyn_min_hw={dyn_min_crop_h}x{dyn_min_crop_w}  "
                f"dyn_max_hw={dyn_max_crop_h}x{dyn_max_crop_w}  "
                f"lock={'ON' if fire_lock_active else 'OFF'}  clear_streak={clear_streak}"
            ),
            (10, 176),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0,0,0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            (
                f"AUTO_TAU={'ON' if tau_auto_enabled else 'OFF'}  "
                f"block={tau_auto_interval}f  ping_target={tau_ping_target}  "
                f"ping_used={'Y' if tau_ping_used else 'N'}  tau_block={tau_block_value:.2f}  "
                f"step={tau_auto_step:.2f}  range=[{tau_auto_min:.2f},{tau_auto_max:.2f}]  "
                f"counter={auto_tau_counter}/{tau_auto_interval}"
            ),
            (10, 204),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (0,0,0),
            2,
            cv2.LINE_AA,
        )
        if use_cuda:
            cv2.putText(
                display,
                (
                    f"GPU alloc={cache_alloc_mb:.1f}MB  reserved={cache_reserved_mb:.1f}MB  "
                    f"peak={peak_alloc_mb:.1f}/{peak_reserved_mb:.1f}MB"
                ),
                (10, 232),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0,0,0),
                2,
                cv2.LINE_AA,
            )
        status = "PAUSED" if paused else "PLAY"
        ft = f"{frame_idx}" if total_frames is None else f"{frame_idx + 1}/{total_frames}"
        cv2.putText(
            display,
            f"{status}  {ft}  | space/p pause  s stop  c crop_mode  wheel/slider seek  [ ] tau  ., step  q quit",
            (10, int(display.shape[0]) - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0,0,0),
            1,
            cv2.LINE_AA,
        )

        canvas = _fit_frame_to_screen(display, screen_w=screen_w, screen_h=screen_h)
        if writer is None and save_output:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(out_video_path),
                fourcc,
                fps,
                (int(display.shape[1]), int(display.shape[0])),
            )
            if not writer.isOpened():
                print(f"[save] could not open writer: {out_video_path}")
                writer = None
        if writer is not None:
            writer.write(display)
        if preview:
            cv2.resizeWindow(win, int(canvas.shape[1]), int(canvas.shape[0]))
            cv2.imshow(win, canvas)

            delay = 50 if paused else 1
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("p") or key == ord("P"):
                paused = not paused
            elif key == ord("s") or key == ord("S"):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret_stop, frame = cap.read()
                if not ret_stop:
                    break
                frame_idx = 0
                paused = True
                last_inferred_idx = None
            elif key == ord("[") or key == ord("{"):
                current_threshold = max(0.0, current_threshold - tau_step)
                last_inferred_idx = None
            elif key == ord("]") or key == ord("}"):
                current_threshold = min(1.0, current_threshold + tau_step)
                last_inferred_idx = None
            elif key == ord("c") or key == ord("C"):
                current_crop_mode = not current_crop_mode
            elif key == ord(".") or key == ord(">"):
                if total_frames is None or frame_idx < total_frames - 1:
                    ret_step, frame = cap.read()
                    if ret_step:
                        frame_idx += 1
                    paused = True
            elif key == ord(",") or key == ord("<"):
                if frame_idx > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx - 1)
                    ret_step, frame = cap.read()
                    if ret_step:
                        frame_idx -= 1
                    paused = True

        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"[save] wrote annotated video: {out_video_path.resolve()}")
    if preview:
        cv2.destroyAllWindows()
    if mem_logger is not None and store_memory_log is True:
        mem_logger.close()
        print(f"[memory] wrote per-frame GPU log: {mem_log_path.resolve()}")
        for mode in ("EE", "DEEP"):
            n = max(1, int(mode_stats[mode]["n"]))
            print(
                f"[memory] {mode}: n={mode_stats[mode]['n']} "
                f"alloc_avg={mode_stats[mode]['alloc_sum']/n:.2f}MB "
                f"reserved_avg={mode_stats[mode]['reserved_sum']/n:.2f}MB "
                f"lat_avg={mode_stats[mode]['lat_sum']/n:.2f}ms"
            )
        print(
            f"[memory] session peaks: alloc={peak_alloc_mb:.2f}MB "
            f"reserved={peak_reserved_mb:.2f}MB"
        )


if __name__ == "__main__":
    video = 3

    if video == 1: #Fire in the hills example
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_4K-Sand-Fire-Footage-7-24-2016-Fair-Oaks_Media_2KWFldkv4AE_001_1080p.mp4")
    elif video == 2: #bad example
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_Aerial-Tour-Bootleg-Fire_Media_PaVFgz5xx74_002_720p - Trim.mp4", crop_mode=True, auto_tau_ee_mode=True)
    elif video == 3: #relationship example
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_Aerials-of-the-High-Park-fire_Media_6Gqa7nas4-0_001_720p.mp4")
    elif video == 4: #best sucessful example
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_Forest-fire-in-the-hills_Media_n61ptaFTn10_001_1080p.mp4", save_output=True, save_output_path=r"wildfire_ee_focus/artifacts/inference_videos/Forest-fire-in-the-hills_annotated.mp4")
    elif video == 5: # successful example
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_Worth-County-MO-Drone-Footage-of-Grass-F_Media_K2Mn0IFGuWQ_001_1080p.mp4")
    elif video == 6: #kinda successful example
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_Drone-footage-of-Helicopter-dropping-wat_Media_nMSeL4WyrRI_001_1080p.mp4", auto_tau_ee_mode=True)
    elif video == 7: #Successful example
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_Yosemite-Forest-Fire-Time-Lapse-and-Flyo_Media_bhvjfC5qenQ_001_1080p.mp4")
    elif video == 8: #1 smoke missed, crop mode on
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_WILDFIRES-SUMMER-2018-8K-TIMELAPSE-FILM_Media_0TzT4gN_xd0_001_1080p.mp4", crop_mode=True)
    elif video == 9: #not work post processing
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_Highland-Wildfire-Damage-Worst-in-Scotti_Media_WHRVQBHnXgg_001_1080p.mp4", crop_mode=True, auto_tau_ee_mode=True)
    elif video == 10: #Very successful example: Clear Forest
        main(video_path=r"wildfire_ee_focus/YTDown.com_YouTube_Aerial-Nature-Videos-Amazing-Drone-Foota_Media_yZENXvTHkFM_001_1080p.mp4")

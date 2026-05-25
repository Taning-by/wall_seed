# coding: utf-8
"""
将 VisionMaster Blob 等模块导出的轮廓 x/y 列表重建为有序、填孔后的外轮廓。

输入：可能乱序、含内环/孔洞的点列（不按列表顺序连线栅格化）。
输出：沿外边界连续、闭合顺序的新 x/y 列表，用于 polygon_to_mask / 轨迹补偿。

流程：局部栅格化旧点 → 极小闭运算 → 填孔 → RETR_EXTERNAL findContours → 坐标还原。

VM 模块变量（可选）：
  输入：in_x, in_y（float 列表）
  输出：out_x, out_y, ok, old_count, new_count, all_old_inside, region_count, invalid
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import cv2
except ImportError as exc:
    raise ImportError("rebuild_contour_from_xy 需要 opencv-python") from exc

try:
    from ioHelper import *
except ImportError:
    def PrintMsg(msg):  # type: ignore
        print(msg)

    INIT_MODULE_VAR = INIT_GLOBAL_VAR = INIT_LOCAL_VAR = 0

    class IoHelper:  # type: ignore
        def __init__(self, data, kind):
            self._d = {}

        def __getattr__(self, name):
            return self._d.get(name)

        def __setattr__(self, name, value):
            if name == "_d":
                object.__setattr__(self, name, value)
            else:
                self._d[name] = value


DEFAULT_BBOX_PAD = 12
DEFAULT_BBOX_PAD_WALL = 16
DEFAULT_INTERNAL_SCALE = 1
DEFAULT_CLOSE_KERNEL_PX = 1
DEFAULT_POINT_RADIUS_PX = 1
DEFAULT_SIMPLIFY_RATIO = 0.0


def _dedupe_adjacent_xy(
    x_arr: np.ndarray, y_arr: np.ndarray, eps: float = 1e-9
) -> Tuple[np.ndarray, np.ndarray]:
    if x_arr.size == 0:
        return x_arr, y_arr
    keep = np.ones(x_arr.shape[0], dtype=bool)
    if x_arr.size > 1:
        dup = (np.abs(np.diff(x_arr)) < eps) & (np.abs(np.diff(y_arr)) < eps)
        keep[1:] = ~dup
    return x_arr[keep], y_arr[keep]


def _frame_from_points(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    bbox_pad: int,
    internal_scale: int,
) -> Tuple[float, float, int, int]:
    pad = max(0, int(bbox_pad))
    scale = max(1, int(internal_scale))
    xmin = float(np.floor(x_arr.min())) - pad
    ymin = float(np.floor(y_arr.min())) - pad
    xmax = float(np.ceil(x_arr.max())) + pad
    ymax = float(np.ceil(y_arr.max())) + pad
    w = int(np.ceil((xmax - xmin) * scale)) + 1
    h = int(np.ceil((ymax - ymin) * scale)) + 1
    if w < 1 or h < 1:
        raise ValueError("无效的局部掩膜尺寸")
    return xmin, ymin, w, h


def _rasterize_points(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    ox: float,
    oy: float,
    scale: int,
    w: int,
    h: int,
    point_radius_px: int = DEFAULT_POINT_RADIUS_PX,
) -> np.ndarray:
    """按坐标打点（不按列表顺序连线）；半径>0 时在掩膜坐标系画实心圆盘以桥接稀疏采样。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    sc = float(scale)
    xi = np.round((x_arr - ox) * sc).astype(np.int32)
    yi = np.round((y_arr - oy) * sc).astype(np.int32)
    valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    xi = xi[valid]
    yi = yi[valid]
    r = max(0, int(point_radius_px))
    if r <= 0:
        mask[yi, xi] = 255
    else:
        for px, py in zip(xi, yi):
            cv2.circle(mask, (int(px), int(py)), r, 255, -1, lineType=cv2.LINE_8)
    return mask


def _morph_close(mask: np.ndarray, close_kernel_px: int) -> np.ndarray:
    k = int(close_kernel_px)
    if k <= 0:
        return mask
    r = max(1, k)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)


def _fill_holes_u8(mask: np.ndarray) -> np.ndarray:
    """将不与图像边界连通的背景孔洞并入前景。"""
    h, w = mask.shape
    if h < 1 or w < 1:
        return mask
    im = mask.copy()
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(im, ff, (0, 0), 255)
    return cv2.bitwise_or(mask, cv2.bitwise_not(im))


def _largest_external_contour(
    filled: np.ndarray,
    simplify_ratio: float,
) -> Tuple[Optional[np.ndarray], int]:
    """返回 (Nx1x2 int32 轮廓或 None, 白色连通域个数)。"""
    num_labels, _ = cv2.connectedComponents((filled > 127).astype(np.uint8), connectivity=8)
    region_count = max(0, num_labels - 1)

    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    valid_cnts = [
        c
        for c in cnts
        if c is not None and len(c) >= 3 and cv2.contourArea(c) > 0.5
    ]
    if not valid_cnts:
        return None, region_count

    c = max(valid_cnts, key=cv2.contourArea)
    ratio = float(simplify_ratio)
    if ratio > 0:
        peri = cv2.arcLength(c, True)
        eps = ratio * peri
        if eps > 0:
            c = cv2.approxPolyDP(c, eps, True)
    if c is None or len(c) < 3:
        return None, region_count
    return c, region_count


def _mask_coords_to_image(
    contour: np.ndarray,
    ox: float,
    oy: float,
    scale: int,
) -> Tuple[List[float], List[float]]:
    sc = float(max(1, scale))
    xs: List[float] = []
    ys: List[float] = []
    for p in contour.reshape(-1, 2):
        xi, yi = int(p[0]), int(p[1])
        xs.append(float(ox) + float(xi) / sc)
        ys.append(float(oy) + float(yi) / sc)
    return xs, ys


def _check_old_inside(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    filled: np.ndarray,
    ox: float,
    oy: float,
    scale: int,
) -> Tuple[bool, int]:
    h, w = filled.shape
    sc = float(scale)
    inside = 0
    for x, y in zip(x_arr, y_arr):
        xi = int(round((float(x) - ox) * sc))
        yi = int(round((float(y) - oy) * sc))
        if 0 <= xi < w and 0 <= yi < h and filled[yi, xi] > 127:
            inside += 1
    total = int(x_arr.size)
    return (inside == total if total > 0 else True), inside


def rebuild_contour_xy(
    x: Union[List[float], np.ndarray],
    y: Union[List[float], np.ndarray],
    bbox_pad: int = DEFAULT_BBOX_PAD,
    internal_scale: int = DEFAULT_INTERNAL_SCALE,
    close_kernel_px: int = DEFAULT_CLOSE_KERNEL_PX,
    point_radius_px: int = DEFAULT_POINT_RADIUS_PX,
    simplify_ratio: float = DEFAULT_SIMPLIFY_RATIO,
    fill_holes: bool = True,
) -> Tuple[List[float], List[float], Dict[str, Any]]:
    """
    由旧轮廓坐标重建新轮廓坐标。

    返回 (new_x, new_y, meta)。
    meta 含 old_count, new_count, all_old_inside, region_count, hole_pixels_filled 等。
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError("x 与 y 长度须一致")
    if x_arr.size < 1:
        raise ValueError("轮廓至少需要 1 个点")

    x_arr, y_arr = _dedupe_adjacent_xy(x_arr, y_arr)
    if x_arr.size < 1:
        raise ValueError("去重后无有效点")

    ox, oy, w, h = _frame_from_points(x_arr, y_arr, bbox_pad, internal_scale)
    scale = max(1, int(internal_scale))

    mask = _rasterize_points(
        x_arr, y_arr, ox, oy, scale, w, h, point_radius_px=point_radius_px
    )
    mask = _morph_close(mask, close_kernel_px)
    fg_before = int(np.count_nonzero(mask > 127))

    filled = _fill_holes_u8(mask) if fill_holes else mask
    fg_after = int(np.count_nonzero(filled > 127))
    hole_pixels_filled = max(0, fg_after - fg_before)

    contour, region_count = _largest_external_contour(filled, simplify_ratio)
    if contour is None:
        raise ValueError("未能从重建掩膜提取外轮廓（前景为空或面积过小）")

    new_x, new_y = _mask_coords_to_image(contour, ox, oy, scale)
    all_inside, inside_count = _check_old_inside(x_arr, y_arr, filled, ox, oy, scale)

    meta: Dict[str, Any] = {
        "old_count": int(x_arr.size),
        "new_count": len(new_x),
        "all_old_inside": bool(all_inside),
        "old_inside_count": int(inside_count),
        "region_count": int(region_count),
        "hole_pixels_filled": int(hole_pixels_filled),
        "frame_ox": float(ox),
        "frame_oy": float(oy),
        "frame_w": int(w),
        "frame_h": int(h),
        "internal_scale": int(scale),
        "point_radius_px": int(max(0, point_radius_px)),
        "invalid": int(region_count > 1),
    }
    return new_x, new_y, meta


def rebuild_seed_contour_xy(
    x: Union[List[float], np.ndarray],
    y: Union[List[float], np.ndarray],
    **kwargs: Any,
) -> Tuple[List[float], List[float], Dict[str, Any]]:
    kw = dict(kwargs)
    kw.setdefault("bbox_pad", DEFAULT_BBOX_PAD)
    kw.setdefault("close_kernel_px", DEFAULT_CLOSE_KERNEL_PX)
    kw.setdefault("simplify_ratio", 0.0)
    return rebuild_contour_xy(x, y, **kw)


def rebuild_wall_contour_xy(
    x: Union[List[float], np.ndarray],
    y: Union[List[float], np.ndarray],
    **kwargs: Any,
) -> Tuple[List[float], List[float], Dict[str, Any]]:
    kw = dict(kwargs)
    kw.setdefault("bbox_pad", DEFAULT_BBOX_PAD_WALL)
    kw.setdefault("close_kernel_px", max(1, DEFAULT_CLOSE_KERNEL_PX))
    kw.setdefault("internal_scale", 2)
    kw.setdefault("simplify_ratio", 0.0)
    return rebuild_contour_xy(x, y, **kw)


def _save_contour_preview(
    x_list: List[float],
    y_list: List[float],
    title: str,
    path: str,
) -> None:
    xs = [float(v) for v in x_list]
    ys = [float(v) for v in y_list]
    if len(xs) < 2:
        return
    pad = 40
    xmin = int(min(xs)) - pad
    ymin = int(min(ys)) - pad
    xmax = int(max(xs)) + pad
    ymax = int(max(ys)) + pad
    w = max(1, xmax - xmin)
    h = max(1, ymax - ymin)
    vis = np.full((h, w, 3), 255, dtype=np.uint8)
    pts = [[int(round(x - xmin)), int(round(y - ymin))] for x, y in zip(xs, ys)]
    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [arr], True, (31, 119, 180), 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(vis, (tuple(p)), 2, (214, 39, 40), -1, cv2.LINE_AA)
    if pts:
        cv2.circle(vis, (pts[0][0], pts[0][1]), 6, (44, 160, 44), 2, cv2.LINE_AA)
        cv2.circle(vis, (pts[-1][0], pts[-1][1]), 6, (0, 127, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(path, vis)


def Process(data) -> int:
    """VM：in_x/in_y → out_x/out_y。"""
    moduleVar = IoHelper(data, INIT_MODULE_VAR)
    globalVar = IoHelper(data, INIT_GLOBAL_VAR)
    localVar = IoHelper(data, INIT_LOCAL_VAR)
    _ = globalVar, localVar

    try:
        in_x = getattr(moduleVar, "in_x", None)
        in_y = getattr(moduleVar, "in_y", None)
        if in_x is None or in_y is None or len(in_x) == 0 or len(in_y) == 0:
            PrintMsg("缺少 in_x / in_y")
            moduleVar.ok = 0
            moduleVar.out_x = []
            moduleVar.out_y = []
            return 1

        bbox_pad = int(getattr(moduleVar, "bbox_pad", DEFAULT_BBOX_PAD))
        internal_scale = int(getattr(moduleVar, "internal_scale", DEFAULT_INTERNAL_SCALE))
        close_kernel_px = int(getattr(moduleVar, "close_kernel_px", DEFAULT_CLOSE_KERNEL_PX))
        point_radius_px = int(
            getattr(moduleVar, "point_radius_px", DEFAULT_POINT_RADIUS_PX)
        )
        simplify_ratio = float(getattr(moduleVar, "simplify_ratio", DEFAULT_SIMPLIFY_RATIO))
        fill_holes = bool(int(getattr(moduleVar, "fill_holes", 1)))

        out_x, out_y, meta = rebuild_contour_xy(
            in_x,
            in_y,
            bbox_pad=bbox_pad,
            internal_scale=internal_scale,
            close_kernel_px=close_kernel_px,
            point_radius_px=point_radius_px,
            simplify_ratio=simplify_ratio,
            fill_holes=fill_holes,
        )

        print(out_x)

        moduleVar.out_x = out_x
        moduleVar.out_y = out_y
        moduleVar.ok = 1
        moduleVar.old_count = meta.get("old_count", 0)
        moduleVar.new_count = meta.get("new_count", 0)
        moduleVar.all_old_inside = 1 if meta.get("all_old_inside") else 0
        moduleVar.region_count = meta.get("region_count", 0)
        moduleVar.invalid = meta.get("invalid", 0)
        moduleVar.hole_pixels_filled = meta.get("hole_pixels_filled", 0)

        PrintMsg(
            "rebuild: old=%d new=%d inside=%d regions=%d holes_fill_px=%d"
            % (
                meta.get("old_count", 0),
                meta.get("new_count", 0),
                meta.get("old_inside_count", 0),
                meta.get("region_count", 0),
                meta.get("hole_pixels_filled", 0),
            )
        )
        if meta.get("region_count", 0) > 1:
            PrintMsg("警告: 多块前景，已取最大外轮廓")
        return 0

    except BaseException as e:
        PrintMsg("执行错误: %s" % e)
        import traceback

        PrintMsg(traceback.format_exc())
        moduleVar.ok = 0
        moduleVar.out_x = []
        moduleVar.out_y = []
        return -1


def _load_main_py_contours():
    """从同目录 main.py 加载 seed/wall 测试数据（若存在）。"""
    import os
    import importlib.util

    main_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")
    if not os.path.isfile(main_path):
        return None
    spec = importlib.util.spec_from_file_location("main_test_data", main_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Blob 轮廓坐标重建")
    parser.add_argument(
        "--output-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="预览 PNG 输出目录",
    )
    parser.add_argument("--scale", type=int, default=2, help="internal_scale")
    args = parser.parse_args()

    mod = _load_main_py_contours()
    if mod is None:
        print("未找到 main.py，无法自测")
        raise SystemExit(1)

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    sx, sy, sm = rebuild_seed_contour_xy(
        mod.seed_x, mod.seed_y, internal_scale=args.scale
    )
    print("seed:", sm)
    _save_contour_preview(
        mod.seed_x,
        mod.seed_y,
        "seed before (Blob)",
        os.path.join(out_dir, "contour_order_seed.png"),
    )
    _save_contour_preview(
        sx,
        sy,
        "seed rebuilt",
        os.path.join(out_dir, "contour_rebuilt_seed.png"),
    )
    print(sx)
    wx, wy, wm = rebuild_wall_contour_xy(
        mod.wall_x, mod.wall_y, internal_scale=args.scale
    )
    print("wall:", wm)
    _save_contour_preview(
        mod.wall_x,
        mod.wall_y,
        "wall before (Blob)",
        os.path.join(out_dir, "contour_order_wall.png"),
    )
    _save_contour_preview(
        wx,
        wy,
        "wall rebuilt",
        os.path.join(out_dir, "contour_rebuilt_wall.png"),
    )
    print("预览已写入:", out_dir)

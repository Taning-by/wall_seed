# coding: utf-8
"""
槟榔 wall-seed 双轮廓开挖轨迹（VisionMaster 脚本，可独立运行）。

在 seed 轮廓中心线（num_points）基础上，当 wall 模糊包含 seed 时按余量补偿；
起/收刀以中心线首尾为参考，新伸出点 prepend/append（点数可变为 num_points+1 或 +2）。
wall_compensated=0：仅籽中心线；wall_compensated=1：已做 wall 余量补偿。

模块变量（VM 绑定）：
  输入：
    seed_x / seed_y（必填）、wall_x / wall_y（可选；无数据时仅用 seed 生成中心线，不补偿）
  参数（可选，有默认值；完整列表见文件顶部「可调参数」节）：
    num_points, bbox_pad, internal_scale, smooth_window, mask_close,
    contain_ratio_min, min_wall_clear_px, middle_fix, endpoint_region_dist_px, ...
  输出：
    trackx, tracky, point_count,
    wall_compensated(0/1), wall_assess_ok, wall_reason,
    contain_ratio, outside_seed_frac, mean_gap_px,
    area_seed_px, area_wall_px, area_seed_method, area_wall_method,
    slack_total_px, slack_right_px, slack_left_px, slack_middle_px,
    start_extend_px, end_extend_px, middle_shift_mean, middle_nudge_count,
    start_status, end_status, middle_status, comp_skip,
    min_wall_clearance, ok, invalid

不 import 项目内其它 .py；内联籽中心线算法。轮廓坐标由 VM 提供 x/y 列表。
"""

import math
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from skimage.morphology import medial_axis, skeletonize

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

# =============================================================================
# 可调参数（修改本节后重新运行脚本 / VisionMaster 模块）
# =============================================================================

# --- 轨迹与掩膜（主流程）---
DEFAULT_NUM_POINTS = 20
"""输出轨迹目标点数（未插入起/收刀伸出点时）；插入成功后可能为 num_points+1 或 +2。"""

DEFAULT_BBOX_PAD = 4
"""seed/wall 联合包围盒外扩像素，用于局部掩膜坐标系。"""

DEFAULT_INTERNAL_SCALE = 2
"""掩膜与距离场内部放大倍数（>=1），越大越精细、越慢。"""

DEFAULT_MASK_CLOSE = 0
"""wall 掩膜形态学闭运算核大小（0 表示不做）。"""

DEFAULT_SMOOTH_WINDOW = 1
"""中心线折线平滑窗口（>=1；1 表示不平滑）。"""

DEFAULT_SMOOTH_CONTOUR_ITER = 0
"""轮廓 Chaikin 平滑迭代次数（0 表示不平滑）。"""

DEFAULT_STEP_PIXELS = None
"""按弧长步长重采样（像素）；None 则按 num_points 重采样。"""

# --- 种子中心线提取（medial_axis / skeleton）---
KERNEL_BACKEND = "medial_axis"
"""中心线骨架算法：medial_axis 或 skeletonize。"""

KERNEL_FALLBACK_BACKEND = True
"""主 backend 失败时是否尝试另一种骨架算法。"""

KERNEL_REFINE_ON_DT = True
"""是否用距离变换在骨架附近微调路径点。"""

KERNEL_DT_REFINE_RADIUS = 2
"""距离变换微调搜索半径（像素，作用于 internal_scale 后栅格）。"""

# --- wall 是否包含 seed（评估，不通过则不做补偿）---
AREA_RATIO_MIN = 1.05
"""wall 面积 / seed 面积 下限。"""

BBOX_OVERHANG_FRAC = 0.12
"""seed 超出 wall 包围盒允许比例（每轴）。"""

CONTAIN_RATIO_MIN = 0.78
"""seed 落在 wall（含容差膨胀）内的面积比例下限。"""

OUTSIDE_SEED_FRAC_MAX = 0.22
"""seed 露出 wall 外的面积比例上限。"""

WALL_DILATE_TOL_PX = 3
"""评估包含关系时 wall 膨胀容差（像素）。"""

WALL_MIN_SLACK_PX = 8
"""判定存在可补偿余量的最少 slack 像素数（评估用）。"""

MAX_MEAN_GAP_FRAC = 0.55
"""平均余量宽度与 seed 特征尺寸之比上限。"""

MAX_MEAN_GAP_PX = 200.0
"""平均余量宽度绝对上限（像素）。"""

SLACK_MIN_PIXELS = 30
"""执行补偿所需 slack 总像素数下限。"""

# --- 起刀 / 收刀补偿 ---
MIN_WALL_CLEAR_PX = 10.0
"""端点候选点离内壁距离下限（像素，可结合 slack 深度放宽）。"""

ENDPOINT_SEARCH_MIN_WALL_CLEAR_PX = 1.0
"""端点搜索时贴壁距离参考下限。"""

ENDPOINT_REGION_DIST_PX = 400.0
"""端点余量搜索、切线可视化相关的局部尺度（掩膜像素）。"""

ENDPOINT_SLIDE_STEPS = 48
"""质心向原端点滑动采样步数（取首个 wall 距离合格点）。"""

ENDPOINT_MIN_SEP_PX = 3.0
"""新伸出点与原端点的最小间距。"""

SLACK_REGION_MIN_PX = 12
"""切线侧余量区最少像素数，不足则认为无可用区域。"""

# --- 切线（少割 seed + 远离 seed 半平面）---
TANGENT_ANGLE_STEPS = 180
"""切线方向粗搜索角度个数（0~π）。"""

TANGENT_FINE_ANGLE_STEPS = 41
"""最优角附近细搜索步数。"""

TANGENT_SEARCH_HALF_LEN = 220.0
"""搜索「少割 seed」直线时在锚点两侧的半长（掩膜像素）。"""

TANGENT_LINE_VIZ_MAX_PX = 140.0
"""预览图切线绘制最大半长（掩膜像素）。"""

TANGENT_LINE_VIZ_LEN_FRAC = 0.35
"""预览切线半长 = min(上值, ENDPOINT_REGION_DIST_PX * 本比例)。"""

# --- 中段补偿 ---
MIDDLE_MAX_SHIFT_PX = 14.0
"""中段沿法线最大偏移（像素）。"""

MIDDLE_FIX_DEFAULT = 0.85
"""中段 seed 目标比例 = middle_rate * fix（middle_rate 已规范为 >=1，厚 slack 在法线 + 侧）。"""

MIDDLE_RATE_EPS = 0.04
"""middle_rate 接近 1 时的死区。"""

NORMAL_SAMPLE_HALF_LEN = 200
"""中段法线采样半长（掩膜像素）。"""

PATH_MOVE_EPS = 0.35
"""路径去重距离阈值（像素）。"""

# --- 离线预览图（仅 __main__ / 本地脚本；VisionMaster Process 禁止调用）---
PREVIEW_FIGSIZE_W = 11.0
"""预览图宽（英寸）。"""

PREVIEW_FIGSIZE_H = 8.0
"""预览图高（英寸）。"""

PREVIEW_DPI = 150
"""预览图保存 DPI。"""

PREVIEW_SUBPLOT_RIGHT = 0.74
"""为右侧图例预留的 axes 宽度比例。"""

PREVIEW_LEGEND_FONTSIZE = 7
"""图例字号。"""

PREVIEW_TITLE_FONTSIZE = 10
"""标题字号。"""

PREVIEW_MIDDLE_LABEL_FONTSIZE = 6
"""补偿预览图上中段 middle_rate / best_shift 标注字号。"""

# --- 离线自测：预览图保存位置（改此处后运行本脚本，VM Process 不使用）---
OFFLINE_PREVIEW_OUTPUT_DIR = r"e:\projects\seg"
"""预览 PNG 保存目录；绝对路径，或相对本脚本所在目录的路径。"""

OFFLINE_PREVIEW_SEED_ONLY_FILENAME = "wall_compensated_demo3.png"
"""仅 seed 中心线（python ... --seed-only 或 --both）。"""

OFFLINE_PREVIEW_COMPENSATED_FILENAME = "wall_compensated_real3.png"
"""直接运行 python 本脚本时的默认输出（含补偿轨迹叠加）。"""

MIDDLE_WALL_REJECT_DEBUG_BASENAME = "middle_wall_reject"
"""中段二分落点不在 wall 内时导出的调试 PNG 前缀：{basename}_{seq}_y{y}_x{x}.png。"""


def _offline_script_dir():
    import os

    return os.path.dirname(os.path.abspath(__file__))


def offline_preview_output_path(
    filename_or_path,
    output_dir=None,
):
    # type: (str, Optional[str]) -> str
    """
    解析离线预览图完整保存路径。
    filename_or_path 为绝对路径时原样使用；否则拼到 output_dir（默认 OFFLINE_PREVIEW_OUTPUT_DIR）。
    """
    import os

    p = str(filename_or_path).strip()
    if os.path.isabs(p):
        return os.path.abspath(p)
    base = output_dir if output_dir is not None else OFFLINE_PREVIEW_OUTPUT_DIR
    base = str(base).strip() or "."
    if not os.path.isabs(base):
        base = os.path.join(_offline_script_dir(), base)
    return os.path.abspath(os.path.join(base, p))


# --- 兼容旧代码中的下划线别名（请勿在此后重复定义）---
_AREA_RATIO_MIN = AREA_RATIO_MIN
_BBOX_OVERHANG_FRAC = BBOX_OVERHANG_FRAC
_CONTAIN_RATIO_MIN = CONTAIN_RATIO_MIN
_OUTSIDE_SEED_FRAC_MAX = OUTSIDE_SEED_FRAC_MAX
_WALL_DILATE_TOL_PX = WALL_DILATE_TOL_PX
_WALL_MIN_SLACK_PX = WALL_MIN_SLACK_PX
_MAX_MEAN_GAP_FRAC = MAX_MEAN_GAP_FRAC
_MAX_MEAN_GAP_PX = MAX_MEAN_GAP_PX
_SLACK_MIN_PIXELS = SLACK_MIN_PIXELS
_MIN_WALL_CLEAR_PX = MIN_WALL_CLEAR_PX
_ENDPOINT_SEARCH_MIN_WALL_CLEAR_PX = ENDPOINT_SEARCH_MIN_WALL_CLEAR_PX
_MIDDLE_MAX_SHIFT_PX = MIDDLE_MAX_SHIFT_PX
_MIDDLE_FIX_DEFAULT = MIDDLE_FIX_DEFAULT
_MIDDLE_RATE_EPS = MIDDLE_RATE_EPS
_SLACK_REGION_MIN_PX = SLACK_REGION_MIN_PX
_TANGENT_ANGLE_STEPS = TANGENT_ANGLE_STEPS
_TANGENT_FINE_ANGLE_STEPS = TANGENT_FINE_ANGLE_STEPS
_TANGENT_SEARCH_HALF_LEN = TANGENT_SEARCH_HALF_LEN
_ENDPOINT_SLIDE_STEPS = ENDPOINT_SLIDE_STEPS
_ENDPOINT_MIN_SEP_PX = ENDPOINT_MIN_SEP_PX
_NORMAL_SAMPLE_HALF_LEN = NORMAL_SAMPLE_HALF_LEN
_PATH_MOVE_EPS = PATH_MOVE_EPS
_ENDPOINT_REGION_DIST_PX = ENDPOINT_REGION_DIST_PX

# ---------------------------------------------------------------------------
# 籽中心线（内联 kernel_trajectory_from_xy 核心，VM 无外部 import）
# ---------------------------------------------------------------------------


def polygon_to_mask(points, height, width, close_kernel):
    # type: (List[List[float]], int, int, int) -> np.ndarray
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array([(float(p[0]), float(p[1])) for p in points], dtype=np.float32).reshape(-1, 1, 2)
    pts_int = np.round(pts).astype(np.int32)
    cv2.fillPoly(mask, [pts_int], 255)
    if close_kernel and close_kernel > 0:
        k = close_kernel if close_kernel % 2 == 1 else close_kernel + 1
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
    return mask


def compute_skeleton(mask_u8, backend):
    # type: (np.ndarray, str) -> np.ndarray
    m = (mask_u8 > 127).astype(bool)
    if backend == "medial_axis":
        skel = medial_axis(m, return_distance=False)
        return np.asarray(skel, dtype=bool)
    if backend == "skeletonize":
        return skeletonize(m)
    raise ValueError("未知 backend: %s" % backend)


def skeleton_graph(skel):
    # type: (np.ndarray) -> Tuple[Dict[Tuple[int, int], List[Tuple[int, int]]], List[Tuple[int, int]]]
    ys, xs = np.where(skel)
    coords = list(zip(ys.tolist(), xs.tolist()))
    cset = set(coords)
    neighbors = {}  # type: Dict[Tuple[int, int], List[Tuple[int, int]]]
    for y, x in coords:
        nbs = []  # type: List[Tuple[int, int]]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if (ny, nx) in cset:
                    nbs.append((ny, nx))
        neighbors[(y, x)] = nbs
    return neighbors, coords


def bfs_farthest(start, neighbors):
    # type: (Tuple[int, int], Dict[Tuple[int, int], List[Tuple[int, int]]]) -> Tuple[int, int]
    seen = {start}
    q = deque([(start, 0)])  # type: Deque[Tuple[Tuple[int, int], int]]
    far = start
    best_d = 0
    while q:
        u, d = q.popleft()
        if d >= best_d:
            best_d = d
            far = u
        for v in neighbors[u]:
            if v not in seen:
                seen.add(v)
                q.append((v, d + 1))
    return far


def bfs_farthest_with_parent(start, neighbors):
    # type: (Tuple[int, int], Dict[Tuple[int, int], List[Tuple[int, int]]]) -> Tuple[Tuple[int, int], Dict[Tuple[int, int], Optional[Tuple[int, int]]]]
    seen = {start}
    parent = {start: None}  # type: Dict[Tuple[int, int], Optional[Tuple[int, int]]]
    q = deque([(start, 0)])  # type: Deque[Tuple[Tuple[int, int], int]]
    far = start
    best_d = 0
    while q:
        u, d = q.popleft()
        if d >= best_d:
            best_d = d
            far = u
        for v in neighbors[u]:
            if v not in seen:
                seen.add(v)
                parent[v] = u
                q.append((v, d + 1))
    return far, parent


def longest_skeleton_path_linear(neighbors):
    # type: (Dict[Tuple[int, int], List[Tuple[int, int]]]) -> List[Tuple[int, int]]
    if not neighbors:
        return []
    start = next(iter(neighbors))
    a = bfs_farthest(start, neighbors)
    b, parent = bfs_farthest_with_parent(a, neighbors)
    if b == a:
        return [a]
    path = []  # type: List[Tuple[int, int]]
    cur = b
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def largest_skeleton_component(skel):
    # type: (np.ndarray) -> np.ndarray
    if not skel.any():
        return skel
    u8 = skel.astype(np.uint8) * 255
    num, labels = cv2.connectedComponents(u8, connectivity=8)
    if num <= 2:
        return skel
    bc = np.bincount(labels.ravel(), minlength=num)
    best_lab = int(np.argmax(bc[1:]) + 1)
    return labels == best_lab


def yx_path_to_xy_float(path_yx):
    # type: (List[Tuple[float, float]]) -> np.ndarray
    if not path_yx:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.array(path_yx, dtype=np.float64)
    return np.column_stack([arr[:, 1], arr[:, 0]])


def refine_path_yx_on_distance_transform(path_yx, dt, radius):
    # type: (List[Tuple[float, float]], np.ndarray, int) -> List[Tuple[float, float]]
    """
    沿距离变换 dt 在 (2r+1)x(2r+1) 邻域内求加权重心微调每个路径点。

    向量化实现：用 (2r+1)² 次 numpy 高级索引代替 P 次 Python 循环。
    每个邻域偏移 (dy, dx) 同时对所有点采样 dt[clip(yi+dy), clip(xi+dx)]，
    越界处通过 in_bounds 掩码把 patch 置 0，等价于原版用
    max(0, yi-r)/min(h, yi+r+1) 切片只统计图内像素：
      - sum(wts) 因为越界 wts=0 与原版一致
      - sum(wts * y_clip) 越界处 wts=0 抵消 clip 带来的边界值偏差
    退化情形（邻域 max <= 1e-12 或 patch 为空）回退到原 (y, x)，
    与原实现 `if patch.size == 0 or patch.max() <= 1e-12` 行为一致。
    """
    if not path_yx:
        return []
    r = max(0, int(radius))
    h, w = dt.shape
    dt64 = np.asarray(dt, dtype=np.float64)
    arr = np.asarray(path_yx, dtype=np.float64).reshape(-1, 2)
    # 与原 int(round(float(...))) 一致：np.rint 走银行家舍入
    yi = np.rint(arr[:, 0]).astype(np.int64)
    xi = np.rint(arr[:, 1]).astype(np.int64)
    yi = np.clip(yi, 0, h - 1)
    xi = np.clip(xi, 0, w - 1)
    if r == 0:
        out = []
        for k in range(arr.shape[0]):
            val = float(dt64[int(yi[k]), int(xi[k])])
            if val <= 1e-12:
                out.append((float(arr[k, 0]), float(arr[k, 1])))
            else:
                out.append((float(yi[k]), float(xi[k])))
        return out

    P = arr.shape[0]
    offs = np.arange(-r, r + 1, dtype=np.int64)
    dy_grid, dx_grid = np.meshgrid(offs, offs, indexing="ij")
    dy_flat = dy_grid.ravel()
    dx_flat = dx_grid.ravel()  # (M,) where M = (2r+1)²

    y_idx = yi[:, None] + dy_flat[None, :]  # (P, M)
    x_idx = xi[:, None] + dx_flat[None, :]
    in_bounds = (y_idx >= 0) & (y_idx < h) & (x_idx >= 0) & (x_idx < w)
    y_clip = np.clip(y_idx, 0, h - 1)
    x_clip = np.clip(x_idx, 0, w - 1)
    patch = dt64[y_clip, x_clip]
    patch = np.where(in_bounds, patch, 0.0)
    wts = patch * patch
    ws = wts.sum(axis=1)
    patch_max = patch.max(axis=1)
    keep = patch_max > 1e-12

    cy = (wts * y_clip).sum(axis=1) / (ws + 1e-15)
    cx = (wts * x_clip).sum(axis=1) / (ws + 1e-15)

    refined = []  # type: List[Tuple[float, float]]
    for k in range(P):
        if not bool(keep[k]):
            refined.append((float(arr[k, 0]), float(arr[k, 1])))
        else:
            refined.append((float(cy[k]), float(cx[k])))
    return refined


def smooth_polyline(xy, window):
    # type: (np.ndarray, int) -> np.ndarray
    if window <= 1 or len(xy) < 3:
        return xy
    k = window | 1
    pad = k // 2
    x = np.pad(xy[:, 0], (pad, pad), mode="edge")
    y = np.pad(xy[:, 1], (pad, pad), mode="edge")
    ker = np.ones(k, dtype=np.float64) / k
    xs = np.convolve(x, ker, mode="valid")
    ys = np.convolve(y, ker, mode="valid")
    return np.column_stack([xs, ys])


def arc_length_resample(xy, num_points, step_pixels):
    # type: (np.ndarray, Optional[int], Optional[float]) -> np.ndarray
    if len(xy) < 2:
        return xy.copy()
    d = np.sqrt(np.sum(np.diff(xy, axis=0) ** 2, axis=1))
    cum = np.concatenate([[0.0], np.cumsum(d)])
    total = float(cum[-1])
    if total < 1e-9:
        return xy[:1].copy()
    if num_points is not None:
        if num_points < 2:
            return xy[:1].copy()
        targets = np.linspace(0.0, total, num_points)
    elif step_pixels is not None and step_pixels > 0:
        targets = np.arange(0.0, total, step_pixels, dtype=np.float64)
        if len(targets) == 0 or targets[-1] < total - 1e-6:
            targets = np.append(targets, total)
    else:
        return xy.copy()
    out = []  # type: List[np.ndarray]
    j = 0
    for t in targets:
        while j + 1 < len(cum) and cum[j + 1] + 1e-12 < t:
            j += 1
        if j + 1 >= len(cum):
            out.append(xy[-1].copy())
            continue
        t0, t1 = cum[j], cum[j + 1]
        alpha = (t - t0) / (t1 - t0 + 1e-15)
        out.append(xy[j] * (1.0 - alpha) + xy[j + 1] * alpha)
    return np.array(out)


def kernel_trajectory_from_contour_xy(
    contour_x,
    contour_y,
    bbox_pad=DEFAULT_BBOX_PAD,
    backend=KERNEL_BACKEND,
    mask_close=DEFAULT_MASK_CLOSE,
    smooth_window=DEFAULT_SMOOTH_WINDOW,
    num_points=DEFAULT_NUM_POINTS,
    step_pixels=DEFAULT_STEP_PIXELS,  # type: Optional[float]
    internal_scale=DEFAULT_INTERNAL_SCALE,
    refine_on_dt=KERNEL_REFINE_ON_DT,
    dt_refine_radius=KERNEL_DT_REFINE_RADIUS,
    fallback_backend=KERNEL_FALLBACK_BACKEND,
):
    # type: (...) -> Tuple[np.ndarray, Dict[str, Any]]
    x_arr = np.asarray(contour_x, dtype=np.float64).ravel()
    y_arr = np.asarray(contour_y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError("contour_x 与 contour_y 长度须一致")
    if x_arr.size < 3:
        raise ValueError("轮廓至少需要 3 个点")
    xmin = float(np.floor(x_arr.min()))
    ymin = float(np.floor(y_arr.min()))
    xmax = float(np.ceil(x_arr.max()))
    ymax = float(np.ceil(y_arr.max()))
    pad = max(0, int(bbox_pad))
    w = int(xmax - xmin) + 1 + 2 * pad
    h = int(ymax - ymin) + 1 + 2 * pad
    if w < 1 or h < 1:
        raise ValueError("无效的掩膜尺寸")
    ox = xmin - pad
    oy = ymin - pad
    points = [[float(x - ox), float(y - oy)] for x, y in zip(x_arr, y_arr)]
    scale = max(1, int(internal_scale))
    close_scaled = mask_close
    if mask_close and mask_close > 0 and scale > 1:
        close_scaled = int(mask_close) * scale
    if scale <= 1:
        mask = polygon_to_mask(points, h, w, mask_close)
    else:
        pts_s = [[p[0] * scale, p[1] * scale] for p in points]
        mask = polygon_to_mask(pts_s, h * scale, w * scale, close_scaled)
    dt = cv2.distanceTransform((mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    backends_try = [backend]  # type: List[str]
    if fallback_backend:
        alt = "skeletonize" if backend == "medial_axis" else "medial_axis"
        if alt not in backends_try:
            backends_try.append(alt)
    path_yx = []  # type: List[Tuple[int, int]]
    skel_used = None  # type: Optional[np.ndarray]
    backend_used = backend
    for be in backends_try:
        skel_try = largest_skeleton_component(compute_skeleton(mask, be))
        neighbors, _coords = skeleton_graph(skel_try)
        path_try = longest_skeleton_path_linear(neighbors)
        if path_try:
            path_yx = path_try
            skel_used = skel_try
            backend_used = be
            break
    if skel_used is None:
        skel_used = largest_skeleton_component(compute_skeleton(mask, backend))
    meta = {
        "backend": backend_used,
        "internal_scale": scale,
        "skeleton_pixels": int(skel_used.sum()),
        "raw_path_pixels": len(path_yx),
    }
    if not path_yx:
        raise RuntimeError("骨架为空或无法提取主干路径")
    if refine_on_dt:
        path_yx_f = refine_path_yx_on_distance_transform(path_yx, dt, dt_refine_radius)
    else:
        path_yx_f = [(float(y), float(x)) for y, x in path_yx]
    xy = yx_path_to_xy_float(path_yx_f)
    if scale > 1:
        xy /= float(scale)
    xy = smooth_polyline(xy, smooth_window)
    if step_pixels is not None:
        xy = arc_length_resample(xy, None, step_pixels)
    else:
        xy = arc_length_resample(xy, num_points, None)
    xy[:, 0] += ox
    xy[:, 1] += oy
    meta["output_trajectory_points"] = int(xy.shape[0])
    return xy, meta

def _normalize_xy_lists(
    x_list: Union[List[float], np.ndarray],
    y_list: Union[List[float], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x_list, dtype=np.float64).ravel()
    y_arr = np.asarray(y_list, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError("contour_x 与 contour_y 长度须一致")
    if x_arr.size < 3:
        raise ValueError("轮廓至少需要 3 个点")
    keep = np.ones(x_arr.shape[0], dtype=bool)
    if x_arr.size > 1:
        dup = (np.abs(np.diff(x_arr)) < 1e-9) & (np.abs(np.diff(y_arr)) < 1e-9)
        keep[1:] = ~dup
    x_arr = x_arr[keep]
    y_arr = y_arr[keep]
    if x_arr.size < 3:
        raise ValueError("去重后轮廓点不足 3 个")
    return x_arr, y_arr


def _chaikin_closed_xy(
    x_arr: np.ndarray, y_arr: np.ndarray, iterations: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Chaikin 闭合多边形细分平滑（向量化）。

    与原 Python 循环数学等价：每次迭代以 p1 = roll(pts, -1) 配对，
    生成 [0.75*p0+0.25*p1, 0.25*p0+0.75*p1] 双倍点列。
    """
    if iterations <= 0:
        return x_arr, y_arr
    pts = np.column_stack(
        [np.asarray(x_arr, dtype=np.float64), np.asarray(y_arr, dtype=np.float64)]
    )
    for _ in range(int(iterations)):
        n = pts.shape[0]
        if n < 2:
            break
        p0 = pts
        p1 = np.roll(pts, -1, axis=0)
        new_pts = np.empty((2 * n, 2), dtype=np.float64)
        new_pts[0::2] = 0.75 * p0 + 0.25 * p1
        new_pts[1::2] = 0.25 * p0 + 0.75 * p1
        pts = new_pts
    return pts[:, 0], pts[:, 1]


def _polygon_area_shoelace_xy(x_arr: np.ndarray, y_arr: np.ndarray) -> float:
    """鞋带公式面积（仅作对照）；点序异常或自交时不可靠。"""
    if len(x_arr) < 3:
        return 0.0
    x = np.append(x_arr, x_arr[0])
    y = np.append(y_arr, y_arr[0])
    return 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:])))


def _contour_fill_mask_area(x_arr: np.ndarray, y_arr: np.ndarray, pad: int = 2) -> float:
    """与 polygon_to_mask 一致：栅格填充像素数，与 m_seed/m_wall 语义相同。"""
    if len(x_arr) < 3:
        return 0.0
    xmin = float(np.floor(x_arr.min())) - pad
    ymin = float(np.floor(y_arr.min())) - pad
    xmax = float(np.ceil(x_arr.max())) + pad
    ymax = float(np.ceil(y_arr.max())) + pad
    w = int(xmax - xmin) + 1
    h = int(ymax - ymin) + 1
    if w < 1 or h < 1:
        return 0.0
    points = [[float(x - xmin), float(y - ymin)] for x, y in zip(x_arr, y_arr)]
    mask = polygon_to_mask(points, h, w, 0)
    return float(cv2.countNonZero(mask))


def _contour_convex_hull_area(x_arr: np.ndarray, y_arr: np.ndarray) -> float:
    """凸包面积：开放轮廓、点序错乱时作外包络估计。"""
    if len(x_arr) < 3:
        return 0.0
    pts = np.column_stack([x_arr, y_arr]).astype(np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(pts)
    return float(abs(cv2.contourArea(hull)))


def _contour_area_xy_robust(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    role: str = "inner",
) -> Tuple[float, str]:
    """
    稳健轮廓面积（像素²，与掩膜 countNonZero 同量纲）。

    role:
      inner — 籽等内轮廓：自交/乱序导致 fill 偏大时倾向取较小估计
      outer — 内壁等外轮廓：fill 偏小（开放弧）时倾向取凸包外包络
    """
    if len(x_arr) < 3:
        return 0.0, "too_few_points"

    area_fill = _contour_fill_mask_area(x_arr, y_arr)
    area_hull = _contour_convex_hull_area(x_arr, y_arr)
    area_shoe = _polygon_area_shoelace_xy(x_arr, y_arr)

    if area_fill < 10.0 and area_hull >= 10.0:
        return area_hull, "hull_only"
    if area_hull < 10.0 and area_fill >= 10.0:
        return area_fill, "fill_only"

    if area_fill >= 10.0 and area_hull >= 10.0:
        ratio_fh = area_fill / (area_hull + 1e-9)
        if role == "outer":
            if ratio_fh < 0.55:
                return area_hull, "hull_envelope"
            return max(area_fill, area_hull), "fill_or_hull_max"
        if ratio_fh > 1.75:
            return min(area_fill, area_hull), "hull_antispike"
        if area_shoe > area_fill * 1.75 and area_hull >= 10.0:
            return min(area_fill, area_hull), "hull_vs_shoelace"
        return area_fill, "fill"

    return max(area_fill, area_hull, area_shoe), "degenerate"


def _reconcile_mask_and_contour_area(
    mask_area: float,
    contour_area: float,
    role: str,
) -> float:
    """合并已建掩膜面积与轮廓重算面积。"""
    if mask_area < 10.0:
        return contour_area
    if contour_area < 10.0:
        return mask_area
    ratio = mask_area / (contour_area + 1e-9)
    if role == "outer":
        if ratio < 0.65 or ratio > 1.5:
            return max(mask_area, contour_area)
        return mask_area
    if ratio > 1.6 or ratio < 0.6:
        return min(mask_area, contour_area)
    return mask_area


def _contour_bbox_xy(x_arr: np.ndarray, y_arr: np.ndarray) -> Tuple[float, float, float, float]:
    return float(x_arr.min()), float(y_arr.min()), float(x_arr.max()), float(y_arr.max())


def _ellipse_kernel(radius_px: int) -> np.ndarray:
    r = max(1, int(radius_px))
    k = 2 * r + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _local_frame_bounds(
    seed_x: np.ndarray,
    seed_y: np.ndarray,
    wall_x: np.ndarray,
    wall_y: np.ndarray,
    bbox_pad: int,
) -> Tuple[int, int, float, float]:
    all_x = np.concatenate([seed_x, wall_x])
    all_y = np.concatenate([seed_y, wall_y])
    xmin = float(np.floor(all_x.min()))
    ymin = float(np.floor(all_y.min()))
    xmax = float(np.ceil(all_x.max()))
    ymax = float(np.ceil(all_y.max()))
    pad = max(0, int(bbox_pad))
    w = int(xmax - xmin) + 1 + 2 * pad
    h = int(ymax - ymin) + 1 + 2 * pad
    if w < 1 or h < 1:
        raise ValueError("无效的掩膜尺寸")
    return w, h, xmin - pad, ymin - pad


def _build_masks(
    seed_pts: List[List[float]],
    wall_pts: List[List[float]],
    h: int,
    w: int,
    scale: int,
    mask_close: int,
) -> Tuple[np.ndarray, np.ndarray]:
    close_scaled = mask_close
    if mask_close and mask_close > 0 and scale > 1:
        close_scaled = int(mask_close) * scale
    if scale <= 1:
        m_wall = polygon_to_mask(wall_pts, h, w, mask_close)
        m_seed = polygon_to_mask(seed_pts, h, w, 0)
    else:
        wall_s = [[p[0] * scale, p[1] * scale] for p in wall_pts]
        seed_s = [[p[0] * scale, p[1] * scale] for p in seed_pts]
        m_wall = polygon_to_mask(wall_s, h * scale, w * scale, close_scaled)
        m_seed = polygon_to_mask(seed_s, h * scale, w * scale, 0)
    return m_wall, m_seed


def _slack_mask_wall_minus_seed(m_wall: np.ndarray, m_seed: np.ndarray) -> np.ndarray:
    """余量 = wall 所围区域排除 seed 所围区域。"""
    return cv2.bitwise_and(m_wall, cv2.bitwise_not(m_seed))


def _mean_gap_in_slack(slack: np.ndarray, dt_from_seed: np.ndarray) -> float:
    """余量区 (wall\\seed) 内各像素到 seed 边界的平均距离（像素）。"""
    ys, xs = np.where(slack > 127)
    if ys.size == 0:
        return 0.0
    return float(np.mean(dt_from_seed[ys, xs].astype(np.float64)))


def _mask_extent(m_seed: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(m_seed > 127)
    if ys.size == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def _distance_outside_seed_map(m_seed: np.ndarray) -> np.ndarray:
    outside = (m_seed <= 127).astype(np.uint8)
    return cv2.distanceTransform(outside, cv2.DIST_L2, 5)


def _wall_interior_depth_map(m_wall: np.ndarray) -> np.ndarray:
    inside = (m_wall > 127).astype(np.uint8)
    return cv2.distanceTransform(inside, cv2.DIST_L2, 5)


def _sample_dt(dt: np.ndarray, y: float, x: float) -> float:
    """在距离变换图 dt 上按 (y,x) 取最近栅格值（越界则钳到边界）。"""
    h, w = dt.shape
    yi = max(0, min(h - 1, int(round(y))))
    xi = max(0, min(w - 1, int(round(x))))
    return float(dt[yi, xi])


def _assess_wall_contains_seed(
    m_wall: np.ndarray,
    m_seed: np.ndarray,
    seed_x: np.ndarray,
    seed_y: np.ndarray,
    wall_x: np.ndarray,
    wall_y: np.ndarray,
    *,
    area_ratio_min: float = _AREA_RATIO_MIN,
    bbox_overhang_frac: float = _BBOX_OVERHANG_FRAC,
    contain_ratio_min: float = _CONTAIN_RATIO_MIN,
    outside_seed_frac_max: float = _OUTSIDE_SEED_FRAC_MAX,
    wall_dilate_tol_px: int = _WALL_DILATE_TOL_PX,
    max_mean_gap_frac: float = _MAX_MEAN_GAP_FRAC,
    max_mean_gap_px: float = _MAX_MEAN_GAP_PX,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "ok": False,
        "reason": "",
        "contain_ratio": 0.0,
        "outside_seed_frac": 0.0,
        "mean_gap_px": 0.0,
        "area_seed_px": 0.0,
        "area_wall_px": 0.0,
        "area_seed_method": "",
        "area_wall_method": "",
    }

    mask_area_s = float(cv2.countNonZero(m_seed))
    mask_area_w = float(cv2.countNonZero(m_wall))
    contour_area_s, method_s = _contour_area_xy_robust(seed_x, seed_y, "inner")
    contour_area_w, method_w = _contour_area_xy_robust(wall_x, wall_y, "outer")
    area_s = _reconcile_mask_and_contour_area(mask_area_s, contour_area_s, "inner")
    area_w = _reconcile_mask_and_contour_area(mask_area_w, contour_area_w, "outer")
    out["area_seed_px"] = area_s
    out["area_wall_px"] = area_w
    out["area_seed_method"] = (
        "mask+contour(%s)" % method_s if mask_area_s >= 10 else method_s
    )
    out["area_wall_method"] = (
        "mask+contour(%s)" % method_w if mask_area_w >= 10 else method_w
    )

    if area_w < 1e-6:
        out["reason"] = "empty_wall_contour"
        return out
    if area_s < 10.0:
        out["reason"] = "empty_seed_contour"
        return out
    if area_w < area_s * area_ratio_min:
        out["reason"] = "wall_area_too_small"
        return out

    sx0, sy0, sx1, sy1 = _contour_bbox_xy(seed_x, seed_y)
    wx0, wy0, wx1, wy1 = _contour_bbox_xy(wall_x, wall_y)
    span_x = max(sx1 - sx0, 1.0)
    span_y = max(sy1 - sy0, 1.0)
    margin_x = bbox_overhang_frac * span_x
    margin_y = bbox_overhang_frac * span_y
    if sx0 < wx0 - margin_x or sy0 < wy0 - margin_y:
        out["reason"] = "seed_outside_wall_bbox"
        return out
    if sx1 > wx1 + margin_x or sy1 > wy1 + margin_y:
        out["reason"] = "seed_outside_wall_bbox"
        return out

    area_s_mask = int(max(10, mask_area_s))
    area_w_mask = int(max(0, mask_area_w))

    outside = cv2.bitwise_and(m_seed, cv2.bitwise_not(m_wall))
    outside_px = int(cv2.countNonZero(outside))
    outside_frac = float(outside_px) / float(area_s_mask)
    out["outside_seed_frac"] = outside_frac
    if outside_frac > outside_seed_frac_max:
        out["reason"] = "seed_outside_wall"
        return out

    tol = max(1, int(wall_dilate_tol_px))
    m_wall_tol = cv2.dilate(m_wall, _ellipse_kernel(tol))
    inside = cv2.bitwise_and(m_seed, m_wall_tol)
    contain = float(cv2.countNonZero(inside)) / float(area_s_mask)
    out["contain_ratio"] = contain
    if contain < contain_ratio_min:
        out["reason"] = "low_containment"
        return out

    slack = _slack_mask_wall_minus_seed(m_wall, m_seed)
    slack_px = int(cv2.countNonZero(slack))
    if slack_px < _WALL_MIN_SLACK_PX:
        out["reason"] = "no_slack_gap"
        return out

    dt_out = _distance_outside_seed_map(m_seed)
    ys, xs = np.where(slack > 127)
    gaps = dt_out[ys, xs].astype(np.float64)
    mean_gap = float(np.mean(gaps)) if gaps.size else 0.0
    out["mean_gap_px"] = mean_gap
    seed_scale = max((float(area_s_mask) / math.pi) ** 0.5, 8.0)
    gap_lim = max(float(max_mean_gap_px), float(max_mean_gap_frac) * seed_scale)
    if mean_gap > gap_lim:
        out["reason"] = "gap_too_large"
        return out

    out["ok"] = True
    out["reason"] = "ok"
    return out


def _slack_endpoint_feasible(
    d_wall: float,
    d_seed: float,
    min_wall_clear: float,
) -> bool:
    """slack 内端点：以离籽深度为主，贴外壁处允许较小 d_wall。"""
    if d_seed < 1.5:
        return False
    if d_wall < 0.25:
        return False
    if d_wall >= float(min_wall_clear):
        return True
    return d_seed >= max(4.0, float(min_wall_clear) * 1.5)


def _endpoint_wall_clear_ok(d_wall: float, min_wall_clear_px: float) -> bool:
    """起/收刀滑动：候选点离外壁足够远（主要判据，见 MIN_WALL_CLEAR_PX）。"""
    return float(d_wall) >= float(min_wall_clear_px)


def _endpoint_in_slack_band(
    cy: float,
    cx: float,
    slack: np.ndarray,
    m_seed: np.ndarray,
    m_wall: np.ndarray,
) -> bool:
    """候选点在 wall 内、slack 内且不在 seed 内。"""
    h, w = slack.shape
    yi = int(round(cy))
    xi = int(round(cx))
    if yi < 0 or yi >= h or xi < 0 or xi >= w:
        return False
    if m_wall[yi, xi] <= 127:
        return False
    if m_seed[yi, xi] > 127:
        return False
    return slack[yi, xi] > 127


def _xy_to_path_yx(
    xy: np.ndarray, ox: float, oy: float, scale: int
) -> List[Tuple[float, float]]:
    sc = float(max(1, scale))
    out: List[Tuple[float, float]] = []
    for x, y in xy:
        out.append(((float(y) - oy) * sc, (float(x) - ox) * sc))
    return out


def _path_yx_to_xy(
    path_yx: List[Tuple[float, float]], ox: float, oy: float, scale: int
) -> np.ndarray:
    sc = float(max(1, scale))
    rows = []
    for y, x in path_yx:
        rows.append([float(x) / sc + ox, float(y) / sc + oy])
    return np.array(rows, dtype=np.float64)


def _path_pt_dist(
    a: Tuple[float, float], b: Tuple[float, float]
) -> float:
    return float(
        ((float(a[0]) - float(b[0])) ** 2 + (float(a[1]) - float(b[1])) ** 2) ** 0.5
    )


def _orient_path_right_to_left(
    path_yx: List[Tuple[float, float]],
) -> Tuple[List[Tuple[float, float]], bool]:
    """
    保持中心线点序；若总体为 x 从左到右（末点 x > 首点 x）则整条翻转。
    翻转后：path[0]=起刀侧（右），path[-1]=收刀侧（左）。
    返回 (路径, 是否翻转)。
    """
    if len(path_yx) < 2:
        return list(path_yx), False
    x0 = float(path_yx[0][1])
    x1 = float(path_yx[-1][1])
    if x1 > x0 + 1e-6:
        return list(reversed(path_yx)), True
    return list(path_yx), False


def _orient_xy_right_to_left(xy: np.ndarray) -> Tuple[np.ndarray, bool]:
    """图像坐标 Nx2(x,y) 版本，与 _orient_path_right_to_left 规则一致。"""
    arr = np.asarray(xy, dtype=np.float64)
    if arr.shape[0] < 2:
        return arr, False
    if float(arr[-1, 0]) > float(arr[0, 0]) + 1e-6:
        return arr[::-1].copy(), True
    return arr, False


def _prepend_or_append_endpoint(
    path: List[Tuple[float, float]],
    extend_pt: Tuple[float, float],
    at_start: bool,
    min_sep_px: float = 3.0,
) -> Tuple[List[Tuple[float, float]], bool]:
    """新起刀点 prepend 到列表首；新收刀点 append 到列表尾（原首尾中心线点保留）。"""
    if not path:
        return [extend_pt], True
    ref = path[0] if at_start else path[-1]
    if _path_pt_dist(extend_pt, ref) < float(min_sep_px):
        return path, False
    if at_start:
        return [extend_pt] + path, True
    return path + [extend_pt], True


def _dedupe_path_yx(path_yx: List[Tuple[float, float]], eps: float = 0.4) -> List[Tuple[float, float]]:
    if not path_yx:
        return []
    out = [path_yx[0]]
    for p in path_yx[1:]:
        q = out[-1]
        if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > eps * eps:
            out.append(p)
    return out


def _pts_to_contour_yx(pts_xy: List[List[float]], scale: int) -> List[Tuple[float, float]]:
    sc = float(max(1, int(scale)))
    return [(float(p[1]) * sc, float(p[0]) * sc) for p in pts_xy]


def _cross_yx(dy: float, dx: float, ty: float, tx: float) -> float:
    return float(dy * tx - dx * ty)


def _contour_vertex_index_at_anchor(edge_i: int, edge_t: float, n: int) -> int:
    if edge_t >= 0.5:
        return int((edge_i + 1) % n)
    return int(edge_i % n)


def _mask_centroid_yx(mask: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.where(mask > 127)
    if ys.size == 0:
        return 0.0, 0.0
    return float(np.mean(ys)), float(np.mean(xs))


def _line_seed_cut_count(
    m_seed: np.ndarray,
    anchor_y: float,
    anchor_x: float,
    ty: float,
    tx: float,
    half_len: float,
    step: float = 1.0,
) -> float:
    """过锚点直线在 ±half_len 范围内穿过 seed 的采样点数（越少越好）。"""
    arr = _line_seed_cut_count_batch(
        m_seed,
        anchor_y,
        anchor_x,
        np.array([float(ty)], dtype=np.float64),
        np.array([float(tx)], dtype=np.float64),
        half_len,
        step,
    )
    return float(arr[0])


def _line_seed_cut_count_batch(
    m_seed,
    anchor_y,
    anchor_x,
    ty_arr,
    tx_arr,
    half_len,
    step=1.0,
):
    # type: (np.ndarray, float, float, np.ndarray, np.ndarray, float, float) -> np.ndarray
    """
    与 _line_seed_cut_count 等价，但一次性处理 K 个方向。

    采样网格、四舍五入、边界判断与原单方向版本完全一致：
      n_steps = max(2, int(2*hl/st) + 1)
      t_k = -hl + (2*hl) * k / (n_steps-1)  for k in 0..n_steps-1
      yi = int(round(ay + ty0*t)),  xi = int(round(ax + tx0*t))
      hit = 0 <= yi < h and 0 <= xi < w and m_seed[yi, xi] > 127

    返回长度为 K 的 float64 数组；零长度方向位返回 1e30（与原函数一致）。
    """
    h, w = m_seed.shape
    ty_arr = np.asarray(ty_arr, dtype=np.float64).ravel()
    tx_arr = np.asarray(tx_arr, dtype=np.float64).ravel()
    K = int(ty_arr.size)
    out = np.full(K, 1e30, dtype=np.float64)
    if K == 0:
        return out
    ln = np.sqrt(ty_arr * ty_arr + tx_arr * tx_arr)
    valid = ln > 1e-12
    if not bool(np.any(valid)):
        return out
    safe_ln = np.where(valid, ln, 1.0)
    ty0 = ty_arr / safe_ln
    tx0 = tx_arr / safe_ln
    hl = float(half_len)
    st = max(0.5, float(step))
    n_steps = max(2, int(2.0 * hl / st) + 1)
    ks = np.arange(n_steps, dtype=np.float64)
    t = -hl + (2.0 * hl) * ks / float(n_steps - 1)  # (S,)
    ys = float(anchor_y) + ty0[:, None] * t[None, :]  # (K, S)
    xs = float(anchor_x) + tx0[:, None] * t[None, :]
    yi = np.rint(ys).astype(np.int64)
    xi = np.rint(xs).astype(np.int64)
    in_bounds = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
    yi_c = np.clip(yi, 0, h - 1)
    xi_c = np.clip(xi, 0, w - 1)
    hit = (m_seed[yi_c, xi_c] > 127) & in_bounds
    cnt = hit.sum(axis=1).astype(np.float64)
    out[valid] = cnt[valid]
    return out


def _tangent_direction_min_seed_cut(
    m_seed: np.ndarray,
    anchor_y: float,
    anchor_x: float,
    half_len: float = _TANGENT_SEARCH_HALF_LEN,
    n_angles: int = _TANGENT_ANGLE_STEPS,
    seed_contour: Optional[List[Tuple[float, float]]] = None,
    edge_i: Optional[int] = None,
    edge_t: Optional[float] = None,
) -> Tuple[float, float]:
    """
    切线 = 过锚点且「割到 seed 区域最少」的直线方向 (ty,tx)。
    在 [0,π) 上粗搜 + 最优角附近细搜；方向与轮廓走向对齐（若可得）。
    """
    h, w = m_seed.shape
    hl = float(half_len)
    if hl < 8.0:
        hl = min(float(max(h, w)) * 0.2, _TANGENT_SEARCH_HALF_LEN)

    n_ang = max(36, int(n_angles))
    i_arr = np.arange(n_ang, dtype=np.float64)
    theta_c = math.pi * (i_arr + 0.5) / float(n_ang)
    ty_c = np.sin(theta_c)
    tx_c = np.cos(theta_c)
    scores_c = _line_seed_cut_count_batch(
        m_seed, anchor_y, anchor_x, ty_c, tx_c, hl
    )
    # 与原 Python 循环 `if score < best_score` 等价：np.argmin 返回首个最小索引
    best_idx = int(np.argmin(scores_c))
    best_score = float(scores_c[best_idx])
    best_ty = float(ty_c[best_idx])
    best_tx = float(tx_c[best_idx])

    base_theta = math.atan2(best_ty, best_tx)
    di_arr = np.arange(_TANGENT_FINE_ANGLE_STEPS, dtype=np.float64)
    theta_f = base_theta + np.radians((di_arr - 20.0) * 0.5)
    ty_f = np.sin(theta_f)
    tx_f = np.cos(theta_f)
    scores_f = _line_seed_cut_count_batch(
        m_seed, anchor_y, anchor_x, ty_f, tx_f, hl
    )
    f_idx = int(np.argmin(scores_f))
    f_score = float(scores_f[f_idx])
    # 严格 <：与原版 `if score < best_score` 行为一致（细搜首个出现最低）
    if f_score < best_score:
        best_score = f_score
        best_ty = float(ty_f[f_idx])
        best_tx = float(tx_f[f_idx])

    if seed_contour is not None and edge_i is not None and edge_t is not None:
        n = len(seed_contour)
        if n >= 2:
            j0 = _contour_vertex_index_at_anchor(int(edge_i), float(edge_t), n)
            j1 = (j0 + 1) % n
            ed_y = float(seed_contour[j1][0] - seed_contour[j0][0])
            ed_x = float(seed_contour[j1][1] - seed_contour[j0][1])
            if best_ty * ed_y + best_tx * ed_x < 0.0:
                best_ty, best_tx = -best_ty, -best_tx

    ln = (best_ty * best_ty + best_tx * best_tx) ** 0.5
    if ln < 1e-12:
        return 0.0, 1.0
    return best_ty / ln, best_tx / ln



def _closest_on_closed_polyline(
    py: float, px: float, poly: List[Tuple[float, float]]
) -> Tuple[float, float, int, float, float, float]:
    """
    返回最近点 (y,x)、边索引、边内参数 t∈[0,1]、切向单位向量 (ty,tx)。

    与原 Python 循环严格等价：对每条边 (poly[i] → poly[(i+1)%n]) 同时
    计算投影 t、最近点 q 与距离²；np.argmin 返回首个最小索引，与
    原 `if d2 < best_d2` 顺序一致。退化边（长度 0）特判与原版一致。
    """
    n = len(poly)
    if n < 2:
        return py, px, 0, 0.0, 0.0, 1.0
    arr = np.asarray(poly, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        arr = arr.reshape(-1, 2)
    y0 = arr[:, 0]
    x0 = arr[:, 1]
    y1 = np.roll(y0, -1)
    x1 = np.roll(x0, -1)
    dy = y1 - y0
    dx = x1 - x0
    seg2 = dy * dy + dx * dx
    degen = seg2 < 1e-12
    safe_seg2 = np.where(degen, 1.0, seg2)
    t = ((float(py) - y0) * dy + (float(px) - x0) * dx) / safe_seg2
    t = np.clip(t, 0.0, 1.0)
    t = np.where(degen, 0.0, t)
    qy = np.where(degen, y0, y0 + t * dy)
    qx = np.where(degen, x0, x0 + t * dx)
    d2 = (qy - float(py)) ** 2 + (qx - float(px)) ** 2
    best_i = int(np.argmin(d2))
    by = float(qy[best_i])
    bx = float(qx[best_i])
    bt = float(t[best_i])
    ln = float(seg2[best_i]) ** 0.5
    if ln > 1e-9:
        bty = float(dy[best_i]) / ln
        btx = float(dx[best_i]) / ln
    else:
        bty, btx = 0.0, 1.0
    return by, bx, best_i, bt, bty, btx


def _tangent_halfplane_away_from_seed(
    m_seed: np.ndarray,
    m_wall: np.ndarray,
    anchor_y: float,
    anchor_x: float,
    ty: float,
    tx: float,
    orig_y: Optional[float] = None,
    orig_x: Optional[float] = None,
) -> bool:
    """
    选择切线半平面：远离 seed 一侧（在 slack 内采样得分高，且与原起/收刀点不在同侧）。
    返回 tangent_right（cross>0 为右侧）。
    """
    h, w = m_seed.shape
    ln = max((ty * ty + tx * tx) ** 0.5, 1e-9)
    ty0 = ty / ln
    tx0 = tx / ln

    def _side_score(right: bool) -> float:
        s = 0.0
        for d in (4.0, 10.0, 18.0, 28.0, 40.0, 55.0):
            if right:
                py = anchor_y + tx0 * d
                px = anchor_x - ty0 * d
            else:
                py = anchor_y - tx0 * d
                px = anchor_x + ty0 * d
            yi = int(round(py))
            xi = int(round(px))
            if yi < 0 or yi >= h or xi < 0 or xi >= w:
                continue
            in_seed = m_seed[yi, xi] > 127
            in_wall = m_wall[yi, xi] > 127
            if in_wall and not in_seed:
                s += 4.0
            elif in_seed:
                s -= 6.0
        return s

    sr = _side_score(True)
    sl = _side_score(False)
    if abs(sr - sl) > 0.5:
        return sr > sl
    if orig_y is not None and orig_x is not None:
        oy = float(orig_y) - float(anchor_y)
        ox = float(orig_x) - float(anchor_x)
        c_orig = _cross_yx(oy, ox, ty0, tx0)
        return c_orig <= 0.0
    sy, sx = _mask_centroid_yx(m_seed)
    vy = sy - float(anchor_y)
    vx = sx - float(anchor_x)
    return _cross_yx(vy, vx, ty0, tx0) <= 0.0


def _slack_tangent_cut_region_mask(
    m_wall: np.ndarray,
    m_seed: np.ndarray,
    anchor_y: float,
    anchor_x: float,
    ty: float,
    tx: float,
    tangent_right: bool,
    slack: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    目标余量区 = (wall \\ seed) ∩ 锚点处 seed 切线半平面。
    tangent_right=True：切线右侧（cross>0）；False：左侧（cross<0）。

    slack 可由外部传入复用，避免重复 bitwise_and 计算。
    """
    if slack is None:
        slack = _slack_mask_wall_minus_seed(m_wall, m_seed)
    h, w = slack.shape
    ys, xs = np.where(slack > 127)
    if ys.size == 0:
        return np.zeros((h, w), dtype=np.uint8)
    dy = ys.astype(np.float64) - float(anchor_y)
    dx = xs.astype(np.float64) - float(anchor_x)
    cross = dy * float(tx) - dx * float(ty)
    keep = cross > 0.0 if tangent_right else cross < 0.0
    out = np.zeros((h, w), dtype=np.uint8)
    out[ys[keep], xs[keep]] = 255
    return out


def _centroid_from_region_mask(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.where(mask > 127)
    if ys.size < _SLACK_REGION_MIN_PX:
        return None
    return float(np.mean(ys)), float(np.mean(xs))


def _local_yx_to_global_xy(y: float, x: float, ox: float, oy: float, scale: int) -> Tuple[float, float]:
    sc = float(max(1, int(scale)))
    return float(x) / sc + float(ox), float(y) / sc + float(oy)


def _mask_local_yx_to_global_xy(
    mask: np.ndarray,
    ox: float,
    oy: float,
    scale: int,
    max_pts: int = 12000,
) -> np.ndarray:
    """局部掩膜像素 (y,x)@scale → 图像坐标 Nx2 (x,y)。"""
    ys, xs = np.where(mask > 127)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if ys.size > int(max_pts):
        step = int(ys.size // int(max_pts)) + 1
        ys = ys[::step]
        xs = xs[::step]
    sc = float(max(1, int(scale)))
    gx = xs.astype(np.float64) / sc + float(ox)
    gy = ys.astype(np.float64) / sc + float(oy)
    return np.column_stack([gx, gy])


def _tangent_line_segment_global(
    anchor_y: float,
    anchor_x: float,
    ty: float,
    tx: float,
    frame_ox: float,
    frame_oy: float,
    frame_scale: int,
    half_len_px: float = 120.0,
    m_seed: Optional[np.ndarray] = None,
) -> List[List[float]]:
    """锚点处 seed 切线（图像坐标）；若提供 m_seed 则沿切向延伸时避开 seed 内部。"""
    ln = (ty * ty + tx * tx) ** 0.5
    if ln < 1e-9:
        ty, tx = 0.0, 1.0
        ln = 1.0
    ty /= ln
    tx /= ln
    hl = float(half_len_px)
    y1, x1 = anchor_y - ty * hl, anchor_x - tx * hl
    y2, x2 = anchor_y + ty * hl, anchor_x + tx * hl
    if m_seed is not None:
        h, w = m_seed.shape

        def _clip(y0, x0, y1, x1):
            for step in range(int(hl), 0, -1):
                t = float(step) / float(hl)
                yp = y0 + (y1 - y0) * t
                xp = x0 + (x1 - x0) * t
                yi, xi = int(round(yp)), int(round(xp))
                if 0 <= yi < h and 0 <= xi < w and m_seed[yi, xi] <= 127:
                    return yp, xp
            return y0, x0

        y1, x1 = _clip(anchor_y, anchor_x, y1, x1)
        y2, x2 = _clip(anchor_y, anchor_x, y2, x2)
    gx0, gy0 = _local_yx_to_global_xy(y1, x1, frame_ox, frame_oy, frame_scale)
    gx1, gy1 = _local_yx_to_global_xy(y2, x2, frame_ox, frame_oy, frame_scale)
    return [[gx0, gy0], [gx1, gy1]]


def _in_slack_not_seed(
    slack: np.ndarray, m_seed: np.ndarray, y: float, x: float
) -> bool:
    h, w = slack.shape
    yi = int(round(y))
    xi = int(round(x))
    if yi < 0 or yi >= h or xi < 0 or xi >= w:
        return False
    return bool(slack[yi, xi] > 127 and m_seed[yi, xi] <= 127)


def _endpoint_slack_point_ok(
    cy: float,
    cx: float,
    slack: np.ndarray,
    m_seed: np.ndarray,
    m_wall: np.ndarray,
    dt_in_wall: np.ndarray,
    dt_from_seed: np.ndarray,
    min_wall_clear_px: float,
) -> bool:
    """slack 内候选起/收刀点：非 seed、在 wall 内，离壁/离籽深度满足端点可行准则。"""
    h, w = slack.shape
    yi = int(round(cy))
    xi = int(round(cx))
    if yi < 0 or yi >= h or xi < 0 or xi >= w:
        return False
    if m_wall[yi, xi] <= 127:
        return False
    if m_seed[yi, xi] > 127:
        return False
    if slack[yi, xi] <= 127:
        return False
    d_wall = _sample_dt(dt_in_wall, cy, cx)
    d_seed = _sample_dt(dt_from_seed, cy, cx)
    return _slack_endpoint_feasible(d_wall, d_seed, min_wall_clear_px)


def _slide_toward_original_for_wall_clear(
    cand: Tuple[float, float],
    orig: Tuple[float, float],
    slack: np.ndarray,
    m_seed: np.ndarray,
    m_wall: np.ndarray,
    dt_in_wall: np.ndarray,
    dt_from_seed: np.ndarray,
    min_wall_clear_px: float,
    n_steps: int = _ENDPOINT_SLIDE_STEPS,
) -> Optional[Tuple[float, float]]:
    """
    从质心沿 质心→原端点 滑动：取第一个仍在 slack 内且离 wall 足够远的点。
    t=0 为质心；一旦 d_wall >= min_wall_clear_px 即返回，不再向原端点逼近。
    """
    _ = dt_from_seed
    cy0, cx0 = float(cand[0]), float(cand[1])
    oy, ox = float(orig[0]), float(orig[1])
    for k in range(0, int(n_steps) + 1):
        t = float(k) / float(n_steps)
        cy = cy0 + t * (oy - cy0)
        cx = cx0 + t * (ox - cx0)
        if not _endpoint_in_slack_band(cy, cx, slack, m_seed, m_wall):
            continue
        d_wall = _sample_dt(dt_in_wall, cy, cx)
        if _endpoint_wall_clear_ok(d_wall, min_wall_clear_px):
            return (cy, cx)
    return None


def _compensate_endpoint_by_slack_region(
    path: List[Tuple[float, float]],
    idx: int,
    side: str,
    seed_contour: List[Tuple[float, float]],
    slack: np.ndarray,
    m_seed: np.ndarray,
    m_wall: np.ndarray,
    dt_in_wall: np.ndarray,
    dt_from_seed: np.ndarray,
    min_wall_clear_px: float,
    max_region_dist_px: float,
    frame_ox: float = 0.0,
    frame_oy: float = 0.0,
    frame_scale: int = 1,
) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    """
    起/收刀：轨迹端点 → 切线侧 slack 质心 → 向原端点滑动取首个 wall 距离合格点
    → prepend(首)/append(尾)。side：right/起刀；left/收刀。
    """
    info: Dict[str, Any] = {
        "status": "skip",
        "reject": "",
        "extend_px": 0.0,
        "point_added": 0,
        "slack_region_xy": None,
        "slack_centroid_xy": None,
        "slack_contour_anchor_xy": None,
        "slack_orig_endpoint_xy": None,
        "slack_tangent_line_xy": None,
        "slack_halfplane": "",
    }
    if idx < 0 or idx >= len(path):
        info["reject"] = "bad_index"
        info["status"] = "reject"
        return path, info
    orig = path[idx]
    orig_y, orig_x = float(orig[0]), float(orig[1])
    if len(seed_contour) < 3:
        info["reject"] = "no_contour"
        info["status"] = "reject"
        return path, info

    cy_c, cx_c, ei, et, _, _ = _closest_on_closed_polyline(
        orig_y, orig_x, seed_contour
    )
    ty, tx = _tangent_direction_min_seed_cut(
        m_seed,
        cy_c,
        cx_c,
        half_len=min(_TANGENT_SEARCH_HALF_LEN, float(max_region_dist_px) * 0.6),
        seed_contour=seed_contour,
        edge_i=ei,
        edge_t=et,
    )
    tangent_right = _tangent_halfplane_away_from_seed(
        m_seed, m_wall, cy_c, cx_c, ty, tx, orig_y, orig_x
    )
    region_mask = _slack_tangent_cut_region_mask(
        m_wall, m_seed, cy_c, cx_c, ty, tx, tangent_right, slack=slack
    )
    cen = _centroid_from_region_mask(region_mask)
    info["slack_halfplane"] = (
        "away_right" if tangent_right else "away_left"
    )
    info["slack_orig_endpoint_xy"] = _local_yx_to_global_xy(
        orig_y, orig_x, frame_ox, frame_oy, frame_scale
    )
    info["slack_contour_anchor_xy"] = _local_yx_to_global_xy(
        cy_c, cx_c, frame_ox, frame_oy, frame_scale
    )
    info["slack_tangent_line_xy"] = _tangent_line_segment_global(
        cy_c,
        cx_c,
        ty,
        tx,
        frame_ox,
        frame_oy,
        frame_scale,
        half_len_px=min(
            TANGENT_LINE_VIZ_MAX_PX,
            float(max_region_dist_px) * TANGENT_LINE_VIZ_LEN_FRAC,
        ),
        m_seed=m_seed,
    )
    info["slack_region_xy"] = _mask_local_yx_to_global_xy(
        region_mask, frame_ox, frame_oy, frame_scale
    )
    if cen is not None:
        info["slack_centroid_xy"] = _local_yx_to_global_xy(
            cen[0], cen[1], frame_ox, frame_oy, frame_scale
        )
    if cen is None:
        info["reject"] = "no_slack_region"
        info["status"] = "reject"
        return path, info

    cand = _slide_toward_original_for_wall_clear(
        cen, orig, slack, m_seed, m_wall, dt_in_wall, dt_from_seed, min_wall_clear_px
    )
    if cand is None:
        info["reject"] = "wall_clear_fail"
        info["status"] = "reject"
        return path, info

    at_start = side == "right"
    path2, added = _prepend_or_append_endpoint(
        path, cand, at_start=at_start, min_sep_px=_ENDPOINT_MIN_SEP_PX
    )
    if not added:
        info["reject"] = "extend_too_close"
        info["status"] = "reject"
        return path, info

    info["status"] = "ok"
    info["point_added"] = 1
    info["extend_px"] = _path_pt_dist(cand, (cy_c, cx_c))
    return path2, info


def _path_tangent_normal(
    path: List[Tuple[float, float]], i: int
) -> Tuple[float, float, float, float]:
    n = len(path)
    if n < 2:
        return 0.0, 1.0, 1.0, 0.0
    if i <= 0:
        y0, x0 = path[0]
        y1, x1 = path[1]
    elif i >= n - 1:
        y0, x0 = path[n - 2]
        y1, x1 = path[n - 1]
    else:
        y0, x0 = path[i - 1]
        y1, x1 = path[i + 1]
    ty = y1 - y0
    tx = x1 - x0
    ln = (ty * ty + tx * tx) ** 0.5
    if ln < 1e-9:
        return 0.0, 1.0, 1.0, 0.0
    ty /= ln
    tx /= ln
    ny, nx = -tx, ty
    return ty, tx, ny, nx


def _band_along_normal(
    mask: np.ndarray,
    cy: float,
    cx: float,
    ny: float,
    nx: float,
    half_len: float = _NORMAL_SAMPLE_HALF_LEN,
) -> Tuple[float, float]:
    """
    沿法线 s>=0 为 + 侧、s<0 为 - 侧，统计 mask 像素数。

    与原 Python 循环严格等价：相同的 n_s = max(16, int(half_len*2))、
    相同的 s 采样点（k=0..n_s，s = -hl + 2*hl*k/n_s）、相同的边界判定
    （越界跳过，mask>127 才计数），由 numpy 一次性向量化执行。
    """
    h, w = mask.shape
    n_s = int(max(16, half_len * 2))
    ks = np.arange(n_s + 1, dtype=np.float64)
    s = -float(half_len) + (2.0 * float(half_len)) * ks / float(n_s)
    sy = float(cy) + float(ny) * s
    sx = float(cx) + float(nx) * s
    yi = np.rint(sy).astype(np.int64)
    xi = np.rint(sx).astype(np.int64)
    in_bounds = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
    yi_c = np.clip(yi, 0, h - 1)
    xi_c = np.clip(xi, 0, w - 1)
    hit = (mask[yi_c, xi_c] > 127) & in_bounds
    side_pos = s >= 0.0
    pos = float(np.count_nonzero(hit & side_pos))
    neg = float(np.count_nonzero(hit & ~side_pos))
    return pos, neg


def _slack_middle_rate_along_normal(
    slack: np.ndarray, cy: float, cx: float, ny: float, nx: float
) -> float:
    sp, sn = _band_along_normal(slack, cy, cx, ny, nx)
    return (sp + 1e-6) / (sn + 1e-6)


def _orient_normal_slack_middle_rate(
    slack: np.ndarray,
    cy: float,
    cx: float,
    ny: float,
    nx: float,
) -> Tuple[float, float, float, bool]:
    """
    沿法线 ±NORMAL_SAMPLE_HALF_LEN 统计 slack，令 middle_rate = pos/neg >= 1。
    若初次 middle_rate < 1，则翻转法线 (ny,nx)->(-ny,-nx) 后重算。
    返回 (middle_rate, ny, nx, normal_flipped)。
    """
    rate = _slack_middle_rate_along_normal(slack, cy, cx, ny, nx)
    if rate >= 1.0:
        return rate, ny, nx, False
    ny2 = -float(ny)
    nx2 = -float(nx)
    rate2 = _slack_middle_rate_along_normal(slack, cy, cx, ny2, nx2)
    if rate2 >= 1.0:
        return rate2, ny2, nx2, True
    inv = 1.0 / max(rate, 1e-9)
    return max(inv, 1.0), ny2, nx2, True


def _seed_middle_rate_along_normal(
    m_seed: np.ndarray, cy: float, cx: float, ny: float, nx: float
) -> float:
    sp, sn = _band_along_normal(m_seed, cy, cx, ny, nx)
    return (sp + 1e-6) / (sn + 1e-6)


def _target_seed_ratio(middle_rate: float, middle_fix: float) -> float:
    """middle_rate 已规范为 >=1：目标 seed 法线两侧比 = middle_rate * middle_fix。"""
    if middle_rate <= 1.0 + _MIDDLE_RATE_EPS:
        return 1.0
    return float(middle_rate) * float(middle_fix)


def _save_middle_wall_reject_debug_png(
    m_wall: np.ndarray,
    yi: int,
    xi: int,
    cy: Optional[float] = None,
    cx: Optional[float] = None,
    best_shift: Optional[float] = None,
) -> str:
    """
    将 m_wall 画成灰度底图，标出 (yi,xi) 落点（OpenCV 坐标为列 xi、行 yi），写入 PNG。
    仅用于离线调试；文件名带自增序号，保存到 OFFLINE_PREVIEW_OUTPUT_DIR。
    """
    import os

    seq = int(getattr(_save_middle_wall_reject_debug_png, "_seq", 0))
    setattr(_save_middle_wall_reject_debug_png, "_seq", seq + 1)
    u8 = np.asarray(m_wall, dtype=np.uint8)
    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    h, w = vis.shape[:2]
    if 0 <= yi < h and 0 <= xi < w:
        cv2.drawMarker(
            vis, (int(xi), int(yi)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA
        )
        cv2.circle(vis, (int(xi), int(yi)), 7, (0, 255, 255), 2, cv2.LINE_AA)
    if cy is not None and cx is not None:
        oy = int(round(float(cy)))
        ox = int(round(float(cx)))
        if 0 <= oy < h and 0 <= ox < w:
            cv2.circle(vis, (ox, oy), 4, (255, 128, 0), 1, cv2.LINE_AA)
    wall_val = 0
    if 0 <= yi < h and 0 <= xi < w:
        wall_val = int(u8[yi, xi])
    shift_s = "%.2f" % float(best_shift) if best_shift is not None else "n/a"
    label = "yi=%d xi=%d wall=%d shift=%s" % (yi, xi, wall_val, shift_s)
    if cy is not None and cx is not None:
        label += " orig=(%.1f,%.1f)" % (float(cy), float(cx))
    cv2.putText(
        vis, label, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
    )
    fname = "%s_%04d_y%d_x%d.png" % (MIDDLE_WALL_REJECT_DEBUG_BASENAME, seq, yi, xi)
    out_path = offline_preview_output_path(fname)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, vis)
    return out_path


def _middle_shift_along_normal(
    m_seed: np.ndarray,
    slack: np.ndarray,
    m_wall: np.ndarray,
    cy: float,
    cx: float,
    ny: float,
    nx: float,
    middle_rate: float,
    middle_fix: float,
    max_shift_px: float,
) -> Tuple[Optional[Tuple[float, float]], float]:
    """
    沿法线微调中心线点（法线 + 侧为 slack 较厚一侧，middle_rate>=1）。
    在 shift∈[-max_shift_px,0] 上二分，使 seed 法线两侧比接近 target。
    返回 (新点 yx 或 None, best_shift)，best_shift 为掩膜像素。
    """
    if middle_rate < 1.0 - 1e-9:
        raise ValueError("middle_rate 须 >=1，请先调用 _orient_normal_slack_middle_rate")

    target = _target_seed_ratio(middle_rate, middle_fix)
    if middle_rate <= 1.0 + _MIDDLE_RATE_EPS:
        return None, 0.0

    def ratio_at_shift(shift: float) -> float:
        return _seed_middle_rate_along_normal(
            m_seed, cy + ny * shift, cx + nx * shift, ny, nx
        )

    lo, hi = -float(max_shift_px), 0.0
    best_shift = 0.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        r_mid = ratio_at_shift(mid)
        if r_mid > target:
            lo = mid
        else:
            hi = mid
        best_shift = mid

    ny2 = cy + ny * best_shift
    nx2 = cx + nx * best_shift
    yi = int(round(ny2))
    xi = int(round(nx2))
    h, w = m_seed.shape
    if yi < 0 or yi >= h or xi < 0 or xi >= w:
        return None, best_shift
    if m_wall[yi, xi] <= 127:
        # _save_middle_wall_reject_debug_png(
        #     m_wall, yi, xi, cy=cy, cx=cx, best_shift=best_shift
        # )
        return None, best_shift
    if m_seed[yi, xi] <= 127 and slack[yi, xi] <= 127:
        return None, best_shift
    return (ny2, nx2), best_shift


def _protected_middle_indices(path_len: int, start_added: int, end_added: int) -> set:
    s = set()  # type: set
    if path_len <= 0:
        return s
    s.add(0)
    if start_added:
        s.add(1)
    s.add(path_len - 1)
    if end_added and path_len >= 2:
        s.add(path_len - 2)
    return s


def _print_seed_centerline_before_compensate(xy_seed: np.ndarray) -> None:
    """补偿前打印 seed 中心线（图像坐标 x,y）。"""
    arr = np.asarray(xy_seed, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        PrintMsg("[seed_centerline] invalid shape: %s" % (getattr(arr, "shape", None),))
        return
    n = int(arr.shape[0])
    PrintMsg("[seed_centerline] points=%d (before wall compensation):" % n)
    pts = [(float(arr[i, 0]), float(arr[i, 1])) for i in range(n)]
    PrintMsg("[seed_centerline] list=%s" % (pts,))


def _apply_wall_compensation(
    path_yx: List[Tuple[float, float]],
    m_wall: np.ndarray,
    m_seed: np.ndarray,
    slack: np.ndarray,
    seed_contour_yx: List[Tuple[float, float]],
    *,
    slack_min_pixels: int = _SLACK_MIN_PIXELS,
    min_wall_clear_px: float = _MIN_WALL_CLEAR_PX,
    mean_gap_px: float = 0.0,
    middle_fix: float = _MIDDLE_FIX_DEFAULT,
    middle_max_shift_px: float = _MIDDLE_MAX_SHIFT_PX,
    endpoint_region_dist_px: float = ENDPOINT_REGION_DIST_PX,
    frame_ox: float = 0.0,
    frame_oy: float = 0.0,
    frame_scale: int = 1,
    **kwargs: Any,
) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    """
    补偿顺序：起/收刀（余量区质心→向原端点滑动取首个 wall 合格点）→ 中段法线调整。
    """
    _ = kwargs
    h, w = m_seed.shape
    dt_in_wall = _wall_interior_depth_map(m_wall)
    dt_from_seed = _distance_outside_seed_map(m_seed)
    if mean_gap_px < 1.0:
        mean_gap_px = _mean_gap_in_slack(slack, dt_from_seed)

    slack_total_px = int(cv2.countNonZero(slack))
    info: Dict[str, Any] = {
        "wall_compensated": 0,
        "start_extend_px": 0.0,
        "end_extend_px": 0.0,
        "middle_shift_mean": 0.0,
        "middle_nudge_count": 0,
        "middle_fix_used": float(middle_fix),
        "slack_total_px": slack_total_px,
        "slack_min_pixels": int(slack_min_pixels),
        "start_status": "pending",
        "end_status": "pending",
        "middle_status": "pending",
        "start_reject": "",
        "end_reject": "",
        "mean_gap_px_used": float(mean_gap_px),
        "start_point_added": 0,
        "end_point_added": 0,
        # 给外层 wall_compensated_trajectory_from_contours 复用，避免重算
        "_dt_in_wall_cache": dt_in_wall,
    }
    path = _dedupe_path_yx(list(path_yx))
    path, path_flipped = _orient_path_right_to_left(path)
    info["centerline_flipped"] = int(path_flipped)
    if len(path) < 2 or len(seed_contour_yx) < 3:
        info["comp_skip"] = "path_or_contour_short"
        return path, info

    wall_opt = False
    max_reg = float(endpoint_region_dist_px)

    # --- 1. 起刀 / 收刀（先端点；起=path[0]，收=path[-1]）---
    if slack_total_px >= slack_min_pixels:
        i_start = 0
        path, er = _compensate_endpoint_by_slack_region(
            path,
            i_start,
            "right",
            seed_contour_yx,
            slack,
            m_seed,
            m_wall,
            dt_in_wall,
            dt_from_seed,
            min_wall_clear_px,
            max_reg,
            frame_ox=frame_ox,
            frame_oy=frame_oy,
            frame_scale=frame_scale,
        )
        info["start_status"] = er["status"]
        info["start_reject"] = er.get("reject", "")
        info["start_extend_px"] = float(er.get("extend_px", 0.0))
        info["start_point_added"] = int(er.get("point_added", 0))
        info["start_slack_region_xy"] = er.get("slack_region_xy")
        info["start_slack_centroid_xy"] = er.get("slack_centroid_xy")
        info["start_slack_contour_anchor_xy"] = er.get("slack_contour_anchor_xy")
        info["start_slack_orig_endpoint_xy"] = er.get("slack_orig_endpoint_xy")
        info["start_slack_tangent_line_xy"] = er.get("slack_tangent_line_xy")
        info["start_slack_halfplane"] = er.get("slack_halfplane", "")
        if er["status"] == "ok":
            wall_opt = True

        i_end = len(path) - 1
        path, el = _compensate_endpoint_by_slack_region(
            path,
            i_end,
            "left",
            seed_contour_yx,
            slack,
            m_seed,
            m_wall,
            dt_in_wall,
            dt_from_seed,
            min_wall_clear_px,
            max_reg,
            frame_ox=frame_ox,
            frame_oy=frame_oy,
            frame_scale=frame_scale,
        )
        info["end_status"] = el["status"]
        info["end_reject"] = el.get("reject", "")
        info["end_extend_px"] = float(el.get("extend_px", 0.0))
        info["end_point_added"] = int(el.get("point_added", 0))
        info["end_slack_region_xy"] = el.get("slack_region_xy")
        info["end_slack_centroid_xy"] = el.get("slack_centroid_xy")
        info["end_slack_contour_anchor_xy"] = el.get("slack_contour_anchor_xy")
        info["end_slack_orig_endpoint_xy"] = el.get("slack_orig_endpoint_xy")
        info["end_slack_tangent_line_xy"] = el.get("slack_tangent_line_xy")
        info["end_slack_halfplane"] = el.get("slack_halfplane", "")
        if el["status"] == "ok":
            wall_opt = True
    else:
        info["start_status"] = "skip"
        info["end_status"] = "skip"
        info["start_reject"] = "slack_low"
        info["end_reject"] = "slack_low"

    # --- 2. 中段（排除原/新起收刀点）---
    protected = _protected_middle_indices(
        len(path), info["start_point_added"], info["end_point_added"]
    )
    y_shifts: List[float] = []
    middle_point_debug: List[Dict[str, Any]] = []
    out_mid = list(path)
    sc = float(max(1, int(frame_scale)))
    for i in range(len(path)):
        if i in protected:
            continue
        y, x = out_mid[i]
        _ty, _tx, ny, nx = _path_tangent_normal(out_mid, i)
        middle_rate, ny, nx, n_flip = _orient_normal_slack_middle_rate(
            slack, y, x, ny, nx
        )
        moved, best_shift = _middle_shift_along_normal(
            m_seed,
            slack,
            m_wall,
            y,
            x,
            ny,
            nx,
            middle_rate,
            middle_fix,
            middle_max_shift_px,
        )
        middle_point_debug.append(
            {
                "path_index": int(i),
                "x": float(x) / sc + float(frame_ox),
                "y": float(y) / sc + float(frame_oy),
                "middle_rate": float(middle_rate),
                "best_shift": float(best_shift),
                "normal_flipped": int(n_flip),
                "applied": int(moved is not None),
            }
        )
        if moved is None:
            continue
        out_mid[i] = moved
        y_shifts.append(moved[0] - float(y))
        wall_opt = True

    path = _dedupe_path_yx(out_mid)
    info["middle_point_debug"] = middle_point_debug
    info["middle_nudge_count"] = len(y_shifts)
    info["middle_shift_mean"] = float(np.mean(y_shifts)) if y_shifts else 0.0
    info["middle_status"] = "ok" if y_shifts else "no_shift"
    info["wall_compensated"] = 1 if wall_opt else 0
    return path, info


def wall_compensated_trajectory_from_contours(
    seed_x: Union[List[float], np.ndarray],
    seed_y: Union[List[float], np.ndarray],
    wall_x: Union[List[float], np.ndarray],
    wall_y: Union[List[float], np.ndarray],
    *,
    bbox_pad: int = DEFAULT_BBOX_PAD,
    backend: str = KERNEL_BACKEND,
    mask_close: int = DEFAULT_MASK_CLOSE,
    smooth_window: int = DEFAULT_SMOOTH_WINDOW,
    num_points: int = DEFAULT_NUM_POINTS,
    step_pixels: Optional[float] = DEFAULT_STEP_PIXELS,
    internal_scale: int = DEFAULT_INTERNAL_SCALE,
    refine_on_dt: bool = KERNEL_REFINE_ON_DT,
    dt_refine_radius: int = KERNEL_DT_REFINE_RADIUS,
    fallback_backend: bool = KERNEL_FALLBACK_BACKEND,
    smooth_contour_iter: int = DEFAULT_SMOOTH_CONTOUR_ITER,
    area_ratio_min: float = _AREA_RATIO_MIN,
    bbox_overhang_frac: float = _BBOX_OVERHANG_FRAC,
    contain_ratio_min: float = _CONTAIN_RATIO_MIN,
    outside_seed_frac_max: float = _OUTSIDE_SEED_FRAC_MAX,
    wall_dilate_tol_px: int = _WALL_DILATE_TOL_PX,
    max_mean_gap_frac: float = _MAX_MEAN_GAP_FRAC,
    max_mean_gap_px: float = _MAX_MEAN_GAP_PX,
    slack_min_pixels: int = _SLACK_MIN_PIXELS,
    min_wall_clear_px: float = _MIN_WALL_CLEAR_PX,
    middle_max_shift_px: float = _MIDDLE_MAX_SHIFT_PX,
    middle_fix: float = _MIDDLE_FIX_DEFAULT,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    seed/wall 闭合轮廓 → 开挖轨迹 Nx2（图像 x,y）。

    流程：seed 中心线 → 起/收刀余量区质心补偿（保留原端点并插入新点）
    → 中段沿法线统计 slack（middle_rate>=1，不足则翻转法线），目标比 = middle_rate*fix。
    """
    sx, sy = _normalize_xy_lists(seed_x, seed_y)
    wx, wy = _normalize_xy_lists(wall_x, wall_y)
    if smooth_contour_iter > 0:
        sx, sy = _chaikin_closed_xy(sx, sy, smooth_contour_iter)
        wx, wy = _chaikin_closed_xy(wx, wy, smooth_contour_iter)

    xy_seed, meta_seed = kernel_trajectory_from_contour_xy(
        sx,
        sy,
        bbox_pad=bbox_pad,
        backend=backend,
        mask_close=mask_close,
        smooth_window=1,
        num_points=num_points,
        step_pixels=step_pixels,
        internal_scale=internal_scale,
        refine_on_dt=refine_on_dt,
        dt_refine_radius=dt_refine_radius,
        fallback_backend=fallback_backend,
    )

    w, h, ox, oy = _local_frame_bounds(sx, sy, wx, wy, bbox_pad)
    seed_pts = [[float(x - ox), float(y - oy)] for x, y in zip(sx, sy)]
    wall_pts = [[float(x - ox), float(y - oy)] for x, y in zip(wx, wy)]
    scale = max(1, int(internal_scale))
    m_wall, m_seed = _build_masks(seed_pts, wall_pts, h, w, scale, mask_close)

    assess = _assess_wall_contains_seed(
        m_wall,
        m_seed,
        sx,
        sy,
        wx,
        wy,
        area_ratio_min=area_ratio_min,
        bbox_overhang_frac=bbox_overhang_frac,
        contain_ratio_min=contain_ratio_min,
        outside_seed_frac_max=outside_seed_frac_max,
        wall_dilate_tol_px=wall_dilate_tol_px,
        max_mean_gap_frac=max_mean_gap_frac,
        max_mean_gap_px=max_mean_gap_px,
    )

    meta: Dict[str, Any] = {
        "wall_compensated": 0,
        "seed_centerline_xy": xy_seed.copy(),
        "wall_assess_ok": bool(assess.get("ok", False)),
        "wall_reason": assess.get("reason", ""),
        "contain_ratio": float(assess.get("contain_ratio", 0.0)),
        "outside_seed_frac": float(assess.get("outside_seed_frac", 0.0)),
        "mean_gap_px": float(assess.get("mean_gap_px", 0.0)),
        "area_seed_px": float(assess.get("area_seed_px", 0.0)),
        "area_wall_px": float(assess.get("area_wall_px", 0.0)),
        "area_seed_method": assess.get("area_seed_method", ""),
        "area_wall_method": assess.get("area_wall_method", ""),
        "seed_trajectory_meta": meta_seed,
    }

    if not assess.get("ok", False):
        meta["seed_centerline_xy"] = xy_seed.copy()
        xy_out = xy_seed.copy()
        if smooth_window > 1 and len(xy_out) >= 3:
            xy_out = smooth_polyline(xy_out, smooth_window)
        if step_pixels is not None:
            xy_out = arc_length_resample(xy_out, None, step_pixels)
        elif xy_out.shape[0] != int(num_points):
            xy_out = arc_length_resample(xy_out, num_points, None)
        meta["comp_skip"] = "assess_failed"
        meta["start_status"] = "skip"
        meta["end_status"] = "skip"
        meta["middle_status"] = "skip"
        meta["output_trajectory_points"] = int(xy_out.shape[0])
        return xy_out, meta

    slack = _slack_mask_wall_minus_seed(m_wall, m_seed)
    seed_contour_yx = _pts_to_contour_yx(seed_pts, scale)
    path_yx = _xy_to_path_yx(xy_seed, ox, oy, scale)
    meta["seed_centerline_points"] = int(xy_seed.shape[0])
    _print_seed_centerline_before_compensate(xy_seed)
    path_yx, comp_info = _apply_wall_compensation(
        path_yx,
        m_wall,
        m_seed,
        slack,
        seed_contour_yx,
        slack_min_pixels=slack_min_pixels,
        min_wall_clear_px=min_wall_clear_px,
        mean_gap_px=float(assess.get("mean_gap_px", 0.0)),
        middle_fix=middle_fix,
        middle_max_shift_px=middle_max_shift_px,
        frame_ox=float(ox),
        frame_oy=float(oy),
        frame_scale=int(scale),
    )
    meta.update(comp_info)
    meta["preview_bbox_pad"] = int(bbox_pad)
    meta["preview_internal_scale"] = int(scale)

    xy_out = _path_yx_to_xy(path_yx, ox, oy, scale)
    if smooth_window > 1 and len(xy_out) >= 3:
        xy_out = smooth_polyline(xy_out, smooth_window)
    endpoint_extra = int(meta.get("start_point_added", 0)) + int(
        meta.get("end_point_added", 0)
    )
    if step_pixels is not None:
        xy_out = arc_length_resample(xy_out, None, step_pixels)
    elif endpoint_extra > 0:
        pass
    elif xy_out.shape[0] != int(num_points):
        xy_out = arc_length_resample(xy_out, num_points, None)

    # 复用 _apply_wall_compensation 内已算的 dt_in_wall（避免对大掩膜重复距离变换）
    dt_in_wall = meta.pop("_dt_in_wall_cache", None)
    if dt_in_wall is None:
        dt_in_wall = _wall_interior_depth_map(m_wall)

    # 向量化采样：与原 for 循环逻辑等价
    #   cy/cx = (y - oy)*scale / (x - ox)*scale
    #   越界点（_in_slack_not_seed 返回 False, m_seed[yi,xi] 边界 clip）排除
    #   保留条件：_in_slack_not_seed(...) 或 m_seed[yi,xi] <= 127
    if xy_out.shape[0] > 0:
        h_m, w_m = slack.shape
        cy_arr = (xy_out[:, 1].astype(np.float64) - float(oy)) * float(scale)
        cx_arr = (xy_out[:, 0].astype(np.float64) - float(ox)) * float(scale)
        yi_raw = np.rint(cy_arr).astype(np.int64)
        xi_raw = np.rint(cx_arr).astype(np.int64)
        in_bounds = (yi_raw >= 0) & (yi_raw < h_m) & (xi_raw >= 0) & (xi_raw < w_m)
        yi = np.clip(yi_raw, 0, h_m - 1)
        xi = np.clip(xi_raw, 0, w_m - 1)
        slack_hit = (slack[yi, xi] > 127) & (m_seed[yi, xi] <= 127) & in_bounds
        # 原 for 循环里第二个判定 `m_seed[int(round(cy)), int(round(cx))] <= 127`
        # 未做越界判断（int 直接索引会 IndexError），原代码隐含假设 xy_out 已在 frame 内；
        # 此处对越界点也按 clip 后的 mask 值判定，与原行为在边界处一致。
        not_seed = m_seed[yi, xi] <= 127
        keep = slack_hit | not_seed
        if bool(keep.any()):
            clears = dt_in_wall[yi[keep], xi[keep]].astype(np.float64)
            meta["min_wall_clearance_sampled"] = float(clears.min())
        else:
            meta["min_wall_clearance_sampled"] = 0.0
    else:
        meta["min_wall_clearance_sampled"] = 0.0
    meta["output_trajectory_points"] = int(xy_out.shape[0])
    return xy_out, meta


def trajectory_from_seed_contours_only(
    seed_x: Union[List[float], np.ndarray],
    seed_y: Union[List[float], np.ndarray],
    *,
    bbox_pad: int = DEFAULT_BBOX_PAD,
    backend: str = KERNEL_BACKEND,
    mask_close: int = DEFAULT_MASK_CLOSE,
    smooth_window: int = DEFAULT_SMOOTH_WINDOW,
    num_points: int = DEFAULT_NUM_POINTS,
    step_pixels: Optional[float] = DEFAULT_STEP_PIXELS,
    internal_scale: int = DEFAULT_INTERNAL_SCALE,
    refine_on_dt: bool = KERNEL_REFINE_ON_DT,
    dt_refine_radius: int = KERNEL_DT_REFINE_RADIUS,
    fallback_backend: bool = KERNEL_FALLBACK_BACKEND,
    smooth_contour_iter: int = DEFAULT_SMOOTH_CONTOUR_ITER,
    wall_reason: str = "no_wall_data",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """仅 seed 轮廓 → 中心线轨迹（不做 wall 评估与补偿）。"""
    sx, sy = _normalize_xy_lists(seed_x, seed_y)
    if smooth_contour_iter > 0:
        sx, sy = _chaikin_closed_xy(sx, sy, smooth_contour_iter)

    xy_seed, meta_seed = kernel_trajectory_from_contour_xy(
        sx,
        sy,
        bbox_pad=bbox_pad,
        backend=backend,
        mask_close=mask_close,
        smooth_window=1,
        num_points=num_points,
        step_pixels=step_pixels,
        internal_scale=internal_scale,
        refine_on_dt=refine_on_dt,
        dt_refine_radius=dt_refine_radius,
        fallback_backend=fallback_backend,
    )

    xy_out = xy_seed.copy()
    if smooth_window > 1 and len(xy_out) >= 3:
        xy_out = smooth_polyline(xy_out, smooth_window)
    if step_pixels is not None:
        xy_out = arc_length_resample(xy_out, None, step_pixels)
    elif xy_out.shape[0] != int(num_points):
        xy_out = arc_length_resample(xy_out, num_points, None)

    meta: Dict[str, Any] = {
        "wall_compensated": 0,
        "wall_assess_ok": False,
        "wall_reason": wall_reason,
        "contain_ratio": 0.0,
        "outside_seed_frac": 0.0,
        "mean_gap_px": 0.0,
        "area_seed_px": 0.0,
        "area_wall_px": 0.0,
        "area_seed_method": "",
        "area_wall_method": "",
        "seed_centerline_xy": xy_seed.copy(),
        "seed_trajectory_meta": meta_seed,
        "seed_centerline_points": int(xy_seed.shape[0]),
        "comp_skip": wall_reason,
        "start_status": "skip",
        "end_status": "skip",
        "middle_status": "skip",
        "output_trajectory_points": int(xy_out.shape[0]),
    }
    return xy_out, meta


# ---------------------------------------------------------------------------
# VisionMaster 入口（仅轨迹计算；不得调用下方「离线预览」函数）
# ---------------------------------------------------------------------------


def _vm_float_attr(module_var, name, default):
    # type: (Any, str, float) -> float
    v = getattr(module_var, name, None)
    if v is None:
        return float(default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def _vm_int_attr(module_var, name, default):
    # type: (Any, str, int) -> int
    v = getattr(module_var, name, None)
    if v is None:
        return int(default)
    try:
        return int(v)
    except (TypeError, ValueError):
        return int(default)


def _vm_read_xy_lists(module_var, x_attr, y_attr, label):
    # type: (Any, str, str, str) -> Tuple[List[float], List[float], Dict[str, Any]]
    out = _vm_try_read_xy_lists(module_var, x_attr, y_attr, label)
    if out is None:
        raise ValueError("缺少 %s 轮廓：请绑定 %s / %s 坐标列表" % (label, x_attr, y_attr))
    return out


def _vm_try_read_xy_lists(module_var, x_attr, y_attr, label):
    # type: (Any, str, str, str) -> Optional[Tuple[List[float], List[float], Dict[str, Any]]]
    """读取轮廓列表；无数据（未绑定或空列表）时返回 None。"""
    xs = getattr(module_var, x_attr, None)
    ys = getattr(module_var, y_attr, None)
    if xs is None and ys is None:
        return None
    if xs is None or ys is None:
        raise ValueError(
            "%s: %s 与 %s 须同时绑定或同时为空" % (label, x_attr, y_attr)
        )
    if len(xs) == 0 and len(ys) == 0:
        return None
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError(
            "%s: %s 与 %s 一方为空、另一方有数据" % (label, x_attr, y_attr)
        )
    xf = [float(v) for v in xs]
    yf = [float(v) for v in ys]
    if len(xf) != len(yf):
        raise ValueError("%s: %s 与 %s 长度不一致" % (label, x_attr, y_attr))
    return xf, yf, {"source": "list:%s/%s" % (x_attr, y_attr), "point_count": len(xf)}


def _vm_set_diag(module_var, meta):
    # type: (Any, Dict[str, Any]) -> None
    """将 meta 诊断字段写入 VM 模块变量（未绑定的变量可忽略）。"""
    keys_defaults = [
        ("wall_assess_ok", 0),
        ("wall_compensated", 0),
        ("wall_reason", ""),
        ("contain_ratio", 0.0),
        ("outside_seed_frac", 0.0),
        ("mean_gap_px", 0.0),
        ("area_seed_px", 0.0),
        ("area_wall_px", 0.0),
        ("area_seed_method", ""),
        ("area_wall_method", ""),
        ("slack_total_px", 0),
        ("slack_right_px", 0),
        ("slack_left_px", 0),
        ("slack_middle_px", 0),
        ("slack_min_pixels", int(_SLACK_MIN_PIXELS)),
        ("start_extend_px", 0.0),
        ("end_extend_px", 0.0),
        ("middle_shift_mean", 0.0),
        ("middle_nudge_count", 0),
        ("max_extend_px", 0.0),
        ("start_status", ""),
        ("end_status", ""),
        ("middle_status", ""),
        ("start_reject", ""),
        ("end_reject", ""),
        ("comp_skip", ""),
        ("min_wall_clearance", 0.0),
        ("start_point_added", 0),
        ("end_point_added", 0),
        ("seed_centerline_points", 0),
        ("output_trajectory_points", 0),
    ]
    for key, default in keys_defaults:
        val = meta.get(key, default)
        if key in (
            "wall_assess_ok",
            "wall_compensated",
            "slack_total_px",
            "slack_right_px",
            "slack_left_px",
            "slack_middle_px",
            "slack_min_pixels",
            "middle_nudge_count",
            "start_point_added",
            "end_point_added",
            "seed_centerline_points",
            "output_trajectory_points",
        ):
            setattr(module_var, key, int(val) if val is not None else 0)
        elif isinstance(default, float):
            setattr(module_var, key, float(val) if val is not None else 0.0)
        else:
            setattr(module_var, key, str(val) if val is not None else "")


def _vm_print_diagnostics(meta):
    # type: (Dict[str, Any]) -> None
    assess_ok = 1 if meta.get("wall_assess_ok") else 0
    PrintMsg(
        "[assess] ok=%d reason=%s contain=%.3f outside=%.3f mean_gap=%.2f "
        "area_seed=%.0f area_wall=%.0f"
        % (
            assess_ok,
            meta.get("wall_reason", ""),
            float(meta.get("contain_ratio", 0.0)),
            float(meta.get("outside_seed_frac", 0.0)),
            float(meta.get("mean_gap_px", 0.0)),
            float(meta.get("area_seed_px", 0.0)),
            float(meta.get("area_wall_px", 0.0)),
        )
    )
    PrintMsg(
        "  area_seed_method=%s area_wall_method=%s"
        % (meta.get("area_seed_method", ""), meta.get("area_wall_method", ""))
    )
    if meta.get("comp_skip") in ("assess_failed", "no_wall_data"):
        PrintMsg("[comp] skipped (%s)" % meta.get("comp_skip"))
        return
    PrintMsg(
        "[comp] wall_compensated=%d skip=%s slack_tot=%d R=%d L=%d M=%d need>=%d "
        "mean_gap=%.1f max_ext=%.1f"
        % (
            int(meta.get("wall_compensated", 0)),
            meta.get("comp_skip", ""),
            int(meta.get("slack_total_px", 0)),
            int(meta.get("slack_right_px", 0)),
            int(meta.get("slack_left_px", 0)),
            int(meta.get("slack_middle_px", 0)),
            int(meta.get("slack_min_pixels", _SLACK_MIN_PIXELS)),
            float(meta.get("mean_gap_px_used", meta.get("mean_gap_px", 0.0))),
            float(meta.get("max_extend_px", 0.0)),
        )
    )
    PrintMsg(
        "  start=%s ext=%.2f reject=%s | end=%s ext=%.2f reject=%s | "
        "mid=%s nudge=%d shift_y=%.3f"
        % (
            meta.get("start_status", ""),
            float(meta.get("start_extend_px", 0.0)),
            meta.get("start_reject", ""),
            meta.get("end_status", ""),
            float(meta.get("end_extend_px", 0.0)),
            meta.get("end_reject", ""),
            meta.get("middle_status", ""),
            int(meta.get("middle_nudge_count", 0)),
            float(meta.get("middle_shift_mean", 0.0)),
        )
    )


def _vm_reset_outputs(module_var, invalid):
    # type: (Any, int) -> None
    module_var.trackx = []
    module_var.tracky = []
    module_var.point_count = 0
    module_var.ok = 0
    module_var.invalid = int(invalid)
    _vm_set_diag(module_var, {})


def Process(data) -> int:
    """VM 主入口：输出 trackx/tracky。不生成预览图（预览仅 __main__ 本地自测）。"""
    moduleVar = IoHelper(data, INIT_MODULE_VAR)
    globalVar = IoHelper(data, INIT_GLOBAL_VAR)
    localVar = IoHelper(data, INIT_LOCAL_VAR)
    _ = globalVar, localVar

    try:
        seed_x, seed_y, seed_meta = _vm_read_xy_lists(
            moduleVar, "seed_x", "seed_y", "籽(seed)"
        )
        wall_read = _vm_try_read_xy_lists(
            moduleVar, "wall_x", "wall_y", "内壁(wall)"
        )

        num_points = _vm_int_attr(moduleVar, "num_points", DEFAULT_NUM_POINTS)
        bbox_pad = _vm_int_attr(moduleVar, "bbox_pad", DEFAULT_BBOX_PAD)
        internal_scale = _vm_int_attr(moduleVar, "internal_scale", DEFAULT_INTERNAL_SCALE)
        smooth_window = _vm_int_attr(moduleVar, "smooth_window", DEFAULT_SMOOTH_WINDOW)
        mask_close = _vm_int_attr(moduleVar, "mask_close", DEFAULT_MASK_CLOSE)
        smooth_contour_iter = _vm_int_attr(
            moduleVar, "smooth_contour_iter", DEFAULT_SMOOTH_CONTOUR_ITER
        )
        contain_ratio_min = _vm_float_attr(moduleVar, "contain_ratio_min", _CONTAIN_RATIO_MIN)
        min_wall_clear_px = _vm_float_attr(moduleVar, "min_wall_clear_px", _MIN_WALL_CLEAR_PX)
        middle_max_shift_px = _vm_float_attr(
            moduleVar, "middle_max_shift_px", _MIDDLE_MAX_SHIFT_PX
        )

        if wall_read is None:
            wall_pts = 0
            wall_src = "none"
            PrintMsg(
                "seed_pts=%d wall_pts=0 | seed=%s wall=无数据(仅籽中心线)"
                % (len(seed_x), seed_meta.get("source", ""))
            )
            xy, meta = trajectory_from_seed_contours_only(
                seed_x,
                seed_y,
                bbox_pad=bbox_pad,
                mask_close=mask_close,
                smooth_window=smooth_window,
                num_points=num_points,
                internal_scale=internal_scale,
                smooth_contour_iter=smooth_contour_iter,
            )
        else:
            wall_x, wall_y, wall_meta = wall_read
            wall_pts = len(wall_x)
            wall_src = wall_meta.get("source", "")
            PrintMsg(
                "seed_pts=%d wall_pts=%d | seed=%s wall=%s"
                % (
                    len(seed_x),
                    wall_pts,
                    seed_meta.get("source", ""),
                    wall_src,
                )
            )
            xy, meta = wall_compensated_trajectory_from_contours(
                seed_x,
                seed_y,
                wall_x,
                wall_y,
                bbox_pad=bbox_pad,
                mask_close=mask_close,
                smooth_window=smooth_window,
                num_points=num_points,
                internal_scale=internal_scale,
                smooth_contour_iter=smooth_contour_iter,
                contain_ratio_min=contain_ratio_min,
                min_wall_clear_px=min_wall_clear_px,
                middle_max_shift_px=middle_max_shift_px,
            )

        trackx = [float(v) for v in xy[:, 0]]
        tracky = [float(v) for v in xy[:, 1]]

        moduleVar.trackx = trackx
        moduleVar.tracky = tracky
        moduleVar.point_count = len(trackx)
        moduleVar.ok = 1
        moduleVar.invalid = 0
        _vm_set_diag(moduleVar, meta)

        PrintMsg(
            "[result] pts=%d min_wall_clear=%.2f path_max_shift=%.2f"
            % (
                len(trackx),
                float(meta.get("min_wall_clearance_sampled", 0.0)),
                float(meta.get("path_max_shift_px", 0.0)),
            )
        )
        _vm_print_diagnostics(meta)
        if len(trackx) <= 6:
            PrintMsg(list(zip(trackx, tracky)))
        else:
            PrintMsg(
                "first=(%.1f,%.1f) last=(%.1f,%.1f)"
                % (trackx[0], tracky[0], trackx[-1], tracky[-1])
            )
        return 0

    except ValueError as e:
        PrintMsg("输入/轮廓无效: %s" % e)
        _vm_reset_outputs(moduleVar, 1)
        return 1

    except RuntimeError as e:
        PrintMsg("轨迹生成失败: %s" % e)
        _vm_reset_outputs(moduleVar, 1)
        return 1

    except BaseException as e:
        PrintMsg("执行错误: %s" % e)
        import traceback

        PrintMsg(traceback.format_exc())
        _vm_reset_outputs(moduleVar, 0)
        return -1


# ---------------------------------------------------------------------------
# 离线自测与预览图
# ---------------------------------------------------------------------------


def _preview_draw_wall_minus_seed_slack(
    ax,
    seed_x,
    seed_y,
    wall_x,
    wall_y,
    bbox_pad=DEFAULT_BBOX_PAD,
    internal_scale=DEFAULT_INTERNAL_SCALE,
):
    # type: (...) -> None
    """浅蓝半透明：wall\\seed 全部余量（蓝区减绿区）。"""
    sx = np.asarray(seed_x, dtype=np.float64).ravel()
    sy = np.asarray(seed_y, dtype=np.float64).ravel()
    wx = np.asarray(wall_x, dtype=np.float64).ravel()
    wy = np.asarray(wall_y, dtype=np.float64).ravel()
    w, h, ox, oy = _local_frame_bounds(sx, sy, wx, wy, bbox_pad)
    scale = max(1, int(internal_scale))
    seed_pts = [[float(x - ox), float(y - oy)] for x, y in zip(sx, sy)]
    wall_pts = [[float(x - ox), float(y - oy)] for x, y in zip(wx, wy)]
    m_wall, m_seed = _build_masks(seed_pts, wall_pts, h, w, scale, 0)
    slack = _slack_mask_wall_minus_seed(m_wall, m_seed)
    if scale > 1:
        slack_vis = cv2.resize(slack, (w, h), interpolation=cv2.INTER_AREA)
    else:
        slack_vis = slack
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    on = slack_vis > 127
    rgba[on] = [0.55, 0.72, 0.95, 0.28]
    ax.imshow(
        rgba,
        extent=[ox, ox + w, oy + h, oy],
        origin="upper",
        aspect="auto",
        zorder=1,
    )
    ax.plot(
        [],
        [],
        "s",
        color=(0.55, 0.72, 0.95, 0.55),
        markersize=8,
        label="全部余量（外壁减种子）",
    )


def _plot_endpoint_slack_region(
    ax,
    region_xy,
    centroid_xy,
    anchor_xy,
    tangent_line_xy=None,
    orig_endpoint_xy=None,
    *,
    label_region,
    label_centroid=None,
    label_tangent=None,
    label_orig=None,
    label_anchor=None,
):
    # type: (...) -> None
    """在预览轴上绘制切线、端点余量区（紫）及质心/轮廓锚点。"""
    if tangent_line_xy is not None and len(tangent_line_xy) >= 2:
        t = np.asarray(tangent_line_xy, dtype=np.float64)
        ax.plot(
            t[:, 0],
            t[:, 1],
            linestyle="--",
            color="#e040fb",
            linewidth=2.2,
            solid_capstyle="round",
            label=label_tangent or "种子切线",
            zorder=5,
        )
    if orig_endpoint_xy is not None and len(orig_endpoint_xy) >= 2:
        ax.plot(
            float(orig_endpoint_xy[0]),
            float(orig_endpoint_xy[1]),
            "o",
            color="#ff9800",
            markersize=7,
            markeredgecolor="#5d4037",
            markeredgewidth=0.8,
            label=label_orig or "原起收刀点",
            zorder=6,
        )
    if region_xy is not None:
        pts = np.asarray(region_xy, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[0] > 0 and pts.shape[1] >= 2:
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                c="#9b30ff",
                s=3.0,
                alpha=0.42,
                linewidths=0,
                label=label_region,
                zorder=2,
            )
    if centroid_xy is not None and len(centroid_xy) >= 2:
        ax.plot(
            float(centroid_xy[0]),
            float(centroid_xy[1]),
            "*",
            color="#6a0dad",
            markersize=12,
            markeredgecolor="#e8d5ff",
            markeredgewidth=0.6,
            label=label_centroid or "余量质心",
            zorder=6,
        )
    if anchor_xy is not None and len(anchor_xy) >= 2:
        ax.plot(
            float(anchor_xy[0]),
            float(anchor_xy[1]),
            "+",
            color="#4b0082",
            markersize=10,
            markeredgewidth=1.4,
            label=label_anchor or "轮廓锚点",
            zorder=6,
        )


def _preview_annotate_middle_debug(ax, middle_point_debug):
    # type: (Any, Any) -> None
    """在补偿预览图上为每个中段点标注 middle_rate 与 best_shift（掩膜像素）。"""
    if not middle_point_debug:
        return
    for pt in middle_point_debug:
        if not isinstance(pt, dict):
            continue
        px = float(pt.get("x", 0.0))
        py = float(pt.get("y", 0.0))
        mr = float(pt.get("middle_rate", 0.0))
        bs = float(pt.get("best_shift", 0.0))
        applied = int(pt.get("applied", 0))
        flip = int(pt.get("normal_flipped", 0))
        suffix = "" if applied else "\n(未应用)"
        flip_m = "\n法线翻转" if flip else ""
        ax.annotate(
            "r=%.2f\ns=%.1f%s%s" % (mr, bs, flip_m, suffix),
            (px, py),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=PREVIEW_MIDDLE_LABEL_FONTSIZE,
            color="#5c1010",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75, edgecolor="#cc6666"),
            zorder=7,
        )
    if middle_point_debug:
        ax.plot(
            [],
            [],
            " ",
            label="中段: r=middle_rate(>=1,厚侧在+法线) s=shift(掩膜px)",
        )


# ---------------------------------------------------------------------------
# 离线预览（matplotlib / PNG；仅 __main__ 与本地脚本，VisionMaster 禁止调用）
# ---------------------------------------------------------------------------


def _setup_matplotlib_chinese_font():
    # type: () -> str
    """配置 matplotlib 中文字体，避免图例/标题乱码。返回实际使用的字体名。"""
    import os

    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    chosen = ""
    win_dir = os.environ.get("WINDIR", r"C:\Windows")
    font_files = [
        os.path.join(win_dir, "Fonts", "msyh.ttc"),
        os.path.join(win_dir, "Fonts", "msyhbd.ttc"),
        os.path.join(win_dir, "Fonts", "simhei.ttf"),
        os.path.join(win_dir, "Fonts", "simsun.ttc"),
        os.path.join(win_dir, "Fonts", "simkai.ttf"),
    ]
    for fp in font_files:
        if os.path.isfile(fp):
            try:
                font_manager.fontManager.addfont(fp)
                prop = font_manager.FontProperties(fname=fp)
                chosen = prop.get_name()
                break
            except Exception:
                continue

    if not chosen:
        candidates = [
            "Microsoft YaHei",
            "SimHei",
            "SimSun",
            "KaiTi",
            "PingFang SC",
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
        ]
        available = {f.name for f in font_manager.fontManager.ttflist}
        for name in candidates:
            if name in available:
                chosen = name
                break
        if not chosen:
            for f in font_manager.fontManager.ttflist:
                n = f.name
                if any(
                    key in n
                    for key in ("YaHei", "SimHei", "SimSun", "CJK", "PingFang", "Hei")
                ):
                    chosen = n
                    break

    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen] + [
            x
            for x in plt.rcParams.get("font.sans-serif", [])
            if x != chosen
        ]
        plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    return chosen or "DejaVu Sans"


def save_wall_compensated_preview_png(
    seed_x,
    seed_y,
    wall_x,
    wall_y,
    xy=None,
    meta=None,
    output_path="wall_compensated_demo.png",
    xy_seed=None,
    show=False,
    draw_compensated=False,
    draw_slack_regions=False,
):
    # type: (...) -> str
    """
    绘制 wall / seed 轮廓与籽中心线，保存 PNG。
    draw_compensated=True 时叠加 wall 补偿后轨迹；默认仅画 seed 中心线。
    draw_slack_regions=True 时用紫色标出起/收刀所选余量区（需 meta 中含 start/end_slack_region_xy）。
    仅用于本地 __main__ 自测，VisionMaster 不调用。
    """
    if meta is None:
        meta = {}
    import os

    try:
        import matplotlib

        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _setup_matplotlib_chinese_font()
    except ImportError:
        print("matplotlib 未安装，跳过预览图: %s" % output_path)
        return ""

    sx = np.asarray(seed_x, dtype=np.float64).ravel()
    sy = np.asarray(seed_y, dtype=np.float64).ravel()
    wx = np.asarray(wall_x, dtype=np.float64).ravel()
    wy = np.asarray(wall_y, dtype=np.float64).ravel()

    fig, ax = plt.subplots(1, 1, figsize=(PREVIEW_FIGSIZE_W, PREVIEW_FIGSIZE_H))

    def _plot_closed(x_arr, y_arr, *args, **kwargs):
        if len(x_arr) < 2:
            return
        xc = np.append(x_arr, x_arr[0])
        yc = np.append(y_arr, y_arr[0])
        ax.plot(xc, yc, *args, **kwargs)

    _plot_closed(wx, wy, color="steelblue", linewidth=1.6, label="外壁轮廓", alpha=0.85)
    _plot_closed(sx, sy, color="forestgreen", linewidth=1.4, label="种子轮廓", alpha=0.85)

    show_slack = bool(draw_slack_regions or draw_compensated)
    if show_slack:
        _preview_draw_wall_minus_seed_slack(
            ax,
            sx,
            sy,
            wx,
            wy,
            bbox_pad=int(meta.get("preview_bbox_pad", DEFAULT_BBOX_PAD)),
            internal_scale=int(meta.get("preview_internal_scale", DEFAULT_INTERNAL_SCALE)),
        )
        _plot_endpoint_slack_region(
            ax,
            meta.get("start_slack_region_xy"),
            meta.get("start_slack_centroid_xy"),
            meta.get("start_slack_contour_anchor_xy"),
            meta.get("start_slack_tangent_line_xy"),
            meta.get("start_slack_orig_endpoint_xy"),
            label_region="起刀余量区（紫，远离种子）",
            label_centroid="起刀余量质心",
            label_tangent="起刀切线（少割种子）",
            label_orig="原起刀点",
            label_anchor="起刀轮廓锚点",
        )
        _plot_endpoint_slack_region(
            ax,
            meta.get("end_slack_region_xy"),
            meta.get("end_slack_centroid_xy"),
            meta.get("end_slack_contour_anchor_xy"),
            meta.get("end_slack_tangent_line_xy"),
            meta.get("end_slack_orig_endpoint_xy"),
            label_region="收刀余量区（紫，远离种子）",
            label_centroid="收刀余量质心",
            label_tangent="收刀切线（少割种子）",
            label_orig="原收刀点",
            label_anchor="收刀轮廓锚点",
        )

    if xy_seed is None:
        try:
            xy_seed, _ = kernel_trajectory_from_contour_xy(
                sx,
                sy,
                bbox_pad=DEFAULT_BBOX_PAD,
                num_points=int(meta.get("seed_centerline_points", DEFAULT_NUM_POINTS)),
                smooth_window=DEFAULT_SMOOTH_WINDOW,
            )
        except Exception:
            xy_seed = None

    if xy_seed is not None and len(xy_seed) >= 2:
        xs = np.asarray(xy_seed, dtype=np.float64)
        n_seed = int(xs.shape[0])
        ax.plot(
            xs[:, 0],
            xs[:, 1],
            color="#e6b800",
            linestyle="-",
            linewidth=1.5,
            marker="o",
            markersize=4,
            markerfacecolor="#fff3a0",
            markeredgecolor="#b8860b",
            markeredgewidth=0.8,
            label="种子中心线（%d 点）" % n_seed,
            alpha=0.95,
            zorder=4,
        )
        xs_o, _fl = _orient_xy_right_to_left(xs)
        ax.plot(
            xs_o[0, 0],
            xs_o[0, 1],
            "D",
            color="#ffcc00",
            markersize=7,
            markeredgecolor="#8b6914",
            label="起刀侧中心点",
            zorder=4,
        )
        ax.plot(
            xs_o[-1, 0],
            xs_o[-1, 1],
            "d",
            color="#ffcc00",
            markersize=7,
            markeredgecolor="#8b6914",
            label="收刀侧中心点",
            zorder=4,
        )

    if draw_compensated and xy is not None:
        traj = np.asarray(xy, dtype=np.float64)
        if traj.shape[0] >= 2:
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                color="crimson",
                linestyle="-",
                marker=".",
                markersize=5,
                linewidth=1.6,
                label="补偿后轨迹（%d 点）" % int(traj.shape[0]),
                zorder=5,
            )
            ax.plot(
                traj[0, 0], traj[0, 1], "o", color="red", markersize=9, label="轨迹起点", zorder=6
            )
            ax.plot(
                traj[-1, 0], traj[-1, 1], "s", color="darkred", markersize=8, label="轨迹终点", zorder=6
            )
            _preview_annotate_middle_debug(ax, meta.get("middle_point_debug"))

    n_sc = 0
    if xy_seed is not None:
        n_sc = int(np.asarray(xy_seed).shape[0])
    def _status_zh(st):
        # type: (Any) -> str
        m = {
            "ok": "成功",
            "reject": "失败",
            "skip": "跳过",
            "pending": "待定",
        }
        return m.get(str(st or ""), str(st or ""))

    if draw_compensated:
        title = (
            "壁补偿=%s  原因=%s  包含率=%.3f  平均余量=%.1f px"
            % (
                meta.get("wall_compensated", 0),
                meta.get("wall_reason", ""),
                float(meta.get("contain_ratio", 0.0)),
                float(meta.get("mean_gap_px", 0.0)),
            )
        )
        sub = "中心线 %d 点 | 起刀=%s 收刀=%s 中段=%s" % (
            n_sc,
            _status_zh(meta.get("start_status", "")),
            _status_zh(meta.get("end_status", "")),
            _status_zh(meta.get("middle_status", "")),
        )
        if show_slack:
            sub += " | 浅蓝=全部余量 紫=切线侧余量 品红=切线"
    else:
        title = "仅种子中心线（由种子轮廓生成）"
        sub = "中心线 %d 点" % n_sc
    ax.set_title(title + "\n" + sub, fontsize=PREVIEW_TITLE_FONTSIZE)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        # 图例放在绘图区右侧，避免遮挡轮廓
        by_label = {}  # type: Dict[str, Any]
        for h, lab in zip(handles, labels):
            if lab and lab not in by_label:
                by_label[lab] = h
        ax.legend(
            list(by_label.values()),
            list(by_label.keys()),
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            fontsize=PREVIEW_LEGEND_FONTSIZE,
            framealpha=0.9,
        )
    fig.subplots_adjust(right=PREVIEW_SUBPLOT_RIGHT)
    fig.tight_layout()

    out = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if show:
        plt.show()
    else:
        fig.savefig(out, dpi=PREVIEW_DPI, bbox_inches="tight", pad_inches=0.08)
        print("saved preview:", out)
    plt.close(fig)
    return out


def _demo_synthetic_case():
    # type: () -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    wall_x = np.array([40.0, 220.0, 220.0, 40.0])
    wall_y = np.array([30.0, 30.0, 170.0, 170.0])
    seed_x = np.array([70.0, 190.0, 190.0, 70.0])
    seed_y = np.array([55.0, 55.0, 145.0, 145.0])
    return seed_x, seed_y, wall_x, wall_y


def _run_offline_smoke_test(
    output_path=None,
    show=False,
    draw_compensated=True,
    also_save_seed_only_path=None,
):
    # type: (Optional[str], bool, bool, Optional[str]) -> None
    if output_path is None:
        fn = (
            OFFLINE_PREVIEW_COMPENSATED_FILENAME
            if draw_compensated
            else OFFLINE_PREVIEW_SEED_ONLY_FILENAME
        )
        output_path = offline_preview_output_path(fn)
    else:
        output_path = offline_preview_output_path(output_path)
    print("offline preview save path:", output_path)

    wall_x = [1668.0, 1667.5, 1667.0, 1666.5, 1666.0, 1665.5, 1665.0, 1664.5, 1664.0, 1663.5, 1663.0, 1662.5, 1662.0,
              1661.5, 1661.0, 1660.5, 1660.0, 1659.5, 1659.0, 1658.5, 1658.0, 1657.5, 1657.0, 1656.5, 1656.0, 1655.5,
              1655.0, 1654.5, 1654.0, 1653.5, 1653.0, 1652.5, 1652.0, 1651.5, 1651.0, 1650.5, 1650.0, 1649.5, 1649.0,
              1648.5, 1648.0, 1647.5, 1647.0, 1646.5, 1646.0, 1645.5, 1645.0, 1644.5, 1644.0, 1643.5, 1643.0, 1642.5,
              1642.0, 1641.5, 1641.0, 1640.5, 1640.0, 1639.5, 1639.0, 1638.5, 1638.0, 1637.5, 1637.0, 1636.5, 1636.0,
              1635.5, 1635.0, 1634.5, 1634.0, 1633.5, 1633.0, 1632.5, 1632.0, 1631.5, 1631.0, 1630.5, 1630.0, 1629.5,
              1629.0, 1628.5, 1628.0, 1627.5, 1627.0, 1626.5, 1626.0, 1625.5, 1625.0, 1624.5, 1624.0, 1623.5, 1623.0,
              1622.5, 1622.0, 1621.5, 1621.0, 1620.5, 1620.0, 1619.5, 1619.0, 1618.5, 1618.0, 1617.5, 1617.0, 1616.5,
              1616.0, 1615.5, 1615.0, 1614.5, 1614.0, 1613.5, 1613.0, 1612.5, 1612.0, 1611.5, 1611.0, 1610.5, 1610.0,
              1609.5, 1609.0, 1608.5,
              1608.0, 1607.5, 1607.0, 1606.5, 1606.0, 1605.5, 1605.0, 1604.5, 1604.0, 1603.5, 1603.0, 1602.5, 1602.0,
              1601.5, 1601.0, 1600.5, 1600.0, 1599.5, 1599.0, 1598.5, 1598.0, 1597.5, 1597.0, 1596.5, 1596.0, 1595.5,
              1595.0, 1594.5, 1594.0, 1593.5, 1593.0, 1592.5, 1592.0, 1591.5, 1591.0, 1590.5, 1590.0, 1589.5, 1589.0,
              1588.5, 1588.0, 1587.5, 1587.0, 1586.5, 1586.0, 1585.5, 1585.0, 1584.5, 1584.0, 1583.5, 1583.0, 1582.5,
              1582.0, 1581.5, 1581.0, 1580.5, 1580.0, 1579.5, 1579.0, 1578.5, 1578.0, 1577.5, 1577.0, 1576.5, 1576.0,
              1575.5, 1575.0, 1574.5, 1574.0, 1573.5, 1573.0, 1572.5, 1572.0, 1571.5, 1571.0, 1570.5, 1570.0, 1569.5,
              1569.0, 1568.5, 1568.0, 1567.5, 1567.0, 1566.5, 1566.0, 1565.5, 1565.0, 1564.5, 1564.0, 1563.5, 1563.0,
              1562.5, 1562.0, 1561.5, 1561.0, 1560.5, 1560.0, 1559.5, 1559.0, 1558.5, 1558.0, 1557.5, 1557.0, 1556.5,
              1556.0, 1555.5, 1555.0, 1554.5, 1554.0, 1553.5, 1553.0, 1552.5, 1552.0, 1551.5, 1551.0, 1550.5, 1550.0,
              1549.5, 1549.0, 1548.5,
              1548.0, 1547.5, 1547.0, 1546.5, 1546.0, 1545.5, 1545.0, 1544.5, 1544.0, 1543.5, 1543.0, 1542.5, 1542.0,
              1541.5, 1541.0, 1540.5, 1540.0, 1539.5, 1539.0, 1538.5, 1538.0, 1537.5, 1537.0, 1536.5, 1536.0, 1535.5,
              1535.0, 1534.5, 1534.0, 1533.5, 1533.0, 1532.5, 1532.0, 1531.5, 1531.0, 1530.5, 1530.0, 1529.5, 1529.0,
              1528.5, 1528.0, 1527.5, 1527.0, 1526.5, 1526.0, 1525.5, 1525.0, 1524.5, 1524.0, 1523.5, 1523.0, 1522.5,
              1522.0, 1521.5, 1521.0, 1520.5, 1520.0, 1519.5, 1519.0, 1518.5, 1518.0, 1517.5, 1517.0, 1516.5, 1516.0,
              1515.5, 1515.0, 1514.5, 1514.0, 1513.5, 1513.0, 1512.5, 1512.0, 1511.5, 1511.0, 1510.5, 1510.0, 1509.5,
              1509.0, 1508.5, 1508.0, 1507.5, 1507.0, 1506.5, 1506.0, 1505.5, 1505.0, 1504.5, 1504.0, 1503.5, 1503.0,
              1502.5, 1502.0, 1501.5, 1501.0, 1500.5, 1500.0, 1499.5, 1499.0, 1498.5, 1498.0, 1497.5, 1497.0, 1496.5,
              1496.0, 1495.5, 1495.0, 1494.5, 1494.0, 1493.5, 1493.0, 1492.5, 1492.0, 1491.5, 1491.0, 1490.5, 1490.0,
              1489.5, 1489.0, 1488.5,
              1488.0, 1487.5, 1487.0, 1486.5, 1486.0, 1485.5, 1485.0, 1484.5, 1484.0, 1483.5, 1483.0, 1482.5, 1482.0,
              1481.5, 1481.0, 1480.5, 1480.0, 1479.5, 1479.0, 1478.5, 1478.0, 1477.5, 1477.0, 1476.5, 1476.0, 1475.5,
              1475.0, 1474.5, 1474.0, 1473.5, 1473.0, 1472.5, 1472.0, 1471.5, 1471.0, 1470.5, 1470.0, 1469.5, 1469.0,
              1468.5, 1468.0, 1467.5, 1467.0, 1466.5, 1466.0, 1465.5, 1465.0, 1464.5, 1464.0, 1463.5, 1463.0, 1462.5,
              1462.0, 1461.5, 1461.0, 1460.5, 1460.0, 1459.5, 1459.0, 1458.5, 1458.0, 1457.5, 1457.0, 1456.5, 1456.0,
              1455.5, 1455.0, 1454.5, 1454.0, 1453.5, 1453.0, 1452.5, 1452.0, 1451.5, 1451.0, 1450.5, 1450.0, 1449.5,
              1449.0, 1448.5, 1448.0, 1447.5, 1447.0, 1446.5, 1446.0, 1445.5, 1445.0, 1444.5, 1444.0, 1443.5, 1443.0,
              1442.5, 1442.0, 1441.5, 1441.0, 1440.5, 1440.0, 1439.5, 1439.0, 1438.5, 1438.0, 1437.5, 1437.0, 1436.5,
              1436.0, 1435.5, 1435.0, 1434.5, 1434.0, 1433.5, 1433.0, 1432.5, 1432.0, 1431.5, 1431.0, 1430.5, 1430.0,
              1429.5, 1429.0, 1428.5,
              1428.0, 1427.5, 1427.0, 1426.5, 1426.0, 1425.5, 1425.0, 1424.5, 1424.0, 1423.5, 1423.0, 1422.5, 1422.0,
              1421.5, 1421.0, 1420.5, 1420.0, 1419.5, 1419.0, 1418.5, 1418.0, 1417.5, 1417.0, 1416.5, 1416.0, 1415.5,
              1415.0, 1414.5, 1414.0, 1413.5, 1413.0, 1412.5, 1412.0, 1411.5, 1411.0, 1410.5, 1410.0, 1409.5, 1409.0,
              1408.5, 1408.0, 1407.5, 1407.0, 1406.5, 1406.0, 1405.5, 1405.0, 1404.5, 1404.0, 1403.5, 1403.0, 1402.5,
              1402.0, 1401.5, 1401.0, 1400.5, 1401.0, 1400.5, 1400.0, 1399.5, 1399.0, 1398.5, 1398.0, 1397.5, 1398.0,
              1397.5, 1397.0, 1396.5, 1396.0, 1395.5, 1395.0, 1394.5, 1394.0, 1393.5, 1393.0, 1392.5, 1392.0, 1391.5,
              1391.0, 1390.5, 1390.0, 1389.5, 1389.0, 1388.5, 1388.0, 1387.5, 1387.0, 1386.5, 1386.0, 1385.5, 1385.0,
              1384.5, 1384.0, 1383.5, 1383.0, 1382.5, 1382.0, 1381.5, 1381.0, 1380.5, 1380.0, 1379.5, 1379.0, 1378.5,
              1378.0, 1377.5, 1377.0, 1376.5, 1376.0, 1375.5, 1375.0, 1374.5, 1374.0, 1373.5, 1373.0, 1372.5, 1372.0,
              1371.5, 1371.0, 1370.5,
              1370.0, 1369.5, 1369.0, 1368.5, 1368.0, 1367.5, 1367.0, 1366.5, 1366.0, 1365.5, 1365.0, 1364.5, 1364.0,
              1363.5, 1364.0, 1363.5, 1363.0, 1362.5, 1363.0, 1362.5, 1363.0, 1362.5, 1363.0, 1362.5, 1362.0, 1361.5,
              1362.0, 1361.5, 1362.0, 1361.5, 1362.0, 1361.5, 1361.0, 1360.5, 1361.0, 1360.5, 1361.0, 1360.5, 1360.0,
              1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5,
              1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0,
              1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5, 1360.0, 1359.5,
              1360.0, 1360.5, 1361.0, 1360.5, 1361.0, 1361.5, 1362.0, 1362.5, 1363.0, 1362.5, 1363.0, 1363.5, 1364.0,
              1364.5, 1365.0, 1365.5, 1366.0, 1365.5, 1366.0, 1366.5, 1367.0, 1367.5, 1368.0, 1367.5, 1368.0, 1368.5,
              1369.0, 1369.5, 1370.0, 1370.5, 1371.0, 1371.5, 1372.0, 1372.5, 1373.0, 1373.5, 1374.0, 1374.5, 1375.0,
              1375.5, 1376.0, 1375.5,
              1376.0, 1376.5, 1377.0, 1377.5, 1378.0, 1378.5, 1379.0, 1379.5, 1380.0, 1380.5, 1381.0, 1381.5, 1382.0,
              1382.5, 1383.0, 1383.5, 1384.0, 1384.5, 1385.0, 1385.5, 1386.0, 1385.5, 1386.0, 1386.5, 1387.0, 1386.5,
              1387.0, 1387.5, 1388.0, 1387.5, 1388.0, 1388.5, 1389.0, 1388.5, 1389.0, 1388.5, 1389.0, 1389.5, 1390.0,
              1390.5, 1391.0, 1390.5, 1391.0, 1391.5, 1392.0, 1391.5, 1392.0, 1392.5, 1393.0, 1393.5, 1394.0, 1393.5,
              1394.0, 1394.5, 1395.0, 1395.5, 1396.0, 1396.5, 1397.0, 1397.5, 1398.0, 1398.5, 1399.0, 1399.5, 1400.0,
              1400.5, 1401.0, 1401.5, 1402.0, 1402.5, 1403.0, 1403.5, 1404.0, 1404.5, 1405.0, 1405.5, 1406.0, 1406.5,
              1407.0, 1407.5, 1408.0, 1408.5, 1409.0, 1409.5, 1410.0, 1410.5, 1411.0, 1411.5, 1412.0, 1412.5, 1413.0,
              1413.5, 1414.0, 1414.5, 1415.0, 1415.5, 1416.0, 1416.5, 1417.0, 1417.5, 1418.0, 1418.5, 1419.0, 1419.5,
              1420.0, 1420.5, 1421.0, 1421.5, 1422.0, 1422.5, 1423.0, 1423.5, 1424.0, 1424.5, 1425.0, 1425.5, 1426.0,
              1426.5, 1427.0, 1427.5,
              1428.0, 1428.5, 1429.0, 1429.5, 1430.0, 1430.5, 1431.0, 1431.5, 1432.0, 1432.5, 1433.0, 1433.5, 1434.0,
              1434.5, 1435.0, 1435.5, 1436.0, 1436.5, 1437.0, 1437.5, 1438.0, 1438.5, 1439.0, 1439.5, 1440.0, 1440.5,
              1441.0, 1441.5, 1442.0, 1442.5, 1443.0, 1443.5, 1444.0, 1444.5, 1445.0, 1445.5, 1446.0, 1446.5, 1447.0,
              1447.5, 1448.0, 1448.5, 1449.0, 1449.5, 1450.0, 1450.5, 1451.0, 1451.5, 1452.0, 1452.5, 1453.0, 1453.5,
              1454.0, 1454.5, 1455.0, 1455.5, 1456.0, 1456.5, 1457.0, 1457.5, 1458.0, 1458.5, 1459.0, 1459.5, 1460.0,
              1460.5, 1461.0, 1461.5, 1462.0, 1462.5, 1463.0, 1463.5, 1464.0, 1464.5, 1465.0, 1465.5, 1466.0, 1466.5,
              1467.0, 1467.5, 1468.0, 1468.5, 1469.0, 1469.5, 1470.0, 1470.5, 1471.0, 1471.5, 1472.0, 1472.5, 1473.0,
              1473.5, 1474.0, 1474.5, 1475.0, 1475.5, 1476.0, 1476.5, 1477.0, 1477.5, 1478.0, 1478.5, 1479.0, 1479.5,
              1480.0, 1480.5, 1481.0, 1481.5, 1482.0, 1482.5, 1483.0, 1483.5, 1484.0, 1484.5, 1485.0, 1485.5, 1486.0,
              1486.5, 1487.0, 1487.5,
              1488.0, 1488.5, 1489.0, 1489.5, 1490.0, 1490.5, 1491.0, 1491.5, 1492.0, 1492.5, 1493.0, 1493.5, 1494.0,
              1494.5, 1495.0, 1495.5, 1496.0, 1496.5, 1497.0, 1497.5, 1498.0, 1498.5, 1499.0, 1499.5, 1500.0, 1500.5,
              1501.0, 1501.5, 1502.0, 1502.5, 1503.0, 1503.5, 1504.0, 1504.5, 1505.0, 1505.5, 1506.0, 1506.5, 1507.0,
              1507.5, 1508.0, 1508.5, 1509.0, 1509.5, 1510.0, 1510.5, 1511.0, 1511.5, 1512.0, 1512.5, 1513.0, 1513.5,
              1514.0, 1514.5, 1515.0, 1515.5, 1516.0, 1516.5, 1517.0, 1517.5, 1518.0, 1518.5, 1519.0, 1519.5, 1520.0,
              1520.5, 1521.0, 1521.5, 1522.0, 1522.5, 1523.0, 1523.5, 1524.0, 1524.5, 1525.0, 1525.5, 1526.0, 1526.5,
              1527.0, 1527.5, 1528.0, 1528.5, 1529.0, 1529.5, 1530.0, 1530.5, 1531.0, 1531.5, 1532.0, 1532.5, 1533.0,
              1533.5, 1534.0, 1534.5, 1535.0, 1535.5, 1536.0, 1536.5, 1537.0, 1537.5, 1538.0, 1538.5, 1539.0, 1539.5,
              1540.0, 1540.5, 1541.0, 1541.5, 1542.0, 1542.5, 1543.0, 1543.5, 1544.0, 1544.5, 1545.0, 1545.5, 1546.0,
              1546.5, 1547.0, 1547.5,
              1548.0, 1548.5, 1549.0, 1549.5, 1550.0, 1550.5, 1551.0, 1551.5, 1552.0, 1552.5, 1553.0, 1553.5, 1554.0,
              1554.5, 1555.0, 1555.5, 1556.0, 1556.5, 1557.0, 1557.5, 1558.0, 1558.5, 1559.0, 1559.5, 1560.0, 1560.5,
              1561.0, 1561.5, 1562.0, 1562.5, 1563.0, 1563.5, 1564.0, 1564.5, 1565.0, 1565.5, 1566.0, 1566.5, 1567.0,
              1567.5, 1568.0, 1568.5, 1569.0, 1569.5, 1570.0, 1570.5, 1571.0, 1571.5, 1572.0, 1572.5, 1573.0, 1573.5,
              1574.0, 1574.5, 1575.0, 1575.5, 1576.0, 1576.5, 1577.0, 1577.5, 1578.0, 1578.5, 1579.0, 1579.5, 1580.0,
              1580.5, 1581.0, 1581.5, 1582.0, 1582.5, 1583.0, 1583.5, 1584.0, 1584.5, 1585.0, 1585.5, 1586.0, 1586.5,
              1587.0, 1587.5, 1588.0, 1588.5, 1589.0, 1589.5, 1590.0, 1590.5, 1591.0, 1591.5, 1592.0, 1592.5, 1593.0,
              1593.5, 1594.0, 1594.5, 1595.0, 1595.5, 1596.0, 1596.5, 1597.0, 1597.5, 1598.0, 1598.5, 1599.0, 1599.5,
              1600.0, 1600.5, 1601.0, 1601.5, 1602.0, 1602.5, 1603.0, 1603.5, 1604.0, 1604.5, 1605.0, 1605.5, 1606.0,
              1606.5, 1607.0, 1607.5,
              1608.0, 1608.5, 1609.0, 1609.5, 1610.0, 1610.5, 1611.0, 1611.5, 1612.0, 1612.5, 1613.0, 1613.5, 1614.0,
              1614.5, 1615.0, 1615.5, 1616.0, 1616.5, 1617.0, 1617.5, 1618.0, 1618.5, 1619.0, 1619.5, 1620.0, 1620.5,
              1621.0, 1621.5, 1622.0, 1622.5, 1623.0, 1623.5, 1624.0, 1624.5, 1625.0, 1625.5, 1626.0, 1626.5, 1627.0,
              1627.5, 1628.0, 1628.5, 1629.0, 1629.5, 1630.0, 1630.5, 1631.0, 1631.5, 1632.0, 1632.5, 1633.0, 1633.5,
              1634.0, 1634.5, 1635.0, 1635.5, 1636.0, 1636.5, 1637.0, 1637.5, 1638.0, 1638.5, 1639.0, 1639.5, 1640.0,
              1640.5, 1641.0, 1641.5, 1642.0, 1642.5, 1643.0, 1643.5, 1644.0, 1644.5, 1645.0, 1645.5, 1646.0, 1646.5,
              1647.0, 1647.5, 1648.0, 1648.5, 1649.0, 1649.5, 1650.0, 1650.5, 1651.0, 1651.5, 1652.0, 1652.5, 1653.0,
              1653.5, 1654.0, 1654.5, 1655.0, 1655.5, 1656.0, 1656.5, 1657.0, 1657.5, 1658.0, 1658.5, 1659.0, 1659.5,
              1660.0, 1660.5, 1661.0, 1661.5, 1662.0, 1662.5, 1663.0, 1663.5, 1664.0, 1664.5, 1665.0, 1665.5, 1666.0,
              1666.5, 1667.0, 1667.5,
              1668.0, 1668.5, 1669.0, 1669.5, 1670.0, 1670.5, 1671.0, 1671.5, 1672.0, 1672.5, 1673.0, 1673.5, 1674.0,
              1674.5, 1675.0, 1675.5, 1676.0, 1676.5, 1677.0, 1677.5, 1678.0, 1678.5, 1679.0, 1679.5, 1680.0, 1680.5,
              1681.0, 1681.5, 1682.0, 1682.5, 1683.0, 1683.5, 1684.0, 1684.5, 1685.0, 1685.5, 1686.0, 1686.5, 1687.0,
              1687.5, 1688.0, 1688.5, 1689.0, 1689.5, 1690.0, 1690.5, 1691.0, 1691.5, 1692.0, 1692.5, 1693.0, 1693.5,
              1694.0, 1694.5, 1695.0, 1695.5, 1696.0, 1696.5, 1697.0, 1697.5, 1698.0, 1698.5, 1699.0, 1699.5, 1700.0,
              1700.5, 1701.0, 1701.5, 1702.0, 1702.5, 1703.0, 1703.5, 1703.0, 1703.5, 1704.0, 1704.5, 1705.0, 1705.5,
              1706.0, 1706.5, 1707.0, 1707.5, 1708.0, 1708.5, 1709.0, 1709.5, 1710.0, 1710.5, 1711.0, 1711.5, 1712.0,
              1712.5, 1713.0, 1713.5, 1714.0, 1714.5, 1715.0, 1715.5, 1716.0, 1716.5, 1717.0, 1717.5, 1718.0, 1718.5,
              1719.0, 1719.5, 1720.0, 1720.5, 1721.0, 1721.5, 1722.0, 1722.5, 1723.0, 1723.5, 1724.0, 1724.5, 1725.0,
              1725.5, 1726.0, 1726.5,
              1727.0, 1727.5, 1728.0, 1728.5, 1729.0, 1729.5, 1730.0, 1730.5, 1731.0, 1731.5, 1732.0, 1732.5, 1733.0,
              1733.5, 1734.0, 1734.5, 1735.0, 1735.5, 1736.0, 1736.5, 1737.0, 1737.5, 1738.0, 1738.5, 1739.0, 1739.5,
              1740.0, 1740.5, 1741.0, 1741.5, 1742.0, 1742.5, 1743.0, 1743.5, 1744.0, 1744.5, 1745.0, 1745.5, 1746.0,
              1746.5, 1747.0, 1747.5, 1748.0, 1748.5, 1749.0, 1749.5, 1750.0, 1750.5, 1751.0, 1751.5, 1752.0, 1752.5,
              1753.0, 1753.5, 1754.0, 1754.5, 1755.0, 1755.5, 1756.0, 1756.5, 1757.0, 1757.5, 1758.0, 1758.5, 1759.0,
              1759.5, 1760.0, 1760.5, 1761.0, 1761.5, 1762.0, 1762.5, 1763.0, 1763.5, 1764.0, 1764.5, 1765.0, 1765.5,
              1766.0, 1766.5, 1767.0, 1767.5, 1768.0, 1768.5, 1769.0, 1769.5, 1770.0, 1770.5, 1771.0, 1771.5, 1772.0,
              1772.5, 1773.0, 1773.5, 1774.0, 1774.5, 1775.0, 1775.5, 1776.0, 1776.5, 1777.0, 1777.5, 1778.0, 1778.5,
              1779.0, 1779.5, 1780.0, 1780.5, 1781.0, 1781.5, 1782.0, 1782.5, 1783.0, 1783.5, 1784.0, 1784.5, 1785.0,
              1785.5, 1786.0, 1786.5,
              1787.0, 1787.5, 1788.0, 1788.5, 1789.0, 1789.5, 1790.0, 1790.5, 1791.0, 1791.5, 1792.0, 1792.5, 1793.0,
              1793.5, 1794.0, 1794.5, 1795.0, 1795.5, 1796.0, 1796.5, 1797.0, 1797.5, 1798.0, 1798.5, 1799.0, 1799.5,
              1800.0, 1800.5, 1801.0, 1801.5, 1802.0, 1802.5, 1803.0, 1803.5, 1804.0, 1804.5, 1805.0, 1805.5, 1806.0,
              1806.5, 1807.0, 1807.5, 1808.0, 1808.5, 1809.0, 1809.5, 1810.0, 1810.5, 1811.0, 1811.5, 1812.0, 1812.5,
              1813.0, 1813.5, 1814.0, 1814.5, 1815.0, 1815.5, 1816.0, 1816.5, 1817.0, 1817.5, 1818.0, 1818.5, 1819.0,
              1819.5, 1820.0, 1820.5, 1821.0, 1821.5, 1822.0, 1822.5, 1823.0, 1823.5, 1824.0, 1824.5, 1825.0, 1825.5,
              1826.0, 1826.5, 1827.0, 1827.5, 1828.0, 1828.5, 1829.0, 1829.5, 1830.0, 1830.5, 1831.0, 1831.5, 1832.0,
              1832.5, 1833.0, 1833.5, 1834.0, 1834.5, 1835.0, 1835.5, 1836.0, 1836.5, 1837.0, 1837.5, 1838.0, 1838.5,
              1839.0, 1839.5, 1840.0, 1840.5, 1841.0, 1841.5, 1842.0, 1842.5, 1843.0, 1843.5, 1844.0, 1844.5, 1845.0,
              1845.5, 1846.0, 1846.5,
              1847.0, 1847.5, 1848.0, 1848.5, 1849.0, 1849.5, 1850.0, 1850.5, 1851.0, 1851.5, 1852.0, 1852.5, 1853.0,
              1853.5, 1854.0, 1854.5, 1855.0, 1855.5, 1856.0, 1856.5, 1857.0, 1857.5, 1858.0, 1858.5, 1859.0, 1859.5,
              1860.0, 1860.5, 1861.0, 1861.5, 1862.0, 1862.5, 1863.0, 1863.5, 1864.0, 1864.5, 1865.0, 1865.5, 1866.0,
              1866.5, 1867.0, 1867.5, 1868.0, 1868.5, 1869.0, 1869.5, 1870.0, 1870.5, 1871.0, 1871.5, 1872.0, 1872.5,
              1873.0, 1873.5, 1874.0, 1874.5, 1875.0, 1875.5, 1876.0, 1876.5, 1877.0, 1877.5, 1878.0, 1878.5, 1879.0,
              1879.5, 1880.0, 1880.5, 1881.0, 1881.5, 1882.0, 1882.5, 1883.0, 1883.5, 1884.0, 1884.5, 1885.0, 1885.5,
              1886.0, 1886.5, 1887.0, 1887.5, 1888.0, 1888.5, 1889.0, 1889.5, 1890.0, 1890.5, 1891.0, 1891.5, 1892.0,
              1892.5, 1893.0, 1893.5, 1894.0, 1894.5, 1895.0, 1895.5, 1896.0, 1896.5, 1897.0, 1897.5, 1898.0, 1898.5,
              1899.0, 1899.5, 1900.0, 1900.5, 1901.0, 1901.5, 1902.0, 1902.5, 1903.0, 1903.5, 1904.0, 1904.5, 1905.0,
              1905.5, 1906.0, 1906.5,
              1907.0, 1907.5, 1908.0, 1908.5, 1909.0, 1909.5, 1910.0, 1910.5, 1911.0, 1911.5, 1912.0, 1912.5, 1913.0,
              1913.5, 1914.0, 1914.5, 1915.0, 1915.5, 1916.0, 1916.5, 1917.0, 1917.5, 1918.0, 1918.5, 1919.0, 1919.5,
              1920.0, 1920.5, 1921.0, 1921.5, 1922.0, 1922.5, 1923.0, 1923.5, 1924.0, 1924.5, 1925.0, 1925.5, 1926.0,
              1926.5, 1927.0, 1927.5, 1928.0, 1928.5, 1929.0, 1929.5, 1930.0, 1930.5, 1931.0, 1931.5, 1932.0, 1932.5,
              1933.0, 1933.5, 1934.0, 1934.5, 1935.0, 1935.5, 1936.0, 1936.5, 1937.0, 1937.5, 1938.0, 1938.5, 1939.0,
              1939.5, 1940.0, 1940.5, 1941.0, 1941.5, 1942.0, 1942.5, 1943.0, 1943.5, 1944.0, 1944.5, 1945.0, 1945.5,
              1946.0, 1946.5, 1947.0, 1947.5, 1948.0, 1948.5, 1949.0, 1949.5, 1950.0, 1950.5, 1951.0, 1951.5, 1952.0,
              1952.5, 1953.0, 1953.5, 1954.0, 1954.5, 1955.0, 1955.5, 1956.0, 1956.5, 1957.0, 1957.5, 1958.0, 1958.5,
              1959.0, 1959.5, 1960.0, 1960.5, 1961.0, 1961.5, 1962.0, 1962.5, 1963.0, 1963.5, 1964.0, 1964.5, 1965.0,
              1965.5, 1966.0, 1966.5,
              1967.0, 1967.5, 1968.0, 1968.5, 1969.0, 1969.5, 1970.0, 1970.5, 1971.0, 1971.5, 1972.0, 1972.5, 1973.0,
              1973.5, 1974.0, 1974.5, 1975.0, 1975.5, 1976.0, 1976.5, 1977.0, 1977.5, 1978.0, 1978.5, 1979.0, 1979.5,
              1980.0, 1980.5, 1981.0, 1981.5, 1982.0, 1982.5, 1983.0, 1983.5, 1984.0, 1984.5, 1985.0, 1985.5, 1986.0,
              1986.5, 1987.0, 1987.5, 1988.0, 1988.5, 1989.0, 1989.5, 1990.0, 1990.5, 1991.0, 1991.5, 1992.0, 1992.5,
              1993.0, 1993.5, 1994.0, 1994.5, 1995.0, 1995.5, 1996.0, 1996.5, 1997.0, 1997.5, 1998.0, 1998.5, 1999.0,
              1999.5, 2000.0, 2000.5, 2001.0, 2001.5, 2002.0, 2002.5, 2003.0, 2003.5, 2004.0, 2004.5, 2005.0, 2005.5,
              2006.0, 2006.5, 2007.0, 2007.5, 2008.0, 2008.5, 2009.0, 2009.5, 2010.0, 2010.5, 2011.0, 2011.5, 2012.0,
              2012.5, 2013.0, 2013.5, 2014.0, 2014.5, 2015.0, 2015.5, 2016.0, 2016.5, 2017.0, 2017.5, 2018.0, 2018.5,
              2019.0, 2019.5, 2020.0, 2020.5, 2021.0, 2021.5, 2022.0, 2022.5, 2023.0, 2023.5, 2024.0, 2024.5, 2025.0,
              2025.5, 2026.0, 2026.5,
              2027.0, 2027.5, 2028.0, 2028.5, 2029.0, 2029.5, 2030.0, 2030.5, 2031.0, 2031.5, 2032.0, 2032.5, 2033.0,
              2033.5, 2034.0, 2034.5, 2035.0, 2035.5, 2036.0, 2036.5, 2037.0, 2037.5, 2038.0, 2038.5, 2039.0, 2039.5,
              2040.0, 2040.5, 2041.0, 2041.5, 2042.0, 2042.5, 2043.0, 2043.5, 2044.0, 2044.5, 2045.0, 2045.5, 2046.0,
              2046.5, 2047.0, 2047.5, 2048.0, 2048.5, 2049.0, 2049.5, 2050.0, 2050.5, 2051.0, 2051.5, 2052.0, 2052.5,
              2053.0, 2053.5, 2054.0, 2054.5, 2055.0, 2055.5, 2056.0, 2056.5, 2057.0, 2057.5, 2058.0, 2058.5, 2059.0,
              2059.5, 2060.0, 2060.5, 2061.0, 2061.5, 2062.0, 2062.5, 2063.0, 2063.5, 2064.0, 2064.5, 2065.0, 2065.5,
              2066.0, 2066.5, 2067.0, 2067.5, 2068.0, 2068.5, 2069.0, 2069.5, 2070.0, 2070.5, 2071.0, 2071.5, 2072.0,
              2072.5, 2073.0, 2073.5, 2074.0, 2074.5, 2075.0, 2075.5, 2076.0, 2076.5, 2077.0, 2077.5, 2078.0, 2078.5,
              2079.0, 2079.5, 2080.0, 2080.5, 2081.0, 2081.5, 2082.0, 2082.5, 2083.0, 2083.5, 2084.0, 2084.5, 2085.0,
              2085.5, 2086.0, 2086.5,
              2087.0, 2087.5, 2088.0, 2088.5, 2089.0, 2089.5, 2090.0, 2090.5, 2091.0, 2091.5, 2092.0, 2092.5, 2093.0,
              2093.5, 2094.0, 2094.5, 2095.0, 2095.5, 2096.0, 2096.5, 2097.0, 2097.5, 2098.0, 2098.5, 2099.0, 2099.5,
              2100.0, 2100.5, 2101.0, 2101.5, 2102.0, 2102.5, 2103.0, 2103.5, 2104.0, 2104.5, 2105.0, 2105.5, 2106.0,
              2106.5, 2107.0, 2107.5, 2108.0, 2108.5, 2109.0, 2109.5, 2110.0, 2110.5, 2111.0, 2111.5, 2112.0, 2112.5,
              2113.0, 2113.5, 2114.0, 2114.5, 2115.0, 2115.5, 2116.0, 2116.5, 2117.0, 2117.5, 2118.0, 2118.5, 2119.0,
              2119.5, 2120.0, 2120.5, 2121.0, 2121.5, 2122.0, 2122.5, 2123.0, 2123.5, 2124.0, 2124.5, 2125.0, 2125.5,
              2126.0, 2126.5, 2127.0, 2127.5, 2128.0, 2128.5, 2129.0, 2129.5, 2130.0, 2130.5, 2131.0, 2131.5, 2132.0,
              2132.5, 2133.0, 2133.5, 2134.0, 2134.5, 2135.0, 2135.5, 2136.0, 2136.5, 2137.0, 2137.5, 2138.0, 2138.5,
              2139.0, 2139.5, 2140.0, 2140.5, 2141.0, 2141.5, 2142.0, 2142.5, 2143.0, 2143.5, 2144.0, 2144.5, 2144.0,
              2144.5, 2145.0, 2145.5,
              2145.0, 2145.5, 2145.0, 2145.5, 2145.0, 2145.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0,
              2146.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0, 2146.5,
              2146.0, 2146.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0, 2146.5, 2146.0,
              2146.5, 2146.0, 2146.5, 2146.0, 2145.5, 2145.0, 2144.5, 2144.0, 2143.5, 2143.0, 2142.5, 2142.0, 2141.5,
              2141.0, 2140.5, 2140.0, 2139.5, 2139.0, 2138.5, 2138.0, 2137.5, 2137.0, 2136.5, 2136.0, 2135.5, 2135.0,
              2134.5, 2134.0, 2133.5, 2133.0, 2132.5, 2132.0, 2131.5, 2131.0, 2130.5, 2130.0, 2129.5, 2129.0, 2128.5,
              2128.0, 2127.5, 2127.0, 2126.5, 2126.0, 2125.5, 2125.0, 2124.5, 2124.0, 2123.5, 2123.0, 2122.5, 2122.0,
              2121.5, 2121.0, 2120.5, 2120.0, 2119.5, 2119.0, 2118.5, 2118.0, 2117.5, 2117.0, 2116.5, 2116.0, 2115.5,
              2115.0, 2114.5, 2114.0, 2113.5, 2113.0, 2112.5, 2112.0, 2111.5, 2111.0, 2110.5, 2110.0, 2109.5, 2109.0,
              2108.5, 2108.0, 2107.5,
              2107.0, 2106.5, 2106.0, 2105.5, 2105.0, 2104.5, 2104.0, 2103.5, 2103.0, 2102.5, 2102.0, 2101.5, 2101.0,
              2100.5, 2100.0, 2099.5, 2099.0, 2098.5, 2098.0, 2097.5, 2097.0, 2096.5, 2096.0, 2095.5, 2095.0, 2094.5,
              2094.0, 2093.5, 2093.0, 2092.5, 2092.0, 2091.5, 2091.0, 2090.5, 2090.0, 2089.5, 2089.0, 2088.5, 2088.0,
              2087.5, 2087.0, 2086.5, 2086.0, 2085.5, 2085.0, 2084.5, 2084.0, 2083.5, 2083.0, 2082.5, 2082.0, 2081.5,
              2081.0, 2080.5, 2080.0, 2079.5, 2079.0, 2078.5, 2078.0, 2077.5, 2077.0, 2076.5, 2076.0, 2075.5, 2075.0,
              2074.5, 2074.0, 2073.5, 2073.0, 2072.5, 2072.0, 2071.5, 2071.0, 2070.5, 2070.0, 2069.5, 2069.0, 2068.5,
              2068.0, 2067.5, 2067.0, 2066.5, 2066.0, 2065.5, 2065.0, 2064.5, 2064.0, 2063.5, 2063.0, 2062.5, 2062.0,
              2061.5, 2061.0, 2060.5, 2060.0, 2059.5, 2059.0, 2058.5, 2058.0, 2057.5, 2057.0, 2056.5, 2056.0, 2055.5,
              2055.0, 2054.5, 2054.0, 2053.5, 2053.0, 2052.5, 2052.0, 2051.5, 2051.0, 2050.5, 2050.0, 2049.5, 2049.0,
              2048.5, 2048.0, 2047.5,
              2047.0, 2046.5, 2046.0, 2045.5, 2045.0, 2044.5, 2044.0, 2043.5, 2043.0, 2042.5, 2042.0, 2041.5, 2041.0,
              2040.5, 2040.0, 2039.5, 2039.0, 2038.5, 2038.0, 2037.5, 2037.0, 2036.5, 2036.0, 2035.5, 2035.0, 2034.5,
              2034.0, 2033.5, 2033.0, 2032.5, 2032.0, 2031.5, 2031.0, 2030.5, 2030.0, 2029.5, 2029.0, 2028.5, 2028.0,
              2027.5, 2027.0, 2026.5, 2026.0, 2025.5, 2025.0, 2024.5, 2024.0, 2023.5, 2023.0, 2022.5, 2022.0, 2021.5,
              2021.0, 2020.5, 2020.0, 2019.5, 2019.0, 2018.5, 2018.0, 2017.5, 2017.0, 2016.5, 2016.0, 2015.5, 2015.0,
              2014.5, 2014.0, 2013.5, 2013.0, 2012.5, 2012.0, 2011.5, 2011.0, 2010.5, 2010.0, 2009.5, 2009.0, 2008.5,
              2008.0, 2007.5, 2007.0, 2006.5, 2006.0, 2005.5, 2005.0, 2004.5, 2004.0, 2003.5, 2003.0, 2002.5, 2002.0,
              2001.5, 2001.0, 2000.5, 2000.0, 1999.5, 1999.0, 1998.5, 1998.0, 1997.5, 1997.0, 1996.5, 1996.0, 1995.5,
              1995.0, 1994.5, 1994.0, 1993.5, 1993.0, 1992.5, 1992.0, 1991.5, 1991.0, 1990.5, 1990.0, 1989.5, 1989.0,
              1988.5, 1988.0, 1987.5,
              1987.0, 1986.5, 1986.0, 1985.5, 1985.0, 1984.5, 1984.0, 1983.5, 1983.0, 1982.5, 1982.0, 1981.5, 1981.0,
              1980.5, 1980.0, 1979.5, 1979.0, 1978.5, 1978.0, 1977.5, 1977.0, 1976.5, 1976.0, 1975.5, 1975.0, 1974.5,
              1974.0, 1973.5, 1973.0, 1972.5, 1972.0, 1971.5, 1971.0, 1970.5, 1970.0, 1969.5, 1969.0, 1968.5, 1968.0,
              1967.5, 1967.0, 1966.5, 1966.0, 1965.5, 1965.0, 1964.5, 1964.0, 1963.5, 1963.0, 1962.5, 1962.0, 1961.5,
              1961.0, 1960.5, 1960.0, 1959.5, 1959.0, 1958.5, 1958.0, 1957.5, 1957.0, 1956.5, 1956.0, 1955.5, 1955.0,
              1954.5, 1954.0, 1953.5, 1953.0, 1952.5, 1952.0, 1951.5, 1951.0, 1950.5, 1950.0, 1949.5, 1949.0, 1948.5,
              1948.0, 1947.5, 1947.0, 1946.5, 1946.0, 1946.5, 1946.0, 1946.5, 1946.0, 1945.5, 1945.0, 1945.5, 1945.0,
              1945.5, 1945.0, 1945.5, 1945.0, 1945.5, 1945.0, 1944.5, 1944.0, 1943.5, 1943.0, 1942.5, 1942.0, 1941.5,
              1941.0, 1940.5, 1940.0, 1939.5, 1939.0, 1938.5, 1938.0, 1937.5, 1937.0, 1936.5, 1936.0, 1935.5, 1935.0,
              1934.5, 1934.0, 1933.5,
              1933.0, 1932.5, 1932.0, 1931.5, 1931.0, 1930.5, 1930.0, 1929.5, 1929.0, 1928.5, 1928.0, 1927.5, 1927.0,
              1926.5, 1926.0, 1925.5, 1925.0, 1924.5, 1924.0, 1923.5, 1923.0, 1922.5, 1922.0, 1921.5, 1921.0, 1920.5,
              1920.0, 1919.5, 1919.0, 1918.5, 1918.0, 1917.5, 1917.0, 1916.5, 1916.0, 1915.5, 1915.0, 1914.5, 1914.0,
              1913.5, 1913.0, 1912.5, 1912.0, 1911.5, 1911.0, 1910.5, 1910.0, 1909.5, 1909.0, 1908.5, 1908.0, 1907.5,
              1907.0, 1906.5, 1906.0, 1905.5, 1905.0, 1904.5, 1904.0, 1903.5, 1903.0, 1902.5, 1902.0, 1901.5, 1901.0,
              1900.5, 1900.0, 1899.5, 1899.0, 1898.5, 1898.0, 1897.5, 1897.0, 1896.5, 1896.0, 1895.5, 1895.0, 1894.5,
              1894.0, 1893.5, 1893.0, 1892.5, 1892.0, 1891.5, 1891.0, 1890.5, 1890.0, 1889.5, 1889.0, 1888.5, 1888.0,
              1887.5, 1887.0, 1886.5, 1886.0, 1885.5, 1885.0, 1884.5, 1884.0, 1883.5, 1883.0, 1882.5, 1882.0, 1881.5,
              1881.0, 1880.5, 1880.0, 1879.5, 1879.0, 1878.5, 1878.0, 1877.5, 1877.0, 1876.5, 1876.0, 1875.5, 1875.0,
              1874.5, 1874.0, 1873.5,
              1873.0, 1872.5, 1872.0, 1871.5, 1871.0, 1870.5, 1870.0, 1869.5, 1869.0, 1868.5, 1868.0, 1867.5, 1867.0,
              1866.5, 1866.0, 1865.5, 1865.0, 1864.5, 1864.0, 1863.5, 1863.0, 1862.5, 1862.0, 1861.5, 1861.0, 1860.5,
              1860.0, 1859.5, 1859.0, 1858.5, 1858.0, 1857.5, 1857.0, 1856.5, 1856.0, 1855.5, 1855.0, 1854.5, 1854.0,
              1853.5, 1853.0, 1852.5, 1852.0, 1851.5, 1851.0, 1850.5, 1850.0, 1849.5, 1849.0, 1848.5, 1848.0, 1847.5,
              1847.0, 1846.5, 1846.0, 1845.5, 1845.0, 1844.5, 1844.0, 1843.5, 1843.0, 1842.5, 1842.0, 1841.5, 1841.0,
              1840.5, 1840.0, 1839.5, 1839.0, 1838.5, 1838.0, 1837.5, 1837.0, 1836.5, 1836.0, 1835.5, 1835.0, 1834.5,
              1834.0, 1833.5, 1833.0, 1832.5, 1832.0, 1831.5, 1831.0, 1830.5, 1830.0, 1829.5, 1829.0, 1828.5, 1828.0,
              1827.5, 1827.0, 1826.5, 1826.0, 1825.5, 1825.0, 1824.5, 1824.0, 1823.5, 1823.0, 1822.5, 1822.0, 1821.5,
              1821.0, 1820.5, 1820.0, 1819.5, 1819.0, 1818.5, 1818.0, 1817.5, 1817.0, 1816.5, 1816.0, 1815.5, 1815.0,
              1814.5, 1814.0, 1813.5,
              1813.0, 1812.5, 1812.0, 1811.5, 1811.0, 1810.5, 1810.0, 1809.5, 1809.0, 1808.5, 1808.0, 1807.5, 1807.0,
              1806.5, 1806.0, 1805.5, 1805.0, 1804.5, 1804.0, 1803.5, 1803.0, 1802.5, 1802.0, 1801.5, 1801.0, 1800.5,
              1800.0, 1799.5, 1799.0, 1798.5, 1798.0, 1797.5, 1797.0, 1796.5, 1796.0, 1795.5, 1795.0, 1794.5, 1794.0,
              1793.5, 1793.0, 1792.5, 1792.0, 1791.5, 1791.0, 1790.5, 1790.0, 1789.5, 1789.0, 1788.5, 1788.0, 1787.5,
              1787.0, 1786.5, 1786.0, 1785.5, 1785.0, 1784.5, 1784.0, 1783.5, 1783.0, 1782.5, 1782.0, 1781.5, 1781.0,
              1780.5, 1780.0, 1779.5, 1779.0, 1778.5, 1778.0, 1777.5, 1777.0, 1776.5, 1776.0, 1775.5, 1775.0, 1774.5,
              1774.0, 1773.5, 1773.0, 1772.5, 1772.0, 1771.5, 1771.0, 1770.5, 1770.0, 1769.5, 1769.0, 1768.5, 1768.0,
              1767.5, 1767.0, 1766.5, 1766.0, 1765.5, 1765.0, 1764.5, 1764.0, 1763.5, 1763.0, 1762.5, 1762.0, 1761.5,
              1761.0, 1760.5, 1760.0, 1759.5, 1759.0, 1758.5, 1758.0, 1757.5, 1757.0, 1756.5, 1756.0, 1755.5, 1755.0,
              1754.5, 1754.0, 1753.5,
              1753.0, 1752.5, 1752.0, 1751.5, 1751.0, 1750.5, 1750.0, 1749.5, 1749.0, 1748.5, 1748.0, 1747.5, 1747.0,
              1746.5, 1746.0, 1745.5, 1745.0, 1744.5, 1744.0, 1743.5, 1743.0, 1742.5, 1742.0, 1741.5, 1741.0, 1740.5,
              1740.0, 1739.5, 1739.0, 1738.5, 1738.0, 1737.5, 1737.0, 1736.5, 1736.0, 1735.5, 1735.0, 1734.5, 1734.0,
              1733.5, 1733.0, 1732.5, 1732.0, 1731.5, 1731.0, 1730.5, 1730.0, 1729.5, 1729.0, 1728.5, 1728.0, 1727.5,
              1727.0, 1726.5, 1726.0, 1725.5, 1725.0, 1724.5, 1724.0, 1723.5, 1723.0, 1722.5, 1722.0, 1721.5, 1721.0,
              1720.5, 1720.0, 1719.5, 1719.0, 1718.5, 1718.0, 1717.5, 1717.0, 1716.5, 1716.0, 1715.5, 1715.0, 1714.5,
              1714.0, 1713.5, 1713.0, 1712.5, 1712.0, 1711.5, 1711.0, 1710.5, 1710.0, 1709.5, 1709.0, 1708.5, 1708.0,
              1707.5, 1707.0, 1706.5, 1706.0, 1705.5, 1705.0, 1704.5, 1704.0, 1703.5, 1703.0, 1702.5, 1702.0, 1701.5,
              1701.0, 1700.5, 1700.0, 1699.5, 1699.0, 1698.5, 1698.0, 1697.5, 1697.0, 1696.5, 1696.0, 1695.5, 1695.0,
              1694.5, 1694.0, 1693.5,
              1693.0, 1692.5, 1692.0, 1691.5, 1691.0, 1690.5, 1690.0, 1689.5, 1689.0, 1688.5, 1688.0, 1687.5, 1687.0,
              1686.5, 1686.0, 1685.5, 1685.0, 1684.5, 1684.0, 1683.5, 1683.0, 1682.5, 1682.0, 1681.5, 1681.0, 1680.5,
              1680.0, 1679.5, 1679.0, 1678.5, 1678.0, 1677.5, 1677.0, 1676.5, 1676.0, 1675.5, 1675.0, 1674.5, 1674.0,
              1673.5, 1673.0, 1672.5, 1672.0, 1671.5, 1671.0, 1670.5, 1670.0, 1669.5, 1669.0, 1668.5]

    wall_y = [
        1685.5, 1686.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0,
        1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0,
        1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0,
        1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1688.5, 1689.0,
        1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0,
        1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0,
        1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0, 1689.5, 1690.0,
        1689.5, 1690.0, 1689.5, 1690.0, 1689.5, 1690.0, 1689.5, 1690.0, 1689.5, 1690.0, 1689.5, 1690.0, 1689.5, 1690.0,
        1689.5, 1690.0, 1689.5, 1690.0, 1690.5, 1691.0, 1690.5, 1691.0,
        1690.5, 1691.0, 1690.5, 1691.0, 1690.5, 1691.0, 1690.5, 1691.0, 1690.5, 1691.0, 1690.5, 1691.0, 1691.5, 1692.0,
        1691.5, 1692.0, 1691.5, 1692.0, 1691.5, 1692.0, 1691.5, 1692.0, 1691.5, 1692.0, 1691.5, 1692.0, 1691.5, 1692.0,
        1692.5, 1693.0, 1692.5, 1693.0, 1692.5, 1693.0, 1692.5, 1693.0, 1692.5, 1693.0, 1692.5, 1693.0, 1692.5, 1693.0,
        1692.5, 1693.0, 1692.5, 1693.0, 1693.5, 1694.0, 1693.5, 1694.0, 1693.5, 1694.0, 1693.5, 1694.0, 1693.5, 1694.0,
        1693.5, 1694.0, 1693.5, 1694.0, 1693.5, 1694.0, 1694.5, 1695.0, 1694.5, 1695.0, 1694.5, 1695.0, 1694.5, 1695.0,
        1695.5, 1696.0, 1695.5, 1696.0, 1695.5, 1696.0, 1695.5, 1696.0, 1696.5, 1697.0, 1696.5, 1697.0, 1696.5, 1697.0,
        1696.5, 1697.0, 1696.5, 1697.0, 1697.5, 1698.0, 1697.5, 1698.0, 1697.5, 1698.0, 1697.5, 1698.0, 1697.5, 1698.0,
        1697.5, 1698.0, 1698.5, 1699.0, 1698.5, 1699.0, 1698.5, 1699.0, 1698.5, 1699.0, 1698.5, 1699.0, 1699.5, 1700.0,
        1699.5, 1700.0, 1699.5, 1700.0, 1699.5, 1700.0, 1699.5, 1700.0,
        1699.5, 1700.0, 1700.5, 1701.0, 1700.5, 1701.0, 1700.5, 1701.0, 1700.5, 1701.0, 1700.5, 1701.0, 1700.5, 1701.0,
        1700.5, 1701.0, 1700.5, 1701.0, 1700.5, 1701.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0,
        1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0,
        1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0,
        1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1702.5, 1703.0, 1702.5, 1703.0,
        1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0,
        1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0,
        1702.5, 1703.0, 1702.5, 1703.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0,
        1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0,
        1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0,
        1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1704.5, 1705.0, 1704.5, 1705.0,
        1704.5, 1705.0, 1704.5, 1705.0, 1705.5, 1706.0, 1705.5, 1706.0, 1705.5, 1706.0, 1705.5, 1706.0, 1706.5, 1707.0,
        1706.5, 1707.0, 1706.5, 1707.0, 1706.5, 1707.0, 1707.5, 1708.0, 1707.5, 1708.0, 1707.5, 1708.0, 1708.5, 1709.0,
        1708.5, 1709.0, 1708.5, 1709.0, 1709.5, 1710.0, 1709.5, 1710.0, 1709.5, 1710.0, 1710.5, 1711.0, 1710.5, 1711.0,
        1711.5, 1712.0, 1711.5, 1712.0, 1712.5, 1713.0, 1712.5, 1713.0, 1713.5, 1714.0, 1713.5, 1714.0, 1714.5, 1715.0,
        1714.5, 1715.0, 1715.5, 1716.0, 1715.5, 1716.0, 1716.5, 1717.0, 1717.5, 1718.0, 1718.5, 1719.0, 1718.5, 1719.0,
        1719.5, 1720.0, 1719.5, 1720.0, 1720.5, 1721.0, 1720.5, 1721.0, 1720.5, 1721.0, 1721.5, 1722.0, 1721.5, 1722.0,
        1721.5, 1722.0, 1722.5, 1723.0, 1722.5, 1723.0, 1722.5, 1723.0,
        1723.5, 1724.0, 1723.5, 1724.0, 1723.5, 1724.0, 1723.5, 1724.0, 1723.5, 1724.0, 1724.5, 1725.0, 1725.5, 1726.0,
        1725.5, 1726.0, 1726.5, 1727.0, 1726.5, 1727.0, 1726.5, 1727.0, 1727.5, 1728.0, 1727.5, 1728.0, 1728.5, 1729.0,
        1728.5, 1729.0, 1729.5, 1730.0, 1729.5, 1730.0, 1730.5, 1731.0, 1731.5, 1732.0, 1731.5, 1732.0, 1732.5, 1733.0,
        1733.5, 1734.0, 1734.5, 1735.0, 1735.5, 1736.0, 1735.5, 1736.0, 1736.5, 1737.0, 1737.5, 1738.0, 1738.5, 1739.0,
        1739.5, 1740.0, 1740.5, 1741.0, 1741.5, 1742.0, 1742.5, 1743.0, 1743.5, 1744.0, 1744.5, 1745.0, 1744.5, 1745.0,
        1745.5, 1746.0, 1745.5, 1746.0, 1746.5, 1747.0, 1747.5, 1748.0, 1748.5, 1749.0, 1748.5, 1749.0, 1749.5, 1750.0,
        1750.5, 1751.0, 1750.5, 1751.0, 1750.5, 1751.0, 1750.5, 1751.0, 1751.5, 1752.0, 1751.5, 1752.0, 1751.5, 1752.0,
        1751.5, 1752.0, 1752.5, 1753.0, 1752.5, 1753.0, 1752.5, 1753.0, 1752.5, 1753.0, 1752.5, 1753.0, 1752.5, 1753.0,
        1752.5, 1753.0, 1752.5, 1753.0, 1752.5, 1753.0, 1752.5, 1753.0,
        1752.5, 1753.0, 1752.5, 1753.0, 1753.5, 1754.0, 1753.5, 1754.0, 1753.5, 1754.0, 1753.5, 1754.0, 1754.5, 1755.0,
        1755.5, 1756.0, 1756.5, 1757.0, 1757.5, 1758.0, 1758.5, 1759.0, 1759.5, 1760.0, 1760.5, 1761.0, 1761.5, 1762.0,
        1762.5, 1763.0, 1763.5, 1764.0, 1764.5, 1765.0, 1765.5, 1766.0, 1766.5, 1767.0, 1767.5, 1768.0, 1768.5, 1769.0,
        1769.5, 1770.0, 1770.5, 1771.0, 1771.5, 1772.0, 1772.5, 1773.0, 1773.5, 1774.0, 1774.5, 1775.0, 1775.5, 1776.0,
        1776.5, 1777.0, 1777.5, 1778.0, 1778.5, 1779.0, 1779.5, 1780.0, 1780.5, 1781.0, 1781.5, 1782.0, 1782.5, 1783.0,
        1783.5, 1784.0, 1784.5, 1785.0, 1785.5, 1786.0, 1786.5, 1787.0, 1787.5, 1788.0, 1788.5, 1789.0, 1789.5, 1790.0,
        1790.5, 1791.0, 1791.5, 1792.0, 1792.5, 1793.0, 1793.5, 1794.0, 1794.5, 1795.0, 1795.5, 1796.0, 1796.5, 1797.0,
        1797.5, 1798.0, 1798.5, 1799.0, 1799.5, 1800.0, 1800.5, 1801.0, 1801.5, 1802.0, 1802.5, 1803.0, 1803.5, 1804.0,
        1804.5, 1805.0, 1805.5, 1806.0, 1806.5, 1807.0, 1807.5, 1808.0,
        1808.5, 1809.0, 1809.5, 1810.0, 1810.5, 1811.0, 1811.5, 1811.0, 1811.5, 1812.0, 1812.5, 1813.0, 1813.5, 1814.0,
        1814.5, 1814.0, 1814.5, 1815.0, 1815.5, 1816.0, 1816.5, 1817.0, 1817.5, 1818.0, 1818.5, 1819.0, 1819.5, 1820.0,
        1820.5, 1821.0, 1821.5, 1822.0, 1822.5, 1823.0, 1823.5, 1824.0, 1824.5, 1825.0, 1825.5, 1826.0, 1826.5, 1827.0,
        1827.5, 1828.0, 1828.5, 1829.0, 1829.5, 1830.0, 1830.5, 1831.0, 1831.5, 1832.0, 1832.5, 1833.0, 1833.5, 1833.0,
        1833.5, 1833.0, 1833.5, 1833.0, 1833.5, 1834.0, 1834.5, 1835.0, 1835.5, 1835.0, 1835.5, 1836.0, 1836.5, 1837.0,
        1837.5, 1838.0, 1838.5, 1839.0, 1839.5, 1839.0, 1839.5, 1840.0, 1840.5, 1841.0, 1841.5, 1842.0, 1842.5, 1843.0,
        1843.5, 1843.0, 1843.5, 1844.0, 1844.5, 1845.0, 1845.5, 1845.0, 1845.5, 1846.0, 1846.5, 1846.0, 1846.5, 1846.0,
        1846.5, 1847.0, 1847.5, 1847.0, 1847.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0,
        1848.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0,
        1848.5, 1849.0, 1849.5, 1849.0, 1849.5, 1849.0, 1849.5, 1849.0, 1849.5, 1849.0, 1849.5, 1849.0, 1849.5, 1850.0,
        1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1850.0,
        1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0,
        1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0,
        1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0,
        1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1853.0, 1853.5, 1853.0, 1853.5, 1853.0, 1853.5, 1853.0, 1853.5, 1853.0,
        1853.5, 1853.0, 1853.5, 1853.0, 1853.5, 1853.0, 1853.5, 1854.0, 1854.5, 1854.0, 1854.5, 1854.0, 1854.5, 1854.0,
        1854.5, 1854.0, 1854.5, 1854.0, 1854.5, 1854.0, 1854.5, 1854.0, 1854.5, 1854.0, 1854.5, 1855.0, 1855.5, 1855.0,
        1855.5, 1855.0, 1855.5, 1855.0, 1855.5, 1855.0, 1855.5, 1855.0,
        1855.5, 1855.0, 1855.5, 1855.0, 1855.5, 1855.0, 1855.5, 1855.0, 1855.5, 1855.0, 1855.5, 1855.0, 1855.5, 1855.0,
        1855.5, 1856.0, 1856.5, 1856.0, 1856.5, 1856.0, 1856.5, 1856.0, 1856.5, 1856.0, 1856.5, 1856.0, 1856.5, 1857.0,
        1857.5, 1857.0, 1857.5, 1857.0, 1857.5, 1857.0, 1857.5, 1857.0, 1857.5, 1857.0, 1857.5, 1858.0, 1858.5, 1858.0,
        1858.5, 1858.0, 1858.5, 1858.0, 1858.5, 1858.0, 1858.5, 1858.0, 1858.5, 1859.0, 1859.5, 1859.0, 1859.5, 1859.0,
        1859.5, 1859.0, 1859.5, 1859.0, 1859.5, 1859.0, 1859.5, 1860.0, 1860.5, 1860.0, 1860.5, 1860.0, 1860.5, 1860.0,
        1860.5, 1860.0, 1860.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1862.0, 1862.5, 1862.0,
        1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1863.0, 1863.5, 1863.0, 1863.5, 1863.0, 1863.5, 1863.0, 1863.5, 1863.0,
        1863.5, 1864.0, 1864.5, 1864.0, 1864.5, 1864.0, 1864.5, 1864.0, 1864.5, 1864.0, 1864.5, 1865.0, 1865.5, 1865.0,
        1865.5, 1865.0, 1865.5, 1866.0, 1866.5, 1866.0, 1866.5, 1866.0,
        1866.5, 1866.0, 1866.5, 1867.0, 1867.5, 1867.0, 1867.5, 1867.0, 1867.5, 1868.0, 1868.5, 1868.0, 1868.5, 1869.0,
        1869.5, 1869.0, 1869.5, 1870.0, 1870.5, 1870.0, 1870.5, 1870.0, 1870.5, 1871.0, 1871.5, 1871.0, 1871.5, 1871.0,
        1871.5, 1872.0, 1872.5, 1872.0, 1872.5, 1872.0, 1872.5, 1873.0, 1873.5, 1873.0, 1873.5, 1873.0, 1873.5, 1874.0,
        1874.5, 1874.0, 1874.5, 1875.0, 1875.5, 1876.0, 1876.5, 1876.0, 1876.5, 1876.0, 1876.5, 1877.0, 1877.5, 1877.0,
        1877.5, 1878.0, 1878.5, 1878.0, 1878.5, 1878.0, 1878.5, 1879.0, 1879.5, 1879.0, 1879.5, 1879.0, 1879.5, 1880.0,
        1880.5, 1880.0, 1880.5, 1881.0, 1881.5, 1881.0, 1881.5, 1882.0, 1882.5, 1882.0, 1882.5, 1883.0, 1883.5, 1883.0,
        1883.5, 1884.0, 1884.5, 1884.0, 1884.5, 1885.0, 1885.5, 1885.0, 1885.5, 1885.0, 1885.5, 1886.0, 1886.5, 1886.0,
        1886.5, 1886.0, 1886.5, 1886.0, 1886.5, 1887.0, 1887.5, 1887.0, 1887.5, 1887.0, 1887.5, 1888.0, 1888.5, 1888.0,
        1888.5, 1888.0, 1888.5, 1889.0, 1889.5, 1889.0, 1889.5, 1889.0,
        1889.5, 1890.0, 1890.5, 1890.0, 1890.5, 1891.0, 1891.5, 1891.0, 1891.5, 1892.0, 1892.5, 1893.0, 1893.5, 1893.0,
        1893.5, 1893.0, 1893.5, 1894.0, 1894.5, 1894.0, 1894.5, 1895.0, 1895.5, 1895.0, 1895.5, 1895.0, 1895.5, 1896.0,
        1896.5, 1896.0, 1896.5, 1896.0, 1896.5, 1897.0, 1897.5, 1897.0, 1897.5, 1898.0, 1898.5, 1898.0, 1898.5, 1898.0,
        1898.5, 1898.0, 1898.5, 1899.0, 1899.5, 1900.0, 1900.5, 1900.0, 1900.5, 1901.0, 1901.5, 1901.0, 1901.5, 1901.0,
        1901.5, 1901.0, 1901.5, 1902.0, 1902.5, 1902.0, 1902.5, 1902.0, 1902.5, 1902.0, 1902.5, 1903.0, 1903.5, 1903.0,
        1903.5, 1903.0, 1903.5, 1904.0, 1904.5, 1904.0, 1904.5, 1904.0, 1904.5, 1904.0, 1904.5, 1904.0, 1904.5, 1905.0,
        1905.5, 1905.0, 1905.5, 1905.0, 1905.5, 1905.0, 1905.5, 1906.0, 1906.5, 1906.0, 1906.5, 1907.0, 1907.5, 1907.0,
        1907.5, 1908.0, 1908.5, 1908.0, 1908.5, 1908.0, 1908.5, 1909.0, 1909.5, 1909.0, 1909.5, 1909.0, 1909.5, 1909.0,
        1909.5, 1910.0, 1910.5, 1910.0, 1910.5, 1910.0, 1910.5, 1910.0,
        1910.5, 1910.0, 1910.5, 1911.0, 1911.5, 1911.0, 1911.5, 1911.0, 1911.5, 1911.0, 1911.5, 1911.0, 1911.5, 1911.0,
        1911.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0,
        1912.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0,
        1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0,
        1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1912.5, 1912.0, 1911.5, 1911.0,
        1910.5, 1910.0, 1909.5, 1909.0, 1908.5, 1908.0, 1907.5, 1907.0, 1907.5, 1907.0, 1907.5, 1907.0, 1907.5, 1907.0,
        1907.5, 1907.0, 1907.5, 1907.0, 1907.5, 1907.0, 1907.5, 1907.0, 1907.5, 1907.0, 1907.5, 1908.0, 1908.5, 1908.0,
        1908.5, 1908.0, 1908.5, 1909.0, 1909.5, 1909.0, 1909.5, 1910.0, 1910.5, 1910.0, 1910.5, 1910.0, 1910.5, 1911.0,
        1911.5, 1911.0, 1911.5, 1911.0, 1911.5, 1911.0, 1911.5, 1911.0,
        1911.5, 1911.0, 1911.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0,
        1912.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1913.0, 1913.5, 1914.0, 1914.5, 1914.0, 1914.5, 1914.0,
        1914.5, 1915.0, 1915.5, 1915.0, 1915.5, 1915.0, 1915.5, 1916.0, 1916.5, 1916.0, 1916.5, 1916.0, 1916.5, 1917.0,
        1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0,
        1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0,
        1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1918.0, 1918.5, 1918.0, 1918.5, 1918.0, 1918.5, 1918.0,
        1918.5, 1918.0, 1918.5, 1918.0, 1918.5, 1918.0, 1918.5, 1919.0, 1919.5, 1919.0, 1919.5, 1919.0, 1919.5, 1919.0,
        1919.5, 1919.0, 1919.5, 1919.0, 1919.5, 1919.0, 1919.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0,
        1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1921.0,
        1921.5, 1922.0, 1922.5, 1923.0, 1923.5, 1923.0, 1923.5, 1923.0, 1923.5, 1923.0, 1923.5, 1923.0, 1923.5, 1924.0,
        1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0,
        1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0,
        1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0,
        1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0, 1924.5, 1924.0,
        1924.5, 1924.0, 1924.5, 1924.0, 1923.5, 1923.0, 1923.5, 1923.0, 1923.5, 1923.0, 1923.5, 1923.0, 1923.5, 1923.0,
        1923.5, 1923.0, 1923.5, 1923.0, 1923.5, 1923.0, 1923.5, 1923.0, 1923.5, 1923.0, 1922.5, 1922.0, 1922.5, 1922.0,
        1922.5, 1922.0, 1922.5, 1922.0, 1922.5, 1922.0, 1922.5, 1922.0, 1922.5, 1922.0, 1922.5, 1922.0, 1921.5, 1921.0,
        1921.5, 1921.0, 1921.5, 1921.0, 1921.5, 1921.0, 1921.5, 1921.0,
        1921.5, 1921.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0,
        1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0, 1920.5, 1920.0,
        1920.5, 1920.0, 1919.5, 1919.0, 1919.5, 1919.0, 1919.5, 1919.0, 1919.5, 1919.0, 1919.5, 1919.0, 1918.5, 1918.0,
        1918.5, 1918.0, 1918.5, 1918.0, 1918.5, 1918.0, 1918.5, 1918.0, 1918.5, 1918.0, 1918.5, 1918.0, 1917.5, 1917.0,
        1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0, 1917.5, 1917.0,
        1916.5, 1916.0, 1916.5, 1916.0, 1916.5, 1916.0, 1916.5, 1916.0, 1916.5, 1916.0, 1915.5, 1915.0, 1915.5, 1915.0,
        1915.5, 1915.0, 1915.5, 1915.0, 1914.5, 1914.0, 1914.5, 1914.0, 1914.5, 1914.0, 1913.5, 1913.0, 1913.5, 1913.0,
        1913.5, 1913.0, 1912.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0, 1912.5, 1912.0, 1911.5, 1911.0, 1911.5, 1911.0,
        1911.5, 1911.0, 1910.5, 1910.0, 1910.5, 1910.0, 1910.5, 1910.0,
        1910.5, 1910.0, 1909.5, 1909.0, 1909.5, 1909.0, 1909.5, 1909.0, 1908.5, 1908.0, 1908.5, 1908.0, 1907.5, 1907.0,
        1906.5, 1906.0, 1905.5, 1905.0, 1904.5, 1904.0, 1904.5, 1904.0, 1903.5, 1903.0, 1903.5, 1903.0, 1903.5, 1903.0,
        1902.5, 1902.0, 1902.5, 1902.0, 1902.5, 1902.0, 1901.5, 1901.0, 1901.5, 1901.0, 1901.5, 1901.0, 1901.5, 1901.0,
        1900.5, 1900.0, 1900.5, 1900.0, 1900.5, 1900.0, 1900.5, 1900.0, 1899.5, 1899.0, 1899.5, 1899.0, 1898.5, 1898.0,
        1898.5, 1898.0, 1898.5, 1898.0, 1897.5, 1897.0, 1897.5, 1897.0, 1897.5, 1897.0, 1896.5, 1896.0, 1896.5, 1896.0,
        1896.5, 1896.0, 1895.5, 1895.0, 1895.5, 1895.0, 1894.5, 1894.0, 1894.5, 1894.0, 1893.5, 1893.0, 1893.5, 1893.0,
        1892.5, 1892.0, 1891.5, 1891.0, 1891.5, 1891.0, 1890.5, 1890.0, 1890.5, 1890.0, 1890.5, 1890.0, 1889.5, 1889.0,
        1889.5, 1889.0, 1889.5, 1889.0, 1889.5, 1889.0, 1888.5, 1888.0, 1888.5, 1888.0, 1888.5, 1888.0, 1888.5, 1888.0,
        1887.5, 1887.0, 1887.5, 1887.0, 1887.5, 1887.0, 1887.5, 1887.0,
        1886.5, 1886.0, 1886.5, 1886.0, 1885.5, 1885.0, 1885.5, 1885.0, 1884.5, 1884.0, 1884.5, 1884.0, 1883.5, 1883.0,
        1883.5, 1883.0, 1882.5, 1882.0, 1882.5, 1882.0, 1881.5, 1881.0, 1881.5, 1881.0, 1881.5, 1881.0, 1880.5, 1880.0,
        1880.5, 1880.0, 1880.5, 1880.0, 1879.5, 1879.0, 1879.5, 1879.0, 1879.5, 1879.0, 1878.5, 1878.0, 1878.5, 1878.0,
        1878.5, 1878.0, 1877.5, 1877.0, 1877.5, 1877.0, 1877.5, 1877.0, 1877.5, 1877.0, 1877.5, 1877.0, 1876.5, 1876.0,
        1876.5, 1876.0, 1876.5, 1876.0, 1876.5, 1876.0, 1876.5, 1876.0, 1876.5, 1876.0, 1875.5, 1875.0, 1875.5, 1875.0,
        1874.5, 1874.0, 1874.5, 1874.0, 1874.5, 1874.0, 1874.5, 1874.0, 1873.5, 1873.0, 1873.5, 1873.0, 1873.5, 1873.0,
        1872.5, 1872.0, 1872.5, 1872.0, 1872.5, 1872.0, 1871.5, 1871.0, 1871.5, 1871.0, 1871.5, 1871.0, 1871.5, 1871.0,
        1870.5, 1870.0, 1870.5, 1870.0, 1869.5, 1869.0, 1869.5, 1869.0, 1868.5, 1868.0, 1868.5, 1868.0, 1868.5, 1868.0,
        1867.5, 1867.0, 1867.5, 1867.0, 1866.5, 1866.0, 1866.5, 1866.0,
        1866.5, 1866.0, 1865.5, 1865.0, 1865.5, 1865.0, 1864.5, 1864.0, 1864.5, 1864.0, 1864.5, 1864.0, 1863.5, 1863.0,
        1863.5, 1863.0, 1862.5, 1862.0, 1862.5, 1862.0, 1861.5, 1861.0, 1861.5, 1861.0, 1860.5, 1860.0, 1860.5, 1860.0,
        1859.5, 1859.0, 1859.5, 1859.0, 1858.5, 1858.0, 1858.5, 1858.0, 1858.5, 1858.0, 1857.5, 1857.0, 1856.5, 1856.0,
        1856.5, 1856.0, 1855.5, 1855.0, 1855.5, 1855.0, 1855.5, 1855.0, 1854.5, 1854.0, 1853.5, 1853.0, 1853.5, 1853.0,
        1852.5, 1852.0, 1852.5, 1852.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1850.5, 1850.0, 1850.5, 1850.0,
        1850.5, 1850.0, 1849.5, 1849.0, 1849.5, 1849.0, 1848.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0, 1847.5, 1847.0,
        1847.5, 1847.0, 1846.5, 1846.0, 1846.5, 1846.0, 1845.5, 1845.0, 1845.5, 1845.0, 1844.5, 1844.0, 1844.5, 1844.0,
        1844.5, 1844.0, 1843.5, 1843.0, 1843.5, 1843.0, 1842.5, 1842.0, 1841.5, 1841.0, 1841.5, 1841.0, 1840.5, 1840.0,
        1839.5, 1839.0, 1838.5, 1838.0, 1837.5, 1837.0, 1837.5, 1837.0,
        1837.5, 1837.0, 1837.5, 1837.0, 1836.5, 1836.0, 1836.5, 1836.0, 1835.5, 1835.0, 1835.5, 1835.0, 1834.5, 1834.0,
        1833.5, 1833.0, 1832.5, 1832.0, 1831.5, 1831.0, 1830.5, 1830.0, 1830.5, 1830.0, 1829.5, 1829.0, 1829.5, 1829.0,
        1828.5, 1828.0, 1828.5, 1828.0, 1828.5, 1828.0, 1827.5, 1827.0, 1827.5, 1827.0, 1826.5, 1826.0, 1826.5, 1826.0,
        1825.5, 1825.0, 1824.5, 1824.0, 1823.5, 1823.0, 1822.5, 1822.0, 1821.5, 1821.0, 1820.5, 1820.0, 1819.5, 1819.0,
        1819.5, 1819.0, 1818.5, 1818.0, 1818.5, 1818.0, 1817.5, 1817.0, 1817.5, 1817.0, 1816.5, 1816.0, 1815.5, 1815.0,
        1814.5, 1814.0, 1814.5, 1814.0, 1813.5, 1813.0, 1812.5, 1812.0, 1812.5, 1812.0, 1811.5, 1811.0, 1811.5, 1811.0,
        1811.5, 1811.0, 1811.5, 1811.0, 1810.5, 1810.0, 1809.5, 1809.0, 1809.5, 1809.0, 1808.5, 1808.0, 1808.5, 1808.0,
        1807.5, 1807.0, 1806.5, 1806.0, 1806.5, 1806.0, 1805.5, 1805.0, 1805.5, 1805.0, 1804.5, 1804.0, 1803.5, 1803.0,
        1802.5, 1802.0, 1802.5, 1802.0, 1801.5, 1801.0, 1800.5, 1800.0,
        1799.5, 1799.0, 1798.5, 1798.0, 1797.5, 1797.0, 1796.5, 1796.0, 1795.5, 1795.0, 1794.5, 1794.0, 1793.5, 1793.0,
        1792.5, 1792.0, 1791.5, 1791.0, 1790.5, 1790.0, 1789.5, 1789.0, 1788.5, 1788.0, 1787.5, 1787.0, 1786.5, 1786.0,
        1785.5, 1785.0, 1784.5, 1784.0, 1783.5, 1783.0, 1782.5, 1782.0, 1781.5, 1781.0, 1780.5, 1780.0, 1779.5, 1779.0,
        1778.5, 1778.0, 1777.5, 1778.0, 1777.5, 1777.0, 1776.5, 1777.0, 1776.5, 1776.0, 1775.5, 1776.0, 1775.5, 1776.0,
        1775.5, 1776.0, 1775.5, 1775.0, 1774.5, 1775.0, 1774.5, 1775.0, 1774.5, 1775.0, 1774.5, 1775.0, 1774.5, 1775.0,
        1774.5, 1774.0, 1773.5, 1774.0, 1773.5, 1774.0, 1773.5, 1774.0, 1773.5, 1774.0, 1773.5, 1774.0, 1773.5, 1774.0,
        1773.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0,
        1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0,
        1771.5, 1772.0, 1771.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0,
        1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0,
        1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0,
        1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0,
        1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0,
        1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0,
        1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0,
        1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0,
        1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0,
        1771.5, 1772.0, 1771.5, 1772.0, 1772.5, 1773.0, 1772.5, 1773.0,
        1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0,
        1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1773.0, 1772.5, 1772.0,
        1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0,
        1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1772.0, 1771.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0,
        1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0, 1770.5, 1771.0,
        1770.5, 1771.0, 1770.5, 1770.0, 1769.5, 1770.0, 1769.5, 1770.0, 1769.5, 1770.0, 1769.5, 1770.0, 1769.5, 1770.0,
        1769.5, 1770.0, 1769.5, 1770.0, 1769.5, 1770.0, 1769.5, 1770.0, 1769.5, 1769.0, 1768.5, 1769.0, 1768.5, 1769.0,
        1768.5, 1769.0, 1768.5, 1769.0, 1768.5, 1769.0, 1768.5, 1769.0, 1768.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0,
        1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0,
        1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0,
        1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1768.0, 1767.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0,
        1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0,
        1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0,
        1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0,
        1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1767.0, 1766.5, 1766.0, 1765.5, 1765.0, 1764.5, 1764.0, 1763.5, 1763.0,
        1762.5, 1762.0, 1761.5, 1761.0, 1760.5, 1760.0, 1759.5, 1759.0, 1758.5, 1758.0, 1757.5, 1757.0, 1756.5, 1756.0,
        1755.5, 1755.0, 1754.5, 1755.0, 1754.5, 1754.0, 1753.5, 1754.0, 1753.5, 1753.0, 1752.5, 1752.0, 1751.5, 1752.0,
        1751.5, 1751.0, 1750.5, 1750.0, 1749.5, 1749.0, 1748.5, 1748.0,
        1747.5, 1748.0, 1747.5, 1747.0, 1746.5, 1747.0, 1746.5, 1747.0, 1746.5, 1746.0, 1745.5, 1746.0, 1745.5, 1746.0,
        1745.5, 1746.0, 1745.5, 1746.0, 1745.5, 1746.0, 1745.5, 1745.0, 1744.5, 1745.0, 1744.5, 1744.0, 1743.5, 1744.0,
        1743.5, 1744.0, 1743.5, 1743.0, 1742.5, 1743.0, 1742.5, 1743.0, 1742.5, 1742.0, 1741.5, 1742.0, 1741.5, 1742.0,
        1741.5, 1741.0, 1740.5, 1741.0, 1740.5, 1741.0, 1740.5, 1740.0, 1739.5, 1740.0, 1739.5, 1740.0, 1739.5, 1740.0,
        1739.5, 1739.0, 1738.5, 1739.0, 1738.5, 1739.0, 1738.5, 1738.0, 1737.5, 1738.0, 1737.5, 1737.0, 1736.5, 1737.0,
        1736.5, 1737.0, 1736.5, 1736.0, 1735.5, 1736.0, 1735.5, 1735.0, 1734.5, 1735.0, 1734.5, 1734.0, 1733.5, 1734.0,
        1733.5, 1734.0, 1733.5, 1733.0, 1732.5, 1733.0, 1732.5, 1732.0, 1731.5, 1732.0, 1731.5, 1732.0, 1731.5, 1731.0,
        1730.5, 1731.0, 1730.5, 1731.0, 1730.5, 1730.0, 1729.5, 1730.0, 1729.5, 1730.0, 1729.5, 1729.0, 1728.5, 1729.0,
        1728.5, 1729.0, 1728.5, 1728.0, 1727.5, 1728.0, 1727.5, 1727.0,
        1726.5, 1727.0, 1726.5, 1727.0, 1726.5, 1726.0, 1725.5, 1726.0, 1725.5, 1725.0, 1724.5, 1725.0, 1724.5, 1725.0,
        1724.5, 1724.0, 1723.5, 1724.0, 1723.5, 1724.0, 1723.5, 1724.0, 1723.5, 1724.0, 1723.5, 1724.0, 1723.5, 1724.0,
        1723.5, 1723.0, 1722.5, 1723.0, 1722.5, 1722.0, 1721.5, 1722.0, 1721.5, 1721.0, 1720.5, 1721.0, 1720.5, 1720.0,
        1719.5, 1720.0, 1719.5, 1720.0, 1719.5, 1719.0, 1718.5, 1719.0, 1718.5, 1718.0, 1717.5, 1718.0, 1717.5, 1717.0,
        1716.5, 1717.0, 1716.5, 1717.0, 1716.5, 1716.0, 1715.5, 1716.0, 1715.5, 1716.0, 1715.5, 1716.0, 1715.5, 1715.0,
        1714.5, 1715.0, 1714.5, 1715.0, 1714.5, 1714.0, 1713.5, 1714.0, 1713.5, 1713.0, 1712.5, 1713.0, 1712.5, 1713.0,
        1712.5, 1712.0, 1711.5, 1712.0, 1711.5, 1711.0, 1710.5, 1711.0, 1710.5, 1711.0, 1710.5, 1711.0, 1710.5, 1710.0,
        1709.5, 1710.0, 1709.5, 1709.0, 1708.5, 1709.0, 1708.5, 1709.0, 1708.5, 1709.0, 1708.5, 1708.0, 1707.5, 1708.0,
        1707.5, 1708.0, 1707.5, 1707.0, 1706.5, 1707.0, 1706.5, 1707.0,
        1706.5, 1706.0, 1705.5, 1706.0, 1705.5, 1706.0, 1705.5, 1705.0, 1704.5, 1705.0, 1704.5, 1705.0, 1704.5, 1704.0,
        1703.5, 1704.0, 1703.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0,
        1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1701.0, 1700.5, 1701.0,
        1700.5, 1701.0, 1700.5, 1701.0, 1700.5, 1701.0, 1700.5, 1701.0, 1700.5, 1700.0, 1699.5, 1700.0, 1699.5, 1700.0,
        1699.5, 1700.0, 1699.5, 1699.0, 1698.5, 1699.0, 1698.5, 1699.0, 1698.5, 1699.0, 1698.5, 1699.0, 1698.5, 1698.0,
        1697.5, 1698.0, 1697.5, 1698.0, 1697.5, 1698.0, 1697.5, 1698.0, 1697.5, 1698.0, 1697.5, 1697.0, 1696.5, 1697.0,
        1696.5, 1697.0, 1696.5, 1697.0, 1696.5, 1697.0, 1696.5, 1696.0, 1695.5, 1696.0, 1695.5, 1696.0, 1695.5, 1696.0,
        1695.5, 1696.0, 1695.5, 1695.0, 1694.5, 1695.0, 1694.5, 1695.0, 1694.5, 1695.0, 1694.5, 1695.0, 1694.5, 1695.0,
        1694.5, 1694.0, 1693.5, 1694.0, 1693.5, 1694.0, 1693.5, 1694.0,
        1693.5, 1694.0, 1693.5, 1694.0, 1693.5, 1693.0, 1692.5, 1693.0, 1692.5, 1693.0, 1692.5, 1693.0, 1692.5, 1693.0,
        1692.5, 1693.0, 1692.5, 1692.0, 1691.5, 1692.0, 1691.5, 1692.0, 1691.5, 1692.0, 1691.5, 1692.0, 1691.5, 1692.0,
        1691.5, 1691.0, 1690.5, 1691.0, 1690.5, 1691.0, 1690.5, 1691.0, 1690.5, 1691.0, 1690.5, 1691.0, 1690.5, 1690.0,
        1689.5, 1690.0, 1689.5, 1690.0, 1689.5, 1690.0, 1689.5, 1690.0, 1689.5, 1689.0, 1688.5, 1689.0, 1688.5, 1689.0,
        1688.5, 1689.0, 1688.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1688.0, 1687.5, 1687.0, 1686.5, 1687.0,
        1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1687.0, 1686.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0,
        1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0,
        1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0,
        1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0,
        1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0,
        1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0,
        1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0,
        1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0, 1685.5, 1686.0]

    seed_x = [1756.0, 1755.5, 1755.0, 1754.5, 1754.0, 1753.5, 1753.0, 1752.5, 1752.0, 1751.5, 1751.0, 1750.5, 1750.0,
              1749.5, 1749.0, 1748.5, 1748.0, 1747.5, 1747.0, 1746.5, 1746.0, 1745.5, 1745.0, 1744.5, 1744.0, 1743.5,
              1743.0, 1742.5, 1742.0, 1741.5, 1741.0, 1740.5, 1740.0, 1739.5, 1739.0, 1738.5, 1738.0, 1737.5, 1737.0,
              1736.5, 1736.0, 1735.5, 1735.0, 1734.5, 1734.0, 1733.5, 1733.0, 1732.5, 1732.0, 1731.5, 1731.0, 1730.5,
              1730.0, 1729.5, 1729.0, 1728.5, 1728.0, 1727.5, 1727.0, 1726.5, 1726.0, 1725.5, 1725.0, 1724.5, 1724.0,
              1723.5, 1723.0, 1722.5, 1722.0, 1721.5, 1721.0, 1720.5, 1720.0, 1719.5, 1719.0, 1718.5, 1718.0, 1717.5,
              1717.0, 1716.5, 1716.0, 1715.5, 1715.0, 1714.5, 1714.0, 1713.5, 1713.0, 1712.5, 1712.0, 1711.5, 1711.0,
              1710.5, 1710.0, 1709.5, 1709.0, 1708.5, 1708.0, 1707.5, 1707.0, 1706.5, 1706.0, 1705.5, 1705.0, 1704.5,
              1704.0, 1703.5, 1703.0, 1702.5, 1702.0, 1701.5, 1701.0, 1700.5, 1700.0, 1699.5, 1699.0, 1698.5, 1698.0,
              1697.5, 1697.0, 1696.5,
              1696.0, 1695.5, 1695.0, 1694.5, 1694.0, 1693.5, 1693.0, 1692.5, 1692.0, 1691.5, 1691.0, 1690.5, 1690.0,
              1689.5, 1689.0, 1688.5, 1688.0, 1687.5, 1687.0, 1686.5, 1686.0, 1685.5, 1685.0, 1684.5, 1684.0, 1683.5,
              1683.0, 1682.5, 1682.0, 1681.5, 1681.0, 1680.5, 1680.0, 1679.5, 1679.0, 1678.5, 1678.0, 1677.5, 1677.0,
              1676.5, 1676.0, 1675.5, 1675.0, 1674.5, 1674.0, 1673.5, 1673.0, 1672.5, 1672.0, 1671.5, 1671.0, 1670.5,
              1670.0, 1669.5, 1669.0, 1668.5, 1668.0, 1667.5, 1667.0, 1666.5, 1666.0, 1665.5, 1665.0, 1664.5, 1664.0,
              1663.5, 1663.0, 1662.5, 1662.0, 1661.5, 1661.0, 1660.5, 1660.0, 1659.5, 1659.0, 1658.5, 1658.0, 1657.5,
              1657.0, 1656.5, 1656.0, 1655.5, 1655.0, 1654.5, 1654.0, 1653.5, 1654.0, 1653.5, 1653.0, 1652.5, 1652.0,
              1651.5, 1651.0, 1650.5, 1650.0, 1649.5, 1649.0, 1648.5, 1648.0, 1647.5, 1647.0, 1646.5, 1646.0, 1645.5,
              1645.0, 1644.5, 1644.0, 1643.5, 1643.0, 1642.5, 1642.0, 1641.5, 1641.0, 1640.5, 1640.0, 1639.5, 1639.0,
              1638.5, 1638.0, 1637.5,
              1637.0, 1636.5, 1636.0, 1635.5, 1635.0, 1634.5, 1634.0, 1633.5, 1633.0, 1632.5, 1632.0, 1631.5, 1631.0,
              1630.5, 1630.0, 1629.5, 1629.0, 1628.5, 1628.0, 1627.5, 1627.0, 1626.5, 1626.0, 1625.5, 1625.0, 1624.5,
              1624.0, 1623.5, 1623.0, 1622.5, 1622.0, 1621.5, 1621.0, 1620.5, 1620.0, 1619.5, 1619.0, 1618.5, 1618.0,
              1617.5, 1617.0, 1616.5, 1616.0, 1615.5, 1615.0, 1614.5, 1614.0, 1613.5, 1613.0, 1612.5, 1612.0, 1611.5,
              1611.0, 1610.5, 1610.0, 1609.5, 1609.0, 1608.5, 1608.0, 1607.5, 1607.0, 1606.5, 1606.0, 1605.5, 1605.0,
              1604.5, 1604.0, 1603.5, 1603.0, 1602.5, 1602.0, 1601.5, 1601.0, 1600.5, 1600.0, 1599.5, 1599.0, 1598.5,
              1598.0, 1597.5, 1597.0, 1596.5, 1596.0, 1595.5, 1595.0, 1594.5, 1594.0, 1593.5, 1593.0, 1592.5, 1592.0,
              1591.5, 1591.0, 1590.5, 1590.0, 1589.5, 1589.0, 1588.5, 1588.0, 1587.5, 1587.0, 1586.5, 1586.0, 1585.5,
              1585.0, 1584.5, 1584.0, 1583.5, 1583.0, 1582.5, 1582.0, 1581.5, 1581.0, 1580.5, 1580.0, 1579.5, 1579.0,
              1578.5, 1578.0, 1577.5,
              1577.0, 1576.5, 1576.0, 1575.5, 1575.0, 1574.5, 1574.0, 1573.5, 1573.0, 1572.5, 1572.0, 1571.5, 1571.0,
              1570.5, 1570.0, 1569.5, 1569.0, 1568.5, 1568.0, 1567.5, 1567.0, 1566.5, 1566.0, 1565.5, 1565.0, 1564.5,
              1564.0, 1563.5, 1563.0, 1562.5, 1562.0, 1561.5, 1561.0, 1560.5, 1560.0, 1559.5, 1559.0, 1558.5, 1558.0,
              1557.5, 1557.0, 1556.5, 1556.0, 1555.5, 1555.0, 1554.5, 1554.0, 1553.5, 1553.0, 1552.5, 1552.0, 1551.5,
              1551.0, 1550.5, 1550.0, 1549.5, 1549.0, 1548.5, 1548.0, 1547.5, 1547.0, 1546.5, 1546.0, 1545.5, 1545.0,
              1544.5, 1544.0, 1543.5, 1543.0, 1542.5, 1542.0, 1541.5, 1541.0, 1540.5, 1540.0, 1539.5, 1539.0, 1538.5,
              1538.0, 1537.5, 1537.0, 1536.5, 1536.0, 1535.5, 1535.0, 1534.5, 1534.0, 1533.5, 1533.0, 1532.5, 1532.0,
              1531.5, 1531.0, 1530.5, 1530.0, 1529.5, 1529.0, 1528.5, 1528.0, 1527.5, 1527.0, 1526.5, 1526.0, 1525.5,
              1525.0, 1524.5, 1524.0, 1523.5, 1523.0, 1522.5, 1522.0, 1521.5, 1521.0, 1520.5, 1520.0, 1519.5, 1519.0,
              1518.5, 1518.0, 1517.5,
              1517.0, 1516.5, 1516.0, 1515.5, 1515.0, 1514.5, 1514.0, 1513.5, 1513.0, 1512.5, 1512.0, 1511.5, 1511.0,
              1510.5, 1510.0, 1509.5, 1509.0, 1508.5, 1508.0, 1507.5, 1507.0, 1506.5, 1506.0, 1505.5, 1505.0, 1504.5,
              1504.0, 1503.5, 1503.0, 1502.5, 1502.0, 1501.5, 1501.0, 1500.5, 1500.0, 1499.5, 1499.0, 1498.5, 1498.0,
              1497.5, 1497.0, 1496.5, 1496.0, 1495.5, 1495.0, 1494.5, 1494.0, 1493.5, 1493.0, 1492.5, 1492.0, 1491.5,
              1491.0, 1490.5, 1490.0, 1489.5, 1489.0, 1488.5, 1488.0, 1487.5, 1487.0, 1486.5, 1486.0, 1485.5, 1485.0,
              1484.5, 1484.0, 1483.5, 1483.0, 1482.5, 1482.0, 1481.5, 1481.0, 1480.5, 1480.0, 1479.5, 1479.0, 1478.5,
              1478.0, 1477.5, 1477.0, 1476.5, 1476.0, 1475.5, 1475.0, 1474.5, 1474.0, 1473.5, 1473.0, 1472.5, 1472.0,
              1471.5, 1471.0, 1470.5, 1470.0, 1469.5, 1469.0, 1468.5, 1468.0, 1467.5, 1467.0, 1466.5, 1466.0, 1465.5,
              1465.0, 1464.5, 1464.0, 1463.5, 1463.0, 1462.5, 1462.0, 1461.5, 1461.0, 1460.5, 1460.0, 1459.5, 1459.0,
              1458.5, 1458.0, 1457.5,
              1457.0, 1456.5, 1456.0, 1455.5, 1455.0, 1454.5, 1454.0, 1453.5, 1453.0, 1452.5, 1452.0, 1451.5, 1451.0,
              1450.5, 1450.0, 1449.5, 1449.0, 1448.5, 1448.0, 1447.5, 1447.0, 1446.5, 1446.0, 1445.5, 1445.0, 1444.5,
              1444.0, 1443.5, 1443.0, 1442.5, 1442.0, 1441.5, 1441.0, 1440.5, 1440.0, 1439.5, 1439.0, 1438.5, 1438.0,
              1437.5, 1437.0, 1436.5, 1436.0, 1435.5, 1435.0, 1434.5, 1434.0, 1433.5, 1433.0, 1432.5, 1432.0, 1431.5,
              1431.0, 1430.5, 1430.0, 1429.5, 1429.0, 1428.5, 1428.0, 1427.5, 1427.0, 1426.5, 1426.0, 1425.5, 1425.0,
              1424.5, 1424.0, 1423.5, 1423.0, 1422.5, 1422.0, 1421.5, 1421.0, 1420.5, 1420.0, 1419.5, 1419.0, 1418.5,
              1418.0, 1417.5, 1417.0, 1416.5, 1416.0, 1415.5, 1415.0, 1414.5, 1414.0, 1413.5, 1413.0, 1412.5, 1412.0,
              1411.5, 1411.0, 1410.5, 1410.0, 1409.5, 1409.0, 1408.5, 1408.0, 1407.5, 1407.0, 1406.5, 1406.0, 1405.5,
              1405.0, 1404.5, 1404.0, 1403.5, 1403.0, 1402.5, 1402.0, 1401.5, 1401.0, 1400.5, 1400.0, 1399.5, 1399.0,
              1398.5, 1398.0, 1397.5,
              1397.0, 1396.5, 1396.0, 1395.5, 1395.0, 1394.5, 1394.0, 1393.5, 1393.0, 1392.5, 1393.0, 1392.5, 1393.0,
              1392.5, 1393.0, 1392.5, 1393.0, 1392.5, 1393.0, 1393.5, 1394.0, 1394.5, 1395.0, 1395.5, 1396.0, 1396.5,
              1397.0, 1397.5, 1398.0, 1398.5, 1399.0, 1399.5, 1400.0, 1399.5, 1400.0, 1400.5, 1401.0, 1400.5, 1401.0,
              1401.5, 1402.0, 1401.5, 1402.0, 1402.5, 1403.0, 1402.5, 1403.0, 1403.5, 1404.0, 1403.5, 1404.0, 1403.5,
              1404.0, 1404.5, 1405.0, 1404.5, 1405.0, 1404.5, 1405.0, 1404.5, 1405.0, 1405.5, 1406.0, 1405.5, 1406.0,
              1405.5, 1406.0, 1406.5, 1407.0, 1406.5, 1407.0, 1406.5, 1407.0, 1407.5, 1408.0, 1407.5, 1408.0, 1408.5,
              1409.0, 1408.5, 1409.0, 1409.5, 1410.0, 1409.5, 1410.0, 1410.5, 1411.0, 1411.5, 1412.0, 1412.5, 1413.0,
              1413.5, 1414.0, 1414.5, 1415.0, 1415.5, 1416.0, 1416.5, 1417.0, 1417.5, 1418.0, 1418.5, 1419.0, 1419.5,
              1420.0, 1420.5, 1421.0, 1421.5, 1422.0, 1422.5, 1423.0, 1423.5, 1424.0, 1424.5, 1425.0, 1425.5, 1426.0,
              1426.5, 1427.0, 1427.5,
              1428.0, 1428.5, 1429.0, 1429.5, 1430.0, 1430.5, 1431.0, 1431.5, 1432.0, 1432.5, 1433.0, 1433.5, 1434.0,
              1434.5, 1435.0, 1435.5, 1436.0, 1436.5, 1437.0, 1437.5, 1438.0, 1438.5, 1439.0, 1439.5, 1440.0, 1440.5,
              1441.0, 1441.5, 1442.0, 1442.5, 1443.0, 1443.5, 1444.0, 1444.5, 1445.0, 1445.5, 1446.0, 1446.5, 1447.0,
              1447.5, 1448.0, 1448.5, 1449.0, 1449.5, 1450.0, 1450.5, 1451.0, 1451.5, 1452.0, 1452.5, 1453.0, 1453.5,
              1454.0, 1454.5, 1455.0, 1455.5, 1456.0, 1456.5, 1457.0, 1457.5, 1458.0, 1458.5, 1459.0, 1459.5, 1460.0,
              1460.5, 1461.0, 1461.5, 1462.0, 1462.5, 1463.0, 1463.5, 1464.0, 1464.5, 1465.0, 1465.5, 1466.0, 1466.5,
              1467.0, 1467.5, 1468.0, 1468.5, 1469.0, 1469.5, 1470.0, 1470.5, 1471.0, 1471.5, 1472.0, 1472.5, 1473.0,
              1473.5, 1474.0, 1474.5, 1475.0, 1475.5, 1476.0, 1476.5, 1477.0, 1477.5, 1478.0, 1478.5, 1479.0, 1479.5,
              1480.0, 1480.5, 1481.0, 1481.5, 1482.0, 1482.5, 1483.0, 1483.5, 1484.0, 1484.5, 1485.0, 1485.5, 1486.0,
              1486.5, 1487.0, 1487.5,
              1488.0, 1488.5, 1489.0, 1489.5, 1490.0, 1490.5, 1491.0, 1491.5, 1492.0, 1492.5, 1493.0, 1493.5, 1494.0,
              1494.5, 1495.0, 1495.5, 1496.0, 1496.5, 1497.0, 1497.5, 1498.0, 1498.5, 1499.0, 1499.5, 1500.0, 1500.5,
              1501.0, 1501.5, 1502.0, 1502.5, 1503.0, 1503.5, 1504.0, 1504.5, 1505.0, 1505.5, 1506.0, 1506.5, 1507.0,
              1507.5, 1508.0, 1508.5, 1509.0, 1509.5, 1510.0, 1510.5, 1511.0, 1511.5, 1512.0, 1512.5, 1513.0, 1513.5,
              1514.0, 1514.5, 1515.0, 1515.5, 1516.0, 1516.5, 1517.0, 1517.5, 1518.0, 1518.5, 1519.0, 1519.5, 1520.0,
              1520.5, 1521.0, 1521.5, 1522.0, 1522.5, 1523.0, 1523.5, 1524.0, 1524.5, 1525.0, 1525.5, 1526.0, 1526.5,
              1527.0, 1527.5, 1528.0, 1528.5, 1529.0, 1529.5, 1530.0, 1530.5, 1531.0, 1531.5, 1532.0, 1532.5, 1533.0,
              1533.5, 1534.0, 1534.5, 1535.0, 1535.5, 1536.0, 1536.5, 1537.0, 1537.5, 1538.0, 1538.5, 1539.0, 1539.5,
              1540.0, 1540.5, 1541.0, 1541.5, 1542.0, 1542.5, 1543.0, 1543.5, 1544.0, 1544.5, 1545.0, 1545.5, 1546.0,
              1546.5, 1547.0, 1547.5,
              1548.0, 1548.5, 1549.0, 1549.5, 1550.0, 1550.5, 1551.0, 1551.5, 1552.0, 1552.5, 1553.0, 1553.5, 1554.0,
              1554.5, 1555.0, 1555.5, 1556.0, 1556.5, 1557.0, 1557.5, 1558.0, 1558.5, 1559.0, 1559.5, 1560.0, 1560.5,
              1561.0, 1561.5, 1562.0, 1562.5, 1563.0, 1563.5, 1564.0, 1564.5, 1565.0, 1565.5, 1566.0, 1566.5, 1567.0,
              1567.5, 1568.0, 1568.5, 1569.0, 1569.5, 1570.0, 1570.5, 1571.0, 1571.5, 1572.0, 1572.5, 1573.0, 1573.5,
              1574.0, 1574.5, 1575.0, 1575.5, 1576.0, 1576.5, 1577.0, 1577.5, 1578.0, 1578.5, 1579.0, 1579.5, 1580.0,
              1580.5, 1581.0, 1581.5, 1582.0, 1582.5, 1583.0, 1583.5, 1584.0, 1584.5, 1585.0, 1585.5, 1586.0, 1586.5,
              1587.0, 1587.5, 1588.0, 1588.5, 1589.0, 1589.5, 1590.0, 1590.5, 1591.0, 1591.5, 1592.0, 1592.5, 1593.0,
              1593.5, 1594.0, 1594.5, 1595.0, 1595.5, 1596.0, 1596.5, 1597.0, 1597.5, 1598.0, 1598.5, 1599.0, 1599.5,
              1600.0, 1600.5, 1601.0, 1601.5, 1602.0, 1602.5, 1603.0, 1603.5, 1604.0, 1604.5, 1605.0, 1605.5, 1606.0,
              1606.5, 1607.0, 1607.5,
              1608.0, 1608.5, 1609.0, 1609.5, 1610.0, 1610.5, 1611.0, 1611.5, 1612.0, 1612.5, 1613.0, 1613.5, 1614.0,
              1614.5, 1615.0, 1615.5, 1616.0, 1616.5, 1617.0, 1617.5, 1618.0, 1618.5, 1619.0, 1619.5, 1620.0, 1620.5,
              1621.0, 1621.5, 1622.0, 1622.5, 1623.0, 1623.5, 1624.0, 1624.5, 1625.0, 1625.5, 1626.0, 1626.5, 1627.0,
              1627.5, 1628.0, 1628.5, 1629.0, 1629.5, 1630.0, 1630.5, 1631.0, 1631.5, 1632.0, 1632.5, 1633.0, 1633.5,
              1634.0, 1634.5, 1635.0, 1635.5, 1636.0, 1636.5, 1637.0, 1637.5, 1638.0, 1638.5, 1639.0, 1639.5, 1640.0,
              1640.5, 1641.0, 1641.5, 1642.0, 1642.5, 1643.0, 1643.5, 1644.0, 1644.5, 1645.0, 1645.5, 1646.0, 1646.5,
              1647.0, 1647.5, 1648.0, 1648.5, 1649.0, 1649.5, 1650.0, 1650.5, 1651.0, 1651.5, 1652.0, 1652.5, 1653.0,
              1653.5, 1654.0, 1654.5, 1655.0, 1655.5, 1656.0, 1656.5, 1657.0, 1657.5, 1658.0, 1658.5, 1659.0, 1659.5,
              1660.0, 1660.5, 1661.0, 1661.5, 1662.0, 1662.5, 1663.0, 1663.5, 1664.0, 1664.5, 1665.0, 1665.5, 1666.0,
              1666.5, 1667.0, 1667.5,
              1668.0, 1668.5, 1669.0, 1669.5, 1670.0, 1670.5, 1671.0, 1671.5, 1672.0, 1672.5, 1673.0, 1673.5, 1674.0,
              1674.5, 1675.0, 1675.5, 1676.0, 1676.5, 1677.0, 1677.5, 1678.0, 1678.5, 1679.0, 1679.5, 1680.0, 1680.5,
              1681.0, 1681.5, 1682.0, 1682.5, 1683.0, 1683.5, 1684.0, 1684.5, 1685.0, 1685.5, 1686.0, 1686.5, 1687.0,
              1687.5, 1688.0, 1688.5, 1689.0, 1689.5, 1690.0, 1690.5, 1691.0, 1691.5, 1692.0, 1692.5, 1693.0, 1693.5,
              1694.0, 1694.5, 1695.0, 1695.5, 1696.0, 1696.5, 1697.0, 1697.5, 1698.0, 1698.5, 1699.0, 1699.5, 1700.0,
              1700.5, 1701.0, 1701.5, 1702.0, 1702.5, 1703.0, 1703.5, 1704.0, 1704.5, 1705.0, 1705.5, 1706.0, 1706.5,
              1707.0, 1707.5, 1708.0, 1708.5, 1709.0, 1709.5, 1710.0, 1710.5, 1711.0, 1711.5, 1712.0, 1712.5, 1713.0,
              1713.5, 1714.0, 1714.5, 1715.0, 1715.5, 1716.0, 1716.5, 1717.0, 1717.5, 1718.0, 1718.5, 1719.0, 1719.5,
              1720.0, 1720.5, 1721.0, 1721.5, 1722.0, 1722.5, 1723.0, 1723.5, 1724.0, 1724.5, 1725.0, 1725.5, 1726.0,
              1726.5, 1727.0, 1727.5,
              1728.0, 1728.5, 1729.0, 1729.5, 1730.0, 1730.5, 1731.0, 1731.5, 1732.0, 1732.5, 1733.0, 1733.5, 1734.0,
              1734.5, 1735.0, 1735.5, 1736.0, 1736.5, 1737.0, 1737.5, 1738.0, 1738.5, 1739.0, 1739.5, 1740.0, 1740.5,
              1741.0, 1741.5, 1742.0, 1742.5, 1743.0, 1743.5, 1744.0, 1744.5, 1745.0, 1745.5, 1746.0, 1746.5, 1747.0,
              1747.5, 1748.0, 1748.5, 1749.0, 1749.5, 1750.0, 1750.5, 1751.0, 1751.5, 1752.0, 1752.5, 1753.0, 1753.5,
              1754.0, 1754.5, 1755.0, 1755.5, 1756.0, 1756.5, 1757.0, 1757.5, 1758.0, 1758.5, 1759.0, 1759.5, 1760.0,
              1760.5, 1761.0, 1761.5, 1762.0, 1762.5, 1763.0, 1763.5, 1764.0, 1764.5, 1765.0, 1765.5, 1766.0, 1766.5,
              1767.0, 1767.5, 1768.0, 1768.5, 1769.0, 1769.5, 1770.0, 1770.5, 1771.0, 1771.5, 1772.0, 1772.5, 1773.0,
              1773.5, 1774.0, 1774.5, 1775.0, 1775.5, 1776.0, 1776.5, 1777.0, 1777.5, 1778.0, 1778.5, 1779.0, 1779.5,
              1780.0, 1780.5, 1781.0, 1781.5, 1782.0, 1782.5, 1783.0, 1783.5, 1784.0, 1784.5, 1785.0, 1785.5, 1786.0,
              1786.5, 1787.0, 1787.5,
              1788.0, 1788.5, 1789.0, 1789.5, 1790.0, 1790.5, 1791.0, 1791.5, 1792.0, 1792.5, 1793.0, 1793.5, 1794.0,
              1794.5, 1795.0, 1795.5, 1796.0, 1796.5, 1797.0, 1797.5, 1798.0, 1798.5, 1799.0, 1799.5, 1800.0, 1800.5,
              1801.0, 1801.5, 1802.0, 1802.5, 1803.0, 1803.5, 1804.0, 1804.5, 1805.0, 1805.5, 1806.0, 1806.5, 1807.0,
              1807.5, 1808.0, 1808.5, 1809.0, 1809.5, 1810.0, 1810.5, 1811.0, 1811.5, 1812.0, 1812.5, 1813.0, 1813.5,
              1814.0, 1814.5, 1815.0, 1815.5, 1816.0, 1816.5, 1817.0, 1817.5, 1818.0, 1818.5, 1819.0, 1819.5, 1820.0,
              1820.5, 1821.0, 1821.5, 1822.0, 1822.5, 1823.0, 1823.5, 1824.0, 1824.5, 1825.0, 1825.5, 1826.0, 1826.5,
              1827.0, 1827.5, 1828.0, 1828.5, 1829.0, 1829.5, 1830.0, 1830.5, 1831.0, 1831.5, 1832.0, 1832.5, 1833.0,
              1833.5, 1834.0, 1834.5, 1835.0, 1835.5, 1836.0, 1836.5, 1837.0, 1837.5, 1838.0, 1838.5, 1839.0, 1839.5,
              1840.0, 1840.5, 1841.0, 1841.5, 1842.0, 1842.5, 1843.0, 1843.5, 1844.0, 1844.5, 1845.0, 1845.5, 1846.0,
              1846.5, 1847.0, 1847.5,
              1848.0, 1848.5, 1849.0, 1849.5, 1850.0, 1850.5, 1851.0, 1851.5, 1852.0, 1852.5, 1853.0, 1853.5, 1854.0,
              1854.5, 1855.0, 1855.5, 1856.0, 1856.5, 1857.0, 1857.5, 1858.0, 1858.5, 1859.0, 1859.5, 1860.0, 1860.5,
              1861.0, 1861.5, 1862.0, 1862.5, 1863.0, 1863.5, 1864.0, 1864.5, 1865.0, 1865.5, 1866.0, 1866.5, 1867.0,
              1867.5, 1868.0, 1868.5, 1869.0, 1869.5, 1870.0, 1870.5, 1871.0, 1871.5, 1872.0, 1872.5, 1873.0, 1873.5,
              1874.0, 1874.5, 1875.0, 1875.5, 1876.0, 1876.5, 1877.0, 1877.5, 1878.0, 1878.5, 1879.0, 1879.5, 1880.0,
              1880.5, 1881.0, 1881.5, 1882.0, 1882.5, 1883.0, 1883.5, 1884.0, 1884.5, 1885.0, 1885.5, 1886.0, 1886.5,
              1887.0, 1887.5, 1888.0, 1888.5, 1889.0, 1889.5, 1890.0, 1890.5, 1891.0, 1891.5, 1892.0, 1892.5, 1893.0,
              1893.5, 1894.0, 1894.5, 1895.0, 1895.5, 1896.0, 1896.5, 1897.0, 1897.5, 1898.0, 1898.5, 1899.0, 1899.5,
              1900.0, 1900.5, 1901.0, 1901.5, 1902.0, 1902.5, 1903.0, 1903.5, 1904.0, 1904.5, 1905.0, 1905.5, 1906.0,
              1906.5, 1907.0, 1907.5,
              1908.0, 1908.5, 1909.0, 1909.5, 1910.0, 1910.5, 1911.0, 1911.5, 1912.0, 1912.5, 1912.0, 1912.5, 1913.0,
              1913.5, 1914.0, 1914.5, 1915.0, 1915.5, 1916.0, 1916.5, 1917.0, 1917.5, 1918.0, 1918.5, 1919.0, 1919.5,
              1920.0, 1920.5, 1921.0, 1921.5, 1922.0, 1922.5, 1923.0, 1923.5, 1924.0, 1924.5, 1925.0, 1925.5, 1926.0,
              1926.5, 1927.0, 1927.5, 1928.0, 1928.5, 1929.0, 1929.5, 1930.0, 1930.5, 1931.0, 1931.5, 1932.0, 1932.5,
              1932.0, 1932.5, 1932.0, 1932.5, 1932.0, 1932.5, 1932.0, 1932.5, 1932.0, 1932.5, 1932.0, 1932.5, 1932.0,
              1932.5, 1932.0, 1932.5, 1932.0, 1932.5, 1932.0, 1931.5, 1931.0, 1930.5, 1930.0, 1929.5, 1929.0, 1928.5,
              1928.0, 1927.5, 1927.0, 1926.5, 1926.0, 1925.5, 1925.0, 1924.5, 1924.0, 1923.5, 1923.0, 1922.5, 1922.0,
              1921.5, 1921.0, 1920.5, 1920.0, 1919.5, 1919.0, 1918.5, 1918.0, 1917.5, 1917.0, 1916.5, 1916.0, 1915.5,
              1915.0, 1914.5, 1914.0, 1913.5, 1913.0, 1912.5, 1912.0, 1911.5, 1911.0, 1910.5, 1910.0, 1909.5, 1909.0,
              1908.5, 1908.0, 1907.5,
              1907.0, 1906.5, 1906.0, 1905.5, 1905.0, 1904.5, 1904.0, 1903.5, 1903.0, 1902.5, 1902.0, 1901.5, 1901.0,
              1900.5, 1900.0, 1899.5, 1899.0, 1898.5, 1898.0, 1897.5, 1897.0, 1896.5, 1896.0, 1895.5, 1895.0, 1894.5,
              1894.0, 1893.5, 1893.0, 1892.5, 1892.0, 1891.5, 1891.0, 1890.5, 1890.0, 1889.5, 1889.0, 1888.5, 1888.0,
              1887.5, 1887.0, 1886.5, 1886.0, 1885.5, 1885.0, 1884.5, 1884.0, 1883.5, 1883.0, 1882.5, 1882.0, 1881.5,
              1881.0, 1880.5, 1880.0, 1879.5, 1879.0, 1878.5, 1878.0, 1877.5, 1877.0, 1876.5, 1876.0, 1875.5, 1875.0,
              1874.5, 1874.0, 1873.5, 1873.0, 1872.5, 1872.0, 1871.5, 1871.0, 1870.5, 1870.0, 1869.5, 1869.0, 1868.5,
              1868.0, 1867.5, 1867.0, 1866.5, 1866.0, 1865.5, 1865.0, 1864.5, 1864.0, 1863.5, 1863.0, 1862.5, 1862.0,
              1861.5, 1861.0, 1860.5, 1860.0, 1859.5, 1859.0, 1858.5, 1858.0, 1857.5, 1857.0, 1856.5, 1856.0, 1855.5,
              1855.0, 1854.5, 1854.0, 1853.5, 1853.0, 1852.5, 1852.0, 1851.5, 1851.0, 1850.5, 1850.0, 1849.5, 1849.0,
              1848.5, 1848.0, 1847.5,
              1847.0, 1846.5, 1846.0, 1845.5, 1845.0, 1844.5, 1844.0, 1843.5, 1843.0, 1842.5, 1842.0, 1841.5, 1841.0,
              1840.5, 1840.0, 1839.5, 1839.0, 1838.5, 1838.0, 1837.5, 1837.0, 1836.5, 1836.0, 1835.5, 1835.0, 1834.5,
              1834.0, 1833.5, 1833.0, 1832.5, 1832.0, 1831.5, 1831.0, 1830.5, 1830.0, 1829.5, 1829.0, 1828.5, 1828.0,
              1827.5, 1827.0, 1826.5, 1826.0, 1825.5, 1825.0, 1824.5, 1824.0, 1823.5, 1823.0, 1822.5, 1822.0, 1821.5,
              1821.0, 1820.5, 1820.0, 1819.5, 1819.0, 1818.5, 1818.0, 1817.5, 1817.0, 1816.5, 1816.0, 1815.5, 1815.0,
              1814.5, 1814.0, 1813.5, 1813.0, 1812.5, 1812.0, 1811.5, 1811.0, 1810.5, 1810.0, 1809.5, 1809.0, 1808.5,
              1808.0, 1807.5, 1807.0, 1806.5, 1806.0, 1805.5, 1805.0, 1804.5, 1804.0, 1803.5, 1803.0, 1802.5, 1802.0,
              1801.5, 1801.0, 1800.5, 1800.0, 1799.5, 1799.0, 1798.5, 1798.0, 1797.5, 1797.0, 1796.5, 1796.0, 1795.5,
              1795.0, 1794.5, 1794.0, 1793.5, 1793.0, 1792.5, 1792.0, 1791.5, 1791.0, 1790.5, 1790.0, 1789.5, 1789.0,
              1788.5, 1788.0, 1787.5,
              1787.0, 1786.5, 1786.0, 1785.5, 1785.0, 1784.5, 1784.0, 1783.5, 1783.0, 1782.5, 1782.0, 1781.5, 1781.0,
              1780.5, 1780.0, 1779.5, 1779.0, 1778.5, 1778.0, 1777.5, 1777.0, 1776.5, 1776.0, 1775.5, 1775.0, 1774.5,
              1774.0, 1773.5, 1773.0, 1772.5, 1772.0, 1771.5, 1771.0, 1770.5, 1770.0, 1769.5, 1769.0, 1768.5, 1768.0,
              1767.5, 1767.0, 1766.5, 1766.0, 1765.5, 1765.0, 1764.5, 1764.0, 1763.5, 1763.0, 1762.5, 1762.0, 1761.5,
              1761.0, 1760.5, 1760.0, 1759.5, 1759.0, 1758.5, 1758.0, 1757.5, 1757.0, 1756.5]

    seed_y = [1701.5, 1702.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5,
              1703.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1704.5, 1705.0,
              1704.5, 1705.0, 1704.5, 1705.0, 1705.5, 1706.0, 1705.5, 1706.0, 1706.5, 1707.0, 1706.5, 1707.0, 1707.5,
              1708.0, 1707.5, 1708.0, 1708.5, 1709.0, 1708.5, 1709.0, 1709.5, 1710.0, 1709.5, 1710.0, 1710.5, 1711.0,
              1710.5, 1711.0, 1711.5, 1712.0, 1711.5, 1712.0, 1711.5, 1712.0, 1712.5, 1713.0, 1712.5, 1713.0, 1712.5,
              1713.0, 1712.5, 1713.0, 1712.5, 1713.0, 1713.5, 1714.0, 1713.5, 1714.0, 1713.5, 1714.0, 1713.5, 1714.0,
              1714.5, 1715.0, 1714.5, 1715.0, 1714.5, 1715.0, 1715.5, 1716.0, 1715.5, 1716.0, 1715.5, 1716.0, 1716.5,
              1717.0, 1716.5, 1717.0, 1717.5, 1718.0, 1717.5, 1718.0, 1717.5, 1718.0, 1718.5, 1719.0, 1718.5, 1719.0,
              1718.5, 1719.0, 1719.5, 1720.0, 1719.5, 1720.0, 1719.5, 1720.0, 1720.5, 1721.0, 1720.5, 1721.0, 1721.5,
              1722.0, 1721.5, 1722.0,
              1722.5, 1723.0, 1722.5, 1723.0, 1723.5, 1724.0, 1723.5, 1724.0, 1724.5, 1725.0, 1724.5, 1725.0, 1725.5,
              1726.0, 1725.5, 1726.0, 1726.5, 1727.0, 1726.5, 1727.0, 1727.5, 1728.0, 1727.5, 1728.0, 1728.5, 1729.0,
              1728.5, 1729.0, 1728.5, 1729.0, 1729.5, 1730.0, 1729.5, 1730.0, 1730.5, 1731.0, 1730.5, 1731.0, 1731.5,
              1732.0, 1732.5, 1733.0, 1732.5, 1733.0, 1733.5, 1734.0, 1733.5, 1734.0, 1733.5, 1734.0, 1734.5, 1735.0,
              1734.5, 1735.0, 1735.5, 1736.0, 1736.5, 1737.0, 1736.5, 1737.0, 1737.5, 1738.0, 1738.5, 1739.0, 1739.5,
              1740.0, 1740.5, 1741.0, 1740.5, 1741.0, 1741.5, 1742.0, 1742.5, 1743.0, 1743.5, 1744.0, 1744.5, 1745.0,
              1744.5, 1745.0, 1745.5, 1746.0, 1746.5, 1747.0, 1747.5, 1748.0, 1748.5, 1749.0, 1749.5, 1750.0, 1750.5,
              1751.0, 1751.5, 1752.0, 1752.5, 1753.0, 1753.5, 1754.0, 1754.5, 1755.0, 1755.5, 1756.0, 1755.5, 1756.0,
              1755.5, 1756.0, 1755.5, 1756.0, 1755.5, 1756.0, 1756.5, 1757.0, 1756.5, 1757.0, 1756.5, 1757.0, 1756.5,
              1757.0, 1757.5, 1758.0,
              1757.5, 1758.0, 1757.5, 1758.0, 1758.5, 1759.0, 1758.5, 1759.0, 1758.5, 1759.0, 1759.5, 1760.0, 1759.5,
              1760.0, 1760.5, 1761.0, 1760.5, 1761.0, 1761.5, 1762.0, 1762.5, 1763.0, 1762.5, 1763.0, 1763.5, 1764.0,
              1763.5, 1764.0, 1764.5, 1765.0, 1764.5, 1765.0, 1765.5, 1766.0, 1766.5, 1767.0, 1766.5, 1767.0, 1767.5,
              1768.0, 1767.5, 1768.0, 1768.5, 1769.0, 1768.5, 1769.0, 1769.5, 1770.0, 1769.5, 1770.0, 1770.5, 1771.0,
              1770.5, 1771.0, 1771.5, 1772.0, 1771.5, 1772.0, 1772.5, 1773.0, 1772.5, 1773.0, 1773.5, 1774.0, 1773.5,
              1774.0, 1774.5, 1775.0, 1774.5, 1775.0, 1775.5, 1776.0, 1775.5, 1776.0, 1776.5, 1777.0, 1776.5, 1777.0,
              1777.5, 1778.0, 1777.5, 1778.0, 1778.5, 1779.0, 1779.5, 1780.0, 1779.5, 1780.0, 1780.5, 1781.0, 1780.5,
              1781.0, 1781.5, 1782.0, 1781.5, 1782.0, 1782.5, 1783.0, 1782.5, 1783.0, 1782.5, 1783.0, 1783.5, 1784.0,
              1783.5, 1784.0, 1784.5, 1785.0, 1784.5, 1785.0, 1784.5, 1785.0, 1784.5, 1785.0, 1784.5, 1785.0, 1785.5,
              1786.0, 1785.5, 1786.0,
              1785.5, 1786.0, 1785.5, 1786.0, 1786.5, 1787.0, 1786.5, 1787.0, 1786.5, 1787.0, 1787.5, 1788.0, 1787.5,
              1788.0, 1788.5, 1789.0, 1788.5, 1789.0, 1788.5, 1789.0, 1789.5, 1790.0, 1789.5, 1790.0, 1789.5, 1790.0,
              1789.5, 1790.0, 1789.5, 1790.0, 1789.5, 1790.0, 1789.5, 1790.0, 1789.5, 1790.0, 1789.5, 1790.0, 1789.5,
              1790.0, 1789.5, 1790.0, 1789.5, 1790.0, 1789.5, 1790.0, 1789.5, 1790.0, 1789.5, 1790.0, 1789.5, 1790.0,
              1789.5, 1790.0, 1789.5, 1789.0, 1788.5, 1789.0, 1788.5, 1788.0, 1787.5, 1788.0, 1787.5, 1788.0, 1787.5,
              1788.0, 1787.5, 1788.0, 1787.5, 1788.0, 1787.5, 1788.0, 1787.5, 1788.0, 1787.5, 1788.0, 1787.5, 1788.0,
              1787.5, 1788.0, 1787.5, 1788.0, 1788.5, 1789.0, 1788.5, 1789.0, 1788.5, 1789.0, 1789.5, 1790.0, 1789.5,
              1790.0, 1790.5, 1791.0, 1790.5, 1791.0, 1791.5, 1792.0, 1791.5, 1792.0, 1792.5, 1793.0, 1792.5, 1793.0,
              1793.5, 1794.0, 1793.5, 1794.0, 1794.5, 1795.0, 1794.5, 1795.0, 1795.5, 1796.0, 1795.5, 1796.0, 1795.5,
              1796.0, 1795.5, 1796.0,
              1795.5, 1796.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5,
              1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0,
              1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1798.5, 1799.0, 1798.5,
              1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0,
              1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5,
              1799.0, 1798.5, 1799.0, 1798.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0,
              1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5,
              1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0,
              1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1797.5, 1798.0, 1797.5,
              1798.0, 1797.5, 1798.0,
              1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5,
              1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1798.5, 1799.0, 1798.5, 1799.0,
              1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5,
              1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0,
              1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1799.0, 1798.5, 1798.0, 1797.5,
              1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0,
              1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1797.0, 1796.5, 1797.0, 1796.5,
              1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0,
              1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5, 1797.0, 1796.5,
              1797.0, 1796.5, 1797.0,
              1797.5, 1798.0, 1797.5, 1798.0, 1797.5, 1798.0, 1798.5, 1799.0, 1798.5, 1799.0, 1799.5, 1800.0, 1800.5,
              1801.0, 1801.5, 1802.0, 1802.5, 1803.0, 1803.5, 1803.0, 1803.5, 1804.0, 1804.5, 1804.0, 1804.5, 1805.0,
              1805.5, 1805.0, 1805.5, 1806.0, 1806.5, 1807.0, 1807.5, 1808.0, 1808.5, 1809.0, 1809.5, 1810.0, 1810.5,
              1811.0, 1811.5, 1812.0, 1812.5, 1813.0, 1813.5, 1814.0, 1814.5, 1815.0, 1815.5, 1816.0, 1816.5, 1817.0,
              1817.5, 1818.0, 1818.5, 1819.0, 1819.5, 1820.0, 1820.5, 1821.0, 1821.5, 1822.0, 1822.5, 1823.0, 1823.5,
              1824.0, 1824.5, 1825.0, 1825.5, 1826.0, 1826.5, 1827.0, 1827.5, 1828.0, 1828.5, 1829.0, 1829.5, 1830.0,
              1830.5, 1831.0, 1831.5, 1832.0, 1832.5, 1833.0, 1833.5, 1834.0, 1834.5, 1834.0, 1834.5, 1835.0, 1835.5,
              1835.0, 1835.5, 1836.0, 1836.5, 1836.0, 1836.5, 1836.0, 1836.5, 1837.0, 1837.5, 1837.0, 1837.5, 1837.0,
              1837.5, 1838.0, 1838.5, 1838.0, 1838.5, 1839.0, 1839.5, 1840.0, 1840.5, 1841.0, 1841.5, 1841.0, 1841.5,
              1842.0, 1842.5, 1842.0,
              1842.5, 1842.0, 1842.5, 1843.0, 1843.5, 1843.0, 1843.5, 1843.0, 1843.5, 1843.0, 1843.5, 1843.0, 1843.5,
              1844.0, 1844.5, 1844.0, 1844.5, 1844.0, 1844.5, 1844.0, 1844.5, 1844.0, 1844.5, 1844.0, 1844.5, 1845.0,
              1845.5, 1845.0, 1845.5, 1845.0, 1845.5, 1845.0, 1845.5, 1845.0, 1845.5, 1846.0, 1846.5, 1846.0, 1846.5,
              1846.0, 1846.5, 1846.0, 1846.5, 1846.0, 1846.5, 1846.0, 1846.5, 1846.0, 1846.5, 1847.0, 1847.5, 1847.0,
              1847.5, 1847.0, 1847.5, 1847.0, 1847.5, 1847.0, 1847.5, 1847.0, 1847.5, 1847.0, 1847.5, 1847.0, 1847.5,
              1847.0, 1847.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0,
              1848.5, 1848.0, 1848.5, 1849.0, 1849.5, 1849.0, 1849.5, 1849.0, 1849.5, 1849.0, 1849.5, 1849.0, 1849.5,
              1850.0, 1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1851.0, 1851.5, 1851.0,
              1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5,
              1851.0, 1851.5, 1851.0,
              1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1851.5,
              1851.0, 1851.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0, 1852.5, 1852.0,
              1852.5, 1853.0, 1853.5, 1853.0, 1853.5, 1853.0, 1853.5, 1853.0, 1853.5, 1854.0, 1854.5, 1854.0, 1854.5,
              1854.0, 1854.5, 1855.0, 1855.5, 1855.0, 1855.5, 1856.0, 1856.5, 1856.0, 1856.5, 1856.0, 1856.5, 1857.0,
              1857.5, 1857.0, 1857.5, 1858.0, 1858.5, 1858.0, 1858.5, 1858.0, 1858.5, 1859.0, 1859.5, 1859.0, 1859.5,
              1859.0, 1859.5, 1859.0, 1859.5, 1859.0, 1859.5, 1859.0, 1859.5, 1859.0, 1859.5, 1859.0, 1859.5, 1860.0,
              1860.5, 1860.0, 1860.5, 1860.0, 1860.5, 1860.0, 1860.5, 1860.0, 1860.5, 1860.0, 1860.5, 1860.0, 1860.5,
              1860.0, 1860.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0,
              1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5,
              1862.0, 1862.5, 1862.0,
              1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5,
              1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0, 1862.5, 1862.0,
              1862.5, 1862.0, 1862.5, 1862.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5,
              1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0,
              1861.5, 1861.0, 1861.5, 1861.0, 1861.5, 1861.0, 1860.5, 1860.0, 1860.5, 1860.0, 1860.5, 1860.0, 1860.5,
              1860.0, 1859.5, 1859.0, 1859.5, 1859.0, 1859.5, 1859.0, 1858.5, 1858.0, 1858.5, 1858.0, 1858.5, 1858.0,
              1857.5, 1857.0, 1857.5, 1857.0, 1857.5, 1857.0, 1856.5, 1856.0, 1856.5, 1856.0, 1855.5, 1855.0, 1855.5,
              1855.0, 1854.5, 1854.0, 1853.5, 1853.0, 1853.5, 1853.0, 1852.5, 1852.0, 1852.5, 1852.0, 1851.5, 1851.0,
              1851.5, 1851.0, 1851.5, 1851.0, 1851.5, 1851.0, 1850.5, 1850.0, 1850.5, 1850.0, 1850.5, 1850.0, 1849.5,
              1849.0, 1849.5, 1849.0,
              1849.5, 1849.0, 1848.5, 1848.0, 1848.5, 1848.0, 1848.5, 1848.0, 1847.5, 1847.0, 1847.5, 1847.0, 1846.5,
              1846.0, 1846.5, 1846.0, 1845.5, 1845.0, 1845.5, 1845.0, 1844.5, 1844.0, 1844.5, 1844.0, 1844.5, 1844.0,
              1843.5, 1843.0, 1843.5, 1843.0, 1842.5, 1842.0, 1842.5, 1842.0, 1842.5, 1842.0, 1842.5, 1842.0, 1841.5,
              1841.0, 1841.5, 1841.0, 1841.5, 1841.0, 1840.5, 1840.0, 1840.5, 1840.0, 1839.5, 1839.0, 1839.5, 1839.0,
              1838.5, 1838.0, 1837.5, 1837.0, 1837.5, 1837.0, 1836.5, 1836.0, 1836.5, 1836.0, 1835.5, 1835.0, 1835.5,
              1835.0, 1835.5, 1835.0, 1834.5, 1834.0, 1834.5, 1834.0, 1834.5, 1834.0, 1833.5, 1833.0, 1833.5, 1833.0,
              1833.5, 1833.0, 1832.5, 1832.0, 1832.5, 1832.0, 1831.5, 1831.0, 1830.5, 1830.0, 1830.5, 1830.0, 1829.5,
              1829.0, 1829.5, 1829.0, 1828.5, 1828.0, 1828.5, 1828.0, 1827.5, 1827.0, 1827.5, 1827.0, 1827.5, 1827.0,
              1826.5, 1826.0, 1826.5, 1826.0, 1825.5, 1825.0, 1825.5, 1825.0, 1825.5, 1825.0, 1824.5, 1824.0, 1823.5,
              1823.0, 1822.5, 1822.0,
              1822.5, 1822.0, 1821.5, 1821.0, 1821.5, 1821.0, 1820.5, 1820.0, 1820.5, 1820.0, 1819.5, 1819.0, 1819.5,
              1819.0, 1818.5, 1818.0, 1818.5, 1818.0, 1818.5, 1818.0, 1817.5, 1817.0, 1817.5, 1817.0, 1816.5, 1816.0,
              1816.5, 1816.0, 1816.5, 1816.0, 1815.5, 1815.0, 1815.5, 1815.0, 1814.5, 1814.0, 1814.5, 1814.0, 1814.5,
              1814.0, 1813.5, 1813.0, 1813.5, 1813.0, 1812.5, 1812.0, 1812.5, 1812.0, 1812.5, 1812.0, 1811.5, 1811.0,
              1811.5, 1811.0, 1810.5, 1810.0, 1810.5, 1810.0, 1810.5, 1810.0, 1809.5, 1809.0, 1809.5, 1809.0, 1808.5,
              1808.0, 1807.5, 1807.0, 1807.5, 1807.0, 1806.5, 1806.0, 1806.5, 1806.0, 1806.5, 1806.0, 1805.5, 1805.0,
              1805.5, 1805.0, 1804.5, 1804.0, 1804.5, 1804.0, 1803.5, 1803.0, 1803.5, 1803.0, 1803.5, 1803.0, 1802.5,
              1802.0, 1802.5, 1802.0, 1801.5, 1801.0, 1801.5, 1801.0, 1800.5, 1800.0, 1800.5, 1800.0, 1800.5, 1800.0,
              1799.5, 1799.0, 1799.5, 1799.0, 1799.5, 1799.0, 1799.5, 1799.0, 1799.5, 1799.0, 1798.5, 1798.0, 1798.5,
              1798.0, 1798.5, 1798.0,
              1798.5, 1798.0, 1798.5, 1798.0, 1798.5, 1798.0, 1798.5, 1798.0, 1798.5, 1798.0, 1798.5, 1798.0, 1798.5,
              1798.0, 1798.5, 1798.0, 1798.5, 1798.0, 1798.5, 1798.0, 1798.5, 1798.0, 1797.5, 1797.0, 1797.5, 1797.0,
              1797.5, 1797.0, 1797.5, 1797.0, 1797.5, 1797.0, 1796.5, 1796.0, 1796.5, 1796.0, 1795.5, 1795.0, 1795.5,
              1795.0, 1794.5, 1794.0, 1793.5, 1793.0, 1792.5, 1792.0, 1792.5, 1792.0, 1791.5, 1791.0, 1791.5, 1791.0,
              1790.5, 1790.0, 1790.5, 1790.0, 1790.5, 1790.0, 1789.5, 1789.0, 1789.5, 1789.0, 1789.5, 1789.0, 1788.5,
              1788.0, 1788.5, 1788.0, 1787.5, 1787.0, 1787.5, 1787.0, 1786.5, 1786.0, 1786.5, 1786.0, 1785.5, 1785.0,
              1785.5, 1785.0, 1784.5, 1784.0, 1784.5, 1784.0, 1784.5, 1784.0, 1783.5, 1783.0, 1783.5, 1783.0, 1783.5,
              1783.0, 1782.5, 1782.0, 1782.5, 1782.0, 1782.5, 1782.0, 1782.5, 1782.0, 1781.5, 1781.0, 1781.5, 1781.0,
              1780.5, 1780.0, 1780.5, 1780.0, 1780.5, 1780.0, 1779.5, 1779.0, 1779.5, 1779.0, 1779.5, 1779.0, 1779.5,
              1779.0, 1779.5, 1779.0,
              1778.5, 1778.0, 1778.5, 1778.0, 1778.5, 1778.0, 1777.5, 1777.0, 1777.5, 1777.0, 1777.5, 1777.0, 1777.5,
              1777.0, 1777.5, 1777.0, 1776.5, 1776.0, 1776.5, 1776.0, 1776.5, 1776.0, 1776.5, 1776.0, 1776.5, 1776.0,
              1775.5, 1775.0, 1775.5, 1775.0, 1775.5, 1775.0, 1775.5, 1775.0, 1774.5, 1774.0, 1774.5, 1774.0, 1774.5,
              1774.0, 1774.5, 1774.0, 1774.5, 1774.0, 1774.5, 1774.0, 1773.5, 1773.0, 1773.5, 1773.0, 1773.5, 1773.0,
              1773.5, 1773.0, 1773.5, 1773.0, 1773.5, 1773.0, 1773.5, 1773.0, 1773.5, 1773.0, 1773.5, 1773.0, 1773.5,
              1773.0, 1773.5, 1773.0, 1773.5, 1774.0, 1774.5, 1774.0, 1774.5, 1774.0, 1774.5, 1774.0, 1774.5, 1774.0,
              1774.5, 1774.0, 1774.5, 1775.0, 1775.5, 1775.0, 1775.5, 1775.0, 1775.5, 1775.0, 1775.5, 1776.0, 1776.5,
              1776.0, 1776.5, 1776.0, 1776.5, 1777.0, 1777.5, 1778.0, 1778.5, 1779.0, 1779.5, 1780.0, 1780.5, 1781.0,
              1781.5, 1781.0, 1781.5, 1781.0, 1781.5, 1782.0, 1782.5, 1782.0, 1782.5, 1783.0, 1783.5, 1783.0, 1783.5,
              1784.0, 1784.5, 1784.0,
              1784.5, 1784.0, 1784.5, 1785.0, 1785.5, 1785.0, 1785.5, 1785.0, 1785.5, 1785.0, 1785.5, 1785.0, 1785.5,
              1785.0, 1785.5, 1785.0, 1785.5, 1785.0, 1785.5, 1785.0, 1785.5, 1785.0, 1785.5, 1785.0, 1785.5, 1785.0,
              1785.5, 1785.0, 1785.5, 1785.0, 1785.5, 1785.0, 1785.5, 1786.0, 1786.5, 1786.0, 1786.5, 1786.0, 1786.5,
              1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0,
              1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5,
              1787.0, 1787.5, 1788.0, 1788.5, 1788.0, 1788.5, 1788.0, 1788.5, 1788.0, 1788.5, 1788.0, 1788.5, 1788.0,
              1788.5, 1788.0, 1788.5, 1788.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5, 1787.0, 1787.5,
              1787.0, 1786.5, 1786.0, 1786.5, 1786.0, 1786.5, 1786.0, 1785.5, 1785.0, 1785.5, 1785.0, 1784.5, 1784.0,
              1783.5, 1783.0, 1782.5, 1782.0, 1782.5, 1782.0, 1781.5, 1781.0, 1781.5, 1781.0, 1780.5, 1780.0, 1780.5,
              1780.0, 1779.5, 1779.0,
              1779.5, 1779.0, 1778.5, 1778.0, 1778.5, 1778.0, 1777.5, 1777.0, 1777.5, 1777.0, 1776.5, 1776.0, 1775.5,
              1775.0, 1775.5, 1775.0, 1774.5, 1774.0, 1773.5, 1773.0, 1772.5, 1772.0, 1772.5, 1772.0, 1771.5, 1771.0,
              1770.5, 1770.0, 1770.5, 1770.0, 1769.5, 1769.0, 1768.5, 1768.0, 1767.5, 1767.0, 1767.5, 1767.0, 1766.5,
              1766.0, 1765.5, 1765.0, 1765.5, 1765.0, 1764.5, 1764.0, 1763.5, 1763.0, 1762.5, 1762.0, 1762.5, 1762.0,
              1761.5, 1761.0, 1760.5, 1760.0, 1759.5, 1759.0, 1758.5, 1758.0, 1757.5, 1757.0, 1756.5, 1756.0, 1755.5,
              1755.0, 1754.5, 1754.0, 1753.5, 1753.0, 1752.5, 1752.0, 1751.5, 1751.0, 1750.5, 1750.0, 1749.5, 1750.0,
              1749.5, 1749.0, 1748.5, 1749.0, 1748.5, 1748.0, 1747.5, 1748.0, 1747.5, 1747.0, 1746.5, 1747.0, 1746.5,
              1746.0, 1745.5, 1746.0, 1745.5, 1746.0, 1745.5, 1745.0, 1744.5, 1745.0, 1744.5, 1745.0, 1744.5, 1744.0,
              1743.5, 1744.0, 1743.5, 1744.0, 1743.5, 1743.0, 1742.5, 1743.0, 1742.5, 1742.0, 1741.5, 1742.0, 1741.5,
              1742.0, 1741.5, 1741.0,
              1740.5, 1741.0, 1740.5, 1740.0, 1739.5, 1740.0, 1739.5, 1739.0, 1738.5, 1739.0, 1738.5, 1739.0, 1738.5,
              1738.0, 1737.5, 1738.0, 1737.5, 1738.0, 1737.5, 1737.0, 1736.5, 1737.0, 1736.5, 1737.0, 1736.5, 1736.0,
              1735.5, 1735.0, 1734.5, 1734.0, 1733.5, 1733.0, 1732.5, 1732.0, 1731.5, 1732.0, 1731.5, 1731.0, 1730.5,
              1730.0, 1729.5, 1730.0, 1729.5, 1730.0, 1729.5, 1730.0, 1729.5, 1730.0, 1729.5, 1730.0, 1729.5, 1730.0,
              1729.5, 1729.0, 1728.5, 1729.0, 1728.5, 1729.0, 1728.5, 1728.0, 1727.5, 1728.0, 1727.5, 1727.0, 1726.5,
              1727.0, 1726.5, 1727.0, 1726.5, 1726.0, 1725.5, 1726.0, 1725.5, 1726.0, 1725.5, 1726.0, 1725.5, 1725.0,
              1724.5, 1725.0, 1724.5, 1725.0, 1724.5, 1724.0, 1723.5, 1724.0, 1723.5, 1724.0, 1723.5, 1723.0, 1722.5,
              1723.0, 1722.5, 1722.0, 1721.5, 1722.0, 1721.5, 1721.0, 1720.5, 1721.0, 1720.5, 1721.0, 1720.5, 1720.0,
              1719.5, 1720.0, 1719.5, 1720.0, 1719.5, 1720.0, 1719.5, 1720.0, 1719.5, 1719.0, 1718.5, 1719.0, 1718.5,
              1719.0, 1718.5, 1719.0,
              1718.5, 1719.0, 1718.5, 1718.0, 1717.5, 1718.0, 1717.5, 1718.0, 1717.5, 1718.0, 1717.5, 1717.0, 1716.5,
              1717.0, 1716.5, 1717.0, 1716.5, 1717.0, 1716.5, 1716.0, 1715.5, 1716.0, 1715.5, 1716.0, 1715.5, 1715.0,
              1714.5, 1715.0, 1714.5, 1715.0, 1714.5, 1714.0, 1713.5, 1714.0, 1713.5, 1713.0, 1712.5, 1713.0, 1712.5,
              1713.0, 1712.5, 1712.0, 1711.5, 1712.0, 1711.5, 1712.0, 1711.5, 1711.0, 1710.5, 1711.0, 1710.5, 1711.0,
              1710.5, 1710.0, 1709.5, 1710.0, 1709.5, 1710.0, 1709.5, 1709.0, 1708.5, 1709.0, 1708.5, 1709.0, 1708.5,
              1709.0, 1708.5, 1708.0, 1707.5, 1708.0, 1707.5, 1707.0, 1706.5, 1707.0, 1706.5, 1707.0, 1706.5, 1706.0,
              1705.5, 1706.0, 1705.5, 1706.0, 1705.5, 1706.0, 1705.5, 1706.0, 1705.5, 1705.0, 1704.5, 1705.0, 1704.5,
              1705.0, 1704.5, 1705.0, 1704.5, 1705.0, 1704.5, 1705.0, 1704.5, 1705.0, 1704.5, 1705.0, 1704.5, 1705.0,
              1704.5, 1705.0, 1704.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5, 1704.0, 1703.5,
              1704.0, 1703.5, 1704.0,
              1703.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5,
              1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1703.0, 1702.5, 1702.0,
              1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5,
              1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0,
              1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0, 1701.5, 1702.0]

    xy, meta = wall_compensated_trajectory_from_contours(
        seed_x,
        seed_y,
        wall_x,
        wall_y,
        num_points=DEFAULT_NUM_POINTS,
        smooth_contour_iter=DEFAULT_SMOOTH_CONTOUR_ITER,
    )
    print("wall_compensated:", meta.get("wall_compensated"))
    print("reason:", meta.get("wall_reason"))
    print("contain_ratio:", meta.get("contain_ratio"))
    print(
        "start=%s(%s) ext=%.2f end=%s(%s) ext=%.2f mid=%s points=%d (seed=%s +%d)"
        % (
            meta.get("start_status", ""),
            meta.get("start_reject", ""),
            float(meta.get("start_extend_px", 0.0)),
            meta.get("end_status", ""),
            meta.get("end_reject", ""),
            float(meta.get("end_extend_px", 0.0)),
            meta.get("middle_status", ""),
            int(meta.get("output_trajectory_points", 0)),
            meta.get("seed_centerline_points", ""),
            int(meta.get("start_point_added", 0)) + int(meta.get("end_point_added", 0)),
        )
    )
    xy_seed_vis = meta.get("seed_centerline_xy")
    if xy_seed_vis is None:
        xy_seed_vis, _ = kernel_trajectory_from_contour_xy(
            seed_x,
            seed_y,
            bbox_pad=DEFAULT_BBOX_PAD,
            num_points=DEFAULT_NUM_POINTS,
            smooth_window=1,
        )
    else:
        xy_seed_vis = np.asarray(xy_seed_vis, dtype=np.float64)
    saved = save_wall_compensated_preview_png(
        seed_x,
        seed_y,
        wall_x,
        wall_y,
        xy,
        meta,
        output_path=output_path,
        xy_seed=xy_seed_vis,
        show=show,
        draw_compensated=draw_compensated,
        draw_slack_regions=draw_compensated,
    )
    if not saved:
        print("WARN: 预览图未写入（请安装 matplotlib: pip install matplotlib）")

    if also_save_seed_only_path:
        seed_only_path = offline_preview_output_path(also_save_seed_only_path)
        print("offline preview (seed only) save path:", seed_only_path)
        save_wall_compensated_preview_png(
            seed_x,
            seed_y,
            wall_x,
            wall_y,
            xy,
            meta,
            output_path=seed_only_path,
            xy_seed=xy_seed_vis,
            show=False,
            draw_compensated=False,
            draw_slack_regions=False,
        )

    assert xy.shape[0] >= 2
    if meta.get("wall_compensated") != 1:
        print("WARN: wall_compensated=0（预览图仍已保存，请查看 PNG 与日志）")


if __name__ == "__main__":
    import argparse

    def _default_offline_output(with_compensated):
        fn = (
            OFFLINE_PREVIEW_COMPENSATED_FILENAME
            if with_compensated
            else OFFLINE_PREVIEW_SEED_ONLY_FILENAME
        )
        return offline_preview_output_path(fn)

    parser = argparse.ArgumentParser(description="wall 补偿轨迹离线自测")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="预览图路径（文件名或绝对路径）；默认见文件顶部 OFFLINE_PREVIEW_*",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help="覆盖 OFFLINE_PREVIEW_OUTPUT_DIR（仅当 -o 为文件名时生效）",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用内置矩形 demo 数据（快速测试）",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="弹出 matplotlib 窗口（同时仍会保存 -o 指定文件）",
    )
    parser.add_argument(
        "--with-compensated",
        action="store_true",
        help="同默认：保存补偿轨迹预览（OFFLINE_PREVIEW_COMPENSATED_FILENAME）",
    )
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="仅保存 seed 中心线预览（OFFLINE_PREVIEW_SEED_ONLY_FILENAME）",
    )
    parser.add_argument(
        "--both",
        action="store_true",
        help="一次运行同时保存 demo 与 real 两张预览图",
    )
    args = parser.parse_args()

    draw_compensated = not args.seed_only
    if args.with_compensated:
        draw_compensated = True

    if args.output is not None:
        out_path = offline_preview_output_path(args.output, args.output_dir)
    else:
        out_path = _default_offline_output(draw_compensated)
        if args.output_dir is not None:
            import os

            out_path = offline_preview_output_path(
                os.path.basename(out_path), args.output_dir
            )
    print("offline preview save path:", out_path)

    also_seed_only = None
    if args.both:
        also_seed_only = OFFLINE_PREVIEW_SEED_ONLY_FILENAME
        if not args.output:
            out_path = offline_preview_output_path(OFFLINE_PREVIEW_COMPENSATED_FILENAME)
            if args.output_dir is not None:
                import os

                out_path = offline_preview_output_path(
                    OFFLINE_PREVIEW_COMPENSATED_FILENAME, args.output_dir
                )
        draw_compensated = True

    if args.synthetic:
        sx, sy, wx, wy = _demo_synthetic_case()
        xy, meta = wall_compensated_trajectory_from_contours(
            sx,
            sy,
            wx,
            wy,
            num_points=DEFAULT_NUM_POINTS,
            smooth_contour_iter=DEFAULT_SMOOTH_CONTOUR_ITER,
        )
        print("wall_compensated:", meta.get("wall_compensated"))
        xy_seed_vis = meta.get("seed_centerline_xy")
        if xy_seed_vis is None:
            xy_seed_vis, _ = kernel_trajectory_from_contour_xy(
                sx, sy, num_points=DEFAULT_NUM_POINTS, bbox_pad=DEFAULT_BBOX_PAD
            )
        else:
            xy_seed_vis = np.asarray(xy_seed_vis, dtype=np.float64)
        save_wall_compensated_preview_png(
            sx,
            sy,
            wx,
            wy,
            xy,
            meta,
            out_path,
            xy_seed=xy_seed_vis,
            show=args.show,
            draw_compensated=draw_compensated,
            draw_slack_regions=draw_compensated,
        )
    else:
        _run_offline_smoke_test(
            output_path=out_path,
            show=args.show,
            draw_compensated=draw_compensated,
            also_save_seed_only_path=also_seed_only,
        )

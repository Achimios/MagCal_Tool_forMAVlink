"""
calibration.py — 磁力计椭球拟合校准
采集 (mx, my, mz) 原始数据 → MAD 滤波 → 最小二乘椭球拟合
→ 硬铁 offset [3] + 软铁变换矩阵 [3x3]

数学模型:
  原始:  (m - h)^T A (m - h) = 1   (椭球)
  校准:  m_cal = W @ (m_raw - h)    (→ 正球)

  h = hard iron offset (椭球中心)
  W = soft iron matrix (椭球→球 变换)
"""

import numpy as np
from numpy.typing import NDArray


# ────────── 离群点滤波 ──────────


def mad_filter(data: NDArray, threshold: float = 4.0) -> NDArray:
    """
    中位数绝对偏差 (MAD) 滤波 — 比 mean±3σ 鲁棒得多
    threshold: 倍数, 4.0 ≈ 保留 99.9% 正常点
    """
    median = np.median(data, axis=0)
    mad = np.median(np.abs(data - median), axis=0)
    # 防止 mad=0 (某轴数据完全一样)
    mad = np.where(mad > 0, mad, 1.0)
    mask = np.all(np.abs(data - median) < threshold * mad, axis=1)
    filtered = data[mask]
    removed = len(data) - len(filtered)
    if removed > 0:
        print(f"  [滤波] 去除 {removed} 个离群点 ({removed / len(data) * 100:.1f}%)")
    return filtered


# ────────── 椭球拟合 ──────────


def fit_ellipsoid(data: NDArray) -> tuple[NDArray, NDArray]:
    """
    最小二乘椭球拟合 (Li 2004 / Markovsky 方法)

    模型: ax² + by² + cz² + 2dxy + 2exz + 2fyz + 2gx + 2hy + 2iz = 1

    参数:
        data: Nx3 原始磁力计数据
    返回:
        (center[3], A_matrix[3x3])  — 椭球中心 + 椭球形状矩阵
    """
    x, y, z = data[:, 0], data[:, 1], data[:, 2]

    # 设计矩阵 D @ v = 1
    D = np.column_stack(
        [x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, 2 * x, 2 * y, 2 * z]
    )

    # 最小二乘解: v = (D^T D)^{-1} D^T 1
    ones = np.ones(len(x))
    v, residuals, rank, sv = np.linalg.lstsq(D, ones, rcond=None)

    # 重建对称矩阵 A 和向量 b
    #   m^T A m + b^T m = 1
    A = np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])
    b = np.array([v[6], v[7], v[8]])

    # 椭球中心: center = -A^{-1} b
    center = -np.linalg.solve(A, b)

    return center, A


# ────────── 校准参数提取 ──────────


def compute_calibration(data: NDArray) -> dict:
    """
    完整校准流程:
      1. MAD 滤波
      2. 椭球拟合
      3. 提取硬铁 offset + 软铁矩阵
      4. 计算校准后残差 (评估质量)

    返回 dict:
      hard_iron: [3]       — 偏移量 (hx, hy, hz)
      soft_iron: [3x3]     — 变换矩阵 W
      field_strength: float — 校准后磁场强度
      fit_error: float      — 拟合误差 (%)
      data_raw: Nx3         — 滤波后原始数据
      data_cal: Nx3         — 校准后数据
    """
    print(f"\n{'=' * 50}")
    print(f"  磁力计校准 — 椭球拟合")
    print(f"{'=' * 50}")
    print(f"  原始数据点: {len(data)}")

    # 1. 滤波
    filtered = mad_filter(data, threshold=4.0)
    if len(filtered) < 100:
        raise ValueError(
            f"有效数据太少 ({len(filtered)} 点), 需要至少 100 点, 建议 500+"
        )
    print(f"  有效数据点: {len(filtered)}")

    # 2. 椭球拟合
    center, A = fit_ellipsoid(filtered)
    print(f"\n  硬铁偏移 (Hard Iron Offset) — 椭球中心:")
    print(f"    X = {center[0]:+.2f} mGauss")
    print(f"    Y = {center[1]:+.2f} mGauss")
    print(f"    Z = {center[2]:+.2f} mGauss")

    # 3. 归一化椭球方程
    # 数学: 原始拟合 m^T A m + 2b^T m = 1, 中心 h = -A^{-1}b
    #   展开 (m-h)^T A (m-h) = 1 + h^T A h  对所有椭球面上的点成立
    #   令 c_val = 1 + h^T A h, 则 (m-h)^T (A/c_val) (m-h) = 1
    c_val = center @ A @ center + 1.0
    if abs(c_val) < 1e-10:
        raise ValueError("椭球拟合退化, 数据可能在一个平面上, 请各方向充分旋转")

    A_norm = A / c_val  # 归一化: (m-h)^T A_norm (m-h) = 1

    # 4. 特征分解 → 对称平方根 → 软铁矩阵
    eigvals, eigvecs = np.linalg.eigh(A_norm)

    # 正定性检查 — A_norm 必须正定才是有效椭球
    if np.any(eigvals < -1e-6 * np.max(np.abs(eigvals))):
        raise ValueError(
            "拟合结果不是有效椭球!\n"
            "  可能原因: 数据分布不均匀 / 噪声过大 / 不构成封闭椭球面\n"
            "  建议: 各方向充分旋转后重新采集 (目标 500+ 点)"
        )

    # 钳位微小负特征值 (数值噪声)
    eigvals = np.maximum(eigvals, 1e-10 * np.max(eigvals))

    # 对称平方根: S² = A_norm, S = V √Λ V^T  (对称正定)
    # 比 Cholesky 更适合: 结果是对称矩阵, 与 ArduPilot 软铁矩阵格式一致
    S = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T

    # 归一化: det(iron) = 1  → 完美球体时 iron = I (单位矩阵)
    # 对角线 ≈ 1.0, 符合 ArduPilot COMPASS_DIA 约定
    det_S = np.linalg.det(S)
    if det_S <= 1e-30:
        raise ValueError("软铁矩阵行列式过小, 数据异常")
    iron = S / (det_S ** (1.0 / 3.0))

    # 椭球半轴 (原始传感器单位, mGauss)
    semi_axes = np.sort(1.0 / np.sqrt(eigvals))[::-1]  # 降序

    print(f"\n  软铁校正矩阵 (Soft Iron, 对称, det≈1, 对角线≈1.0):")
    for i in range(3):
        print(f"    [{iron[i, 0]:+.6f}  {iron[i, 1]:+.6f}  {iron[i, 2]:+.6f}]")

    # 5. 校准后数据
    data_cal = (filtered - center) @ iron.T  # iron 对称 → iron.T ≡ iron

    # 6. 评估质量
    cal_norms = np.linalg.norm(data_cal, axis=1)
    field_strength = np.mean(cal_norms)
    fit_error = np.std(cal_norms) / field_strength * 100

    print(
        f"\n  椭球半轴: [{semi_axes[0]:.1f}, {semi_axes[1]:.1f}, {semi_axes[2]:.1f}] mGauss"
    )
    print(
        f"  校准后磁场强度: {field_strength:.1f} mGauss  ({field_strength / 10:.2f} µT)"
    )
    print(f"  (参考: 地球磁场 ≈ 250~650 mGauss / 25~65 µT)")
    print(f"  拟合误差 (1σ): {fit_error:.2f}%")

    if fit_error < 1.0:
        quality = "优秀 ★★★"
    elif fit_error < 3.0:
        quality = "良好 ★★☆"
    elif fit_error < 5.0:
        quality = "一般 ★☆☆"
    else:
        quality = "较差 — 建议重新采集"
    print(f"  校准质量: {quality}")

    # 7. ArduPilot 参数 — 可直接写入 MissionPlanner
    # ArduPilot correct_field(): mag += offset; mag = iron * mag
    # 因此 offset = -center  (加上偏移 = 去除硬铁偏置)
    ofs = -center
    print(f"\n{'─' * 50}")
    print(f"  ArduPilot / MissionPlanner 参数")
    print(f"  (直接写入 Full Parameter List)")
    print(f"{'─' * 50}")
    print(f"  COMPASS_OFS_X  = {ofs[0]:+.1f}")
    print(f"  COMPASS_OFS_Y  = {ofs[1]:+.1f}")
    print(f"  COMPASS_OFS_Z  = {ofs[2]:+.1f}")
    print(f"  COMPASS_DIA_X  = {iron[0, 0]:.6f}")
    print(f"  COMPASS_DIA_Y  = {iron[1, 1]:.6f}")
    print(f"  COMPASS_DIA_Z  = {iron[2, 2]:.6f}")
    print(f"  COMPASS_ODI_X  = {iron[0, 1]:.6f}")
    print(f"  COMPASS_ODI_Y  = {iron[0, 2]:.6f}")
    print(f"  COMPASS_ODI_Z  = {iron[1, 2]:.6f}")
    print(f"{'─' * 50}")

    return {
        "hard_iron": center,
        "soft_iron": iron,
        "field_strength": field_strength,
        "fit_error": fit_error,
        "data_raw": filtered,
        "data_cal": data_cal,
        "semi_axes": semi_axes,
        "ofs_ardupilot": ofs,
    }


# ────────── 3D 可视化 ──────────


def plot_calibration(result: dict, block: bool = True):
    """
    matplotlib 3D 散点图: 校准前 (椭球) vs 校准后 (正球)
    """
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except ImportError:
        print("[可视化] matplotlib 未安装, 跳过绘图")
        return

    # 中文字体: Windows 用微软雅黑, macOS 用 PingFang, Linux 用 Noto
    import platform
    _sys = platform.system()
    if _sys == "Windows":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
    elif _sys == "Darwin":
        plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial"]
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False  # 负号显示

    raw = result["data_raw"]
    cal = result["data_cal"]
    hi = result["hard_iron"]

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle("磁力计校准结果", fontsize=14)

    # ── 左图: 校准前 ──
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.scatter(
        raw[:, 0], raw[:, 1], raw[:, 2], c="red", s=2, alpha=0.5, label="原始数据"
    )
    ax1.scatter(*hi, c="black", s=100, marker="x", label="椭球中心")
    ax1.set_title("校准前 (椭球)")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")
    ax1.legend()
    _set_equal_axes(ax1, raw)

    # ── 右图: 校准后 ──
    ax2 = fig.add_subplot(122, projection="3d")
    ax2.scatter(
        cal[:, 0], cal[:, 1], cal[:, 2], c="blue", s=2, alpha=0.5, label="校准后"
    )

    # 画参考球面
    r = result["field_strength"]
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    xs = r * np.outer(np.cos(u), np.sin(v))
    ys = r * np.outer(np.sin(u), np.sin(v))
    zs = r * np.outer(np.ones_like(u), np.cos(v))
    ax2.plot_wireframe(xs, ys, zs, color="green", alpha=0.15, label="理想球面")

    ax2.set_title(f"校准后 (正球) — 误差 {result['fit_error']:.2f}%")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.legend()
    _set_equal_axes(ax2, cal)

    plt.tight_layout()
    plt.show(block=block)


def _set_equal_axes(ax, data: NDArray):
    """让 3D 坐标轴等比例"""
    center = data.mean(axis=0)
    max_range = (data.max(axis=0) - data.min(axis=0)).max() / 2.0
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)

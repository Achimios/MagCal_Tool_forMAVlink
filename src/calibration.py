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

import numpy as np  # NumPy: 数值计算核心库 (矩阵运算/线性代数/统计)
from numpy.typing import (
    NDArray,
)  # NDArray: NumPy 数组类型注解 (仅用于类型检查, 不影响运行)


# ────────── 离群点滤波 ──────────


def mad_filter(data: NDArray, threshold: float = 4.0) -> NDArray:
    """
    中位数绝对偏差 (MAD) 滤波 — 比 mean±3σ 鲁棒得多

    原理: MAD = median(|x_i - median(x)|)
    保留条件: |x_i - median| / MAD < threshold  (对每个轴都满足)

    为什么用 MAD 而不用 mean±3σ:
      - mean 和 σ 都受极端值影响 (偶偶有一个巨大离群值会拉偏 mean)
      - median 和 MAD 的 breakdown point = 50% (50% 数据都异常才会失效)

    参数:
        data:      Nx3 数组, 每行是 (mx, my, mz)
        threshold: 倍数阈值, 4.0 ≈ 保留 99.9% 正态分布数据
    返回:
        滤波后的数据 (Mx3, M <= N)
    """
    median = np.median(data, axis=0)  # 每列的中位数 [median_x, median_y, median_z]
    mad = np.median(np.abs(data - median), axis=0)  # 每列的 MAD
    mad = np.where(mad > 0, mad, 1.0)  # 防止除以零 (某轴数据完全相同时 MAD=0)
    # 每个点的每个轴都必须通过阈值检查 (np.all: 三个轴都满足)
    mask = np.all(np.abs(data - median) < threshold * mad, axis=1)
    filtered = data[mask]  # 布尔索引: 只保留 mask=True 的行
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
    x, y, z = data[:, 0], data[:, 1], data[:, 2]  # 拆分三个分量列

    # 设计矩阵 D: 每行 = [x², y², z², 2xy, 2xz, 2yz, 2x, 2y, 2z]
    # D @ v = 1  (所有点都在椭球上, 右边全是 1)
    D = np.column_stack(
        [x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, 2 * x, 2 * y, 2 * z]
    )

    # 最小二乘解: v = (D^T D)^{-1} D^T @ 1, 最小化 ||Dv - 1||²
    # rcond=None: 使用 numpy 默认的奇异值截断阈值
    ones = np.ones(len(x))
    v, residuals, rank, sv = np.linalg.lstsq(D, ones, rcond=None)

    # 从 9 个拟合参数重建矩阵
    # v = [a, b, c, d, e, f, g, h, i]
    # 对称矩阵 A: [[a,d,e],[d,b,f],[e,f,c]]
    # 线性向量 b: [g, h, i]  (消息: D 已包含系数 2)
    A = np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])
    b = np.array([v[6], v[7], v[8]])

    # 椭球中心: 求解 A @ center = -b  →  center = -A⁻¹b
    # np.linalg.solve 比直接求逆矩阵更稳定、更快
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
    # 原始拟合: m^T A m + 2b^T m = 1
    # 代入 center 展开: (m-h)^T A (m-h) = 1 + h^T A h
    # c_val 是椭球方程的归一化因子
    c_val = (
        center @ A @ center + 1.0
    )  # 注意: 是 +1.0 不是 -1.0 (见 2_数学原理.md 第四节)
    if abs(c_val) < 1e-10:
        raise ValueError("椭球拟合退化, 数据可能在一个平面上, 请各方向充分旋转")

    A_norm = A / c_val  # 归一化后: (m-h)^T A_norm (m-h) = 1  (标准椭球方程)

    # 4. 特征分解 → 对称平方根 → 软铁矩阵
    # eigh: 对称矩阵专用特征分解 (A_norm = V Λ V^T)
    # eigvals: 3 个特征值 (升序); eigvecs: 3×3 正交矩阵 (特征向量 = 椭球主轴方向)
    eigvals, eigvecs = np.linalg.eigh(A_norm)

    # 正定性检查 — A_norm 必须正定才是有效椭球
    # 允许微小负值 (数值噪声), 但不允许显著负值
    if np.any(eigvals < -1e-6 * np.max(np.abs(eigvals))):
        raise ValueError(
            "拟合结果不是有效椭球!\n"
            "  可能原因: 数据分布不均匀 / 噪声过大 / 不构成封闭椭球面\n"
            "  建议: 各方向充分旋转后重新采集 (目标 500+ 点)"
        )

    # 钳位微小负特征值 (数值噪声, 如 -1e-15 → 钳为 max_eigval*1e-10)
    eigvals = np.maximum(eigvals, 1e-10 * np.max(eigvals))

    # 对称平方根: S = V √Λ V^T  (S² = A_norm)
    # - 结果是对称矩阵, 与 ArduPilot 软铁参数格式一致 (3 DIA + 3 ODI)
    # - Cholesky 分解给出三角矩阵, 上半部全零, 不符合 ArduPilot 格式
    S = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T

    # 行列式归一化: det(iron) = 1
    # 意义: 完美球体时 iron = I (单位矩阵), 对角线 ≈ 1.0
    # 符合 ArduPilot COMPASS_DIA 的约定 (DIA 默认值 = 1.0)
    det_S = np.linalg.det(S)
    if det_S <= 1e-30:
        raise ValueError("软铁矩阵行列式过小, 数据异常")
    iron = S / (det_S ** (1.0 / 3.0))  # 立方根归一: (det^{1/3})^3 = det

    # 椭球半轴长度: a_i = 1/√λ_i  (特征值与半轴的平方成反比)
    semi_axes = np.sort(1.0 / np.sqrt(eigvals))[::-1]  # 降序排列

    print(f"\n  软铁校正矩阵 (Soft Iron, 对称, det≈1, 对角线≈1.0):")
    for i in range(3):
        print(f"    [{iron[i, 0]:+.6f}  {iron[i, 1]:+.6f}  {iron[i, 2]:+.6f}]")

    # 5. 应用校准: m_cal = iron @ (m_raw - center)
    # iron 对称 → iron.T ≡ iron, 但显式写 iron.T 符合线性代数惯例
    data_cal = (filtered - center) @ iron.T

    # 6. 评估校准质量: 校准后所有点的模长应趋于一致 (理想球面)
    cal_norms = np.linalg.norm(data_cal, axis=1)  # 每个点的模长 |√(x²+y²+z²)|
    field_strength = np.mean(cal_norms)  # 平均磁场强度 (球半径)
    fit_error = np.std(cal_norms) / field_strength * 100  # 相对标准差 (%)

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

    # 7. ArduPilot 参数 — 可直接写入 MissionPlanner Full Parameter List
    # ArduPilot correct_field() 逻辑:
    #   Step 1: mag += offset       (硬铁: 先加偏移)
    #   Step 2: mag = iron * mag    (软铁: 再乘矩阵)
    # 因此: offset = -center (加上偏移 = 去除硬铁式)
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

    参数:
        result: compute_calibration() 返回的字典
        block:  True = 阻塞到窗口关闭; False = 非阻塞 (调试用)
    """
    try:
        import matplotlib.pyplot as plt  # matplotlib: 绘图库
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # 注册 3D 投影 (import 即生效)
    except ImportError:
        print("[可视化] matplotlib 未安装, 跳过绘图")
        return

    # 中文字体配置: 根据操作系统选择合适的中文字体
    import platform

    _sys = platform.system()
    if _sys == "Windows":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
    elif _sys == "Darwin":  # macOS
        plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial"]
    else:  # Linux
        plt.rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
            "Arial",
        ]
    plt.rcParams["axes.unicode_minus"] = False  # 修复负号显示为方块的问题

    raw = result["data_raw"]
    cal = result["data_cal"]
    hi = result["hard_iron"]

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle("磁力计校准结果", fontsize=14)

    # ── 左图: 校准前原始数据 (椭球形分布) ──
    ax1 = fig.add_subplot(121, projection="3d")  # 121: 1行2列, 第1个子图
    ax1.scatter(
        raw[:, 0],
        raw[:, 1],
        raw[:, 2],
        c="red",
        s=2,
        alpha=0.5,  # 红色小点, 半透明
        label="原始数据",
    )
    ax1.scatter(*hi, c="black", s=100, marker="x", label="椭球中心")  # 椭球中心黑色×
    ax1.set_title("校准前 (椭球)")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")  # type: ignore[attr-defined]
    ax1.legend()
    _set_equal_axes(ax1, raw)  # 让三轴等比例
    ax1.set_box_aspect([1, 1, 1])  # 3D 盒子物理尺寸相等, 修正 Z 轴偏矮

    # ── 右图: 校准后数据 (应近似正球分布) ──
    ax2 = fig.add_subplot(122, projection="3d")  # 122: 1行2列, 第2个子图
    ax2.scatter(
        cal[:, 0], cal[:, 1], cal[:, 2], c="blue", s=2, alpha=0.5, label="校准后"
    )

    # 画参考球面 (wireframe): 理想情况下数据应贴合这个球
    r = result["field_strength"]  # 球半径 = 平均磁场强度
    u = np.linspace(0, 2 * np.pi, 30)  # 经度角 (0~2π)
    v = np.linspace(0, np.pi, 20)  # 纬度角 (0~π)
    # 参数方程: x=r*cos(u)*sin(v), y=r*sin(u)*sin(v), z=r*cos(v)
    xs = r * np.outer(np.cos(u), np.sin(v))  # outer: 外积, 生成 30×20 网格
    ys = r * np.outer(np.sin(u), np.sin(v))
    zs = r * np.outer(np.ones_like(u), np.cos(v))
    ax2.plot_wireframe(xs, ys, zs, color="green", alpha=0.15, label="理想球面")

    ax2.set_title(f"校准后 (正球) — 误差 {result['fit_error']:.2f}%")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.legend()
    _set_equal_axes(ax2, cal)
    ax2.set_box_aspect([1, 1, 1])  # 3D 盒子物理尺寸相等, 修正 Z 轴偏矮

    plt.tight_layout()
    plt.show(block=block)


def _set_equal_axes(ax, data: NDArray):
    """
    让 3D 坐标轴等比例显示, 避免椭球被拉伸或压缩
    方法: 计算数据范围, 用最大范围给三轴设置相同的显示范围
    """
    center = data.mean(axis=0)  # 数据中心
    max_range = (data.max(axis=0) - data.min(axis=0)).max() / 2.0  # 最大半范围
    # 以数据中心为基准, 三轴设置相同的显示窗口
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)  # type: ignore[attr-defined]

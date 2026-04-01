"""
main.py — MagCal Tool 入口
MAVLink 磁力计数据 → 采集 → 椭球拟合校准 → 输出参数 + 3D 可视化

═══════════════ 运行方式 ═══════════════

  ● F5 一键运行 (VS Code):
      左下角选 launch 配置 → 按 F5
      配置在 .vscode/launch.json, 默认 "MagCal — GUI"

  ● 终端 (推荐):
      python -m src.main                           # 启动 GUI (默认, 无参数)
      python -m src.main --from-csv test_mag.csv   # CLI 离线校准

  ● CLI 实时模式 (命令行, 无 GUI):
      python -m src.main -t tcp --host 10.0.0.1 --port 5761
      python -m src.main -t serial --serial-port COM3 --baud 115200
      python -m src.main -t udp --host 10.0.0.1 --port 5761 --local-port 14550
      python -m src.main -t ble --ble-name ESP32

═══════════════ 实现原理 ═══════════════

  1. 数据链路:
     飞控 → (Serial/TCP/UDP/BLE/SPP) → 本工具
     Transport 层统一 connect/read/write/close 接口

  2. MAVLink 解析:
     pymavlink 增量解析 raw bytes → RAW_IMU / SCALED_IMU 消息
     提取 xmag/ymag/zmag 三轴磁力计读数 (单位: mGauss)

  3. 数据过滤:
     - 数据包频率限制 (时间戳间隔过滤, 防止串口缓冲区爆发)
     - 零值/小模长丢弃 (飞控未初始化)
     - 角度过滤: 新向量与最近 10 个已接受向量中任一夹角 < 阈值 → 丢弃
       (last_vec 不更新, 小角度震荡不会累积通过)

  4. 椭球拟合 (calibration.py):
     - MAD 离群点滤波 (中位数绝对偏差, 比 3σ 鲁棒)
     - 最小二乘椭球拟合:
         模型: ax²+by²+cz²+2dxy+2exz+2fyz+2gx+2hy+2iz = 1
         解: v = (D^T D)^{-1} D^T 1
     - 椭球中心 = -A^{-1}b  → 硬铁偏移 (Hard Iron Offset)
     - 归一化: (m-h)^T (A/c_val) (m-h) = 1, c_val = 1 + h^T A h
     - 对称平方根: S = V√Λ V^T  → 软铁矩阵 (Soft Iron)
       归一化 det(iron)=1, 完美球体时 iron = I (单位矩阵)

  5. ArduPilot 参数:
     correct_field(): mag += offset; mag = iron * mag
     因此 COMPASS_OFS = -center, DIA = 对角线, ODI = 非对角线
"""

import argparse  # 命令行参数解析
import sys  # sys.argv 命令行参数, sys.exit 退出
import time  # time.monotonic 单调时钟, time.strftime 时间戳
import signal  # Ctrl+C (SIGINT) 信号捕获
import os  # os.path.exists 文件存在检查
import numpy as np  # 数值计算 (数组操作)

# 本项目模块
from src.transport import (
    Transport,
    TCPTransport,
    UDPTransport,
    SerialTransport,
    BLETransport,
)
from src.mag_extract import MagExtractor  # MAVLink 解析 → 磁力计 xyz
from src.calibration import (
    compute_calibration,
    plot_calibration,
)  # 校准算法 + 3D 可视化


# ────────── 全局控制 ──────────
collecting = True  # Ctrl+C 第一次设为 False → 结束采集开始校准


def signal_handler(sig, frame):
    """Ctrl+C 信号处理: 第一次 → 停止采集; 第二次 → 强制退出"""
    global collecting
    if collecting:
        print("\n\n  >>> Ctrl+C: 停止采集, 开始校准计算 <<<")
        collecting = False
    else:
        print("\n  >>> 再次 Ctrl+C: 强制退出 <<<")
        sys.exit(1)


signal.signal(signal.SIGINT, signal_handler)  # 注册 Ctrl+C 处理函数


# ────────── 构建 Transport ──────────
def build_transport(args) -> Transport:
    """根据命令行参数创建对应的 Transport 实例"""
    t = args.transport.lower()  # 统一小写比较
    if t == "tcp":
        return TCPTransport(args.host, args.port, timeout=2.0)
    elif t == "udp":
        return UDPTransport(
            remote_host=args.host,
            remote_port=args.port,
            local_port=args.local_port,
            timeout=0.5,
        )
    elif t in ("serial", "spp"):
        if not args.serial_port:
            print("[错误] --serial-port 必须指定 (如 COM3)")
            sys.exit(1)
        return SerialTransport(args.serial_port, args.baud, timeout=0.1)
    elif t == "ble":
        # getattr 安全取属性: 参数可能未提供时返回 None
        return BLETransport(
            address=getattr(args, "ble_address", None) or "",
            device_name=getattr(args, "ble_name", None) or "",
            timeout=10.0,  # BLE 扫描超时 10 秒
        )
    else:
        print(f"[错误] 未知 transport: {t}")
        sys.exit(1)


# ────────── 保存/加载 CSV ──────────
def save_csv(data: np.ndarray, path: str):
    """保存 Nx3 数据到 CSV (表头 mx,my,mz)"""
    # comments="" 避免 numpy 默认在 header 前加 # 号
    np.savetxt(path, data, delimiter=",", header="mx,my,mz", comments="", fmt="%.2f")
    print(f"  [保存] {len(data)} 点 → {path}")


def load_csv(path: str) -> np.ndarray:
    """从 CSV 加载 Nx3 磁力计数据 (跳过第一行表头)"""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    print(f"  [加载] {len(data)} 点 ← {path}")
    return data


# ────────── 实时采集 ──────────
def collect_data(transport: Transport, extractor: MagExtractor, args) -> np.ndarray:
    """实时采集磁力计数据, Ctrl+C 结束"""

    # 向飞控请求指定频率的 MAVLink 数据流
    if not args.no_request:
        interval_us = int(1e6 / args.rate)  # Hz → 微秒间隔
        # 根据 compass_id 选择消息 ID: 0→RAW_IMU, 1→SCALED_IMU2, 2→SCALED_IMU3
        msg_id = {0: 27, 1: 116, 2: 129}.get(args.compass_id, 27)
        extractor.request_message_interval(
            transport, msg_id=msg_id, interval_us=interval_us
        )
        time.sleep(0.1)  # 等飞控响应
        extractor.request_data_stream(transport)
        time.sleep(0.1)

    print(f"\n{'=' * 50}")
    print("  开始采集磁力计数据")
    print("  请缓慢转动飞控, 覆盖各个方向")
    print("  目标: 500+ 点, 覆盖球面")
    print("  按 Ctrl+C 结束采集并开始校准")
    print(f"{'=' * 50}\n")

    mag_points: list[list[float]] = []
    last_print = time.monotonic()
    print_interval = 1.0

    global collecting
    collecting = True

    while collecting:
        raw = transport.read(4096)
        if not raw:
            continue

        for mx, my, mz in extractor.parse_mag(raw):
            # 跳过全零 (飞控未初始化)
            if mx == 0 and my == 0 and mz == 0:
                continue
            mag_points.append([mx, my, mz])

        # 定期打印进度
        now = time.monotonic()
        if now - last_print >= print_interval and mag_points:
            n = len(mag_points)
            last = mag_points[-1]
            bar = "█" * min(n // 20, 30)
            print(
                f"\r  点数: {n:5d}  最新: ({last[0]:+7.1f}, {last[1]:+7.1f}, {last[2]:+7.1f})  {bar}",
                end="",
                flush=True,
            )
            last_print = now

    print(f"\n\n  采集完成: {len(mag_points)} 点\n")
    return np.array(mag_points) if mag_points else np.array([]).reshape(0, 3)


# ────────── 主函数 ──────────
def main():
    # 无参数 → 启动 GUI (默认行为)
    if len(sys.argv) <= 1:
        from src.gui import launch_gui  # 延迟导入避免 CLI 模式加载 tkinter

        launch_gui()
        return

    # 有参数 → CLI 模式
    parser = argparse.ArgumentParser(
        description="MAVLink 磁力计校准工具 (椭球拟合)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # TCP 连接 ESP 透传
  python -m src.main -t tcp --host 10.0.0.1 --port 5761

  # UDP
  python -m src.main -t udp --host 10.0.0.1 --port 5761 --local-port 14550

  # 串口 / SPP 蓝牙
  python -m src.main -t serial --serial-port COM3 --baud 115200

  # BLE (Bluetooth Low Energy)
  python -m src.main -t ble --ble-name ESP32
  python -m src.main -t ble --ble-address AA:BB:CC:DD:EE:FF

  # 从之前保存的 CSV 文件校准 (不需要连飞控)
  python -m src.main --from-csv mag_data.csv

  # 保存数据同时校准
  python -m src.main -t tcp --host 10.0.0.1 --port 8880 --save-csv mag_data.csv
        """,
    )

    # 连接参数
    parser.add_argument(
        "-t",
        "--transport",
        default="tcp",
        choices=["tcp", "udp", "serial", "spp", "ble"],
        help="连接方式 (default: tcp)",
    )
    parser.add_argument("--host", default="10.0.0.1", help="ESP IP (default: 10.0.0.1)")
    parser.add_argument(
        "--port",
        type=int,
        default=5761,
        help="ESP 端口 (default: 5761, MAVLink 常用 5760/5761)",
    )
    parser.add_argument(
        "--local-port", type=int, default=0, help="UDP 本地端口 (default: 自动)"
    )
    parser.add_argument("--serial-port", help="串口 / SPP 蓝牙 (如 COM3)")
    parser.add_argument(
        "--baud", type=int, default=115200, help="波特率 (default: 115200)"
    )

    # BLE 参数
    parser.add_argument("--ble-address", help="BLE 设备地址 (如 AA:BB:CC:DD:EE:FF)")
    parser.add_argument("--ble-name", help="BLE 设备名称 (模糊匹配, 如 ESP32)")

    # MAVLink 参数
    parser.add_argument(
        "--compass-id",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="磁力计: 0=主, 1=第二, 2=第三 (default: 0)",
    )
    parser.add_argument(
        "--rate", type=int, default=50, help="请求频率 Hz (default: 50)"
    )
    parser.add_argument("--no-request", action="store_true", help="不主动请求数据流")

    # 文件 I/O
    parser.add_argument("--from-csv", help="从 CSV 文件加载数据 (跳过实时采集)")
    parser.add_argument("--save-csv", default="", help="保存采集数据到 CSV")

    # 可视化
    parser.add_argument("--no-plot", action="store_true", help="不显示 3D 图")

    args = parser.parse_args()

    # Banner
    print()
    print("╔══════════════════════════════════════════════╗")
    print("║     MagCal Tool — 磁力计椭球拟合校准        ║")
    print("║     MAVLink → 采集 → 校准 → 参数输出        ║")
    print("╚══════════════════════════════════════════════╝")

    # ═══════ 数据来源 ═══════
    if args.from_csv:
        # 从文件加载
        if not os.path.exists(args.from_csv):
            print(f"[错误] 文件不存在: {args.from_csv}")
            sys.exit(1)
        data = load_csv(args.from_csv)
    else:
        # 实时采集
        transport = build_transport(args)
        print(f"\n  正在连接 {transport.name} ...")
        if not transport.connect():
            sys.exit(1)
        print(f"  已连接 {transport.name}")

        extractor = MagExtractor(use_acc_gyro=False, compass_id=args.compass_id)

        try:
            data = collect_data(transport, extractor, args)
        finally:
            transport.close()
            print("  连接已关闭")

    # ═══════ 数据检查 ═══════
    if len(data) < 50:
        print(f"\n[错误] 数据点太少 ({len(data)}), 至少需要 50 点, 建议 500+")
        sys.exit(1)

    # 保存 CSV
    if args.save_csv:
        save_csv(data, args.save_csv)
    elif not args.from_csv:
        # 自动保存一份带时间戳的
        ts = time.strftime("%Y%m%d_%H%M%S")
        auto_path = f"mag_data_{ts}.csv"
        save_csv(data, auto_path)

    # ═══════ 校准 ═══════
    try:
        result = compute_calibration(data)
    except ValueError as e:
        print(f"\n[校准失败] {e}")
        sys.exit(1)

    # ═══════ 可视化 ═══════
    if not args.no_plot:
        print("\n  正在生成 3D 可视化...")
        plot_calibration(result)

    print("\n  完成! 请将上述参数写入 MissionPlanner / QGC")
    print()


if __name__ == "__main__":
    main()

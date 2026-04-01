"""
gui.py — MagCal Tool 图形界面
tkinter + matplotlib 嵌入式 3D 实时散点 + 椭球拟合校准

功能:
  - TCP / UDP / Serial / SPP / BLE 连接选择
  - Serial / BLE 设备扫描 + 下拉选择
  - 实时 3D 磁力计散点图
  - 角度过滤 (last 10 vecs) + 数据包频率限制
  - 自动/手动椭球拟合校准
  - 硬铁偏移 + 3×3 软铁矩阵 实时显示
  - 一键复制 ArduPilot 参数
  - CSV 加载 / 保存
"""

import os
import io
import contextlib
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import queue
import time
import collections
import platform

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import serial.tools.list_ports

from src.transport import (
    Transport, TCPTransport, UDPTransport, SerialTransport, BLETransport,
)
from src.mag_extract import MagExtractor
from src.calibration import compute_calibration, plot_calibration

# ─── CJK 字体 ───
_os = platform.system()
if _os == "Windows":
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
elif _os == "Darwin":
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial"]
else:
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "Arial"]
matplotlib.rcParams["axes.unicode_minus"] = False


# ═══════════════════════════════════════════════════════════════
class MagCalGUI:
    """MagCal Tool 主界面"""

    CAL_TRIGGER = 200  # 每新增 N 个有效点自动重算

    # ─────────── init ───────────
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("MagCal Tool — 磁力计椭球拟合校准")
        self.root.geometry("1280x820")
        self.root.minsize(960, 620)

        # ─ State ─
        self.mag_points: list[list[float]] = []
        self.last_vecs: collections.deque = collections.deque(maxlen=10)
        self.cal_result: dict | None = None
        self.collecting = False
        self.transport: Transport | None = None
        self.extractor: MagExtractor | None = None
        self._collect_thread: threading.Thread | None = None
        self._data_queue: queue.Queue = queue.Queue()
        self._new_since_cal = 0
        self._filtered_count = 0
        self._total_received = 0
        self._last_rate_time = 0.0
        self._last_plot_time = 0.0
        self._plot_dirty = False
        self._params_text = ""
        self._csv_loaded = False  # 当前数据是否来自 CSV

        # ─ Tkinter Variables ─
        self.transport_var = tk.StringVar(value="TCP")
        self.host_var = tk.StringVar(value="10.0.0.1")
        self.port_var = tk.StringVar(value="8880")
        self.listen_port_var = tk.StringVar(value="14550")
        self.serial_device_var = tk.StringVar(value="")
        self.baud_var = tk.StringVar(value="115200")
        self.ble_device_var = tk.StringVar(value="")
        self.compass_var = tk.StringVar(value="0 (主)")
        self.max_points_var = tk.IntVar(value=2000)
        self.refresh_var = tk.DoubleVar(value=2.0)
        self.min_angle_var = tk.DoubleVar(value=3.0)
        self.mav_rate_var = tk.IntVar(value=10)

        # ─ Scan state ─
        self._serial_ports: list[str] = []
        self._ble_devices: list[tuple[str, str]] = []  # (address, name)
        self._ble_scanning = False

        # ─ Build ─
        self._build_ui()
        self._on_transport_changed()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()

    # helpers for safe spinbox reads
    def _safe_int(self, var: tk.IntVar, default: int) -> int:
        try:
            return max(var.get(), 1)
        except (tk.TclError, ValueError):
            return default

    def _safe_float(self, var: tk.DoubleVar, default: float) -> float:
        try:
            return max(var.get(), 0.01)
        except (tk.TclError, ValueError):
            return default

    # ═══════════ UI Construction ═══════════

    def _build_ui(self):
        left = ttk.Frame(self.root, width=300)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 4), pady=8)
        left.pack_propagate(False)

        right = ttk.Frame(self.root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(4, 8), pady=8)

        self._build_left(left)
        self._build_right(right)

    def _build_left(self, parent):
        # ── 连接设置 ──
        conn = ttk.LabelFrame(parent, text="连接设置", padding=6)
        conn.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(conn, text="传输方式:").grid(row=0, column=0, sticky=tk.W)
        cb = ttk.Combobox(
            conn, textvariable=self.transport_var,
            values=["TCP", "UDP", "Serial", "SPP", "BLE"],
            state="readonly", width=12,
        )
        cb.grid(row=0, column=1, columnspan=2, sticky=tk.EW, padx=2)
        cb.bind("<<ComboboxSelected>>", self._on_transport_changed)

        self._conn_fields = ttk.Frame(conn)
        self._conn_fields.grid(row=1, column=0, columnspan=3, sticky=tk.EW)

        ttk.Label(conn, text="磁力计:").grid(row=2, column=0, sticky=tk.W)
        ttk.Combobox(
            conn, textvariable=self.compass_var,
            values=["0 (主)", "1 (第二)", "2 (第三)"],
            state="readonly", width=12,
        ).grid(row=2, column=1, columnspan=2, sticky=tk.EW, padx=2)

        bf = ttk.Frame(conn)
        bf.grid(row=3, column=0, columnspan=3, pady=5)
        self.connect_btn = ttk.Button(bf, text="🔗 连接", command=self._connect)
        self.connect_btn.pack(side=tk.LEFT, padx=2)
        self.disconnect_btn = ttk.Button(
            bf, text="⛔ 断开", command=self._disconnect, state=tk.DISABLED,
        )
        self.disconnect_btn.pack(side=tk.LEFT, padx=2)
        conn.columnconfigure(1, weight=1)

        # ── 采集参数 ──
        params = ttk.LabelFrame(parent, text="采集参数", padding=6)
        params.pack(fill=tk.X, pady=(0, 5))
        _spinbox_defs = [
            ("最大点数:",            self.max_points_var, 500, 9999, 100),
            ("向量点刷新率 (Hz):",   self.refresh_var,    0.5, 10.0, 0.5),
            ("向量最小间隔角 (°):",  self.min_angle_var,  1.0, 15.0, 0.5),
            ("数据包最大频率 (Hz):", self.mav_rate_var,   5,   60,   5),
        ]
        for i, (label, var, lo, hi, step) in enumerate(_spinbox_defs):
            ttk.Label(params, text=label).grid(row=i, column=0, sticky=tk.W)
            ttk.Spinbox(
                params, from_=lo, to=hi, increment=step,
                textvariable=var, width=8,
            ).grid(row=i, column=1, sticky=tk.E, padx=2)
        params.columnconfigure(1, weight=1)

        # ── 文件操作 ──
        files = ttk.LabelFrame(parent, text="文件操作", padding=6)
        files.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(files, text="📂 选择 CSV 文件", command=self._load_csv).pack(fill=tk.X, pady=1)
        ttk.Button(files, text="💾 保存数据 CSV",  command=self._save_csv).pack(fill=tk.X, pady=1)
        ttk.Button(files, text="🗑 清除数据",       command=self._clear_data).pack(fill=tk.X, pady=1)

        # ── 状态 ──
        st = ttk.LabelFrame(parent, text="状态", padding=6)
        st.pack(fill=tk.X)
        self.status_points   = ttk.Label(st, text="点数: 0 / 2000")
        self.status_points.pack(anchor=tk.W)
        self.status_filtered = ttk.Label(st, text="已过滤: 0")
        self.status_filtered.pack(anchor=tk.W)
        self.status_recv     = ttk.Label(st, text="已接收: 0")
        self.status_recv.pack(anchor=tk.W)
        self.status_conn     = ttk.Label(st, text="连接: 未连接")
        self.status_conn.pack(anchor=tk.W)

    def _build_right(self, parent):
        # ── 3D Plot ──
        plot_frame = ttk.Frame(parent)
        plot_frame.pack(fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(8, 5), dpi=100)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.set_title("实时磁力计数据")
        self.ax.set_xlabel("X (mGauss)")
        self.ax.set_ylabel("Y (mGauss)")
        self.ax.set_zlabel("Z (mGauss)")

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar_frame = ttk.Frame(plot_frame)
        toolbar_frame.pack(fill=tk.X)
        NavigationToolbar2Tk(self.canvas, toolbar_frame)

        # ── 校准结果 ──
        rlf = ttk.LabelFrame(parent, text="校准结果", padding=6)
        rlf.pack(fill=tk.X, pady=(5, 0))

        self.result_text = tk.Text(
            rlf, height=12, font=("Consolas", 10),
            state=tk.DISABLED, wrap=tk.NONE, bg="#f5f5f5",
        )
        self.result_text.pack(fill=tk.X)

        bf = ttk.Frame(rlf)
        bf.pack(fill=tk.X, pady=3)
        ttk.Button(bf, text="📋 复制参数",     command=self._copy_params).pack(side=tk.LEFT, padx=2)
        ttk.Button(bf, text="🔄 立即计算",     command=self._recalculate).pack(side=tk.LEFT, padx=2)
        ttk.Button(bf, text="📊 校准前后对比", command=self._show_dual_plot).pack(side=tk.LEFT, padx=2)

        ttk.Label(
            rlf,
            text="💡 复制后: MissionPlanner → Config → Full Parameter List "
                 "→ 搜索参数名逐个修改 → Write Params",
            foreground="gray", wraplength=600,
        ).pack(anchor=tk.W)

    # ═══════════ Dynamic Transport Fields ═══════════

    def _on_transport_changed(self, *_args):
        for w in self._conn_fields.winfo_children():
            w.destroy()
        t = self.transport_var.get()
        f = self._conn_fields

        if t == "TCP":
            ttk.Label(f, text="Host:").grid(row=0, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.host_var, width=16).grid(
                row=0, column=1, columnspan=2, sticky=tk.EW, padx=2)
            ttk.Label(f, text="Port:").grid(row=1, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.port_var, width=16).grid(
                row=1, column=1, columnspan=2, sticky=tk.EW, padx=2)

        elif t == "UDP":
            ttk.Label(f, text="远程 Host:").grid(row=0, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.host_var, width=16).grid(
                row=0, column=1, columnspan=2, sticky=tk.EW, padx=2)
            ttk.Label(f, text="远程端口:").grid(row=1, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.port_var, width=16).grid(
                row=1, column=1, columnspan=2, sticky=tk.EW, padx=2)
            ttk.Label(f, text="本地端口:").grid(row=2, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.listen_port_var, width=16).grid(
                row=2, column=1, columnspan=2, sticky=tk.EW, padx=2)

        elif t in ("Serial", "SPP"):
            ttk.Label(f, text="设备:").grid(row=0, column=0, sticky=tk.W)
            self._serial_combo = ttk.Combobox(
                f, textvariable=self.serial_device_var, width=13,
            )
            self._serial_combo.grid(row=0, column=1, sticky=tk.EW, padx=2)
            ttk.Button(
                f, text="🔄", width=3, command=self._scan_serial_ports,
            ).grid(row=0, column=2, padx=2)
            ttk.Label(f, text="波特率:").grid(row=1, column=0, sticky=tk.W)
            ttk.Combobox(
                f, textvariable=self.baud_var,
                values=["9600", "38400", "57600", "115200", "460800", "921600"],
                width=13,
            ).grid(row=1, column=1, columnspan=2, sticky=tk.EW, padx=2)
            # 自动扫描一次
            self._scan_serial_ports()

        elif t == "BLE":
            ttk.Label(f, text="设备:").grid(row=0, column=0, sticky=tk.W)
            self._ble_combo = ttk.Combobox(
                f, textvariable=self.ble_device_var, width=13,
            )
            self._ble_combo.grid(row=0, column=1, sticky=tk.EW, padx=2)
            self._ble_scan_btn = ttk.Button(
                f, text="🔄", width=3, command=self._scan_ble_devices,
            )
            self._ble_scan_btn.grid(row=0, column=2, padx=2)

        f.columnconfigure(1, weight=1)

    # ═══════════ Device Scanning ═══════════

    def _scan_serial_ports(self):
        """扫描系统 COM 端口, 更新下拉列表"""
        ports = sorted(p.device for p in serial.tools.list_ports.comports())
        self._serial_ports = ports
        if hasattr(self, "_serial_combo"):
            self._serial_combo["values"] = ports
            if ports and not self.serial_device_var.get():
                self.serial_device_var.set(ports[0])

    def _scan_ble_devices(self):
        """后台扫描 BLE 设备, 更新下拉列表"""
        if self._ble_scanning:
            return
        self._ble_scanning = True
        if hasattr(self, "_ble_scan_btn"):
            self._ble_scan_btn.config(state=tk.DISABLED)
        self.status_conn.config(text="BLE: 正在扫描...")

        def _worker():
            devices: list[tuple[str, str]] = []
            try:
                import asyncio
                from bleak import BleakScanner  # type: ignore

                async def _scan():
                    found = await BleakScanner.discover(timeout=4.0)
                    return [(d.address, d.name or "(unnamed)") for d in found]

                loop = asyncio.new_event_loop()
                try:
                    devices = loop.run_until_complete(_scan())
                finally:
                    loop.close()
            except ImportError:
                self.root.after(0, lambda: messagebox.showwarning(
                    "BLE", "bleak 未安装, 请运行: pip install bleak"))
            except Exception as e:
                self.root.after(0, lambda: self.status_conn.config(
                    text=f"BLE 扫描失败: {e}"))

            self.root.after(0, lambda: self._on_ble_scan_done(devices))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_ble_scan_done(self, devices: list[tuple[str, str]]):
        """BLE 扫描完成回调 (主线程)"""
        self._ble_scanning = False
        self._ble_devices = devices
        if hasattr(self, "_ble_scan_btn"):
            self._ble_scan_btn.config(state=tk.NORMAL)
        display = [f"{name} ({addr})" for addr, name in devices]
        if hasattr(self, "_ble_combo"):
            self._ble_combo["values"] = display
            if display and not self.ble_device_var.get():
                self.ble_device_var.set(display[0])
        self.status_conn.config(text=f"BLE: 发现 {len(devices)} 个设备")

    # ═══════════ Connect / Disconnect ═══════════

    def _build_transport(self) -> Transport:
        t = self.transport_var.get()
        if t == "TCP":
            return TCPTransport(self.host_var.get(), int(self.port_var.get()))
        elif t == "UDP":
            return UDPTransport(
                self.host_var.get(), int(self.port_var.get()),
                local_port=int(self.listen_port_var.get() or 0),
            )
        elif t in ("Serial", "SPP"):
            port = self.serial_device_var.get()
            if not port:
                raise ValueError("请先选择串口设备 (点击 🔄 扫描)")
            return SerialTransport(port, int(self.baud_var.get()))
        elif t == "BLE":
            sel = self.ble_device_var.get()
            addr = ""
            name = sel
            if "(" in sel and sel.endswith(")"):
                idx = sel.rfind("(")
                addr = sel[idx + 1:-1]
                name = sel[:idx].strip()
            return BLETransport(address=addr, device_name=name)
        raise ValueError(f"未知传输方式: {t}")

    def _connect(self):
        # 连接时清除 CSV 加载的数据, 开始实时采集
        if self._csv_loaded:
            self._clear_data()

        try:
            transport = self._build_transport()
        except Exception as e:
            self.status_conn.config(text=f"参数错误: {e}")
            return
        self.connect_btn.config(state=tk.DISABLED)
        self.status_conn.config(text="连接: 正在连接...")

        def _worker():
            ok = transport.connect()
            self.root.after(0, lambda: self._on_connected(transport, ok))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_connected(self, transport: Transport, ok: bool):
        if not ok:
            self.connect_btn.config(state=tk.NORMAL)
            self.status_conn.config(text="连接: 失败!")
            return
        self.transport = transport
        self._csv_loaded = False
        compass_id = int(self.compass_var.get()[0])
        self.extractor = MagExtractor(compass_id=compass_id)

        # 请求 MAVLink 数据流
        try:
            rate = self._safe_int(self.mav_rate_var, 10)
            interval_us = int(1e6 / rate)
            msg_id = {0: 27, 1: 116, 2: 129}.get(compass_id, 27)
            self.extractor.request_message_interval(
                transport, msg_id=msg_id, interval_us=interval_us,
            )
            time.sleep(0.05)
            self.extractor.request_data_stream(transport)
        except Exception:
            pass

        self.collecting = True
        self._last_rate_time = 0.0
        self._collect_thread = threading.Thread(
            target=self._collection_worker, daemon=True,
        )
        self._collect_thread.start()

        self.connect_btn.config(state=tk.DISABLED)
        self.disconnect_btn.config(state=tk.NORMAL)
        self.status_conn.config(text=f"连接: {transport.name}")

    def _disconnect(self):
        self.collecting = False
        if self._collect_thread:
            self._collect_thread.join(timeout=2.0)
            self._collect_thread = None
        if self.transport:
            try:
                self.transport.close()
            except Exception:
                pass
            self.transport = None
        self.connect_btn.config(state=tk.NORMAL)
        self.disconnect_btn.config(state=tk.DISABLED)
        self.status_conn.config(text="连接: 已断开")
        # 断开后做一次最终校准
        if len(self.mag_points) >= 200:
            self._recalculate()

    # ═══════════ Data Collection Thread ═══════════

    def _collection_worker(self):
        """后台线程: transport → MAVLink parse → queue"""
        while self.collecting and self.transport:
            try:
                raw = self.transport.read(4096)
            except Exception:
                break
            if not raw:
                time.sleep(0.005)
                continue
            if not self.extractor:
                continue
            for mx, my, mz in self.extractor.parse_mag(raw):
                if not self.collecting:
                    break
                self._data_queue.put((time.monotonic(), mx, my, mz))

    # ═══════════ Main Tick (50ms) ═══════════

    def _tick(self):
        try:
            self._process_queue()
            self._enforce_max_points()
            self._update_status()
            self._maybe_update_plot()
            self._maybe_auto_cal()
        except Exception:
            pass
        self.root.after(50, self._tick)

    def _process_queue(self):
        rate_interval = 1.0 / self._safe_int(self.mav_rate_var, 10)
        min_angle = self._safe_float(self.min_angle_var, 3.0)

        # 批量取出 (最多 500 条/tick, 避免主线程卡顿)
        batch: list[tuple] = []
        for _ in range(500):
            try:
                batch.append(self._data_queue.get_nowait())
            except queue.Empty:
                break

        for t_stamp, mx, my, mz in batch:
            self._total_received += 1

            # ── 频率过滤 ──
            if t_stamp - self._last_rate_time < rate_interval:
                self._filtered_count += 1
                continue

            # ── 零值/噪声过滤 ──
            vec = np.array([mx, my, mz])
            norm = np.linalg.norm(vec)
            if norm < 1.0:
                self._filtered_count += 1
                continue

            # ── 角度过滤 (vs last 10 accepted) ──
            too_close = False
            for lv in self.last_vecs:
                cos_a = np.dot(vec, lv) / (norm * np.linalg.norm(lv))
                angle_deg = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
                if angle_deg < min_angle:
                    too_close = True
                    break
            if too_close:
                self._filtered_count += 1
                continue

            # ── Accept ──
            self._last_rate_time = t_stamp
            self.last_vecs.append(vec.copy())
            self.mag_points.append([mx, my, mz])
            self._new_since_cal += 1
            self._plot_dirty = True

    def _enforce_max_points(self):
        max_pts = self._safe_int(self.max_points_var, 2000)
        if len(self.mag_points) > max_pts:
            excess = len(self.mag_points) - max_pts
            del self.mag_points[:excess]
            self._plot_dirty = True

    def _update_status(self):
        max_pts = self._safe_int(self.max_points_var, 2000)
        n = len(self.mag_points)
        self.status_points.config(text=f"点数: {n} / {max_pts}")
        self.status_filtered.config(text=f"已过滤: {self._filtered_count}")
        self.status_recv.config(text=f"已接收: {self._total_received}")

    def _maybe_update_plot(self):
        if not self._plot_dirty:
            return
        interval = 1.0 / self._safe_float(self.refresh_var, 2.0)
        now = time.monotonic()
        if now - self._last_plot_time >= interval:
            self._update_plot()
            self._last_plot_time = now
            self._plot_dirty = False

    def _maybe_auto_cal(self):
        if (self._new_since_cal >= self.CAL_TRIGGER
                and len(self.mag_points) >= 200):
            self._recalculate()
            self._new_since_cal = 0

    # ═══════════ 3D Plot ═══════════

    def _update_plot(self):
        if not self.mag_points:
            return
        # 保持视角
        elev = self.ax.elev
        azim = self.ax.azim
        self.ax.clear()

        data = np.array(self.mag_points)
        self.ax.scatter(
            data[:, 0], data[:, 1], data[:, 2],
            c="red", s=2, alpha=0.5,
        )
        # 显示椭球中心
        if self.cal_result:
            hi = self.cal_result["hard_iron"]
            self.ax.scatter(*hi, c="black", s=120, marker="x", zorder=10)

        self.ax.set_title(f"磁力计数据 ({len(self.mag_points)} 点)")
        self.ax.set_xlabel("X (mGauss)")
        self.ax.set_ylabel("Y (mGauss)")
        self.ax.set_zlabel("Z (mGauss)")

        # 等比例坐标轴
        if len(data) > 1:
            center = data.mean(axis=0)
            max_range = (data.max(axis=0) - data.min(axis=0)).max() / 2.0
            if max_range > 0:
                for setter, c in zip(
                    [self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim],
                    center,
                ):
                    setter(c - max_range, c + max_range)

        self.ax.view_init(elev=elev, azim=azim)
        self.canvas.draw_idle()

    # ═══════════ Calibration ═══════════

    def _recalculate(self):
        if len(self.mag_points) < 200:
            self._set_result("数据不足 — 至少需要 200 点才能校准")
            return

        data = np.array(self.mag_points)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                result = compute_calibration(data)
        except ValueError as e:
            self._set_result(f"校准失败: {e}")
            return

        self.cal_result = result
        hi   = result["hard_iron"]
        iron = result["soft_iron"]
        fs   = result["field_strength"]
        err  = result["fit_error"]
        ofs  = result["ofs_ardupilot"]
        semi = result["semi_axes"]

        if err < 1.0:
            q = "优秀 ★★★"
        elif err < 3.0:
            q = "良好 ★★☆"
        elif err < 5.0:
            q = "一般 ★☆☆"
        else:
            q = "较差 — 建议重新采集"

        # 3×3 矩阵显示
        m = iron
        txt = (
            f"硬铁偏移 (椭球中心):\n"
            f"  X = {hi[0]:+.2f}   Y = {hi[1]:+.2f}   Z = {hi[2]:+.2f}  mGauss\n\n"
            f"软铁校正矩阵 (对称, det≈1):            ArduPilot 参数名:\n"
            f"  [{m[0,0]:+.5f}  {m[0,1]:+.5f}  {m[0,2]:+.5f}]"
            f"      [DIA_X   ODI_X   ODI_Y]\n"
            f"  [{m[1,0]:+.5f}  {m[1,1]:+.5f}  {m[1,2]:+.5f}]"
            f"      [ODI_X   DIA_Y   ODI_Z]\n"
            f"  [{m[2,0]:+.5f}  {m[2,1]:+.5f}  {m[2,2]:+.5f}]"
            f"      [ODI_Y   ODI_Z   DIA_Z]\n\n"
            f"磁场: {fs:.1f} mGauss ({fs/10:.1f} µT)  |  "
            f"误差: {err:.2f}%  |  {q}\n"
            f"椭球半轴: [{semi[0]:.1f}, {semi[1]:.1f}, {semi[2]:.1f}]  |  "
            f"有效点: {len(result['data_raw'])}"
        )
        self._set_result(txt)

        self._params_text = (
            f"COMPASS_OFS_X = {ofs[0]:+.1f}\n"
            f"COMPASS_OFS_Y = {ofs[1]:+.1f}\n"
            f"COMPASS_OFS_Z = {ofs[2]:+.1f}\n"
            f"COMPASS_DIA_X = {iron[0,0]:.6f}\n"
            f"COMPASS_DIA_Y = {iron[1,1]:.6f}\n"
            f"COMPASS_DIA_Z = {iron[2,2]:.6f}\n"
            f"COMPASS_ODI_X = {iron[0,1]:.6f}\n"
            f"COMPASS_ODI_Y = {iron[0,2]:.6f}\n"
            f"COMPASS_ODI_Z = {iron[1,2]:.6f}"
        )
        # 同步更新 3D 图 (显示中心标记)
        self._plot_dirty = True

    def _set_result(self, text: str):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)
        self.result_text.config(state=tk.DISABLED)

    def _copy_params(self):
        if not self._params_text:
            messagebox.showinfo("提示", "还没有校准结果, 请先采集数据并计算")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self._params_text)
        # 反馈
        prev = self.status_conn.cget("text")
        self.status_conn.config(text="📋 参数已复制到剪贴板!")
        self.root.after(2000, lambda: self.status_conn.config(text=prev))

    def _show_dual_plot(self):
        if not self.cal_result:
            messagebox.showinfo("提示", "还没有校准结果, 请先计算")
            return
        plot_calibration(self.cal_result, block=False)

    # ═══════════ File Operations ═══════════

    def _load_csv(self):
        # 加载 CSV 前先断开连接
        if self.collecting or self.transport:
            self._disconnect()

        path = filedialog.askopenfilename(
            title="选择磁力计 CSV 文件",
            filetypes=[("CSV", "*.csv"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            data = np.loadtxt(path, delimiter=",", skiprows=1)
            if data.ndim != 2 or data.shape[1] < 3:
                raise ValueError("CSV 需要至少 3 列 (mx, my, mz)")
        except Exception as e:
            messagebox.showerror("加载失败", str(e))
            return

        self.mag_points = data[:, :3].tolist()
        self.last_vecs.clear()
        self._filtered_count = 0
        self._new_since_cal = 0
        self._total_received = len(self.mag_points)
        self._csv_loaded = True

        self._update_plot()
        self._recalculate()
        self.status_conn.config(text=f"文件: {os.path.basename(path)}")

    def _save_csv(self):
        if not self.mag_points:
            messagebox.showinfo("提示", "没有数据可保存")
            return
        path = filedialog.asksaveasfilename(
            title="保存磁力计数据",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return
        arr = np.array(self.mag_points)
        np.savetxt(path, arr, delimiter=",", header="mx,my,mz",
                   comments="", fmt="%.2f")
        self.status_conn.config(text=f"已保存: {os.path.basename(path)}")

    def _clear_data(self):
        self.mag_points.clear()
        self.last_vecs.clear()
        self.cal_result = None
        self._new_since_cal = 0
        self._filtered_count = 0
        self._total_received = 0
        self._last_rate_time = 0.0
        self._params_text = ""
        self._csv_loaded = False
        self._set_result("")
        self._update_plot()

    # ═══════════ Close ═══════════

    def _on_close(self):
        self.collecting = False
        if self.transport:
            try:
                self.transport.close()
            except Exception:
                pass
        self.root.destroy()


# ═══════════════════════════════════════════════════════════════
def launch_gui():
    """入口: 创建并启动 GUI"""
    root = tk.Tk()
    MagCalGUI(root)
    root.mainloop()

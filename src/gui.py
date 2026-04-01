"""
gui.py — MagCal Tool 图形界面
tkinter + matplotlib 嵌入式 3D 实时散点 + 椭球拟合校准

功能:
  - TCP / UDP / Serial / SPP / BLE 连接选择
  - Serial / BLE 设备扫描 + 下拉选择
  - 实时 3D 磁力计散点图 (等比例 XYZ 轴 + 三视图切换)
  - 角度过滤 (last 10 vecs) + 数据包频率限制
  - 自动/手动椭球拟合校准
  - 硬铁偏移 + 3×3 软铁矩阵 + ArduPilot 参数 实时显示
  - CSV 加载 / 保存
"""

# ─── 标准库 ───
import os  # 文件路径操作 (os.path.basename 等)
import io  # StringIO — 捕获 calibration 打印输出
import contextlib  # redirect_stdout — 重定向 print 输出到缓冲区
import tkinter as tk  # Python 内置 GUI 框架 (窗口、按钮、标签等)
from tkinter import ttk  # ttk: 主题化控件 (Combobox, Spinbox, LabelFrame 等)
from tkinter import filedialog, messagebox  # 文件选择对话框, 弹窗消息
import threading  # 后台线程 (数据采集不能阻塞 GUI 主线程)
import queue  # 线程安全队列 (后台线程 → 主线程 传递数据)
import time  # time.monotonic() 单调时钟 (不受系统时间跳变影响)
import collections  # deque: 固定长度双端队列 (最近 10 个已接受向量)
import platform  # 检测操作系统 (用于选择 CJK 字体)

# ─── 第三方库 ───
import numpy as np  # 数值计算 (向量运算、矩阵操作)
import matplotlib  # 绑定 TkAgg 后端, 嵌入 tkinter 窗口

matplotlib.use("TkAgg")  # 必须在 import pyplot / Figure 之前设置后端
from matplotlib.figure import Figure  # matplotlib 图形对象 (不依赖 pyplot)

# NavigationToolbar2Tk 在 .pyi 存根中标注在 _backend_tk, 但实际运行时
# backend_tkagg 正常导出它。这是 matplotlib 类型存根与实际代码的差异,
# Pylance 报错但不影响功能 → type: ignore 消除警告
from matplotlib.backends.backend_tkagg import (  # type: ignore[attr-defined]
    FigureCanvasTkAgg,  # 将 matplotlib Figure 嵌入 tkinter Canvas
    NavigationToolbar2Tk,  # matplotlib 内置导航工具栏 (缩放、平移、保存)
)

import serial.tools.list_ports  # pyserial 子模块: 枚举系统所有 COM 端口

# ─── 本项目模块 ───
from src.transport import (
    Transport,  # 抽象基类: 统一 connect/read/write/close 接口
    TCPTransport,  # TCP 客户端连接 ESP TCP 服务器
    UDPTransport,  # UDP 绑定本地端口 + 发送到 ESP
    SerialTransport,  # 串口 / SPP 蓝牙虚拟串口 (COM 口)
    BLETransport,  # BLE UART (Nordic UART Service)
)
from src.mag_extract import MagExtractor  # MAVLink 解析 → 提取磁力计 xyz
from src.calibration import (
    compute_calibration,  # 完整校准流程: 滤波 → 椭球拟合 → 参数提取
    plot_calibration,  # matplotlib 3D 散点: 校准前后对比图
)

# ─── CJK 字体配置 ───
# matplotlib 默认字体 DejaVu Sans 不包含中文字符, 需要手动指定
_os = platform.system()
if _os == "Windows":
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
elif _os == "Darwin":  # macOS
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial"]
else:  # Linux
    matplotlib.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "Arial",
    ]
matplotlib.rcParams["axes.unicode_minus"] = False  # 负号用普通减号, 避免中文字体缺失


# ═══════════════════════════════════════════════════════════════
class MagCalGUI:
    """MagCal Tool 主界面 — tkinter + matplotlib 3D 实时散点"""

    CAL_TRIGGER = 200  # 每新增 N 个有效点自动触发重新校准

    # ─────────── 初始化 ───────────
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("MagCal Tool — 磁力计椭球拟合校准")
        self.root.geometry("900x900")  # 初始窗口大小 (窄100+高50)
        self.root.minsize(860, 860)  # 最小窗口尺寸

        # ─ 运行状态 ─
        self.mag_points: list[
            list[float]
        ] = []  # 已接受的磁力计数据点 [[mx,my,mz], ...]
        self.last_vecs: collections.deque = collections.deque(
            maxlen=10
        )  # 最近 10 个已接受向量 (角度过滤用)
        self.cal_result: dict | None = (
            None  # 最新校准结果 dict (来自 compute_calibration)
        )
        self.collecting = False  # 数据采集中标志 (控制后台线程循环)
        self.transport: Transport | None = None  # 当前活跃的传输对象
        self.extractor: MagExtractor | None = None  # MAVLink 解析器实例
        self._collect_thread: threading.Thread | None = None  # 后台数据采集线程
        self._data_queue: queue.Queue = queue.Queue()  # 后台线程 → 主线程 数据队列
        self._new_since_cal = 0  # 自上次校准以来新增的有效点数
        self._filtered_count = 0  # 被过滤器丢弃的数据包总数
        self._total_received = 0  # 从 transport 收到的数据包总数
        self._last_rate_time = 0.0  # 上一个通过频率过滤的数据包时间戳
        self._last_plot_time = 0.0  # 上一次刷新 3D 图的时间戳
        self._plot_dirty = False  # 有新数据但尚未刷新图表
        self._params_text = ""  # ArduPilot 参数文本 (复制到剪贴板用)
        self._csv_loaded = False  # True = 当前数据来自 CSV 文件 (连接时应清除)

        # ─ tkinter 控件变量 (双向绑定: 控件改值 → 变量更新, 代码改变量 → 控件更新) ─
        self.transport_var = tk.StringVar(value="TCP")  # 当前选择的传输方式
        self.host_var = tk.StringVar(value="10.0.0.1")  # TCP/UDP 远程地址
        self.port_var = tk.StringVar(
            value="5761"
        )  # TCP/UDP 远程端口 (MAVLink 常用: 5760/5761)
        self.listen_port_var = tk.StringVar(
            value="14550"
        )  # UDP 本地监听端口 (QGC 默认 14550)
        self.serial_device_var = tk.StringVar(value="")  # 串口设备名 (如 COM3)
        self.baud_var = tk.StringVar(value="115200")  # 串口波特率
        self.ble_device_var = tk.StringVar(value="")  # BLE 设备 "name (address)" 格式
        self.compass_var = tk.StringVar(value="0 (主)")  # 磁力计序号
        self.max_points_var = tk.IntVar(value=2000)  # 最大采集点数 (超出则删最旧的)
        self.refresh_var = tk.DoubleVar(value=2.0)  # 3D 图刷新率 (Hz)
        self.min_angle_var = tk.DoubleVar(value=3.0)  # 相邻向量最小夹角 (度)
        self.mav_rate_var = tk.IntVar(value=10)  # 数据包接受频率上限 (Hz)

        # ─ 设备扫描状态 ─
        self._serial_ports: list[str] = []  # 缓存的 COM 端口列表
        self._ble_devices: list[
            tuple[str, str]
        ] = []  # 缓存 BLE 设备 [(addr, name), ...]
        self._ble_scanning = False  # BLE 正在扫描中标志

        # ─ 构建 UI → 启动主循环定时器 ─
        self._build_ui()
        self._on_transport_changed()  # 初始化传输方式对应的输入字段
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)  # 窗口关闭回调
        self._tick()  # 启动 50ms 主循环定时器

    # ─── 安全读取 Spinbox 值 (用户可能输入非法字符) ───

    def _safe_int(self, var: tk.IntVar, default: int) -> int:
        """安全读取 IntVar, 异常时返回默认值"""
        try:
            return max(var.get(), 1)
        except (tk.TclError, ValueError):
            return default

    def _safe_float(self, var: tk.DoubleVar, default: float) -> float:
        """安全读取 DoubleVar, 异常时返回默认值"""
        try:
            return max(var.get(), 0.01)
        except (tk.TclError, ValueError):
            return default

    # ═══════════ UI 构建 ═══════════

    def _build_ui(self):
        """构建主界面: 左侧控制面板 + 右侧 3D 图和结果"""
        # 左侧面板 — 固定宽度 300px, 不随窗口缩放
        left = ttk.Frame(self.root, width=300)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 4), pady=8)
        left.pack_propagate(False)  # 禁止子控件改变 Frame 宽度

        # 右侧面板 — 填满剩余空间, expand=True 使其跟随窗口缩放
        right = ttk.Frame(self.root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(4, 8), pady=8)

        self._build_left(left)
        self._build_right(right)

    def _build_left(self, parent):
        """构建左侧面板: 连接设置 / 采集参数 / 文件操作 / 状态 / 参数显示"""

        # ── 连接设置 ──
        conn = ttk.LabelFrame(parent, text="连接设置", padding=6)
        conn.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(conn, text="传输方式:").grid(row=0, column=0, sticky=tk.W)
        cb = ttk.Combobox(
            conn,
            textvariable=self.transport_var,
            values=["TCP", "UDP", "Serial", "SPP", "BLE"],
            state="readonly",
            width=12,  # readonly = 只能选不能手动输入
        )
        cb.grid(row=0, column=1, columnspan=2, sticky=tk.EW, padx=2)
        cb.bind(
            "<<ComboboxSelected>>", self._on_transport_changed
        )  # 选择改变时重建字段

        # 动态传输参数区域 (根据选择的传输方式显示不同输入框)
        self._conn_fields = ttk.Frame(conn)
        self._conn_fields.grid(row=1, column=0, columnspan=3, sticky=tk.EW)

        ttk.Label(conn, text="磁力计:").grid(row=2, column=0, sticky=tk.W)
        ttk.Combobox(
            conn,
            textvariable=self.compass_var,
            values=["0 (主)", "1 (第二)", "2 (第三)"],
            state="readonly",
            width=12,
        ).grid(row=2, column=1, columnspan=2, sticky=tk.EW, padx=2)

        # 连接/断开按钮
        bf = ttk.Frame(conn)
        bf.grid(row=3, column=0, columnspan=3, pady=5)
        self.connect_btn = ttk.Button(bf, text="🔗 连接", command=self._connect)
        self.connect_btn.pack(side=tk.LEFT, padx=2)
        self.disconnect_btn = ttk.Button(
            bf,
            text="⛔ 断开",
            command=self._disconnect,
            state=tk.DISABLED,
        )
        self.disconnect_btn.pack(side=tk.LEFT, padx=2)
        conn.columnconfigure(1, weight=1)  # 第 1 列自动拉伸

        # ── 采集参数 ──
        params = ttk.LabelFrame(parent, text="采集参数", padding=6)
        params.pack(fill=tk.X, pady=(0, 5))
        # (标签文本, 绑定变量, 最小值, 最大值, 步长)
        _spinbox_defs = [
            ("最大点数:", self.max_points_var, 500, 9999, 100),
            ("向量点刷新率 (Hz):", self.refresh_var, 0.5, 10.0, 0.5),
            ("向量最小间隔角 (°):", self.min_angle_var, 1.0, 15.0, 0.5),
            ("数据包最大频率 (Hz):", self.mav_rate_var, 5, 60, 5),
        ]
        for i, (label, var, lo, hi, step) in enumerate(_spinbox_defs):
            ttk.Label(params, text=label).grid(row=i, column=0, sticky=tk.W)
            ttk.Spinbox(
                params,
                from_=lo,
                to=hi,
                increment=step,
                textvariable=var,
                width=8,
            ).grid(row=i, column=1, sticky=tk.E, padx=2)
        params.columnconfigure(1, weight=1)

        # ── 文件操作 ──
        files = ttk.LabelFrame(parent, text="文件操作", padding=6)
        files.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(files, text="📂 选择 CSV 文件", command=self._load_csv).pack(
            fill=tk.X, pady=1
        )
        ttk.Button(files, text="💾 保存数据 CSV", command=self._save_csv).pack(
            fill=tk.X, pady=1
        )
        ttk.Button(files, text="🗑 清除数据", command=self._clear_data).pack(
            fill=tk.X, pady=1
        )

        # ── 状态 ──
        st = ttk.LabelFrame(parent, text="状态", padding=6)
        st.pack(fill=tk.X, pady=(0, 5))
        self.status_points = ttk.Label(st, text="点数: 0 / 2000")
        self.status_points.pack(anchor=tk.W)
        self.status_filtered = ttk.Label(st, text="已过滤: 0")
        self.status_filtered.pack(anchor=tk.W)
        self.status_recv = ttk.Label(st, text="已接收: 0")
        self.status_recv.pack(anchor=tk.W)
        self.status_conn = ttk.Label(st, text="连接: 未连接")
        self.status_conn.pack(anchor=tk.W)

        # ── MissionPlanner 参数 (左侧面板底部, 自动填充剩余空间) ──
        mp = ttk.LabelFrame(parent, text="MissionPlanner 参数", padding=6)
        mp.pack(fill=tk.BOTH, expand=True, pady=(0, 0))

        self.params_display = tk.Text(
            mp,
            height=10,
            font=("Consolas", 9),
            state=tk.DISABLED,
            wrap=tk.NONE,
            bg="#f0f4f0",
        )
        self.params_display.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            mp,
            text="💡 MissionPlanner → Config → Full Parameter List\n"
            "   搜索参数名 → 逐行修改数值 → Write Params\n"
            "⟳ 写入参数后, 重新运行本软件采集数据,\n"
            "   检查偏移是否减小、散点是否呈完美球形",
            foreground="gray",
            wraplength=280,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(3, 0))

    def _build_right(self, parent):
        """构建右侧面板: 3D 散点图 + 工具栏 + 校准结果"""

        # ── 3D Plot ──
        plot_frame = ttk.Frame(parent)
        plot_frame.pack(fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(8, 5), dpi=100)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.set_title("实时磁力计数据")
        self.ax.set_xlabel("X (mGauss)")
        self.ax.set_ylabel("Y (mGauss)")
        self.ax.set_zlabel("Z (mGauss)")

        # 嵌入 matplotlib Canvas 到 tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # matplotlib 导航工具栏 + 自定义三视图按钮
        toolbar_frame = ttk.Frame(plot_frame)
        toolbar_frame.pack(fill=tk.X)
        NavigationToolbar2Tk(self.canvas, toolbar_frame)

        # 三视图按钮 (在工具栏右侧追加)
        view_btns = ttk.Frame(toolbar_frame)
        view_btns.pack(side=tk.RIGHT, padx=4)
        for label, elev, azim in [
            ("XY 俯视", 90, -90),  # 从 Z 轴正方向向下看
            ("XZ 正视", 0, -90),  # 从 Y 轴正方向看
            ("YZ 侧视", 0, 0),  # 从 X 轴正方向看
            ("3D 透视", 30, -60),  # 默认 3D 透视角
        ]:
            ttk.Button(
                view_btns,
                text=label,
                width=7,
                command=lambda e=elev, a=azim: self._set_view(e, a),
            ).pack(side=tk.LEFT, padx=1)

        # ── 校准结果 ──
        rlf = ttk.LabelFrame(parent, text="校准结果", padding=6)
        rlf.pack(fill=tk.X, pady=(5, 0))

        self.result_text = tk.Text(
            rlf,
            height=12,
            font=("Consolas", 10),
            state=tk.DISABLED,
            wrap=tk.NONE,
            bg="#f5f5f5",
        )
        self.result_text.pack(fill=tk.X)

        # 操作按钮行
        bf = ttk.Frame(rlf)
        bf.pack(fill=tk.X, pady=3)
        ttk.Button(bf, text="🔄 立即计算", command=self._recalculate).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(bf, text="📊 校准前后对比", command=self._show_dual_plot).pack(
            side=tk.LEFT, padx=2
        )

    # ═══════════ 三视图切换 ═══════════

    def _set_view(self, elev: float, azim: float):
        """设置 3D 图视角: elev=仰角, azim=方位角"""
        self.ax.view_init(elev=elev, azim=azim)
        self.canvas.draw_idle()  # 请求重绘 (非阻塞)

    # ═══════════ 动态传输参数字段 ═══════════

    def _on_transport_changed(self, *_args):
        """传输方式改变时, 重建对应的输入字段"""
        # 清除旧字段
        for w in self._conn_fields.winfo_children():
            w.destroy()
        t = self.transport_var.get()  # 当前选择: "TCP"/"UDP"/"Serial"/"SPP"/"BLE"
        f = self._conn_fields

        if t == "TCP":
            ttk.Label(f, text="Host:").grid(row=0, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.host_var, width=16).grid(
                row=0, column=1, columnspan=2, sticky=tk.EW, padx=2
            )
            ttk.Label(f, text="Port:").grid(row=1, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.port_var, width=16).grid(
                row=1, column=1, columnspan=2, sticky=tk.EW, padx=2
            )

        elif t == "UDP":
            ttk.Label(f, text="远程 Host:").grid(row=0, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.host_var, width=16).grid(
                row=0, column=1, columnspan=2, sticky=tk.EW, padx=2
            )
            ttk.Label(f, text="远程端口:").grid(row=1, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.port_var, width=16).grid(
                row=1, column=1, columnspan=2, sticky=tk.EW, padx=2
            )
            ttk.Label(f, text="本地端口:").grid(row=2, column=0, sticky=tk.W)
            ttk.Entry(f, textvariable=self.listen_port_var, width=16).grid(
                row=2, column=1, columnspan=2, sticky=tk.EW, padx=2
            )

        elif t in ("Serial", "SPP"):
            ttk.Label(f, text="设备:").grid(row=0, column=0, sticky=tk.W)
            self._serial_combo = ttk.Combobox(
                f,
                textvariable=self.serial_device_var,
                width=13,
            )
            self._serial_combo.grid(row=0, column=1, sticky=tk.EW, padx=2)
            ttk.Button(
                f,
                text="🔄",
                width=3,
                command=self._scan_serial_ports,
            ).grid(row=0, column=2, padx=2)
            ttk.Label(f, text="波特率:").grid(row=1, column=0, sticky=tk.W)
            ttk.Combobox(
                f,
                textvariable=self.baud_var,
                values=["9600", "38400", "57600", "115200", "460800", "921600"],
                width=13,
            ).grid(row=1, column=1, columnspan=2, sticky=tk.EW, padx=2)
            self._scan_serial_ports()  # 选择 Serial 时自动扫描一次

        elif t == "BLE":
            ttk.Label(f, text="设备:").grid(row=0, column=0, sticky=tk.W)
            self._ble_combo = ttk.Combobox(
                f,
                textvariable=self.ble_device_var,
                width=13,
            )
            self._ble_combo.grid(row=0, column=1, sticky=tk.EW, padx=2)
            self._ble_scan_btn = ttk.Button(
                f,
                text="🔄",
                width=3,
                command=self._scan_ble_devices,
            )
            self._ble_scan_btn.grid(row=0, column=2, padx=2)

        f.columnconfigure(1, weight=1)

    # ═══════════ 设备扫描 ═══════════

    def _scan_serial_ports(self):
        """枚举系统 COM 端口, 更新下拉列表"""
        # serial.tools.list_ports.comports() 返回 ListPortInfo 对象列表
        ports = sorted(p.device for p in serial.tools.list_ports.comports())
        self._serial_ports = ports
        if hasattr(self, "_serial_combo"):
            self._serial_combo["values"] = ports  # 更新下拉选项
            if ports and not self.serial_device_var.get():
                self.serial_device_var.set(ports[0])  # 默认选第一个

    def _scan_ble_devices(self):
        """后台线程扫描 BLE 设备 (阻塞 ~4 秒), 完成后回调更新下拉列表"""
        if self._ble_scanning:
            return  # 防止重复扫描
        self._ble_scanning = True
        if hasattr(self, "_ble_scan_btn"):
            self._ble_scan_btn.config(state=tk.DISABLED)
        self.status_conn.config(text="BLE: 正在扫描...")

        def _worker():
            """后台线程: bleak 异步扫描 → 收集结果 → 回调主线程"""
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
                self.root.after(
                    0,
                    lambda: messagebox.showwarning(
                        "BLE", "bleak 未安装, 请运行: pip install bleak"
                    ),
                )
            except Exception as exc:
                # 捕获异常消息到局部变量, 避免 Python3 except 块结束后 exc 被销毁
                err_msg = str(exc)
                self.root.after(
                    0, lambda: self.status_conn.config(text=f"BLE 扫描失败: {err_msg}")
                )

            # root.after(0, ...) 将回调放入主线程事件队列 (线程安全)
            self.root.after(0, lambda: self._on_ble_scan_done(devices))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_ble_scan_done(self, devices: list[tuple[str, str]]):
        """BLE 扫描完成回调 — 运行在主线程, 安全更新 UI"""
        self._ble_scanning = False
        self._ble_devices = devices
        if hasattr(self, "_ble_scan_btn"):
            self._ble_scan_btn.config(state=tk.NORMAL)
        # 显示格式: "ESP32 (AA:BB:CC:DD:EE:FF)"
        display = [f"{name} ({addr})" for addr, name in devices]
        if hasattr(self, "_ble_combo"):
            self._ble_combo["values"] = display
            if display and not self.ble_device_var.get():
                self.ble_device_var.set(display[0])
        self.status_conn.config(text=f"BLE: 发现 {len(devices)} 个设备")

    # ═══════════ 连接 / 断开 ═══════════

    def _build_transport(self) -> Transport:
        """根据当前 UI 选项创建 Transport 实例 (尚未连接)"""
        t = self.transport_var.get()
        if t == "TCP":
            return TCPTransport(self.host_var.get(), int(self.port_var.get()))
        elif t == "UDP":
            return UDPTransport(
                self.host_var.get(),
                int(self.port_var.get()),
                local_port=int(self.listen_port_var.get() or 0),
            )
        elif t in ("Serial", "SPP"):
            port = self.serial_device_var.get()
            if not port:
                raise ValueError("请先选择串口设备 (点击 🔄 扫描)")
            return SerialTransport(port, int(self.baud_var.get()))
        elif t == "BLE":
            # 从 "ESP32 (AA:BB:CC:DD:EE:FF)" 格式解析出 address 和 name
            sel = self.ble_device_var.get()
            addr = ""
            name = sel
            if "(" in sel and sel.endswith(")"):
                idx = sel.rfind("(")
                addr = sel[idx + 1 : -1]  # 提取括号内的 MAC 地址
                name = sel[:idx].strip()  # 提取括号前的设备名
            return BLETransport(address=addr, device_name=name)
        raise ValueError(f"未知传输方式: {t}")

    def _connect(self):
        """连接按钮回调 — 创建 transport, 后台线程尝试连接"""
        # 连接时清除 CSV 加载的数据, 开始全新的实时采集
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
            ok = transport.connect()  # 可能阻塞数秒 (TCP 超时 / BLE 扫描)
            # 连接结果回传主线程处理
            self.root.after(0, lambda: self._on_connected(transport, ok))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_connected(self, transport: Transport, ok: bool):
        """连接完成回调 (主线程) — 成功则启动数据采集线程"""
        if not ok:
            self.connect_btn.config(state=tk.NORMAL)
            self.status_conn.config(text="连接: 失败!")
            return
        self.transport = transport
        self._csv_loaded = False
        # 从磁力计序号字符 "0 (主)" 提取第一个字符 → int
        compass_id = int(self.compass_var.get()[0])
        self.extractor = MagExtractor(compass_id=compass_id)

        # 向飞控请求 MAVLink 数据流 (提高数据发送频率)
        try:
            rate = self._safe_int(self.mav_rate_var, 10)
            interval_us = int(1e6 / rate)  # Hz → 微秒间隔
            # compass_id → 对应消息 ID: 0→RAW_IMU(27), 1→SCALED_IMU2(116), 2→SCALED_IMU3(129)
            msg_id = {0: 27, 1: 116, 2: 129}.get(compass_id, 27)
            self.extractor.request_message_interval(
                transport,
                msg_id=msg_id,
                interval_us=interval_us,
            )
            time.sleep(0.05)
            self.extractor.request_data_stream(transport)
        except Exception:
            pass  # 请求失败不影响接收 (飞控可能已在发送)

        # 启动后台数据采集线程
        self.collecting = True
        self._last_rate_time = 0.0
        self._collect_thread = threading.Thread(
            target=self._collection_worker,
            daemon=True,  # daemon=True: 主线程退出时自动终止
        )
        self._collect_thread.start()

        self.connect_btn.config(state=tk.DISABLED)
        self.disconnect_btn.config(state=tk.NORMAL)
        self.status_conn.config(text=f"连接: {transport.name}")

    def _disconnect(self):
        """断开连接 — 停止采集线程, 关闭 transport"""
        self.collecting = False  # 通知后台线程退出循环
        if self._collect_thread:
            self._collect_thread.join(timeout=2.0)  # 等待线程结束 (最多 2 秒)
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
        # 断开后自动做一次最终校准 (如果数据够)
        if len(self.mag_points) >= 200:
            self._recalculate()

    # ═══════════ 后台数据采集线程 ═══════════

    def _collection_worker(self):
        """后台线程: 循环读取 transport → MAVLink 解析 → 放入队列"""
        while self.collecting and self.transport:
            try:
                raw = self.transport.read(4096)  # 读取最多 4KB 原始字节
            except Exception:
                break  # 连接异常, 退出循环
            if not raw:
                time.sleep(0.005)  # 无数据时短暂休眠, 避免 CPU 空转
                continue
            if not self.extractor:
                continue
            # parse_mag 返回 [(mx, my, mz), ...] 本次解析出的所有磁力计数据
            for mx, my, mz in self.extractor.parse_mag(raw):
                if not self.collecting:
                    break
                # 放入线程安全队列, 主线程 _tick() 定时取出处理
                self._data_queue.put((time.monotonic(), mx, my, mz))

    # ═══════════ 主循环定时器 (50ms) ═══════════

    def _tick(self):
        """每 50ms 执行一次: 处理队列 → 更新状态 → 刷新图表 → 自动校准"""
        try:
            self._process_queue()  # 从队列取数据, 过滤, 存入 mag_points
            self._enforce_max_points()  # 超出最大点数时删除最旧的
            self._update_status()  # 更新状态标签文字
            self._maybe_update_plot()  # 按刷新率限制更新 3D 图
            self._maybe_auto_cal()  # 新增够多点时自动重新校准
        except Exception:
            pass  # 主循环不能崩溃
        self.root.after(50, self._tick)  # 注册下一次调用 (50ms 后)

    def _process_queue(self):
        """从数据队列批量取出, 经过三级过滤后存入 mag_points"""
        rate_interval = 1.0 / self._safe_int(self.mav_rate_var, 10)  # Hz → 秒
        min_angle = self._safe_float(self.min_angle_var, 3.0)  # 最小角度阈值 (度)

        # 批量取出 (最多 500 条/tick, 避免单次 tick 耗时过长阻塞 GUI)
        batch: list[tuple] = []
        for _ in range(500):
            try:
                batch.append(self._data_queue.get_nowait())
            except queue.Empty:
                break

        for t_stamp, mx, my, mz in batch:
            self._total_received += 1

            # ── 第 1 级: 频率过滤 — 限制接受速率 ──
            if t_stamp - self._last_rate_time < rate_interval:
                self._filtered_count += 1
                continue

            # ── 第 2 级: 零值/噪声过滤 — 丢弃模长过小的数据 ──
            vec = np.array([mx, my, mz])
            norm = np.linalg.norm(vec)  # 向量模长 = 磁场强度
            if norm < 1.0:  # < 1 mGauss 视为无效
                self._filtered_count += 1
                continue

            # ── 第 3 级: 角度过滤 — 与最近 10 个已接受向量比较 ──
            # 如果新向量与任一已接受向量的夹角 < min_angle, 则丢弃
            # 注意: 被丢弃时 last_vecs 不更新, 防止小角度震荡累积通过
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

            # ── 通过所有过滤 → 接受 ──
            self._last_rate_time = t_stamp
            self.last_vecs.append(vec.copy())  # 加入最近向量环形缓冲区
            self.mag_points.append([mx, my, mz])  # 加入数据点列表
            self._new_since_cal += 1
            self._plot_dirty = True  # 标记图表需要刷新

    def _enforce_max_points(self):
        """超出最大点数时删除最旧的数据"""
        max_pts = self._safe_int(self.max_points_var, 2000)
        if len(self.mag_points) > max_pts:
            excess = len(self.mag_points) - max_pts
            del self.mag_points[:excess]  # 删除列表头部 (最旧的)
            self._plot_dirty = True

    def _update_status(self):
        """更新左侧状态标签"""
        max_pts = self._safe_int(self.max_points_var, 2000)
        n = len(self.mag_points)
        self.status_points.config(text=f"点数: {n} / {max_pts}")
        self.status_filtered.config(text=f"已过滤: {self._filtered_count}")
        self.status_recv.config(text=f"已接收: {self._total_received}")

    def _maybe_update_plot(self):
        """按刷新率限制更新 3D 图 (避免高频重绘卡顿)"""
        if not self._plot_dirty:
            return
        interval = 1.0 / self._safe_float(self.refresh_var, 2.0)
        now = time.monotonic()
        if now - self._last_plot_time >= interval:
            self._update_plot()
            self._last_plot_time = now
            self._plot_dirty = False

    def _maybe_auto_cal(self):
        """新增够多点时自动触发校准 (CAL_TRIGGER = 200)"""
        if self._new_since_cal >= self.CAL_TRIGGER and len(self.mag_points) >= 200:
            self._recalculate()
            self._new_since_cal = 0

    # ═══════════ 3D 散点图 ═══════════

    def _update_plot(self):
        """重绘 3D 散点图 — 保持当前视角, 设置等比例坐标轴"""
        if not self.mag_points:
            return
        # 保存当前视角 (用户可能已手动旋转)
        elev = self.ax.elev
        azim = self.ax.azim
        self.ax.clear()  # 清除所有绑定的散点/标签/标题

        data = np.array(self.mag_points)  # list → numpy array
        # scatter 的 zs 参数类型存根标注为 int (默认 0), 但实际接受 ndarray
        # 这是 matplotlib 类型存根不完整的已知问题 → type: ignore
        self.ax.scatter(  # type: ignore[arg-type]
            data[:, 0],
            data[:, 1],
            data[:, 2],
            c="red",
            s=2,
            alpha=0.5,  # 红色, 点大小2, 半透明
        )
        # 校准后显示椭球中心标记
        if self.cal_result:
            hi = self.cal_result["hard_iron"]
            self.ax.scatter(*hi, c="black", s=120, marker="x", zorder=10)

        self.ax.set_title(f"磁力计数据 ({len(self.mag_points)} 点)")
        self.ax.set_xlabel("X (mGauss)")
        self.ax.set_ylabel("Y (mGauss)")
        self.ax.set_zlabel("Z (mGauss)")

        # ── 设置等比例坐标轴 (XYZ 范围相同, 避免椭球看起来变形) ──
        if len(data) > 1:
            center = data.mean(axis=0)
            max_range = (data.max(axis=0) - data.min(axis=0)).max() / 2.0
            if max_range > 0:
                for setter, c in zip(
                    [self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim],
                    center,
                ):
                    setter(c - max_range, c + max_range)
                # set_box_aspect 使 3D 盒子物理尺寸相等
                # 避免 Z 轴显示比 X/Y 矮的问题
                self.ax.set_box_aspect([1, 1, 1])

        self.ax.view_init(elev=elev, azim=azim)  # 恢复视角
        self.canvas.draw_idle()  # 请求非阻塞重绘

    # ═══════════ 校准计算 ═══════════

    def _recalculate(self):
        """执行一次完整校准: 数据 → compute_calibration → 更新显示"""
        if len(self.mag_points) < 200:
            self._set_result("数据不足 — 至少需要 200 点才能校准")
            return

        data = np.array(self.mag_points)
        buf = io.StringIO()
        try:
            # redirect_stdout 将 calibration.py 的 print 输出捕获到 buf
            with contextlib.redirect_stdout(buf):
                result = compute_calibration(data)
        except ValueError as e:
            self._set_result(f"校准失败: {e}")
            return

        self.cal_result = result
        hi = result["hard_iron"]  # 硬铁偏移 (椭球中心) [3]
        iron = result["soft_iron"]  # 软铁矩阵 [3x3]
        fs = result["field_strength"]  # 校准后平均磁场强度
        err = result["fit_error"]  # 拟合误差百分比
        ofs = result["ofs_ardupilot"]  # ArduPilot OFS = -center
        semi = result["semi_axes"]  # 椭球半轴长度

        # 校准质量评级
        if err < 1.0:
            q = "优秀 ★★★"
        elif err < 3.0:
            q = "良好 ★★☆"
        elif err < 5.0:
            q = "一般 ★☆☆"
        else:
            q = "较差 — 建议重新采集"

        # ── 右侧校准结果: 数学细节 ──
        m = iron  # 3x3 软铁矩阵
        txt = (
            f"硬铁偏移 (椭球中心):\n"
            f"  X = {hi[0]:+.2f}   Y = {hi[1]:+.2f}   Z = {hi[2]:+.2f}  mGauss\n"
            f"  → COMPASS_OFS = -center = ({ofs[0]:+.1f}, {ofs[1]:+.1f}, {ofs[2]:+.1f})\n\n"
            f"软铁校正矩阵 (对称, det≈1):            ArduPilot 参数名:\n"
            f"  [{m[0, 0]:+.5f}  {m[0, 1]:+.5f}  {m[0, 2]:+.5f}]"
            f"      [DIA_X   ODI_X   ODI_Y]\n"
            f"  [{m[1, 0]:+.5f}  {m[1, 1]:+.5f}  {m[1, 2]:+.5f}]"
            f"      [ODI_X   DIA_Y   ODI_Z]\n"
            f"  [{m[2, 0]:+.5f}  {m[2, 1]:+.5f}  {m[2, 2]:+.5f}]"
            f"      [ODI_Y   ODI_Z   DIA_Z]\n\n"
            f"磁场: {fs:.1f} mGauss ({fs / 10:.1f} µT)  |  "
            f"误差: {err:.2f}%  |  {q}\n"
            f"椭球半轴: [{semi[0]:.1f}, {semi[1]:.1f}, {semi[2]:.1f}]  |  "
            f"有效点: {len(result['data_raw'])}"
        )
        self._set_result(txt)

        # ── 左侧参数面板: MissionPlanner 逐行参数 ──
        self._params_text = (
            f"COMPASS_OFS_X  = {ofs[0]:+.1f}\n"
            f"COMPASS_OFS_Y  = {ofs[1]:+.1f}\n"
            f"COMPASS_OFS_Z  = {ofs[2]:+.1f}\n"
            f"\n"
            f"COMPASS_DIA_X  = {iron[0, 0]:.6f}\n"
            f"COMPASS_DIA_Y  = {iron[1, 1]:.6f}\n"
            f"COMPASS_DIA_Z  = {iron[2, 2]:.6f}\n"
            f"\n"
            f"COMPASS_ODI_X  = {iron[0, 1]:.6f}\n"
            f"COMPASS_ODI_Y  = {iron[0, 2]:.6f}\n"
            f"COMPASS_ODI_Z  = {iron[1, 2]:.6f}"
        )
        self._update_params_display()

        # 同步更新 3D 图 (显示椭球中心标记)
        self._plot_dirty = True

    def _update_params_display(self):
        """更新左侧 MissionPlanner 参数面板内容"""
        self.params_display.config(state=tk.NORMAL)
        self.params_display.delete("1.0", tk.END)
        self.params_display.insert("1.0", self._params_text)
        self.params_display.config(state=tk.DISABLED)

    def _set_result(self, text: str):
        """更新右侧校准结果文本区域"""
        self.result_text.config(state=tk.NORMAL)  # 允许编辑
        self.result_text.delete("1.0", tk.END)  # 清空
        self.result_text.insert("1.0", text)  # 插入新内容
        self.result_text.config(state=tk.DISABLED)  # 恢复只读

    def _show_dual_plot(self):
        """弹出 matplotlib 窗口: 校准前后对比 (椭球 vs 正球)"""
        if not self.cal_result:
            messagebox.showinfo("提示", "还没有校准结果, 请先计算")
            return
        plot_calibration(self.cal_result, block=False)  # block=False 不阻塞 GUI

    # ═══════════ 文件操作 ═══════════

    def _load_csv(self):
        """加载 CSV 文件 → 替换当前数据 → 自动校准"""
        # 加载 CSV 前先断开实时连接 (防止数据混合)
        if self.collecting or self.transport:
            self._disconnect()

        path = filedialog.askopenfilename(
            title="选择磁力计 CSV 文件",
            filetypes=[("CSV", "*.csv"), ("所有文件", "*.*")],
        )
        if not path:
            return  # 用户取消
        try:
            # skiprows=1 跳过表头行 "mx,my,mz"
            data = np.loadtxt(path, delimiter=",", skiprows=1)
            if data.ndim != 2 or data.shape[1] < 3:
                raise ValueError("CSV 需要至少 3 列 (mx, my, mz)")
        except Exception as e:
            messagebox.showerror("加载失败", str(e))
            return

        self.mag_points = data[:, :3].tolist()  # 取前 3 列, 转为 list
        self.last_vecs.clear()
        self._filtered_count = 0
        self._new_since_cal = 0
        self._total_received = len(self.mag_points)
        self._csv_loaded = True  # 标记数据来源为 CSV

        self._update_plot()
        self._recalculate()  # 自动触发校准
        self.status_conn.config(text=f"文件: {os.path.basename(path)}")

    def _save_csv(self):
        """保存当前数据到 CSV 文件"""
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
        np.savetxt(
            path, arr, delimiter=",", header="mx,my,mz", comments="", fmt="%.2f"
        )  # comments="" 避免 # 前缀
        self.status_conn.config(text=f"已保存: {os.path.basename(path)}")

    def _clear_data(self):
        """清除所有数据和校准结果"""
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
        self._update_params_display()
        self._update_plot()

    # ═══════════ 窗口关闭 ═══════════

    def _on_close(self):
        """窗口关闭时: 停止采集 → 关闭连接 → 销毁窗口"""
        self.collecting = False
        if self.transport:
            try:
                self.transport.close()
            except Exception:
                pass
        self.root.destroy()


# ═══════════════════════════════════════════════════════════════
def launch_gui():
    """入口: 创建 Tk 根窗口 → 实例化 MagCalGUI → 启动事件循环"""
    root = tk.Tk()
    MagCalGUI(root)
    root.mainloop()  # 阻塞, 直到窗口关闭

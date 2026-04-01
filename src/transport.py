"""
transport.py — 统一连接接口
支持: TCP / UDP / Serial (含蓝牙虚拟串口 SPP)
所有 transport 实现同一接口: connect(), read(), write(), close()
"""

import socket          # 标准库: TCP/UDP 网络通信
import serial          # pyserial: 串口通信 (COM 口, 含蓝牙 SPP 虚拟串口)
import time            # 标准库: 延时 (time.sleep)
import threading       # 标准库: BLE 需要独立线程运行 asyncio 事件循环
import asyncio         # 标准库: 异步 IO 框架 (BLE 的 bleak 库基于此)
from abc import ABC, abstractmethod   # 标准库: 抽象基类, 强制子类实现接口方法
from typing import Any                # 标准库: 类型注解, Any 表示任意类型


class Transport(ABC):
    """
    基类 — 所有连接方式的统一接口 (抽象类, 不能直接实例化)
    子类必须实现: connect / read / write / close / name
    上层代码只依赖此接口, 不关心具体是串口还是网络
    """

    @abstractmethod
    def connect(self) -> bool:
        """建立连接, 成功返回 True"""
        ...

    @abstractmethod
    def read(self, size: int = 4096) -> bytes:
        """读取最多 size 字节, 无数据时返回 b''"""
        ...

    @abstractmethod
    def write(self, data: bytes) -> int:
        """发送数据, 返回实际发送字节数"""
        ...

    @abstractmethod
    def close(self):
        """关闭连接并释放资源"""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """返回可读名称, 用于日志/界面显示"""
        ...


class SerialTransport(Transport):
    """串口 / SPP 蓝牙虚拟串口 (COM 口都走这里)"""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.1):
        """
        port:     串口名, 如 'COM3' (Windows) 或 '/dev/ttyUSB0' (Linux)
        baudrate: 波特率, ESP32 默认 115200
        timeout:  read 超时秒数, 0.1s 适合高频轮询
        """
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser: serial.Serial | None = None   # 底层 pyserial 对象

    def connect(self) -> bool:
        try:
            self._ser = serial.Serial(
                self.port, self.baudrate,
                timeout=self.timeout,     # read 超时
                write_timeout=1.0         # write 超时, 防止死锁
            )
            time.sleep(0.1)  # 等串口稳定 (DTR/RTS 信号稳定, 部分设备需要)
            return True
        except serial.SerialException as e:
            print(f"[Serial] 连接失败: {e}")
            return False

    def read(self, size: int = 4096) -> bytes:
        if not self._ser:
            return b""
        try:
            # in_waiting: 缓冲区中已有字节数; 若为 0 则至少读 1 字节 (阻塞到 timeout)
            return self._ser.read(self._ser.in_waiting or 1)
        except serial.SerialException:
            return b""

    def write(self, data: bytes) -> int:
        if not self._ser:
            return 0
        return self._ser.write(data)  # type: ignore[return-value]  # pyserial 返回 int|None

    def close(self):
        if self._ser and self._ser.is_open:
            self._ser.close()   # 关闭串口, 释放 COM 资源
            self._ser = None

    @property
    def name(self) -> str:
        return f"Serial({self.port}@{self.baudrate})"


class TCPTransport(Transport):
    """TCP 客户端 — 连接 ESP 的 TCP 服务器"""

    def __init__(self, host: str, port: int, timeout: float = 2.0):
        """
        host:    目标 IP, 如 '192.168.4.1' (ESP AP 模式) 或 '127.0.0.1'
        port:    目标 TCP 端口, MagCal 默认 5761
        timeout: 连接/读取超时秒数
        """
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: socket.socket | None = None   # 底层 TCP socket 对象

    def connect(self) -> bool:
        try:
            # AF_INET: IPv4, SOCK_STREAM: TCP (面向连接, 可靠传输)
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(self.timeout)
            # TCP_NODELAY: 关闭 Nagle 算法, 减小延迟 (MAVLink 小包场景)
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock.connect((self.host, self.port))  # 阻塞直到连接或超时
            return True
        except (socket.error, OSError) as e:
            print(f"[TCP] 连接失败: {e}")
            self._sock = None
            return False

    def read(self, size: int = 4096) -> bytes:
        if not self._sock:
            return b""
        try:
            return self._sock.recv(size)  # 阻塞读取, 最多 size 字节
        except socket.timeout:
            return b""   # 超时 = 暂时没有数据, 正常
        except socket.error:
            return b""   # 连接断开等错误

    def write(self, data: bytes) -> int:
        if not self._sock:
            return 0
        return self._sock.send(data)  # 返回实际发送字节数

    def close(self):
        if self._sock:
            self._sock.close()   # 关闭 TCP 连接
            self._sock = None

    @property
    def name(self) -> str:
        return f"TCP({self.host}:{self.port})"


class UDPTransport(Transport):
    """
    UDP — 绑定本地端口接收, 发送到 ESP
    ESP AP 模式: 本机连 ESP 热点, ESP IP = 10.0.0.1
    """

    def __init__(self, remote_host: str, remote_port: int,
                 local_port: int = 0, timeout: float = 0.5):
        """
        remote_host: ESP 的 IP, 如 '10.0.0.1' (AP 模式默认网关)
        remote_port: ESP 的 UDP 端口
        local_port:  本地绑定端口, 0 = 系统自动分配
        timeout:     recvfrom 超时秒数
        """
        self.remote_host = remote_host
        self.remote_port = remote_port
        self.local_port = local_port
        self.timeout = timeout
        self._sock: socket.socket | None = None   # 底层 UDP socket 对象

    def connect(self) -> bool:
        try:
            # AF_INET: IPv4, SOCK_DGRAM: UDP (无连接, 低延迟)
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.settimeout(self.timeout)
            if self.local_port:
                # 绑定固定端口, 让 ESP 能回发数据到已知端口
                self._sock.bind(("0.0.0.0", self.local_port))
            # 发一个空包让 ESP 记住我们的 IP:端口 (UDP 无连接, 需要首包注册)
            self._sock.sendto(b"\x00", (self.remote_host, self.remote_port))
            return True
        except (socket.error, OSError) as e:
            print(f"[UDP] 连接失败: {e}")
            self._sock = None
            return False

    def read(self, size: int = 4096) -> bytes:
        if not self._sock:
            return b""
        try:
            data, _ = self._sock.recvfrom(size)  # 返回 (数据, 来源地址)
            return data
        except socket.timeout:
            return b""   # 超时 = 暂时没有数据
        except socket.error:
            return b""

    def write(self, data: bytes) -> int:
        if not self._sock:
            return 0
        # sendto: 每次发送都指定目标地址 (UDP 无连接)
        return self._sock.sendto(data, (self.remote_host, self.remote_port))

    def close(self):
        if self._sock:
            self._sock.close()   # 关闭 UDP socket
            self._sock = None

    @property
    def name(self) -> str:
        return f"UDP({self.remote_host}:{self.remote_port})"


class BLETransport(Transport):
    """BLE UART (Nordic UART Service) — 连接 ESP32 BLE-UART"""

    # Nordic UART Service (NUS) — BLE 上模拟串口的标准服务
    # 几乎所有 ESP32 BLE-UART 例程都用这组 UUID
    NUS_SERVICE = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"   # 服务 UUID
    NUS_RX_CHAR = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"   # PC→ESP (Write 特征值)
    NUS_TX_CHAR = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"   # ESP→PC (Notify 特征值)

    def __init__(self, address: str = "", device_name: str = "",
                 timeout: float = 10.0):
        """
        address:     BLE MAC 地址, 如 'AA:BB:CC:DD:EE:FF'; 空字符串 = 自动扫描
        device_name: 按名称匹配设备 (当 address 为空时用)
        timeout:     扫描/连接超时秒数
        """
        self.address = address
        self.device_name = device_name
        self.timeout = timeout
        self._buffer = bytearray()       # 接收缓冲区, BLE notify 回调写入
        self._lock = threading.Lock()    # 保护 _buffer 的线程锁
        self._loop: asyncio.AbstractEventLoop | None = None   # asyncio 事件循环
        self._thread: threading.Thread | None = None          # 事件循环线程
        self._client: Any = None         # BleakClient 实例, 延迟导入避免未安装时报错
        self._connected = False

    def _start_loop(self):
        """
        在独立线程运行 asyncio 事件循环
        bleak 库基于 asyncio, 但 tkinter 主线程不能运行 asyncio
        所以用子线程 + 独立 event loop 解决
        """
        self._loop = asyncio.new_event_loop()     # 创建新事件循环
        asyncio.set_event_loop(self._loop)         # 设为当前线程的循环
        self._loop.run_forever()                   # 阻塞, 直到 stop() 被调用

    def _run_async(self, coro):
        """
        从同步代码 (主线程) 调用异步协程 (在子线程的 event loop 执行)
        run_coroutine_threadsafe: 线程安全地把协程提交到另一个线程的事件循环
        future.result(): 阻塞等待结果
        """
        if not self._loop:
            return None
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=self.timeout)

    def connect(self) -> bool:
        try:
            # bleak: 跨平台 BLE 库, 支持 Windows/macOS/Linux
            # 延迟导入: 只在用到 BLE 时才 import, 未安装时其他功能正常
            from bleak import BleakClient, BleakScanner  # type: ignore
        except ImportError:
            print("[BLE] bleak 未安装, 请运行: pip install bleak")
            return False

        # 启动 asyncio 事件循环线程 (daemon=True: 主线程退出时自动结束)
        self._thread = threading.Thread(target=self._start_loop, daemon=True)
        self._thread.start()
        time.sleep(0.1)   # 等事件循环启动完毕

        async def _do_connect():
            """异步连接流程: 扫描 → 匹配 → 连接 → 订阅通知"""
            if not self.address:
                # 未指定地址 → 扫描附近 BLE 设备
                print("[BLE] 正在扫描 BLE 设备...")
                devices = await BleakScanner.discover(timeout=self.timeout)
                target = None
                for d in devices:
                    dname = d.name or ""
                    # 按设备名称模糊匹配 (不区分大小写)
                    if self.device_name and self.device_name.lower() in dname.lower():
                        target = d
                        break
                if not target:
                    # 未匹配到 → 列出所有发现的设备供用户参考
                    print(f"[BLE] 发现 {len(devices)} 个设备:")
                    for d in devices:
                        print(f"  {d.address}  {d.name or '(unnamed)'}")
                    if self.device_name:
                        print(f"[BLE] 未找到名称含 '{self.device_name}' 的设备")
                    return False
                self.address = target.address
                print(f"[BLE] 找到: {target.name} ({target.address})")

            # 建立 GATT 连接
            self._client = BleakClient(self.address)
            await self._client.connect()

            def _on_notify(_sender, data: bytearray):
                """BLE Notify 回调 — ESP→PC 每次发送数据时触发"""
                with self._lock:              # 线程安全: 回调在 asyncio 线程
                    self._buffer.extend(data)  # 追加到缓冲区, 供 read() 取用

            # 订阅 NUS TX 特征值的通知 (ESP→PC 方向)
            await self._client.start_notify(self.NUS_TX_CHAR, _on_notify)
            self._connected = True
            return True

        try:
            return self._run_async(_do_connect())  # type: ignore[return-value]
        except Exception as e:
            print(f"[BLE] 连接失败: {e}")
            return False

    def read(self, size: int = 4096) -> bytes:
        """从缓冲区取数据 (线程安全), 由 notify 回调异步写入"""
        with self._lock:
            chunk = bytes(self._buffer[:size])   # 取前 size 字节
            del self._buffer[:size]              # 从缓冲区移除已取走的部分
        return chunk

    def write(self, data: bytes) -> int:
        """向 ESP 发送数据 (PC→ESP 方向, 写 NUS RX 特征值)"""
        if not self._connected or not self._client:
            return 0

        async def _do_write():
            mtu = 20  # 保守 MTU (BLE 4.0 默认 20 字节), 实际协商后可能更大
            # 按 MTU 分片发送, 确保不超过 BLE 单次写入上限
            for i in range(0, len(data), mtu):
                await self._client.write_gatt_char(
                    self.NUS_RX_CHAR, data[i:i + mtu],
                    response=False)    # response=False: Write Without Response, 更快
            return len(data)

        try:
            return self._run_async(_do_write())  # type: ignore[return-value]
        except Exception:
            return 0

    def close(self):
        """断开 BLE 连接, 停止事件循环, 等待线程结束"""
        if self._client and self._connected:
            try:
                self._run_async(self._client.disconnect())  # 断开 GATT 连接
            except Exception:
                pass
        self._connected = False
        if self._loop:
            # 线程安全地停止事件循环
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=2.0)   # 等待事件循环线程退出
        self._client = None

    @property
    def name(self) -> str:
        addr = self.address or self.device_name or "scanning"
        return f"BLE({addr})"

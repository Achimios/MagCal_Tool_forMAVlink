"""
transport.py — 统一连接接口
支持: TCP / UDP / Serial (含蓝牙虚拟串口 SPP)
所有 transport 实现同一接口: connect(), read(), write(), close()
"""

import socket
import serial
import time
import threading
import asyncio
from abc import ABC, abstractmethod
from typing import Any


class Transport(ABC):
    """基类 — 所有连接方式的统一接口"""

    @abstractmethod
    def connect(self) -> bool:
        ...

    @abstractmethod
    def read(self, size: int = 4096) -> bytes:
        ...

    @abstractmethod
    def write(self, data: bytes) -> int:
        ...

    @abstractmethod
    def close(self):
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


class SerialTransport(Transport):
    """串口 / SPP 蓝牙虚拟串口 (COM 口都走这里)"""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.1):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser: serial.Serial | None = None

    def connect(self) -> bool:
        try:
            self._ser = serial.Serial(
                self.port, self.baudrate,
                timeout=self.timeout,
                write_timeout=1.0
            )
            time.sleep(0.1)  # 等串口稳定
            return True
        except serial.SerialException as e:
            print(f"[Serial] 连接失败: {e}")
            return False

    def read(self, size: int = 4096) -> bytes:
        if not self._ser:
            return b""
        try:
            return self._ser.read(self._ser.in_waiting or 1)
        except serial.SerialException:
            return b""

    def write(self, data: bytes) -> int:
        if not self._ser:
            return 0
        return self._ser.write(data)  # type: ignore[return-value]

    def close(self):
        if self._ser and self._ser.is_open:
            self._ser.close()
            self._ser = None

    @property
    def name(self) -> str:
        return f"Serial({self.port}@{self.baudrate})"


class TCPTransport(Transport):
    """TCP 客户端 — 连接 ESP 的 TCP 服务器"""

    def __init__(self, host: str, port: int, timeout: float = 2.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: socket.socket | None = None

    def connect(self) -> bool:
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(self.timeout)
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock.connect((self.host, self.port))
            return True
        except (socket.error, OSError) as e:
            print(f"[TCP] 连接失败: {e}")
            self._sock = None
            return False

    def read(self, size: int = 4096) -> bytes:
        if not self._sock:
            return b""
        try:
            return self._sock.recv(size)
        except socket.timeout:
            return b""
        except socket.error:
            return b""

    def write(self, data: bytes) -> int:
        if not self._sock:
            return 0
        return self._sock.send(data)

    def close(self):
        if self._sock:
            self._sock.close()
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
        self.remote_host = remote_host
        self.remote_port = remote_port
        self.local_port = local_port
        self.timeout = timeout
        self._sock: socket.socket | None = None

    def connect(self) -> bool:
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.settimeout(self.timeout)
            if self.local_port:
                self._sock.bind(("0.0.0.0", self.local_port))
            # 发一个空包让 ESP 记住我们的 IP (UDP 配对)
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
            data, _ = self._sock.recvfrom(size)
            return data
        except socket.timeout:
            return b""
        except socket.error:
            return b""

    def write(self, data: bytes) -> int:
        if not self._sock:
            return 0
        return self._sock.sendto(data, (self.remote_host, self.remote_port))

    def close(self):
        if self._sock:
            self._sock.close()
            self._sock = None

    @property
    def name(self) -> str:
        return f"UDP({self.remote_host}:{self.remote_port})"


class BLETransport(Transport):
    """BLE UART (Nordic UART Service) — 连接 ESP32 BLE-UART"""

    # Nordic UART Service UUIDs (ESP32 常用)
    NUS_SERVICE = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
    NUS_RX_CHAR = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"  # PC→ESP (Write)
    NUS_TX_CHAR = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"  # ESP→PC (Notify)

    def __init__(self, address: str = "", device_name: str = "",
                 timeout: float = 10.0):
        self.address = address
        self.device_name = device_name
        self.timeout = timeout
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client: Any = None  # BleakClient, 延迟导入
        self._connected = False

    def _start_loop(self):
        """在独立线程运行 asyncio 事件循环 (bleak 需要)"""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run_async(self, coro):
        """同步等待异步协程完成"""
        if not self._loop:
            return None
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=self.timeout)

    def connect(self) -> bool:
        try:
            from bleak import BleakClient, BleakScanner  # type: ignore
        except ImportError:
            print("[BLE] bleak 未安装, 请运行: pip install bleak")
            return False

        # 启动 asyncio 事件循环线程
        self._thread = threading.Thread(target=self._start_loop, daemon=True)
        self._thread.start()
        time.sleep(0.1)

        async def _do_connect():
            if not self.address:
                print("[BLE] 正在扫描 BLE 设备...")
                devices = await BleakScanner.discover(timeout=self.timeout)
                target = None
                for d in devices:
                    dname = d.name or ""
                    if self.device_name and self.device_name.lower() in dname.lower():
                        target = d
                        break
                if not target:
                    print(f"[BLE] 发现 {len(devices)} 个设备:")
                    for d in devices:
                        print(f"  {d.address}  {d.name or '(unnamed)'}")
                    if self.device_name:
                        print(f"[BLE] 未找到名称含 '{self.device_name}' 的设备")
                    return False
                self.address = target.address
                print(f"[BLE] 找到: {target.name} ({target.address})")

            self._client = BleakClient(self.address)
            await self._client.connect()

            def _on_notify(_sender, data: bytearray):
                with self._lock:
                    self._buffer.extend(data)

            await self._client.start_notify(self.NUS_TX_CHAR, _on_notify)
            self._connected = True
            return True

        try:
            return self._run_async(_do_connect())  # type: ignore[return-value]
        except Exception as e:
            print(f"[BLE] 连接失败: {e}")
            return False

    def read(self, size: int = 4096) -> bytes:
        with self._lock:
            chunk = bytes(self._buffer[:size])
            del self._buffer[:size]
        return chunk

    def write(self, data: bytes) -> int:
        if not self._connected or not self._client:
            return 0

        async def _do_write():
            mtu = 20  # 保守 MTU, 实际可能更大
            for i in range(0, len(data), mtu):
                await self._client.write_gatt_char(
                    self.NUS_RX_CHAR, data[i:i + mtu], response=False)
            return len(data)

        try:
            return self._run_async(_do_write())  # type: ignore[return-value]
        except Exception:
            return 0

    def close(self):
        if self._client and self._connected:
            try:
                self._run_async(self._client.disconnect())
            except Exception:
                pass
        self._connected = False
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=2.0)
        self._client = None

    @property
    def name(self) -> str:
        addr = self.address or self.device_name or "scanning"
        return f"BLE({addr})"

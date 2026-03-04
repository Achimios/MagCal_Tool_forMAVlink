"""
virtual_serial.py — 虚拟串口桥接
方案 A: com0com 虚拟串口对 (推荐, 最稳定)
方案 B: RFC 2217 (pyserial 内置, 但 MotionCal 不支持)

实际用法:
  1. 安装 com0com, 创建一对虚拟串口 (如 COM10 <-> COM11)
  2. 本工具写 COM10
  3. MotionCal 打开 COM11
"""

import serial
import time


class VirtualSerialBridge:
    """向虚拟串口写 MotionCal 格式数据"""

    def __init__(self, port: str, baudrate: int = 115200):
        """
        port: com0com 创建的其中一个端口 (本工具写这端)
              e.g. "COM10"  → MotionCal 要打开对端 "COM11"
        """
        self.port = port
        self.baudrate = baudrate
        self._ser: serial.Serial | None = None
        self._count = 0

    def open(self) -> bool:
        try:
            self._ser = serial.Serial(
                self.port, self.baudrate,
                timeout=0.1,
                write_timeout=1.0,
                rtscts=False,
                dsrdtr=False
            )
            time.sleep(0.05)
            print(f"[VSerial] 已打开 {self.port} @ {self.baudrate}")
            print(f"[VSerial] 请在 MotionCal 中打开对端串口")
            return True
        except serial.SerialException as e:
            print(f"[VSerial] 打开 {self.port} 失败: {e}")
            print(f"[VSerial] 请确认已安装 com0com 并创建虚拟串口对")
            return False

    def write_line(self, line: str) -> bool:
        """写一行 MotionCal 数据 (含换行)"""
        if not self._ser or not self._ser.is_open:
            return False
        try:
            self._ser.write(line.encode("ascii"))
            self._count += 1
            return True
        except serial.SerialException:
            return False

    def write_lines(self, lines: list[str]) -> int:
        """批量写多行, 返回成功条数"""
        ok = 0
        for line in lines:
            if self.write_line(line):
                ok += 1
        return ok

    def close(self):
        if self._ser and self._ser.is_open:
            self._ser.close()
            self._ser = None
            print(f"[VSerial] 已关闭 {self.port}")

    @property
    def count(self) -> int:
        return self._count


def list_serial_ports() -> list[str]:
    """列出系统上可用的串口"""
    import serial.tools.list_ports
    ports = serial.tools.list_ports.comports()
    return [p.device for p in sorted(ports, key=lambda x: x.device)]


def print_serial_ports():
    """打印可用串口列表"""
    ports = list_serial_ports()
    if not ports:
        print("  (无可用串口)")
        print("  请安装 com0com 创建虚拟串口对:")
        print("  https://sourceforge.net/projects/com0com/")
    else:
        for p in ports:
            print(f"  {p}")

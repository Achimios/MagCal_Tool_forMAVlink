"""
mag_extract.py — MAVLink 解析 + 磁力计数据提取
从 transport 读到 raw bytes → pymavlink 解析 → 提取 RAW_IMU / SCALED_IMU 的 mag 字段
输出 MotionCal 格式: "Raw:ax,ay,az,gx,gy,gz,mx,my,mz\n"
"""

from pymavlink import mavutil
from pymavlink.dialects.v20 import common as mavlink2


class MagExtractor:
    """
    状态机: 喂入 bytes → 输出 MotionCal raw 行
    内部用 pymavlink 增量解析 MAVLink 帧
    """

    # 支持的消息 ID
    MSG_RAW_IMU = "RAW_IMU"            # #27  xacc yacc zacc xgyro ygyro zgyro xmag ymag zmag
    MSG_SCALED_IMU = "SCALED_IMU"      # #26  同上但 scaled
    MSG_SCALED_IMU2 = "SCALED_IMU2"    # #116 第二套 IMU
    MSG_SCALED_IMU3 = "SCALED_IMU3"    # #129 第三套 IMU

    SUPPORTED = {MSG_RAW_IMU, MSG_SCALED_IMU, MSG_SCALED_IMU2, MSG_SCALED_IMU3}

    def __init__(self, use_acc_gyro: bool = False, compass_id: int = 0):
        """
        use_acc_gyro: True = 也输出加速度计/陀螺仪真实值; False = 全填 0
        compass_id:   0 = RAW_IMU / SCALED_IMU (主磁力计)
                      1 = SCALED_IMU2
                      2 = SCALED_IMU3
        """
        self.use_acc_gyro = use_acc_gyro
        self.compass_id = compass_id
        self._mav = mavlink2.MAVLink(self, robust_parsing=True)  # type: ignore[call-arg]
        self._mav.robust_parsing = True
        self._mav.srcSystem = 255   # GCS system ID, 飞控默认接受
        self._mav.srcComponent = 0
        self._count = 0

        # 根据 compass_id 选对应消息
        self._target_msgs: set[str] = set()
        if compass_id == 0:
            self._target_msgs = {self.MSG_RAW_IMU, self.MSG_SCALED_IMU}
        elif compass_id == 1:
            self._target_msgs = {self.MSG_SCALED_IMU2}
        elif compass_id == 2:
            self._target_msgs = {self.MSG_SCALED_IMU3}

    # pymavlink 回调 — MAVLink 类构造时要求一个可 write 的对象
    def write(self, buf: bytes):
        pass

    def parse(self, raw_bytes: bytes) -> list[str]:
        """
        喂入原始字节, 返回 MotionCal 格式行列表
        每行: "Raw:ax,ay,az,gx,gy,gz,mx,my,mz\n"
        """
        lines: list[str] = []
        try:
            msgs = self._mav.parse_buffer(raw_bytes)
        except Exception:
            return lines

        if msgs is None:
            return lines

        for msg in msgs:
            msg_type = msg.get_type()
            if msg_type not in self._target_msgs:
                continue

            # 提取 mag (所有这些消息都有 xmag ymag zmag)
            mx = msg.xmag   # type: ignore[attr-defined]
            my = msg.ymag   # type: ignore[attr-defined]
            mz = msg.zmag   # type: ignore[attr-defined]

            if self.use_acc_gyro:
                ax = msg.xacc   # type: ignore[attr-defined]
                ay = msg.yacc   # type: ignore[attr-defined]
                az = msg.zacc   # type: ignore[attr-defined]
                gx = msg.xgyro  # type: ignore[attr-defined]
                gy = msg.ygyro  # type: ignore[attr-defined]
                gz = msg.zgyro  # type: ignore[attr-defined]
            else:
                ax = ay = az = gx = gy = gz = 0

            line = f"Raw:{ax},{ay},{az},{gx},{gy},{gz},{mx},{my},{mz}\n"
            lines.append(line)
            self._count += 1

        return lines

    def parse_mag(self, raw_bytes: bytes) -> list[tuple[float, float, float]]:
        """
        解析原始字节, 返回磁力计数值列表 [(mx, my, mz), ...]
        直接返回数值, 用于校准计算 (区别于 parse() 返回 MotionCal 格式字符串)
        """
        results: list[tuple[float, float, float]] = []
        try:
            msgs = self._mav.parse_buffer(raw_bytes)
        except Exception:
            return results
        if msgs is None:
            return results
        for msg in msgs:
            if msg.get_type() not in self._target_msgs:
                continue
            mx = float(msg.xmag)   # type: ignore[attr-defined]
            my = float(msg.ymag)   # type: ignore[attr-defined]
            mz = float(msg.zmag)   # type: ignore[attr-defined]
            results.append((mx, my, mz))
            self._count += 1
        return results

    @property
    def count(self) -> int:
        return self._count

    def request_data_stream(self, transport) -> None:
        """
        向飞控请求 RAW_IMU 数据流 — 加快数据发送速率
        发送 REQUEST_DATA_STREAM 消息
        """
        # stream_id=1 = RAW_SENSORS (含 RAW_IMU)
        # 组装 REQUEST_DATA_STREAM 消息
        msg = self._mav.request_data_stream_send(
            target_system=1,        # 飞控 sysid, 一般是1
            target_component=1,     # 飞控 compid
            req_stream_id=1,        # RAW_SENSORS
            req_message_rate=50,    # 50 Hz
            start_stop=1            # 1 = start
        )
        # request_data_stream_send 直接调用 write(), 我们重写了 write()
        # 所以需要手动发送
        try:
            packed = self._mav.request_data_stream_encode(
                target_system=1,
                target_component=1,
                req_stream_id=1,
                req_message_rate=50,
                start_stop=1
            ).pack(self._mav)
            transport.write(packed)
            print("[MAVLink] 已发送 REQUEST_DATA_STREAM (RAW_SENSORS @ 50Hz)")
        except Exception as e:
            print(f"[MAVLink] 发送数据流请求失败: {e}")

    def request_message_interval(self, transport, msg_id: int = 27, interval_us: int = 20000) -> None:
        """
        MAVLink v2 方式请求特定消息频率
        msg_id=27 → RAW_IMU, interval_us=20000 → 50Hz
        """
        try:
            packed = self._mav.command_long_encode(
                target_system=1,
                target_component=1,
                command=mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                confirmation=0,
                param1=float(msg_id),           # 消息 ID
                param2=float(interval_us),      # 间隔 (微秒)
                param3=0, param4=0, param5=0, param6=0, param7=0
            ).pack(self._mav)
            transport.write(packed)
            print(f"[MAVLink] 已请求消息 #{msg_id} 间隔 {interval_us}us ({1e6/interval_us:.0f}Hz)")
        except Exception as e:
            print(f"[MAVLink] SET_MESSAGE_INTERVAL 失败: {e}")

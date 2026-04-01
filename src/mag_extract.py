"""
mag_extract.py — MAVLink 解析 + 磁力计数据提取
从 transport 读到 raw bytes → pymavlink 解析 → 提取 RAW_IMU / SCALED_IMU 的 mag 字段
输出 MotionCal 格式: "Raw:ax,ay,az,gx,gy,gz,mx,my,mz\n"
"""

from pymavlink import mavutil           # pymavlink: MAVLink 协议解析库, mavutil 提供常量/工具
from pymavlink.dialects.v20 import common as mavlink2  # MAVLink v2 协议方言 (=消息定义)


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
                      1 = SCALED_IMU2 (第二套 IMU)
                      2 = SCALED_IMU3 (第三套 IMU)
        """
        self.use_acc_gyro = use_acc_gyro
        self.compass_id = compass_id

        # 创建 MAVLink 解析器. 第一个参数 self 是 "file-like" 对象 (pymavlink 要求有 write 方法)
        # robust_parsing=True: 即使字节流中有垃圾数据也能继续解析
        self._mav = mavlink2.MAVLink(self, robust_parsing=True)  # type: ignore[call-arg]
        self._mav.robust_parsing = True
        self._mav.srcSystem = 255   # GCS system ID (255 = 地面站, 飞控默认接受)
        self._mav.srcComponent = 0  # 组件 ID 0 = 未指定
        self._count = 0             # 累计解析成功的磁力计数据点数

        # 根据 compass_id 选择对应的 MAVLink 消息类型
        # ArduPilot 用不同消息区分多套 IMU (主/副/第三)
        self._target_msgs: set[str] = set()
        if compass_id == 0:
            self._target_msgs = {self.MSG_RAW_IMU, self.MSG_SCALED_IMU}
        elif compass_id == 1:
            self._target_msgs = {self.MSG_SCALED_IMU2}
        elif compass_id == 2:
            self._target_msgs = {self.MSG_SCALED_IMU3}

    def write(self, buf: bytes):
        """
        pymavlink 回调 — MAVLink 类构造时要求第一个参数有 write() 方法.
        当 MAVLink 内部需要 "send" 时调用此方法.
        我们只做解析不做发送, 所以留空.
        """
        pass

    def parse(self, raw_bytes: bytes) -> list[str]:
        """
        喂入原始字节, 返回 MotionCal 格式行列表
        每行: "Raw:ax,ay,az,gx,gy,gz,mx,my,mz\n"
        """
        lines: list[str] = []
        try:
            # parse_buffer(): 增量解析 — 内部维护状态机, 跨调用续接上次未完成的帧
            # 返回解析出的消息列表 (MAVLink_message[]), 无消息时返回 None
            msgs = self._mav.parse_buffer(raw_bytes)
        except Exception:
            return lines   # 解析异常时返回空列表, 不崩溃

        if msgs is None:
            return lines   # 没有完整帧 (字节可能是半个帧, 等下次续接)

        for msg in msgs:
            msg_type = msg.get_type()   # 消息类型字符串, 如 "RAW_IMU"
            if msg_type not in self._target_msgs:
                continue   # 跳过非目标消息 (心跳/GPS/态势等)

            # 提取 mag (所有 IMU 消息都有 xmag/ymag/zmag 字段)
            mx = msg.xmag   # type: ignore[attr-defined]  # 单位: mGauss
            my = msg.ymag   # type: ignore[attr-defined]
            mz = msg.zmag   # type: ignore[attr-defined]

            if self.use_acc_gyro:
                # 提取加速度计和陀螺仪 (单位: mg 和 mrad/s)
                ax = msg.xacc   # type: ignore[attr-defined]
                ay = msg.yacc   # type: ignore[attr-defined]
                az = msg.zacc   # type: ignore[attr-defined]
                gx = msg.xgyro  # type: ignore[attr-defined]
                gy = msg.ygyro  # type: ignore[attr-defined]
                gz = msg.zgyro  # type: ignore[attr-defined]
            else:
                ax = ay = az = gx = gy = gz = 0  # 校准只需 mag, 其他填 0

            # MotionCal 格式: "Raw:ax,ay,az,gx,gy,gz,mx,my,mz\n"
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
            # float() 确保类型统一 (原始可能是 int16)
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
        # MAVLink v1 方式请求数据流
        # stream_id=1 = RAW_SENSORS (包含 RAW_IMU 消息)
        # 注意: request_data_stream_send() 会通过 self.write() 发送
        # 但我们的 write() 是空的, 所以用 encode().pack() 手动发送
        try:
            # encode: 构建消息对象; pack: 序列化为字节流 (含帧头+CRC)
            packed = self._mav.request_data_stream_encode(
                target_system=1,        # 飞控 sysid (默认 1)
                target_component=1,     # 飞控 compid (默认 1)
                req_stream_id=1,        # RAW_SENSORS 流 ID
                req_message_rate=50,    # 请求 50Hz 发送频率
                start_stop=1            # 1=开始, 0=停止
            ).pack(self._mav)
            transport.write(packed)  # 通过传输层发送字节流
            print("[MAVLink] 已发送 REQUEST_DATA_STREAM (RAW_SENSORS @ 50Hz)")
        except Exception as e:
            print(f"[MAVLink] 发送数据流请求失败: {e}")

    def request_message_interval(self, transport, msg_id: int = 27, interval_us: int = 20000) -> None:
        """
        MAVLink v2 方式请求特定消息频率
        msg_id=27 → RAW_IMU, interval_us=20000 → 50Hz
        """
        try:
            # MAVLink v2 方式: 用 COMMAND_LONG 发送 MAV_CMD_SET_MESSAGE_INTERVAL
            # 比 REQUEST_DATA_STREAM 更精确 — 可指定单个消息类型和精确频率
            packed = self._mav.command_long_encode(
                target_system=1,            # 飞控 sysid
                target_component=1,         # 飞控 compid
                command=mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,  # 命令编号 511
                confirmation=0,             # 首次发送, 不是重试
                param1=float(msg_id),       # 目标消息 ID (27=RAW_IMU)
                param2=float(interval_us),  # 发送间隔 (微秒, 20000=50Hz)
                param3=0, param4=0, param5=0, param6=0, param7=0  # 未用参数
            ).pack(self._mav)
            transport.write(packed)  # 通过传输层发送
            print(f"[MAVLink] 已请求消息 #{msg_id} 间隔 {interval_us}us ({1e6/interval_us:.0f}Hz)")
        except Exception as e:
            print(f"[MAVLink] SET_MESSAGE_INTERVAL 失败: {e}")

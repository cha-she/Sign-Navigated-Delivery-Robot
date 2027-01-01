"""Talks to the Kobuki base (the wheels) over its USB cable. Plain Python, needs only pyserial.

    from robot.kobuki import Kobuki
    robot = Kobuki()
    robot.start()
    robot.drive(0.10, 0.0)      # metres per second forward, radians per second turning (positive = left)
    ...
    robot.stop()

Safety built in:
- drive() must be called again at least every 0.5 s. If the program hangs, the wheels stop.
- A pressed bumper, a lifted wheel or a floor edge (cliff) stops forward motion whatever the program asks.
"""
import glob
import struct
import threading
import time

WHEEL_DISTANCE_M = 0.230            # between the two wheels
METRES_PER_TICK = 0.0000852920905   # one step of a wheel encoder
MAX_SPEED_M_S = 0.50
MAX_TURN_RAD_S = 1.50
COMMAND_TIMEOUT_S = 0.5             # no new drive() for this long -> stop
SEND_EVERY_S = 0.05                 # the base itself stops if it hears nothing for 0.6 s


def find_port():
    """Finds the Kobuki's USB cable: a COM port on Windows (FTDI chip, serial number starting with KOBUKI),
    /dev/ttyUSB... on Linux."""
    try:
        from serial.tools import list_ports
        ports = list(list_ports.comports())
        for port in ports:
            if 'KOBUKI' in (port.serial_number or '').upper() or 'KOBUKI' in (port.hwid or '').upper():
                return port.device
        for port in ports:
            if port.vid == 0x0403 and port.pid == 0x6001:          # the FTDI chip the Kobuki uses
                return port.device
    except ImportError:
        pass
    found = sorted(glob.glob('/dev/serial/by-id/*Kobuki*')) or sorted(glob.glob('/dev/ttyUSB*'))
    return found[0] if found else None


def drive_packet(speed_m_s, turn_rad_s):
    """The bytes that tell the base to move. Speed in metres per second, turn in radians per second."""
    speed_m_s = max(-MAX_SPEED_M_S, min(MAX_SPEED_M_S, speed_m_s))
    turn_rad_s = max(-MAX_TURN_RAD_S, min(MAX_TURN_RAD_S, turn_rad_s))
    if abs(turn_rad_s) < 0.0001:                       # straight
        speed, radius = 1000 * speed_m_s, 0
    else:
        radius = 1000 * speed_m_s / turn_rad_s         # in millimetres
        if abs(speed_m_s) < 0.0001 or abs(radius) <= 1:   # turning on the spot
            speed, radius = 1000 * WHEEL_DISTANCE_M * turn_rad_s / 2, 1
        elif radius > 0:
            speed = (radius + 1000 * WHEEL_DISTANCE_M / 2) * turn_rad_s
        else:
            speed = (radius - 1000 * WHEEL_DISTANCE_M / 2) * turn_rad_s
    speed = int(max(-32768, min(32767, round(speed))))
    radius = int(max(-32768, min(32767, round(radius))))
    payload = bytes([0x01, 0x04]) + struct.pack('<hh', speed, radius)
    checksum = len(payload)
    for byte in payload:
        checksum ^= byte
    return bytes([0xAA, 0x55, len(payload)]) + payload + bytes([checksum])


class PacketReader:
    """Cuts the stream of bytes from the base into packets and keeps only the ones that arrived undamaged."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer += data
        packets = []
        while True:
            start = self.buffer.find(b'\xAA\x55')
            if start < 0:
                del self.buffer[:-1]                   # keep one byte: it may be the first half of a header
                break
            del self.buffer[:start]
            if len(self.buffer) < 3:
                break
            length = self.buffer[2]
            if len(self.buffer) < 3 + length + 1:
                break
            payload = bytes(self.buffer[3:3 + length])
            checksum = length
            for byte in payload:
                checksum ^= byte
            if checksum == self.buffer[3 + length]:
                packets.append(payload)
                del self.buffer[:3 + length + 1]
            else:
                del self.buffer[:2]                    # damaged: look for the next header
        return packets


class Kobuki:
    def __init__(self, port=None, connection=None, listen_only=False):
        """`connection` is only for tests. `listen_only` reads the sensors and never sends a wheel command."""
        self.listen_only = listen_only
        if connection is None:
            import serial                              # pyserial
            port = port or find_port()
            if port is None:
                raise RuntimeError('Cannot find the Kobuki. Is its USB cable plugged into this computer?')
            connection = serial.Serial(port, 115200, timeout=0.02)
        self.port = port
        self._connection = connection
        self._reader = PacketReader()
        self._lock = threading.Lock()
        self._wanted = (0.0, 0.0)
        self._wanted_time = 0.0
        self._last_data_time = 0.0
        self._sensors = {'bumper': 0, 'wheel_drop': 0, 'cliff': 0, 'battery_v': None, 'charger': 0,
                         'left_ticks': None, 'right_ticks': None}
        self._distance_m = 0.0
        self._heading_deg = None           # gyro heading since start, in degrees, positive = turned left
        self._last_gyro_deg = None
        self._running = False
        self._thread = None

    # ---- what the driving program uses ----

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def drive(self, speed_m_s, turn_rad_s=0.0):
        """Ask for a speed. Call it again at least every 0.5 s, or the wheels stop."""
        with self._lock:
            self._wanted = (float(speed_m_s), float(turn_rad_s))
            self._wanted_time = time.monotonic()

    def stop(self):
        """Stop the wheels now and end the connection."""
        with self._lock:
            self._wanted = (0.0, 0.0)
            self._wanted_time = 0.0
        if self._thread:
            self._running = False
            self._thread.join(timeout=1)
        try:
            if not self.listen_only:
                self._connection.write(drive_packet(0.0, 0.0))
            self._connection.close()
        except Exception:
            pass

    def connected(self):
        """True while the base keeps sending its sensor data (it does that 50 times a second when switched on)."""
        with self._lock:
            return time.monotonic() - self._last_data_time < 0.5

    def hazard(self):
        """A reason why the robot must not go forward, or None."""
        with self._lock:
            sensors = dict(self._sensors)
            fresh = time.monotonic() - self._last_data_time < 0.5
        if not fresh:
            return 'the robot base sends no data'
        if sensors['wheel_drop']:
            return 'a wheel is off the floor'
        if sensors['cliff']:
            return 'floor edge under the robot'
        if sensors['bumper']:
            return 'bumper pressed'
        return None

    def sensors(self):
        with self._lock:
            result = dict(self._sensors)
            result['distance_m'] = round(self._distance_m, 3)
            result['heading_deg'] = None if self._heading_deg is None else round(self._heading_deg, 2)
        return result

    def distance(self):
        """Metres driven since start (forward adds, backward subtracts), from the wheel encoders."""
        with self._lock:
            return self._distance_m

    def heading(self):
        """Degrees turned since start, from the base's gyro. Positive = turned left. Keeps counting past 360.
        None until the first gyro reading arrives."""
        with self._lock:
            return self._heading_deg

    # ---- background work ----

    def _loop(self):
        next_send = 0.0
        while self._running:
            try:
                data = self._connection.read(256)
            except Exception:
                data = b''
                time.sleep(0.05)
            if data:
                for payload in self._reader.feed(data):
                    self._read_packet(payload)
            now = time.monotonic()
            if not self.listen_only and now >= next_send:
                next_send = now + SEND_EVERY_S
                with self._lock:
                    speed, turn = self._wanted
                    if now - self._wanted_time > COMMAND_TIMEOUT_S:
                        speed, turn = 0.0, 0.0             # the program stopped asking: stop the wheels
                if speed >= 0 and self.hazard():
                    speed, turn = 0.0, 0.0                 # never push forward into a hazard
                try:
                    self._connection.write(drive_packet(speed, turn))
                except Exception:
                    pass

    def _read_packet(self, payload):
        position = 0
        while position + 2 <= len(payload):
            kind, size = payload[position], payload[position + 1]
            part = payload[position + 2:position + 2 + size]
            position += 2 + size
            if kind == 0x01 and len(part) >= 15:           # basic sensor data
                (_stamp, bumper, wheel_drop, cliff, left, right, _lp, _rp, _button, charger, battery,
                 _over) = struct.unpack('<HBBBHHbbBBBB', part[:15])
                with self._lock:
                    old_left, old_right = self._sensors['left_ticks'], self._sensors['right_ticks']
                    if old_left is not None:
                        moved_left = (left - old_left + 32768) % 65536 - 32768     # the counter wraps round
                        moved_right = (right - old_right + 32768) % 65536 - 32768
                        self._distance_m += (moved_left + moved_right) / 2 * METRES_PER_TICK
                    self._sensors.update(bumper=bumper, wheel_drop=wheel_drop, cliff=cliff, charger=charger,
                                         battery_v=battery / 10.0, left_ticks=left, right_ticks=right)
                    self._last_data_time = time.monotonic()
            elif kind == 0x04 and len(part) >= 4:          # gyro: heading in hundredths of a degree
                angle = struct.unpack('<h', part[:2])[0] / 100.0
                with self._lock:
                    if self._last_gyro_deg is None:
                        self._heading_deg = 0.0
                    else:
                        step = (angle - self._last_gyro_deg + 180.0) % 360.0 - 180.0   # it wraps at +-180
                        self._heading_deg += step
                    self._last_gyro_deg = angle

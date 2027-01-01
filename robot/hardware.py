"""Connects the real hardware (Kobuki base + Astra camera) to the navigator's simple needs:
look() for signs, blocked() and scan() for obstacles, and the robot itself.
"""
import time

from .astra import Astra
from .detector import ObstacleDetector
from .kobuki import Kobuki
from settings import Settings
from .signs import SignReader


class Hardware:
    def __init__(self, settings=None, dry=False, obstacles=True, need_robot=True):
        self.s = settings or Settings()
        self.dry = dry
        self.use_obstacles = obstacles
        self.camera = Astra(colour=True, depth=obstacles, ir_gain=self.s.ir_gain if obstacles else None)
        self.reader = SignReader(self.s)
        self.detector = ObstacleDetector(self.s)
        self.robot = None
        if need_robot:
            self.robot = Kobuki(listen_only=dry)
            self.robot.start()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and (not self.robot.connected() or self.robot.heading() is None):
                time.sleep(0.05)
            if not self.robot.connected():
                self.close()
                raise RuntimeError('The Kobuki sends nothing. Switch it on (switch on its side) and try again.')
        self.picture = None              # newest colour picture, for the window
        self.signs = []                  # signs in it
        self._colour_time = 0.0
        self._depth_time = 0.0
        self._scan_time = 0.0
        self._blocked = (True, 'starting')

    def wait_for_camera(self, seconds=5.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.camera.read_colour() is not None and (not self.use_obstacles or self.camera.read_depth() is not None):
                return True
            time.sleep(0.05)
        return False

    def look(self):
        """Signs in the newest colour picture, or None if no new picture arrived since the last call."""
        picture, when = self.camera.colour_with_time()
        if picture is None or when == self._colour_time:
            return None
        self._colour_time = when
        self.picture = picture
        self.signs = self.reader.read(picture)
        return self.signs

    def blocked(self):
        """(True/False, reason) from the depth camera. Each new depth picture is counted once."""
        if not self.use_obstacles:
            return False, 'obstacle stop switched off'
        depth, when = self.camera.depth_with_time()
        if depth is None or time.monotonic() - when > self.s.max_frame_age_s:
            self._blocked = (True, 'the depth camera sends no pictures')
            return self._blocked
        if when != self._depth_time:
            self._depth_time = when
            is_blocked = self.detector.update(depth, when)
            self._blocked = (is_blocked, self.detector.reason)
        return self._blocked

    def scan(self):
        """Where the things in the newest depth picture are (detector.scan), or None if there is no new picture."""
        if not self.use_obstacles:
            return None
        depth, when = self.camera.depth_with_time()
        if depth is None or when == self._scan_time:
            return None
        self._scan_time = when
        return self.detector.scan(depth)

    def close(self):
        if self.robot is not None:
            self.robot.stop()
        self.camera.close()

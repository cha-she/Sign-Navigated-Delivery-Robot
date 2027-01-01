"""Decides from one depth picture whether the robot's path is blocked.

A depth picture is a grid of numbers. Each number is the distance, in millimetres, from the camera to whatever that
pixel sees. 0 means "no reading" (too close, too far, or a surface the camera cannot see).

The idea: imagine a box in front of the robot, as wide and as tall as the robot. If enough pixels land inside that
box closer than the stop distance, the path is blocked. The floor and the guide line are below the box, so they
never trigger a stop.

"No reading" in front is ambiguous. It can mean something closer than the camera can measure (about 0.45 m), but
it also comes from things that are simply far away (an open hall), dark (black clothes, the black ink of a
sign) or shiny (glass, a bright window). Tests on the real robot showed the second kind stopping it again and
again for nothing. So "no reading" counts as "too close" only if something was MEASURED close in front just
before (it came closer and dropped below the camera's range), and it stays that way while the reading is still
missing. Something that appears closer than 0.45 m without passing through the measurable range first is left
to the bumper.
"""
import math
import time

import numpy as np

from settings import Settings


class ObstacleDetector:
    def __init__(self, settings=None):
        self.s = settings or Settings()
        s = self.s
        # For every pixel, work out which way it looks. Done once, reused for every picture.
        fx = (s.width / 2) / math.tan(math.radians(s.hfov_deg / 2))
        fy = (s.height / 2) / math.tan(math.radians(s.vfov_deg / 2))
        u = np.arange(s.width) - (s.width - 1) / 2
        v = np.arange(s.height) - (s.height - 1) / 2
        self.kx = (u / fx)[None, :].astype(np.float32)          # sideways per metre of depth (right is positive)
        self.ky = (v / fy)[:, None].astype(np.float32)          # downwards per metre of depth
        tilt = math.radians(s.camera_tilt_deg)
        self.cos_t, self.sin_t = math.cos(tilt), math.sin(tilt)
        self.half_width = s.robot_width_m / 2 + s.side_margin_m

        # The pixels that look into the robot's path at the stop distance. Used for the "too close to see" check.
        z = np.float32(s.stop_distance_m)
        forward, height, side = self._position(np.full((s.height, s.width), z, dtype=np.float32))
        self.path_window = (np.abs(side) <= self.half_width) & (height >= s.floor_clearance_m) & (height <= s.robot_height_m)

        # For the "too close to see" check, leave out the pixels that look down at the floor. A shiny floor
        # sends the camera's infrared light away and gives no reading, which must not count as "something
        # close". Only pixels that would not reach the floor within the camera's range are used (the ones at
        # or above the horizon). Anything that suddenly appears very close in front is tall enough to cover them.
        one = np.ones((s.height, s.width), dtype=np.float32)
        ahead, height1, _side = self._position(one)
        drop = s.camera_height_m - height1                     # how far the ray falls per metre of depth
        reaches_floor_at = np.where(drop > 1e-6, s.camera_height_m * ahead / np.maximum(drop, 1e-6), np.inf)
        self.blind_window = self.path_window & (reaches_floor_at > s.max_range_m)
        if np.count_nonzero(self.blind_window) < 500:        # camera tilted far down: fall back to the whole window
            self.blind_window = self.path_window

        # For scan(): every 4th row is enough
        rows = slice(0, s.height, 4)
        self.scan_rows = rows
        self.scan_forward = self.cos_t - self.ky[rows] * self.sin_t      # metres ahead per metre of depth
        self.scan_down = self.sin_t + self.ky[rows] * self.cos_t         # metres below the camera per metre of depth
        middle = self.kx[0].reshape(-1, 10).mean(axis=1)                 # 10 columns of pixels = about 1 degree
        self.scan_slant = np.sqrt(1.0 + middle ** 2)
        self.scan_bearings = [-math.degrees(math.atan(k)) for k in middle]

        self.blocked = False
        self._stop_count = 0
        self._clear_count = 0
        self.nearest_m = float('inf')    # distance of the nearest thing in the path, from the last picture
        self.reason = 'starting'
        self._near_time = -1e9           # when something was last measured close in front (near_memory_m)
        self._too_close = False          # something came close and is now too close to measure
        self._last_update = None

    def _position(self, z):
        """Turns depth (metres) into: distance ahead, height above the floor, and sideways offset."""
        y = self.ky * z
        forward = z * self.cos_t - y * self.sin_t
        down = z * self.sin_t + y * self.cos_t
        height = self.s.camera_height_m - down
        side = self.kx * z
        return forward, height, side

    def measure(self, depth_mm):
        """Looks at one picture. Returns (nearest distance in the path, True if the camera is blinded)."""
        s = self.s
        valid = depth_mm > 0
        z = depth_mm.astype(np.float32) / 1000.0
        forward, height, side = self._position(z)
        in_path = valid & (np.abs(side) <= self.half_width) & (height >= s.floor_clearance_m) & (height <= s.robot_height_m)
        distances = forward[in_path]
        if distances.size >= s.min_points:
            # the distance that at least `min_points` pixels are closer than: one noisy pixel cannot cause a stop
            nearest = float(np.partition(distances, s.min_points - 1)[s.min_points - 1])
        else:
            nearest = float('inf')
        window = self.blind_window
        missing = np.count_nonzero(window & ~valid) / max(1, np.count_nonzero(window))
        return nearest, missing > s.blind_fraction

    def scan(self, depth_mm):
        """The picture as seen from above: (bearings, distances), the nearest thing in every direction, about 1 degree
        apart, from left (positive) to right. inf = nothing there, nan = no reading there. For going round an obstacle."""
        s = self.s
        z = depth_mm[self.scan_rows].astype(np.float32) / 1000.0
        forward = z * self.scan_forward
        height = s.camera_height_m - z * self.scan_down
        # the floor: a little more room with the distance, the camera may be tilted by a degree
        thing = (z > 0) & (height >= s.floor_clearance_m + 0.02 * forward) & (height <= s.robot_height_m)
        nearest = np.partition(np.where(thing, forward, np.inf), 3, axis=0)[3]          # one noisy pixel does not count
        nearest = np.partition(nearest.reshape(-1, 10), 2, axis=1)[:, 2] * self.scan_slant
        level = z[:z.shape[0] // 2 + 1]                                   # looks straight ahead or up: never at the floor
        missing = (level <= 0).mean(axis=0).reshape(-1, 10).mean(axis=1) > 0.6
        return self.scan_bearings, np.where(missing & np.isinf(nearest), np.nan, nearest).tolist()

    def update(self, depth_mm, now=None):
        """Call once per picture (now = the picture's time in seconds). Returns True while the path is blocked."""
        s = self.s
        now = time.monotonic() if now is None else now
        if self._last_update is not None and now - self._last_update > s.view_changed_s:
            # no pictures were checked for a while (the robot was turning): what was in front before is gone
            self._too_close = False
            self._near_time = -1e9
        self._last_update = now
        nearest, missing = self.measure(depth_mm)
        self.nearest_m = nearest
        if nearest <= s.near_memory_m:
            self._near_time = now
        # "no reading" counts only if something was measured close just before, and while it stays missing
        recently_near = now - self._near_time <= s.blind_memory_s
        self._too_close = missing and (recently_near or self._too_close)
        blinded = self._too_close
        says_blocked = blinded or nearest <= s.stop_distance_m
        says_clear = (not blinded) and nearest > s.clear_distance_m

        if says_blocked:
            self._stop_count += 1
            self._clear_count = 0
        elif says_clear:
            self._clear_count += 1
            self._stop_count = 0
        else:                               # between the two distances: keep whatever we decided before
            self._stop_count = 0
            self._clear_count = 0

        if not self.blocked and self._stop_count >= s.frames_to_stop:
            self.blocked = True
        elif self.blocked and self._clear_count >= s.frames_to_clear:
            self.blocked = False

        if blinded:
            self.reason = 'something very close in front (too close for the depth camera to measure)'
        elif self.blocked and nearest > s.clear_distance_m:
            self.reason = 'path looks clear, confirming before going'
        elif self.blocked:
            self.reason = f'object at {nearest:.2f} m'
        else:
            self.reason = 'clear'
        return self.blocked

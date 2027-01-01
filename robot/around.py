"""The way round an obstacle that stays.

Things  a small memory of what the depth camera has seen in the last minute, in squares of 5 cm. It is needed because the
        camera looks only 60 degrees wide and sees nothing nearer than 0.45 m: while the robot drives past a thing, the
        camera cannot see it any more. A thing that the camera later looks through (it was moved away) is forgotten.
way()   the shortest free way (Dijkstra's algorithm) on those squares to a place where the robot may go on. It keeps away
        from everything it knows. What has not been seen yet counts as free: the robot looks again after every turn, and
        way() is asked again.

Places are (x, y) in metres from where the delivery began: x = the way the robot faced then, y = to its left.
"""
import bisect
import heapq
import math

import cv2
import numpy as np

SQUARE = 0.05                   # metres
KEEP_S = 60.0                   # things not seen for this long are forgotten
FAR_M = 2.5                     # things farther from the camera than this are not noted
TOUCHED = 1000                  # "times seen" of a thing that only the bumper found: looking through it does not count
NEIGHBOURS = [(a, b, math.hypot(a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]


class Things:
    def __init__(self, settings):
        self.s = settings
        self.squares = {}       # (column, row) -> [times seen, time last seen]

    def add(self, scan, x, y, heading_deg, now):
        """Notes one depth picture (detector.scan) taken at (x, y), looking to heading_deg."""
        bearings, distances = scan
        turned = math.radians(heading_deg)
        cx, cy = x + self.s.camera_ahead_m * math.cos(turned), y + self.s.camera_ahead_m * math.sin(turned)
        edges = [-(a + b) / 2 for a, b in zip(bearings, bearings[1:])]       # between two directions (they are not evenly spaced)
        clear = [0.0 if math.isnan(d) else d for d in distances]             # no reading: nothing is known there
        gone = []
        for square, (times, when) in self.squares.items():
            dx, dy = square[0] * SQUARE - cx, square[1] * SQUARE - cy
            away = math.hypot(dx, dy)
            if away > 4.0 or now - when > KEEP_S:
                gone.append(square)
            elif times < TOUCHED and away >= self.s.min_range_m:
                bearing = (math.degrees(math.atan2(dy, dx)) - heading_deg + 180.0) % 360.0 - 180.0
                i = bisect.bisect(edges, -bearing)                           # the direction it lies in
                if 1 <= i < len(clear) - 1 and away < min(clear[i - 1:i + 2]) - 0.15:
                    gone.append(square)                                      # the camera looks through it
        for square in gone:
            del self.squares[square]
        for bearing, distance in zip(bearings, distances):
            if distance <= FAR_M:                                            # (false for "no reading")
                way = turned + math.radians(bearing)
                for more in (0.0, 0.1, 0.2):                                 # only its front is seen: it has a back too
                    self._note(cx + (distance + more) * math.cos(way), cy + (distance + more) * math.sin(way), 1, now)

    def touched(self, x, y, heading_deg, now):
        """The bumper touched something the camera does not see, just in front of a robot at (x, y)."""
        way = math.radians(heading_deg)
        for ahead in (0.22, 0.32):
            for aside in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15):
                self._note(x + ahead * math.cos(way) - aside * math.sin(way),
                           y + ahead * math.sin(way) + aside * math.cos(way), TOUCHED, now)

    def _note(self, x, y, times, now):
        square = self.squares.setdefault((round(x / SQUARE), round(y / SQUARE)), [0, now])
        square[0] += times
        square[1] = now

    def forget_ahead(self, x, y, heading_deg, reach_m):
        """Forgets what the camera saw right in front of a robot at (x, y): it is probably gone."""
        c, n = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
        for square, (times, _when) in list(self.squares.items()):
            dx, dy = square[0] * SQUARE - x, square[1] * SQUARE - y
            if times < TOUCHED and 0.0 < dx * c + dy * n < reach_m and abs(-dx * n + dy * c) < 0.3:
                del self.squares[square]

    def solid(self):
        """The squares seen more than once, as an array of (x, y)."""
        return np.array([k for k, v in self.squares.items() if v[0] >= 2], dtype=float).reshape(-1, 2) * SQUARE

    def room(self, a, b):
        """How near the nearest thing is to the straight line from a to b (metres; far away if nothing is known)."""
        points = self.solid()
        if not len(points):
            return 9.0
        ax, ay = a
        ex, ey = b[0] - ax, b[1] - ay
        along = np.clip(((points[:, 0] - ax) * ex + (points[:, 1] - ay) * ey) / max(1e-9, ex * ex + ey * ey), 0.0, 1.0)
        return float(np.hypot(points[:, 0] - ax - along * ex, points[:, 1] - ay - along * ey).min())

    def way(self, start, origin, heading_deg, forward_m, stop_here, lean=0):
        """The shortest free way from start, as a list of places to drive to in straight lines. None: there is none.
        origin, heading_deg   the straight line the robot was driving; it stays within avoid_aside_m of it
        forward_m             it goes at most this far along that line
        stop_here(left, forward)   arrays of places -> what it costs (metres) to end there; infinite = not a place to end
        lean                  +1 / -1: rather pass on the left / right (it has begun to go that way)"""
        s, edge = self.s, 8                                  # edge: squares around the area, so things just outside count
        aside, back = round(s.avoid_aside_m / SQUARE), 8
        rows, columns = back + max(1, round(forward_m / SQUARE)) + 1, 2 * aside + 1
        c, n = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))

        def to_square(x, y):
            dx, dy = x - origin[0], y - origin[1]
            return (np.rint((dx * c + dy * n) / SQUARE).astype(int) + back,          # forward
                    np.rint((-dx * n + dy * c) / SQUARE).astype(int) + aside)        # to the left

        def to_place(row, column):
            forward, left = (row - back) * SQUARE, (column - aside) * SQUARE
            return origin[0] + forward * c - left * n, origin[1] + forward * n + left * c

        free = np.ones((rows + 2 * edge, columns + 2 * edge), np.uint8)
        points = self.solid()
        if len(points):
            r, k = to_square(points[:, 0], points[:, 1])
            inside = (r >= -edge) & (r < rows + edge) & (k >= -edge) & (k < columns + edge)
            free[r[inside] + edge, k[inside] + edge] = 0
        room = np.full(free.shape, 9.0) if free.all() else cv2.distanceTransform(free, cv2.DIST_L2, 5) * SQUARE
        room = room[edge:-edge, edge:-edge]
        least = s.robot_width_m / 2 + s.avoid_gap_m
        easy = least + 0.08                                  # nearer than this to a thing costs extra
        row0, column0 = (int(v) for v in to_square(np.float64(start[0]), np.float64(start[1])))
        if not (0 <= row0 < rows and 0 <= column0 < columns):
            return None
        grid_r, grid_k = np.mgrid[0:rows, 0:columns]
        here = np.hypot(grid_r - row0, grid_k - column0) * SQUARE <= 0.3
        allowed = (room >= least) | (here & (room >= min(least, float(room[row0, column0]) - 0.01)))    # it stands there already
        price = 1.0 + 4.0 * np.clip((easy - room) / 0.08, 0.0, 1.0)
        if lean:
            price = price * np.where((grid_k - aside) * lean < -2, 1.3, 1.0)
        ends = np.where(allowed, stop_here((grid_k - aside) * SQUARE, (grid_r - back) * SQUARE), np.inf)

        cost = np.full((rows, columns), np.inf)
        cost[row0, column0] = 0.0
        came = {}
        queue = [(0.0, row0, column0)]
        while queue:
            so_far, r, k = heapq.heappop(queue)
            if so_far > cost[r, k]:
                continue
            for a, b, length in NEIGHBOURS:
                r2, k2 = r + a, k + b
                if 0 <= r2 < rows and 0 <= k2 < columns and allowed[r2, k2]:
                    total = so_far + length * SQUARE * price[r2, k2]
                    if total < cost[r2, k2] - 1e-9:
                        cost[r2, k2] = total
                        came[r2, k2] = (r, k)
                        heapq.heappush(queue, (total, r2, k2))
        best = np.unravel_index(np.argmin(cost + ends), cost.shape)
        if not np.isfinite((cost + ends)[best]):
            return None
        squares = [tuple(int(v) for v in best)]
        while squares[-1] in came:
            squares.append(came[squares[-1]])
        squares.reverse()

        # squares -> as few straight lines as possible, none of them nearer to a thing than the squares were
        places, i = [], 0
        while i < len(squares) - 1:
            j = i + 1
            for far in range(len(squares) - 1, i + 1, -1):
                steps = 2 * max(abs(squares[far][0] - squares[i][0]), abs(squares[far][1] - squares[i][1]))
                rr = np.rint(np.linspace(squares[i][0], squares[far][0], steps + 1)).astype(int)
                kk = np.rint(np.linspace(squares[i][1], squares[far][1], steps + 1)).astype(int)
                if room[rr, kk].min() >= min(easy, min(room[q] for q in squares[i:far + 1])) - 0.02:
                    j = far
                    break
            places.append(to_place(*squares[j]))
            i = j
        return places

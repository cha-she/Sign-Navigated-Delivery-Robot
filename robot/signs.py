"""Finds the printed signs (ArUco markers) in a colour picture and works out where each one is.

For every sign it returns its ID number and its position from the camera:
    forward_m   how far ahead it is
    side_m      how far to the right (negative = left)
    bearing_deg which way to steer to face it (positive = turn left)
    facing_deg  how much the sign is turned away from the camera (0 = straight on)
    wall_deg    which way to turn to face the sign's wall squarely (positive = left). About 1 degree accurate from
                1.2 m or closer; the robot measures its 90 degree turns from it

The position comes from the size of the black square in the picture: the printed size is known
(settings.marker_size_m), so the smaller it looks, the farther away it is.

Every picture is read twice: once as it is, and once with the middle strip enlarged (4 times wider, 2 times taller).
The enlarged strip shows signs that are far away or turned far to the side, which are too narrow to read otherwise.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from settings import Settings

FAR_WIDER, FAR_TALLER = 4, 2        # how much the middle strip is enlarged for far and side-on signs


@dataclass
class Sign:
    id: int
    forward_m: float
    side_m: float
    distance_m: float
    bearing_deg: float
    facing_deg: float
    wall_deg: float = 0.0
    corners: np.ndarray = None     # the four corners in the picture, in pixels


def camera_matrix(s):
    """The camera's lens numbers, worked out from its field of view (good enough for this camera)."""
    fx = (s.width / 2) / math.tan(math.radians(s.hfov_deg / 2))
    fy = (s.height / 2) / math.tan(math.radians(s.vfov_deg / 2))
    return np.array([[fx, 0, (s.width - 1) / 2], [0, fy, (s.height - 1) / 2], [0, 0, 1]], dtype=np.float64)


class SignReader:
    def __init__(self, settings=None):
        self.s = settings or Settings()
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.s.marker_dictionary))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX    # sharper corners = steadier distance
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        far = cv2.aruco.DetectorParameters()                              # for the enlarged strip: accept smaller squares
        far.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        far.cornerRefinementWinSize = 3
        far.minMarkerPerimeterRate = 0.015
        far.minCornerDistanceRate = 0.02
        far.minDistanceToBorder = 1
        far.polygonalApproxAccuracyRate = 0.05
        far.adaptiveThreshWinSizeMax = 43
        far.maxErroneousBitsInBorderRate = 0.2     # stricter about the black border: no other pattern taken for a sign
        self.far_detector = cv2.aruco.ArucoDetector(dictionary, far)
        self.matrix = camera_matrix(self.s)
        self.no_distortion = np.zeros(5)
        half = self.s.marker_size_m / 2
        # the square's corners on the sign itself, in the order the detector gives them
        self.square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
                               dtype=np.float64)

    def _find(self, grey):
        """The markers in a grey picture: [(id, four corners in pixels), ...], also far and side-on ones."""
        corners, ids, _rejected = self.detector.detectMarkers(grey)
        found = [] if ids is None else [(int(i), c.reshape(4, 2).astype(np.float64)) for c, i in zip(corners, ids.flatten())]
        near = {marker_id for marker_id, _points in found}
        top, bottom = self.s.far_rows
        strip = cv2.resize(grey[top:bottom], None, fx=FAR_WIDER, fy=FAR_TALLER, interpolation=cv2.INTER_CUBIC)
        corners, ids, _rejected = self.far_detector.detectMarkers(strip)
        if ids is not None:
            for corner, marker_id in zip(corners, ids.flatten()):
                if int(marker_id) not in near:
                    points = corner.reshape(4, 2).astype(np.float64)       # back to pixels of the whole picture
                    points[:, 0] = (points[:, 0] + 0.5) / FAR_WIDER - 0.5
                    points[:, 1] = (points[:, 1] + 0.5) / FAR_TALLER - 0.5 + top
                    found.append((int(marker_id), points))
        return found

    def read(self, picture):
        """All signs in one colour picture (BGR), nearest first."""
        if picture is None:
            return []
        if picture.shape[1] != self.s.width or picture.shape[0] != self.s.height:
            picture = cv2.resize(picture, (self.s.width, self.s.height))
        grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        found = []
        for marker_id, points in self._find(grey):
            ok, rotation, position = cv2.solvePnP(self.square, points, self.matrix, self.no_distortion,
                                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            x, _y, z = (position.flatten() * self.s.distance_scale).tolist()
            if z <= 0:
                continue
            distance = math.sqrt(x * x + z * z)
            if distance > self.s.read_range_m:
                continue
            matrix, _ = cv2.Rodrigues(rotation)
            normal = matrix[:, 2]                      # the direction the sign's face points
            facing = math.degrees(math.atan2(abs(normal[0]), abs(normal[2])))
            into_wall = normal if normal[2] > 0 else -normal       # the direction straight at the wall
            wall = -math.degrees(math.atan2(into_wall[0], into_wall[2]))
            found.append(Sign(id=marker_id, forward_m=z, side_m=x, distance_m=distance,
                              bearing_deg=-math.degrees(math.atan2(x, z)), facing_deg=facing, wall_deg=wall, corners=points))
        found.sort(key=lambda sign: sign.distance_m)
        return found


def draw(picture, signs, layout=None):
    """Draws the signs that were found onto the picture, for the live windows."""
    for sign in signs:
        points = sign.corners.astype(int)
        cv2.polylines(picture, [points], True, (0, 220, 0), 2)
        meaning = layout.describe(sign.id) if layout else ''
        text = f'ID {sign.id}  {sign.distance_m:.2f} m  {sign.bearing_deg:+.0f} deg'
        x, y = points[:, 0].min(), points[:, 1].min() - 28
        for i, line in enumerate((text, meaning)):
            if line:
                cv2.putText(picture, line, (int(x), int(max(14, y + 18 * i))), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 0), 3)
                cv2.putText(picture, line, (int(x), int(max(14, y + 18 * i))), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1)
    return picture

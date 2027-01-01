"""Reads the Orbbec Astra (first generation) through Orbbec's OpenNI2 library: the colour picture for reading
signs and the depth picture for the obstacle stop. No extra Python package is needed for the camera itself.

    camera = Astra(r"C:\\orbbec")        # any folder that contains OpenNI2.dll (searched inside)
    colour = camera.read_colour()        # 480 x 640 x 3 picture in OpenCV's BGR order, or None
    depth = camera.read_depth()          # 480 x 640 grid of millimetres, 0 = no reading, or None
    camera.close()

A background thread keeps the newest picture of each kind, so reading never waits long.
"""
import ctypes
import os
import sys
import threading
import time

import numpy as np

LIBRARY_NAMES = ('OpenNI2.dll',) if sys.platform.startswith('win') else ('libOpenNI2.so', 'libOpenNI2.so.0')
DEFAULT_FOLDER = r'C:\orbbec' if sys.platform.startswith('win') else '/opt/orbbec_openni2'

# Numbers from the OpenNI2 header files
ONI_API_VERSION = 2002
ONI_STATUS_OK = 0
ONI_SENSOR_COLOR = 2
ONI_SENSOR_DEPTH = 3
ONI_PIXEL_FORMAT_DEPTH_1_MM = 100
ONI_PIXEL_FORMAT_RGB888 = 200
ONI_STREAM_PROPERTY_VIDEO_MODE = 3
ONI_STREAM_PROPERTY_MIRRORING = 7
ONI_DEVICE_PROPERTY_IMAGE_REGISTRATION = 5
ONI_IMAGE_REGISTRATION_DEPTH_TO_COLOR = 1
ORBBEC_IR_GAIN = 11                   # Orbbec's own setting number for the infrared gain


class OniVideoMode(ctypes.Structure):
    _fields_ = [('pixelFormat', ctypes.c_int), ('resolutionX', ctypes.c_int), ('resolutionY', ctypes.c_int),
                ('fps', ctypes.c_int)]


class OniFrame(ctypes.Structure):
    _fields_ = [('dataSize', ctypes.c_int), ('data', ctypes.c_void_p), ('sensorType', ctypes.c_int),
                ('timestamp', ctypes.c_uint64), ('frameIndex', ctypes.c_int), ('width', ctypes.c_int),
                ('height', ctypes.c_int), ('videoMode', OniVideoMode), ('croppingEnabled', ctypes.c_int),
                ('cropOriginX', ctypes.c_int), ('cropOriginY', ctypes.c_int), ('stride', ctypes.c_int)]


def find_openni_folders(start):
    """Looks through `start` and everything inside it for the OpenNI2 library. Best matches come first."""
    start = os.path.abspath(start)
    if os.path.isfile(start):
        start = os.path.dirname(start)
    found = []
    for folder, _dirs, files in os.walk(start):
        if any(name in files for name in LIBRARY_NAMES):
            found.append(folder)
    want64 = sys.maxsize > 2 ** 32

    def score(path):
        p = path.lower().replace('\\', '/')
        has_driver = os.path.isdir(os.path.join(path, 'OpenNI2', 'Drivers'))
        return (0 if ('64' in p) == want64 else 1, 0 if has_driver else 1, len(p))

    return sorted(found, key=score)


def _load(folder):
    name = next(n for n in LIBRARY_NAMES if os.path.isfile(os.path.join(folder, n)))
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(folder)
    lib = ctypes.CDLL(os.path.join(folder, name))
    h = ctypes.c_void_p
    lib.oniInitialize.argtypes, lib.oniInitialize.restype = [ctypes.c_int], ctypes.c_int
    lib.oniShutdown.argtypes, lib.oniShutdown.restype = [], None
    lib.oniGetExtendedError.argtypes, lib.oniGetExtendedError.restype = [], ctypes.c_char_p
    lib.oniDeviceOpen.argtypes, lib.oniDeviceOpen.restype = [ctypes.c_char_p, ctypes.POINTER(h)], ctypes.c_int
    lib.oniDeviceClose.argtypes, lib.oniDeviceClose.restype = [h], ctypes.c_int
    lib.oniDeviceCreateStream.argtypes, lib.oniDeviceCreateStream.restype = [h, ctypes.c_int, ctypes.POINTER(h)], ctypes.c_int
    lib.oniStreamDestroy.argtypes, lib.oniStreamDestroy.restype = [h], None
    lib.oniStreamStart.argtypes, lib.oniStreamStart.restype = [h], ctypes.c_int
    lib.oniStreamStop.argtypes, lib.oniStreamStop.restype = [h], None
    lib.oniStreamReadFrame.argtypes = [h, ctypes.POINTER(ctypes.POINTER(OniFrame))]
    lib.oniStreamReadFrame.restype = ctypes.c_int
    lib.oniFrameRelease.argtypes, lib.oniFrameRelease.restype = [ctypes.POINTER(OniFrame)], None
    lib.oniWaitForAnyStream.argtypes = [ctypes.POINTER(h), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.oniWaitForAnyStream.restype = ctypes.c_int
    lib.oniStreamSetProperty.argtypes, lib.oniStreamSetProperty.restype = [h, ctypes.c_int, ctypes.c_void_p, ctypes.c_int], ctypes.c_int
    lib.oniDeviceSetProperty.argtypes, lib.oniDeviceSetProperty.restype = [h, ctypes.c_int, ctypes.c_void_p, ctypes.c_int], ctypes.c_int
    return lib


class Astra:
    def __init__(self, openni_folder=DEFAULT_FOLDER, colour=True, depth=True, width=640, height=480, fps=30,
                 ir_gain=None, register=False):
        """`register`: line the depth picture up with the colour picture (used by the distance check)."""
        folders = find_openni_folders(openni_folder)
        if not folders:
            raise RuntimeError(f'No {LIBRARY_NAMES[0]} was found inside "{openni_folder}".')
        self.lib = None
        self.device = ctypes.c_void_p()
        errors = []
        for folder in folders:
            here = os.getcwd()
            try:
                os.chdir(folder)                       # OpenNI2 looks for its camera driver next to itself
                lib = _load(folder)
                if lib.oniInitialize(ONI_API_VERSION) != ONI_STATUS_OK:
                    raise RuntimeError('could not start OpenNI2: ' + self._error(lib))
                if lib.oniDeviceOpen(None, ctypes.byref(self.device)) != ONI_STATUS_OK:
                    message = self._error(lib)
                    lib.oniShutdown()
                    raise RuntimeError('no camera opened: ' + message)
                self.lib = lib
                break
            except (OSError, RuntimeError) as error:
                errors.append(f'{folder}: {error}')
            finally:
                os.chdir(here)
        if self.lib is None:
            raise RuntimeError('The Astra could not be opened. Is it plugged in, and is no other program using it?\n  '
                               + '\n  '.join(errors))

        self._streams = {}                             # 'colour' / 'depth' -> stream handle
        if colour:
            self._streams['colour'] = self._open(ONI_SENSOR_COLOR, ONI_PIXEL_FORMAT_RGB888, width, height, fps)
        if depth:
            self._streams['depth'] = self._open(ONI_SENSOR_DEPTH, ONI_PIXEL_FORMAT_DEPTH_1_MM, width, height, fps)
            if ir_gain is not None:                    # lower gain keeps daylight from washing the picture out
                gain = ctypes.c_int32(int(ir_gain))
                self.lib.oniDeviceSetProperty(self.device, ORBBEC_IR_GAIN, ctypes.byref(gain), ctypes.sizeof(gain))
        self.registered = False
        if colour and depth and register:
            # line the depth picture up with the colour picture, so a pixel means the same spot in both
            value = ctypes.c_int(ONI_IMAGE_REGISTRATION_DEPTH_TO_COLOR)
            self.registered = self.lib.oniDeviceSetProperty(self.device, ONI_DEVICE_PROPERTY_IMAGE_REGISTRATION,
                                                            ctypes.byref(value), ctypes.sizeof(value)) == ONI_STATUS_OK
        self._latest = {name: (None, 0.0) for name in self._streams}
        self._lock = threading.Lock()
        self._depth_mirrored = 0
        self.depth_restarts = 0
        self._empty_in_a_row = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _error(lib):
        text = lib.oniGetExtendedError()
        return (text or b'').decode('utf-8', 'replace').strip() or 'no details given'

    def _open(self, sensor, pixel_format, width, height, fps):
        stream = ctypes.c_void_p()
        if self.lib.oniDeviceCreateStream(self.device, sensor, ctypes.byref(stream)) != ONI_STATUS_OK:
            raise RuntimeError(f'The camera has no {"colour" if sensor == ONI_SENSOR_COLOR else "depth"} stream: '
                               + self._error(self.lib))
        mode = OniVideoMode(pixel_format, width, height, fps)
        self.lib.oniStreamSetProperty(stream, ONI_STREAM_PROPERTY_VIDEO_MODE, ctypes.byref(mode), ctypes.sizeof(mode))
        self._set_mirror(stream, 0)                    # left in the picture = left of the robot
        if self.lib.oniStreamStart(stream) != ONI_STATUS_OK:
            raise RuntimeError('A camera stream did not start: ' + self._error(self.lib))
        return stream

    def _set_mirror(self, stream, value):
        mirror = ctypes.c_int(value)
        self.lib.oniStreamSetProperty(stream, ONI_STREAM_PROPERTY_MIRRORING, ctypes.byref(mirror), ctypes.sizeof(mirror))

    # ---- what the robot program uses ----

    def read_colour(self, max_age_s=0.5):
        """Newest colour picture (BGR, for OpenCV), or None if none arrived in the last `max_age_s` seconds."""
        return self._get('colour', max_age_s)

    def read_depth(self, max_age_s=0.5):
        """Newest depth picture in millimetres (0 = no reading), or None if it is too old."""
        return self._get('depth', max_age_s)

    def colour_with_time(self):
        """(picture, time it arrived) so a program can tell whether a picture is new."""
        with self._lock:
            return self._latest.get('colour', (None, 0.0))

    def depth_with_time(self):
        with self._lock:
            return self._latest.get('depth', (None, 0.0))

    def close(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self.lib is None:
            return
        try:
            for stream in self._streams.values():
                self.lib.oniStreamStop(stream)
                self.lib.oniStreamDestroy(stream)
            self.lib.oniDeviceClose(self.device)
        finally:
            self.lib.oniShutdown()
            self.lib = None

    # ---- background work ----

    def _get(self, name, max_age_s):
        with self._lock:
            picture, when = self._latest.get(name, (None, 0.0))
        if picture is None or time.monotonic() - when > max_age_s:
            return None
        return picture

    def _loop(self):
        names = list(self._streams)
        handles = (ctypes.c_void_p * len(names))(*[self._streams[n].value for n in names])
        index = ctypes.c_int(0)
        while self._running:
            if self.lib.oniWaitForAnyStream(handles, len(names), ctypes.byref(index), 200) != ONI_STATUS_OK:
                continue
            name = names[index.value]
            picture = self._read_frame(self._streams[name], name)
            if picture is None:
                continue
            if name == 'depth':
                # Fault of this camera unit (found in MedBot): after a long time on it sends empty depth pictures,
                # except the first one after a restart. Flipping the mirror setting restarts the stream.
                if np.count_nonzero(picture) < picture.size * 0.02:
                    if self._empty_in_a_row == 0:   # first empty one: restart the stream once
                        self._empty_in_a_row = 1
                        self._depth_mirrored = 1 - self._depth_mirrored
                        self._set_mirror(self._streams['depth'], self._depth_mirrored)
                        self.depth_restarts += 1
                        continue
                    # still empty after a restart: really nothing to see (sunlight, or the lens is covered);
                    # pass it on so the obstacle stop reports that, instead of "no pictures"
                else:
                    self._empty_in_a_row = 0
                if self._depth_mirrored:
                    picture = picture[:, ::-1].copy()
            with self._lock:
                self._latest[name] = (picture, time.monotonic())

    def _read_frame(self, stream, name):
        frame = ctypes.POINTER(OniFrame)()
        if self.lib.oniStreamReadFrame(stream, ctypes.byref(frame)) != ONI_STATUS_OK or not frame:
            return None
        try:
            f = frame.contents
            raw = ctypes.string_at(f.data, f.dataSize)
            if name == 'depth':
                row = max(f.stride // 2, f.width)
                grid = np.frombuffer(raw, dtype=np.uint16)[:f.height * row].reshape(f.height, row)
                return grid[:, :f.width].copy()
            row = max(f.stride // 3, f.width)
            rgb = np.frombuffer(raw, dtype=np.uint8)[:f.height * row * 3].reshape(f.height, row, 3)
            return rgb[:, :f.width, ::-1].copy()          # RGB -> BGR for OpenCV
        finally:
            self.lib.oniFrameRelease(frame)

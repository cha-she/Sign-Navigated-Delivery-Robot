"""A one-page dashboard in the browser: choose the room with a click, watch the robot drive there, stop it.

    python dashboard.py              opens http://localhost:8000 in the browser
    python dashboard.py --port 8080  use another port

The page runs only on this laptop (nobody else on the network can reach it). It uses the same code as
deliver.py: the same signs, routes (layout.json), settings and reports.
Voice: press the microphone button (or V) and say "room four". The laptop's own microphone records it and Whisper
on this laptop recognises it, without internet (robot/voice.py).
Rooms: the Route map shows every room's path. "Add / edit rooms" adds a room (its name and the turn at each
junction), changes or deletes one, and prints any new sign; it writes layout.json (robot/rooms.py).
Stop the robot with the STOP button, the Esc key on the page, or Ctrl+C in this terminal.
"""
import argparse
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from deliver import Delivery, resolve
from robot import rooms
from robot.layout import Layout
from robot.voice import Listener
from settings import Settings

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, 'web', 'dashboard.html')
PRINT_PAGE = os.path.join(HERE, 'web', 'print.html')


class Control:
    """Starts, stops and watches one delivery at a time, in a background thread."""

    def __init__(self):
        self.lock = threading.Lock()
        self.delivery = None
        self.thread = None
        self.error = ''
        self.layout = Layout.load()
        self.finished = []                  # earlier deliveries this session: (time, destination, result, reason)

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def rooms(self):
        self.layout = Layout.load()         # read layout.json again, so changes show without a restart
        items = []
        for name in self.layout.destinations():
            ids = self.layout.route(name)
            items.append({
                'name': name,
                'signs': [{'id': i, 'junction': self.layout.signs[i]['junction'], 'do': self.layout.signs[i]['do'],
                           'text': self.layout.describe(i)} for i in ids],
            })
        return items

    def change_rooms(self, what, body):
        """The room editor: 'check' a room without saving, 'save' it, or 'delete' it."""
        with self.lock:
            try:
                if what == 'check':
                    _data, report = rooms.plan(body)
                    return 200, {'ok': True, **report}
                if what == 'save':
                    report = rooms.save(body)
                    message = f'Saved {report["name"]}.'
                else:
                    name = rooms.delete(str(body.get('name', '')))
                    report, message = {'name': name}, f'Deleted {name}. Its signs stay in layout.json.'
            except ValueError as error:                 # a check only asks: an unfinished room is a normal answer
                return (200 if what == 'check' else 400), {'ok': False, 'error': str(error)}
            except OSError as error:
                return 500, {'ok': False, 'error': f'Could not write layout.json: {error}'}
            self.layout = Layout.load()
            return 200, {'ok': True, 'message': message, **report}

    def start(self, destination, follow=False, speak=False, dry=False):
        with self.lock:
            if self.running():
                return False, 'The robot is already on a delivery. Stop it first.'
            self.layout = Layout.load()
            try:
                name, route = resolve(self.layout, destination, follow)
            except ValueError as error:
                return False, str(error)
            self.error = ''
            self.delivery = Delivery(name, route, self.layout, Settings(), dry=dry, speak=speak)
            self.thread = threading.Thread(target=self._run, args=(self.delivery,), daemon=True)
            self.thread.start()
            return True, f'Starting: {name}'

    def _run(self, delivery):
        try:
            delivery.run()
        except RuntimeError as error:
            self.error = str(error)
        except Exception as error:               # never leave the robot moving because of a program error
            self.error = f'Program error: {error}'
            delivery.stop('program error')
        finally:
            self.finished.insert(0, (time.strftime('%H:%M'), delivery.destination, delivery.result or 'failed',
                                     delivery.reason or self.error))
            del self.finished[8:]

    def stop(self):
        if self.delivery is not None and self.running():
            self.delivery.stop('STOP pressed on the dashboard')
            return True
        return False

    def status(self):
        d = self.delivery
        out = {'running': self.running(), 'error': self.error,
               'history': [{'time': t, 'destination': n, 'result': r, 'reason': why} for t, n, r, why in self.finished]}
        if d is None:
            out['phase'] = 'idle'
            return out
        nav, hw = d.nav, d.hw
        out.update({
            'phase': 'running' if self.running() and nav is not None else ('starting' if self.running() else 'finished'),
            'destination': d.destination, 'follow': d.route is None, 'dry': d.dry,
            'result': d.result, 'reason': d.reason,
            'events': [{'time': t, 'kind': k, 'text': x} for t, k, x in d.reporter.lines[-80:]],
        })
        if nav is None or hw is None:
            return out
        speed, turn = d.watcher.last if d.watcher else (0.0, 0.0)
        blocked, why = hw._blocked
        sensors = hw.robot.sensors() if hw.robot is not None else {}
        steps = []
        if d.route is not None:
            for i, sign_id in enumerate(d.route):
                done = i < nav.index or (nav.result == 'arrived' and i == len(d.route) - 1)
                steps.append({'id': sign_id, 'junction': d.layout.signs[sign_id]['junction'],
                              'do': d.layout.signs[sign_id]['do'],
                              'status': 'done' if done else ('current' if i == nav.index else 'next')})
        else:                                      # follow mode: the signs obeyed so far, then the one being followed
            for _t, kind, text in d.reporter.lines:
                if kind == 'sign' and text.split()[1] == 'sign':
                    sign_id = int(text.split()[2])
                    if sign_id in d.layout.signs and not any(s['id'] == sign_id for s in steps):
                        steps.append({'id': sign_id, 'junction': d.layout.signs[sign_id]['junction'],
                                      'do': d.layout.signs[sign_id]['do'], 'status': 'done'})
            if nav.current is not None and nav.result is None and not any(s['id'] == nav.current for s in steps):
                steps.append({'id': nav.current, 'junction': d.layout.signs[nav.current]['junction'],
                              'do': d.layout.signs[nav.current]['do'], 'status': 'current'})
        out.update({
            'state': nav.state,
            'next_id': nav.next_id,
            'next_text': d.layout.describe(nav.next_id) if nav.next_id is not None else '',
            'steps': steps,
            'speed': speed, 'turn': turn, 'heading': hw.robot.heading() if hw.robot else None,
            'battery': sensors.get('battery_v'),
            'blocked': bool(blocked), 'obstacle': why,
            'in_view': [{'id': s.id, 'distance': round(s.distance_m, 2), 'bearing': round(s.bearing_deg),
                         'text': d.layout.describe(s.id) if s.id in d.layout.signs else 'not in layout.json'}
                        for s in (hw.signs or [])],
            'elapsed': ((d.ended or time.monotonic()) - d.started) if d.started else 0,
        })
        return out

    def frame(self):
        """The newest camera picture with the signs marked, as JPEG bytes, or None."""
        d = self.delivery
        if d is None or d.hw is None or d.hw.picture is None or not self.running():
            return None
        import cv2
        from robot.signs import draw
        picture = draw(d.hw.picture.copy(), d.hw.signs or [], d.layout)
        ok, data = cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return data.tobytes() if ok else None


CONTROL = Control()
VOICE = Listener(Settings())


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):          # keep the terminal for the robot's reports
        pass

    def _send(self, code, body, kind='application/json'):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode('utf-8')
        elif isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path in ('/', '/index.html'):
            with open(PAGE, 'rb') as f:
                self._send(200, f.read(), 'text/html; charset=utf-8')
        elif path == '/api/status':
            self._send(200, CONTROL.status())
        elif path == '/api/rooms':
            try:
                self._send(200, CONTROL.rooms())
            except ValueError as error:
                self._send(400, {'error': f'layout.json: {error}'})
        elif path == '/api/layout':
            try:
                s = Settings()
                self._send(200, {**rooms.overview(), 'marker_cm': round(s.marker_size_m * 100, 1),
                                 'camera_cm': round(s.camera_height_m * 100)})
            except ValueError as error:
                self._send(400, {'error': f'layout.json: {error}'})
        elif path == '/api/voice':
            ok, why = VOICE.available()
            self._send(200, {'ok': ok, 'why': why, 'whisper': VOICE.whisper.state, 'whisper_why': VOICE.whisper.why})
        elif path == '/print':
            with open(PRINT_PAGE, 'rb') as f:
                self._send(200, f.read(), 'text/html; charset=utf-8')
        elif path.startswith('/marker/') and path.endswith('.png'):
            number = path[len('/marker/'):-len('.png')]
            if not number.isdigit() or int(number) >= rooms.MARKERS:
                self._send(404, {'error': 'no such marker'})
                return
            import cv2
            s = Settings()
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, s.marker_dictionary))
            ok, data = cv2.imencode('.png', cv2.aruco.generateImageMarker(dictionary, int(number), 600))
            self._send(200, data.tobytes(), 'image/png')
        elif path == '/camera.jpg':
            data = CONTROL.frame()
            if data is None:
                self.send_response(204)
                self.end_headers()
            else:
                self._send(200, data, 'image/jpeg')
        else:
            self._send(404, {'error': 'not found'})

    def do_POST(self):
        path = self.path.split('?')[0]
        length = int(self.headers.get('Content-Length') or 0)
        try:
            data = json.loads(self.rfile.read(length) or b'{}')
        except ValueError:
            data = {}
        if path == '/api/go':
            ok, message = CONTROL.start(str(data.get('destination', '')), follow=bool(data.get('follow')),
                                        speak=bool(data.get('speak')), dry=bool(data.get('dry')))
            self._send(200 if ok else 409, {'ok': ok, 'message': message})
        elif path == '/api/stop':
            self._send(200, {'ok': CONTROL.stop()})
        elif path == '/api/listen':                # record one spoken command from the laptop's microphone
            self._send(200, VOICE.listen(CONTROL.layout.destinations(), busy=CONTROL.running()))
        elif path in ('/api/room/check', '/api/room/save', '/api/room/delete'):
            code, answer = CONTROL.change_rooms(path.rsplit('/', 1)[1], data)
            self._send(code, answer)
        else:
            self._send(404, {'error': 'not found'})


def main():
    parser = argparse.ArgumentParser(description='Dashboard for the sign-navigated delivery robot.')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--no-browser', action='store_true', help='do not open the browser')
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    VOICE.start()                               # loads the speech programs in the background (about 10 seconds)
    url = f'http://localhost:{args.port}'
    print(f'Dashboard: {url}   (Ctrl+C here stops the robot and the dashboard)', flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if CONTROL.running():
            CONTROL.stop()
            CONTROL.thread.join(timeout=5)
        VOICE.close()
        server.server_close()


if __name__ == '__main__':
    main()

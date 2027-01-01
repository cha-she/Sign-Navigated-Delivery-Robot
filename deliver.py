"""Tell the robot where to go; it drives there by reading the signs, and reports arrival or failure.

    python deliver.py "room 4"           the robot drives to room 4 (keep clear space around it)
    python deliver.py --follow           no room: the robot does what each sign says until a room sign
    python deliver.py "room 4" --dry     the wheels get NO command: carry or turn the robot by hand and watch
    python deliver.py                    asks for the destination
    python dashboard.py                  the same, from a page in the browser (choose the room with a click)

Other options:
    --speak        also say the reports out loud
    --no-window    no camera window (prints only)
    --no-obstacle  switch the depth-camera obstacle stop off (only for tests on a table; not recommended)

Stop at any time: press Q or Esc in the camera window, or Ctrl+C in the terminal. The robot stops at once.
Every delivery is written to reports/deliveries.log, and the last one also to reports/last_delivery.json.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

from robot.layout import Layout, normalise
from robot.navigator import Navigator
from settings import Settings

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, 'reports')


class Reporter:
    """Prints each report, writes it to reports/deliveries.log, keeps it for the dashboard, and can speak it."""

    def __init__(self, speak):
        self.speak = speak
        self.lines = []                         # (time stamp, kind, text)
        os.makedirs(REPORTS, exist_ok=True)
        self.log = open(os.path.join(REPORTS, 'deliveries.log'), 'a', encoding='utf-8')

    def __call__(self, kind, text):
        stamp = datetime.datetime.now().strftime('%H:%M:%S')
        self.lines.append((stamp, kind, text))
        line = f'{stamp}  {kind.upper():8s} {text}'
        print(line, flush=True)
        self.log.write(line + '\n')
        self.log.flush()
        if self.speak and kind in ('start', 'sign', 'arrived', 'failed'):
            say(text)

    def close(self):
        self.log.close()


def say(text):
    """Speaks a sentence with Windows' own voice, without waiting for it to finish."""
    if not sys.platform.startswith('win'):
        return
    text = text.replace("'", ' ').replace('"', ' ')
    command = ("Add-Type -AssemblyName System.Speech; "
               f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')")
    try:
        subprocess.Popen(['powershell', '-NoProfile', '-Command', command], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except OSError:
        pass


class CommandWatcher:
    """Wraps the robot so the window and the dashboard can show what the navigator asked the wheels to do."""

    def __init__(self, robot):
        self.robot = robot
        self.last = (0.0, 0.0)

    def drive(self, speed, turn=0.0):
        self.last = (speed, turn)
        self.robot.drive(speed, turn)

    def heading(self):
        return self.robot.heading()

    def distance(self):
        return self.robot.distance()

    def hazard(self):
        return self.robot.hazard()


def resolve(layout, destination, follow=False):
    """(name, route) for a destination typed by a person; route None = follow mode. Raises ValueError if unknown."""
    if follow or normalise(destination or '') == 'follow':
        return 'follow', None
    route = layout.route(destination)
    if route is None:
        raise ValueError(f'I do not know "{destination}". Destinations in layout.json: '
                         f'{", ".join(layout.destinations())}')
    return layout.name(destination), route


class Delivery:
    """One delivery on the real robot: starts the hardware, runs the navigator until it arrives, fails or is
    stopped, then stops the robot and writes the reports. Used by this program and by the dashboard."""

    def __init__(self, destination, route, layout, settings=None, dry=False, obstacles=True, speak=False):
        self.destination, self.route, self.layout = destination, route, layout
        self.s = settings or Settings()
        self.dry, self.obstacles = dry, obstacles
        self.reporter = Reporter(speak)
        self.hw = None
        self.nav = None
        self.watcher = None
        self.started = None
        self.ended = None
        self.result, self.reason = None, ''
        self.stop_requested = False

    def stop(self, why='stopped by hand'):
        """Asks the running delivery to stop (safe to call from another thread)."""
        self.stop_requested = why

    def run(self, keep_going=lambda delivery: True):
        """Runs to the end. keep_going(self) is called every step; returning False stops the robot.
        Returns 'arrived', 'failed' or 'stopped'. Raises RuntimeError if the hardware cannot start."""
        from robot.hardware import Hardware
        self.reporter('info', 'Starting the camera and the robot base ...')
        try:
            self.hw = Hardware(self.s, dry=self.dry, obstacles=self.obstacles)
        except RuntimeError as error:
            self.result, self.reason = 'failed', f'Cannot start: {error}'
            self.reporter('failed', self.reason)
            self.reporter.close()
            raise
        try:
            if not self.hw.wait_for_camera():
                self.result = 'failed'
                self.reason = 'Cannot start: the camera sends no pictures. Unplug it, wait 10 seconds, plug it in again.'
                self.reporter('failed', self.reason)
                return self.result
            if self.dry:
                self.reporter('info', 'DRY RUN: the wheels get no command. Move the robot by hand to see what it would do.')
            if not self.obstacles:
                self.reporter('info', 'WARNING: the obstacle stop is OFF.')
            self.watcher = CommandWatcher(self.hw.robot)
            self.reporter('info', f'Battery {self.hw.robot.sensors()["battery_v"]} V.')
            self.started = time.monotonic()
            self.nav = Navigator(self.destination, self.route, self.layout, self.watcher, self.hw.look,
                                 self.hw.blocked, self.reporter, self.s, start_time=self.started,
                                 scan=self.hw.scan if self.obstacles else None)
            while True:
                result = self.nav.step(time.monotonic())
                if result:
                    self.result, self.reason = result, self.nav.reason
                    end = time.monotonic() + 3            # keep the last pictures coming for a moment
                    while time.monotonic() < end and keep_going(self) and not self.stop_requested:
                        self.nav.step(time.monotonic())
                        time.sleep(0.03)
                    break
                if self.stop_requested or not keep_going(self):
                    self._stopped(self.stop_requested or 'stopped by hand')
                    break
                time.sleep(0.03)
        except KeyboardInterrupt:
            self._stopped('stopped by hand (Ctrl+C)')
        finally:
            self.ended = time.monotonic()
            if self.watcher is not None:
                self.watcher.last = (0.0, 0.0)
            self.hw.close()
            self._write_summary()
            self.reporter.close()
        return self.result

    def _stopped(self, why):
        self.result, self.reason = 'stopped', why
        if self.hw is not None and self.hw.robot is not None:
            self.hw.robot.stop()
        if self.watcher is not None:
            self.watcher.last = (0.0, 0.0)
        self.reporter('failed', f'STOPPED: {why}.')

    def _write_summary(self):
        if self.nav is None:
            return
        summary = {
            'destination': self.destination, 'route': self.route, 'result': self.result, 'reason': self.reason,
            'dry_run': self.dry, 'finished': datetime.datetime.now().isoformat(timespec='seconds'),
            'events': [text for _t, text in self.nav.events],
        }
        with open(os.path.join(REPORTS, 'last_delivery.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)


def show(delivery):
    """The camera window for the terminal program. Returns False when Q or Esc is pressed."""
    import cv2
    from robot.signs import draw
    hw, nav = delivery.hw, delivery.nav
    picture = hw.picture
    if picture is None:
        return True
    picture = draw(picture.copy(), hw.signs, nav.layout)
    speed, turn = delivery.watcher.last
    blocked, why = hw._blocked
    lines = [
        f'{"DRY RUN (wheels off)  " if delivery.dry else ""}'
        + ('FOLLOW MODE (no route)' if nav.follow else f'Going to {nav.destination}'),
        f'state: {nav.state}   next sign: {nav.next_id}  ({nav.layout.describe(nav.next_id) if nav.next_id is not None else "-"})',
        f'wheels: {speed:+.2f} m/s, turn {turn:+.2f} rad/s   heading {hw.robot.heading() or 0:.0f} deg',
        f'obstacle: {"STOP - " + why if blocked else why}',
    ]
    if nav.result:
        lines.append(nav.reason)
    for i, line in enumerate(lines):
        y = 20 + 20 * i
        cv2.putText(picture, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(picture, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imshow('Sign-navigated delivery  (Q = stop)', picture)
    key = cv2.waitKey(1) & 0xFF
    return key not in (ord('q'), ord('Q'), 27)


def main():
    parser = argparse.ArgumentParser(description='Drive to a destination by reading the signs on the walls.')
    parser.add_argument('destination', nargs='*', help='for example: room 4')
    parser.add_argument('--follow', action='store_true',
                        help='no route: do whatever each sign says until a sign says ARRIVED')
    parser.add_argument('--dry', action='store_true', help='wheels get no command')
    parser.add_argument('--speak', action='store_true', help='say the reports out loud')
    parser.add_argument('--no-window', action='store_true', help='no camera window')
    parser.add_argument('--no-obstacle', action='store_true', help='switch the obstacle stop off')
    parser.add_argument('--max-seconds', type=float, default=0, help=argparse.SUPPRESS)   # for automatic tests
    args = parser.parse_args()

    layout = Layout.load()
    destination = ' '.join(args.destination).strip()
    if not args.follow and not destination:
        print('Destinations: ' + ', '.join(layout.destinations()) + ', or follow')
        destination = input('Where to? ').strip()
    try:
        destination, route = resolve(layout, destination, args.follow)
    except ValueError as error:
        print(error)
        return 1

    delivery = Delivery(destination, route, layout, Settings(), dry=args.dry, obstacles=not args.no_obstacle,
                        speak=args.speak)

    def keep_going(d):
        if args.max_seconds and time.monotonic() - d.started > args.max_seconds:
            d.stop('test time over')
        return args.no_window or show(d)

    try:
        delivery.run(keep_going)
    except RuntimeError:
        return 1
    finally:
        if not args.no_window:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass
    return 0 if delivery.result == 'arrived' else 2


if __name__ == '__main__':
    sys.exit(main())

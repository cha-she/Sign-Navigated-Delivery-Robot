"""The robot's decisions: follow a route of signs to the destination, or report why it could not.

Two ways to use it:
  route mode   Navigator('room 4', [3, 8, 5, 12], ...)   only the signs of that route count, in that order
  follow mode  Navigator('follow', None, ...)         no route: the robot does whatever the next sign it sees
               says (left, right, straight on, back), until it reaches an "arrive" sign.
               Junctions are taken in the order of "order" in layout.json (Junction A, then B, ...), door signs
               last: when signs of A and B are both in view, A is obeyed first. A junction is obeyed only once.
               When looking around, the robot turns the full circle first and then picks the right sign
               (unless it sees a sign of the very next junction, which it takes at once).

What it does, one leg at a time (a leg = from one sign to the next):
  SEARCH   look for the next sign (at the start, and after every turn at a sign): stand still for a moment, then turn on
           the spot, all the way round. A turning camera smears the picture, so the robot stops every
           settings.search_stop_deg (45 degrees) for a sharp look, and also when it catches a glimpse of the sign.
  WALK     the sign was not found there: go to the next of settings.search_places (1 m left, 1 m right, 0.5 m forward,
           0.5 m back) and SEARCH there, always by way of the place where it began. It makes a full turn there only the
           first time; later it just drives through. If something is in the way the robot goes as far as it can and
           turns round there, but not if that is still beside the last full turn (settings.new_place_m). Each place
           is tried ONCE for each sign, also if the sign is found and lost again.
           Still not found: one last move and one last SEARCH, then FAILED, MISSING. The last move is
           settings.last_move_m (2 m) the way the last sign showed; for the first sign, up to 1 m from another sign of
           the same junction if one was seen
  DRIVE    drive straight, holding the heading with the gyro, until the next sign is read; at most
           settings.max_leg_m (1 m) while it is not in view, then SEARCH there
  APPROACH steer towards the sign and drive up to it. If the sign goes out of view on the last bit
           (settings.finish_unseen_m), the wheels count the rest. If the robot comes so much from the side that the sign's own
           wall gets in its way, it drives round to stand straight in front of the sign first
  AROUND   something stands in the way and stays there (settings.avoid_after_s): go round it. The shortest free way comes
           from robot/around.py, which remembers what the depth camera has seen. The robot drives it in straight lines,
           slowly, stands still for a look after every turn, and asks again. With a free way to the sign it faces the sign
           and goes on (APPROACH); with no sign in view it goes back to its line behind the obstacle and drives on
  BACK     back off a little: the bumper touched something the camera does not see (then AROUND), or something low is so
           near that the camera cannot see it any more (then look whether it is still there)
  TURN     turn on the spot to the new heading (left 90, right 90 or around 180), using the gyro. The turn is
           measured from the wall the sign hangs on, so it is right even if the robot came to the sign at an angle.
           Then it looks for the next sign (SEARCH) before driving
  ARRIVED  the destination sign is reached: stop and report arrival
  FAILED   stop and report why:
           - MISSING: the next sign was not found from any of the places and not after the last move
           - a wrong sign: the same looks found another sign of the junction, but not the one the route needs
           - it found the sign but lost it again on the way, settings.lost_sign_tries times
           - the path stayed blocked, and there was no way round

When something blocks the way, there is no way round it and the next sign is not in view, the robot waits
settings.wait_for_clear_s, looks all round, then faces the way ahead again: if the path is clear by then it goes on, if
not it looks from the other places.

The navigator never talks to hardware directly. It gets five things, so the same logic runs on the real robot
and in the simulator:
  robot    drive(speed, turn), heading() in degrees (left = positive), distance() in metres, hazard()
  look()   the signs in the newest colour picture (a list), or None if there is no new picture
  blocked() (True/False, reason) from the depth camera
  report(kind, text) where messages go
  scan()   the newest depth picture as distances per direction, or None if there is no new one (scan=None: the robot
           waits at an obstacle but cannot go round it)
"""
import math

import numpy as np

from settings import Settings
from .around import Things

TURN_FOR = {'left': 90.0, 'right': -90.0, 'back': 180.0}
WAYS = {'left': (1.0, 0.0), 'right': (-1.0, 0.0), 'forward': (0.0, 1.0), 'back': (0.0, -1.0)}   # (to the left, forward)


def wrap(angle_deg):
    """An angle between -180 and +180 degrees."""
    return (angle_deg + 180.0) % 360.0 - 180.0


class Navigator:
    def __init__(self, destination, route, layout, robot, look, blocked, report=print, settings=None, start_time=0.0,
                 scan=None):
        self.s = settings or Settings()
        s = self.s
        if s.turn_at_m <= s.stop_distance_m + 0.1 or s.arrive_at_m <= s.stop_distance_m + 0.1:
            raise ValueError('turn_at_m and arrive_at_m must be more than stop_distance_m + 0.1, '
                             'or the obstacle stop would halt the robot before it reaches the sign.')
        self.destination = destination
        self.follow = route is None         # follow mode: no route, obey any sign of layout.json
        self.route = [] if route is None else list(route)
        self.current = None                 # follow mode: the sign being followed now
        self.used = None                    # follow mode: the sign acted on last (not obeyed again straight away)
        self.visited = set()                # follow mode: junctions already obeyed (never obeyed again)
        self.scanning = False               # follow mode: turning the full circle, noting every sign seen
        self.scan = {}                      # follow mode: sign id -> [times seen, rank, distance, direction]
        self.layout = layout
        self.robot = robot
        self.look = look
        self.blocked = blocked
        self.report = report

        self.index = 0                      # which sign of the route comes next
        self.state = None
        self.result = None                  # 'arrived' or 'failed' when finished
        self.reason = ''
        self.speed = 0.0                    # the speed actually being asked for (ramped)
        self.turn = 0.0
        self.last_time = start_time
        self.start_time = start_time
        self.target_heading = None          # the heading to hold while driving
        self.leg_start_m = 0.0
        self.seen_count = 0                 # pictures in a row that showed the next sign
        self.last_sign = None               # the next sign as last seen
        self.last_sign_time = -1e9
        self.ignored = set()                # signs seen that are not on the route (reported once each)
        self.wrong_here = None              # (sign id, time, direction, distance) of another sign of the next junction
        self.wrong_count = 0                # pictures that showed it, this leg
        self.wrong_said = False
        self.board_looked = False           # stood still in front of it, this search
        self.went_in_front = False          # APPROACH: drove round to stand in front of the sign, this leg
        self.to_front = False               # DRIVE: on the way there now
        self.front_heading = 0.0            # the heading that faces the sign's wall from there
        self.circle_done = False            # SEARCH: no full turn here, only a look (it was done elsewhere)
        self.leg_heading = None             # the way the last sign showed (None: no sign obeyed yet)
        self.origin_heading = None          # looking from several places: which way is "forward" (None = not moved yet)
        self.place = 0                      # ...which of settings.search_places comes next (each once per sign)
        self.place_name = ''                # ...the one it is going to or at
        self.looked_from = []               # ...the points where it made a full turn
        self.places_tried = []              # ...where it turned round, for the MISSING message
        self.at = (0.0, 0.0)                # ...where it is now, from where it began: (metres to the left, forward)
        self.other_at = None                # ...where the junction's other sign is, measured the same way
        self.last_move = False              # ...the last move was made, this leg
        self.last_text = ''                 # ...what it was, for the MISSING message
        self.walk_home = False              # WALK: on the way back to where it began
        self.found_from = None              # APPROACH: the sign was found from a place to the side: (forward, place, spot)
        self.straight_on = None             # WALK: back to the corridor's line, then straight on in this direction
        self.walk_length = 0.0
        self.walk_start = 0.0               # wheel distance when the walk began
        self.lost_count = 0                 # APPROACH: how often the sign was lost on the way to it, this leg
        self.last_sign_m = 0.0              # wheel distance when the next sign was last seen
        self.finishing = False              # APPROACH: the sign is out of view, the wheels count the rest
        self.next_stop = 0.0                # SEARCH: stand still for a look once this much has been turned
        self.face = None                    # SEARCH: turn to this heading, then stand still and look
        self.hold_until = -1e9              # SEARCH: stand still until this time
        self.blocked_since = None
        self.blocked_reason = ''
        self.search_turned = 0.0
        self.search_last_heading = 0.0
        self.search_return_heading = None
        self.turn_goal = 0.0
        self.after_turn = 'next'
        self.pass_goal = 0.0                # PASS: wheel distance at which the robot is level with the sign
        self.pass_sign = None
        self.leg_block_searches = 0         # searches started because the robot was stuck, this leg
        self.search_because_blocked = False
        self.looked_here = False            # blocked, looked all round, and still at the same place
        self.look_began = None              # when the robot began looking for the next sign (its first search this leg)
        self.search_dir = 1                 # +1 the search turns left, -1 right
        self.search_start_heading = 0.0
        self.corridor_heading = None        # direction of the corridor the robot is in (known after a turn)
        self.wall_headings = []             # APPROACH: the heading that faces the sign's wall, one per near picture
        self.leg_limit_m = s.max_leg_m      # DRIVE: how far to go while the next sign is not in view
        self.depth_scan = scan
        self.things = Things(s)             # what the depth camera has seen around the robot
        self.scan_after = -1e9              # the next depth picture is noted at this time
        self.turning_until = -1e9           # the pictures up to this time were taken while the robot turned: they are smeared,
                                            # and too old to say in which direction things are
        self.spot = (0.0, 0.0)              # where the robot is, by wheels and gyro (metres, from where it began)
        self.spot_wheels = robot.distance()
        self.spot_heading = None
        self.spots = []                     # the last half second of it: (time, x, y, heading)
        self.sign_spot = None               # where the next sign hangs, measured the same way
        self.no_reading = False             # the depth camera has no reading straight ahead: far away, dark, or very close
        self.feel_to = 0.0                  # drive slowly up to this wheel distance if so (just turned, or just forgot a thing)
        self.met = 0                        # how many things it went round or touched, in the whole delivery
        self.detour = None                  # AROUND: a dictionary, see _go_around
        self.detours = 0                    # ...how often, on the way to this sign
        self.no_way_at = None               # ...there was no way round when it stood here
        self.bumps = 0                      # BACK: how often, on the way to this sign
        self.back = None                    # BACK: (state before, wheels, time, how far)
        self.stepped_back = False           # ...it did so to see the thing in front again
        self.events = []                    # (time, text), the history for the delivery report

        if self.follow:
            self._say('start', 'Follow mode: no route. I will do what each sign says until a sign says ARRIVED.')
        else:
            self._say('start', f'Going to {destination}: follow signs {", ".join(map(str, self.route))}.')
        self._enter('SEARCH', start_time)   # the robot may face any way at the start, so look around first

    # ---------------------------------------------------------------- helpers

    @property
    def next_id(self):
        if self.follow:
            return self.current
        return self.route[self.index] if self.index < len(self.route) else None

    def _next_name(self):
        """How to name the sign being looked for, in messages."""
        if self.follow and self.next_id is None:
            return 'any sign'
        return f'sign {self.next_id}'

    def _where(self, sign_id):
        """The place name for the arrival message."""
        name = self.layout.signs[sign_id]['junction']
        return name if self.follow else f'{self.destination} (sign {sign_id}, {name})'


    def _say(self, kind, text, now=None):
        self.events.append((now if now is not None else self.last_time, text))
        self.report(kind, text)

    def _enter(self, state, now):
        self.state = state
        self.seen_count = 0
        if state == 'DRIVE':
            self.search_because_blocked = False
        if state == 'SEARCH':
            self.scanning = self.follow
            self.scan = {}
            if self.follow:
                self.current = None
            heading = self.robot.heading() or 0.0
            self.search_start_heading = heading if self.origin_heading is None else self.origin_heading
            self.search_turned = 0.0
            self.search_last_heading = heading
            self.search_dir = 1
            self.board_looked = False
            self.face = None
            self.to_front = False
            self.circle_done = False
            self.next_stop = self.s.search_stop_deg
            self.hold_until = now + self.s.still_look_s       # look before turning: the sign may be right here
            if self.look_began is None:
                self.look_began = now
        if state in ('DRIVE', 'SEARCH'):
            self.leg_start_m = self.robot.distance()

    def _new_place(self):
        """The robot has moved on: the next look for a sign starts with a full turn again."""
        self.look_began = None
        self.looked_here = False

    def _next_leg(self, now, turned=None):
        """A sign has been obeyed: on to the next one. turned: the turn just made there (None = straight on)."""
        self.leg_limit_m = self.s.max_leg_m
        if turned is None and self.last_sign is not None:
            self.leg_limit_m += self.last_sign.distance_m      # a straight-on sign is read before the robot reaches it
        self.wall_headings = []
        self.index += 1
        self._new_place()
        if self.follow:
            if self.current is not None:
                self.visited.add(self.layout.signs[self.current]['junction'])
            self.used, self.current = self.current, None
        self.leg_block_searches = 0
        self.wrong_here = None
        self.wrong_count = 0
        self.wrong_said = False
        self.went_in_front = False
        self.leg_heading = self.target_heading
        self.origin_heading, self.at, self.other_at = None, (0.0, 0.0), None
        self.found_from = None
        self.place, self.places_tried = 0, []
        self.last_move, self.last_text = False, ''
        self.lost_count = 0
        self.last_sign = self.sign_spot = None
        self.detours = self.bumps = 0
        self.no_way_at = None
        self.seen_count = 0
        self._enter('DRIVE', now)
        if turned is not None:
            self._look_after_turn(turned, now)

    def _look_after_turn(self, turned, now):
        """The robot has just turned at a sign. Look for the next one before driving: straight ahead first, then all the
        way round, going on the way it was turning."""
        self.search_return_heading = self.leg_heading
        self.search_because_blocked = False
        self._enter('SEARCH', now)
        self.search_dir = -1 if turned == 'right' else 1

    def _fail_missing(self, now):
        """The next sign was looked for from every place and not found: it is missing."""
        took = now - self.look_began if self.look_began is not None else 0.0
        how = 'I turned all the way round'
        if self.places_tried:
            how += ', then again ' + ', '.join(self.places_tried)
        elif self.place:
            how += ', but there was no room to move and look from another place'
        how += self.last_text
        extra = ' The way ahead was blocked.' if self.search_because_blocked else ''
        if self.wrong_here is not None and self.wrong_count >= 2:
            # the junction is here, but only another of its signs was found: say so plainly
            wrong = self.wrong_here[0]
            self._finish('failed', f'FAILED: at {self.layout.signs[self.next_id]["junction"]} I can see '
                                   f'sign {wrong} ({self.layout.describe(wrong)}), but the route to '
                                   f'{self.destination} needs sign {self.next_id} '
                                   f'({self.layout.describe(self.next_id)}). {how} ({took:.0f} s). '
                                   f'Put up sign {self.next_id} so that it faces the robot, or change the route.', now)
            return
        if self.follow and self.next_id is None:
            self._finish('failed', f'FAILED: cannot find the next sign: no sign is in view, it is MISSING. '
                                   f'{how} ({took:.0f} s).{extra}', now)
            return
        junction = self.layout.signs[self.next_id]['junction']
        self._finish('failed', f'FAILED: cannot find the next sign, {self.next_id} ({junction}): it is MISSING. '
                               f'{how} ({took:.0f} s).{extra}', now)

    def _finish(self, result, reason, now):
        self.result = result
        self.reason = reason
        self.state = 'ARRIVED' if result == 'arrived' else 'FAILED'
        self.speed = self.turn = 0.0
        self.robot.drive(0.0, 0.0)
        self._say('arrived' if result == 'arrived' else 'failed', reason, now)

    def _ramp(self, wanted, dt):
        if self.no_reading and self.robot.distance() < self.feel_to:
            wanted = min(wanted, self.s.feel_speed_m_s)
        step = self.s.acceleration_m_s2 * dt
        if wanted > self.speed:
            self.speed = min(wanted, self.speed + step)
        else:
            self.speed = max(wanted, self.speed - 2 * step)        # slow down faster than speeding up
        return self.speed

    def _sign_speed(self, remaining_m):
        """Speed from how far the robot still has to go to the sign: fast while the sign is far, slowing down
        smoothly as it comes near (far_speed_m_s at slow_down_from_m or more, near_speed_m_s at the sign)."""
        s = self.s
        part = max(0.0, min(1.0, remaining_m / s.slow_down_from_m))
        return s.near_speed_m_s + part * (s.far_speed_m_s - s.near_speed_m_s)

    def _steer_to(self, heading_wanted, heading_now):
        error = math.radians(wrap(heading_wanted - heading_now))
        limit = self.s.max_steer_rad_s
        return max(-limit, min(limit, self.s.heading_gain * error))

    def _same_junction(self, a, b):
        """True if signs a and b both belong to the same junction (not a door) in layout.json."""
        sa, sb = self.layout.signs.get(a), self.layout.signs.get(b)
        return (sa is not None and sb is not None and sa['junction'] == sb['junction']
                and sa['do'] != 'arrive' and sb['do'] != 'arrive')

    def _watch_signs(self, signs, now):
        """Updates what is known about the next sign. Returns the next sign if it is confirmed, else None."""
        if signs is None:                    # no new picture: keep the counts as they are
            return self.last_sign if self.seen_count >= self.s.sign_confirm_frames else None
        if self.follow:
            return self._watch_any(signs, now)
        wanted = None
        for sign in signs:
            if sign.id == self.next_id:
                wanted = sign
            elif sign.id not in self.route and self._same_junction(sign.id, self.next_id):
                self.wrong_here = (sign.id, now, (self.robot.heading() or 0.0) + sign.bearing_deg, sign.distance_m)
                self.wrong_count += 1
                if self.state == 'SEARCH':           # standing at a known place: note where that sign is
                    start = self.search_start_heading if self.origin_heading is None else self.origin_heading
                    way = math.radians(self.wrong_here[2] - start)
                    self.other_at = (self.at[0] + sign.distance_m * math.sin(way),
                                     self.at[1] + sign.distance_m * math.cos(way))
            if sign.id != self.next_id and sign.id not in self.ignored and sign.id not in self.route:
                self.ignored.add(sign.id)
                upcoming = self.next_id
                if self.state == 'TURN' and self.after_turn == 'next' and self.index + 1 < len(self.route):
                    upcoming = self.route[self.index + 1]     # turning after a sign: the one after it comes next
                self._say('info', f'Saw sign {sign.id} ({self.layout.describe(sign.id)}): not on my route to '
                                  f'{self.destination}, ignoring it. I am looking for sign {upcoming}.', now)
        if wanted is None:
            # a missed picture now and then is normal (the real camera misses some at 1.5 m and more):
            # count down instead of starting again, so a few misses do not stop the sign being confirmed
            self.seen_count = max(0, self.seen_count - 1)
            return None
        self.seen_count += 1
        self._saw(wanted, now)
        return wanted if self.seen_count >= self.s.sign_confirm_frames else None

    def _saw(self, sign, now):
        """The next sign is in the newest picture."""
        self.last_sign = sign
        self.last_sign_time = now
        self.last_sign_m = self.robot.distance()
        self.hold_until = max(self.hold_until, now + 0.5)      # a glimpse while turning: stop for a sharp picture
        if now < self.turning_until and self.sign_spot is not None:
            return
        heading = math.radians(self.robot.heading() or 0.0)
        way, ahead = heading + math.radians(sign.bearing_deg), self.s.camera_ahead_m
        self.sign_spot = (self.spot[0] + ahead * math.cos(heading) + sign.distance_m * math.cos(way),
                          self.spot[1] + ahead * math.sin(heading) + sign.distance_m * math.sin(way))

    def _note_spot(self, heading, dt, now):
        """Keeps track of where the robot is, and of the things the depth camera sees around it."""
        wheels, way = self.robot.distance(), math.radians(heading)
        went, self.spot_wheels = wheels - self.spot_wheels, wheels
        self.spot = (self.spot[0] + went * math.cos(way), self.spot[1] + went * math.sin(way))
        turned = 0.0 if self.spot_heading is None else abs(wrap(heading - self.spot_heading))
        self.spot_heading = heading
        self.spots = [p for p in self.spots if now - p[0] < 0.5] + [(now, *self.spot, heading)]
        if turned > 8.0 * max(dt, 0.02):                       # turning faster than 8 degrees a second
            self.turning_until = now + 0.25
            self.feel_to = wheels + 0.4
        elif self.depth_scan is not None and now >= max(self.scan_after, self.turning_until):
            seen = self.depth_scan()
            if seen is not None:
                # it shows things from where the robot was a moment ago
                then = [p for p in self.spots if p[0] <= now - self.s.depth_delay_s] or self.spots[:1]
                self.things.add(seen, *then[-1][1:], now)
                middle = [math.isnan(d) for b, d in zip(*seen) if abs(b) <= 15.0]
                self.no_reading = sum(middle) > len(middle) / 2
                self.scan_after = now + 0.1                    # ten pictures a second are enough

    def _at_board(self, now, within_m=99.0):
        """True if another sign of the next junction, one that hangs ahead (not beside the corridor), is in view now
        and this near: the sign that is needed should hang right beside it."""
        return (self.wrong_here is not None and self.wrong_count >= 2 and now - self.wrong_here[1] <= 0.5
                and self.wrong_here[3] <= within_m and self.layout.place(self.wrong_here[0]) == 'ahead')

    def _faces_me(self, sign):
        """A sign meant for beside the corridor ('side') that is actually mounted flat on the wall straight ahead,
        facing the robot. It is then driven up to and acted on like a sign on the wall ahead: the robot can never
        get level with it, because the wall is in the way."""
        return (self.layout.place(sign.id) == 'side' and self.layout.action(sign.id) != 'straight'
                and sign.facing_deg <= self.s.faces_me_deg and abs(sign.bearing_deg) <= self.s.faces_me_bearing_deg)

    def _usable(self, sign_id):
        """Follow mode: may this sign be obeyed now?"""
        return (sign_id in self.layout.signs and sign_id != self.used
                and self.layout.signs[sign_id]['junction'] not in self.visited)

    def _first_rank(self):
        """Follow mode: the rank of the junction that should come next (the earliest one not yet obeyed)."""
        ranks = [self.layout.rank(i) for i in self.layout.signs if self._usable(i)]
        return min(ranks) if ranks else None

    def _watch_any(self, signs, now):
        """Follow mode: picks the sign to obey: the earliest junction in view (nearest if two), never one already
        obeyed. While scanning (turning the full circle) every sign seen is only noted."""
        usable = []
        for sign in signs:
            if sign.id not in self.layout.signs:
                if sign.id not in self.ignored:
                    self.ignored.add(sign.id)
                    self._say('info', f'Saw sign {sign.id}: not in layout.json, ignoring it.', now)
            elif self._usable(sign.id):
                usable.append(sign)
        usable.sort(key=lambda sg: (self.layout.rank(sg.id), sg.distance_m))
        if self.scanning:
            heading = self.robot.heading() or 0.0
            for sign in usable:
                note = self.scan.setdefault(sign.id, [0, self.layout.rank(sign.id), sign.distance_m, 0.0])
                note[0] += 1
                if note[0] < 2:              # a glimpse while turning: stop for a sharp picture
                    self.hold_until = max(self.hold_until, now + 0.5)
                note[2] = min(note[2], sign.distance_m)
                note[3] = heading + sign.bearing_deg
            return None
        wanted = next((sg for sg in usable if sg.id == self.current), None)
        best = usable[0] if usable else None
        looking = self.state in ('SEARCH', 'DRIVE', None)
        if best is not None and looking and (
                wanted is None and (self.current is None or self.seen_count == 0)
                or wanted is not None and self.layout.rank(best.id) < self.layout.rank(wanted.id)):
            wanted = best                            # an earlier junction is in view: that one comes first
            if wanted.id != self.current:
                self.current = wanted.id
                self.seen_count = 0
        if wanted is None:
            self.seen_count = max(0, self.seen_count - 1)
            return None
        self.seen_count += 1
        self._saw(wanted, now)
        return wanted if self.seen_count >= self.s.sign_confirm_frames else None

    # ---------------------------------------------------------------- one step

    def step(self, now):
        """Call this regularly (about 20 times a second). Returns None while working, or 'arrived' / 'failed'."""
        if self.result:
            self.robot.drive(0.0, 0.0)
            return self.result
        dt = max(0.0, min(0.2, now - self.last_time))
        self.last_time = now
        heading = self.robot.heading()
        if heading is None:                  # the base has not sent its gyro yet
            self.robot.drive(0.0, 0.0)
            return None
        if self.target_heading is None:
            self.target_heading = heading
        self._note_spot(heading, dt, now)

        signs = self.look()
        sign = self._watch_signs(signs, now)
        action = self.layout.action(self.next_id) if self.next_id is not None else None

        # ---- obstacles: only matter when driving forward ----
        if self.state in ('DRIVE', 'APPROACH', 'PASS', 'WALK', 'AROUND'):
            is_blocked, why = (False, '') if self.state == 'AROUND' else self.blocked()     # AROUND looks by itself
            hazard = self.robot.hazard()
            from_memory = not is_blocked and not hazard and self.state != 'AROUND' and self._close_ahead(heading)
            if from_memory:
                is_blocked, why = True, 'something close in front that the camera has seen before'
                if self.blocked_since is not None and now - self.blocked_since > self.s.avoid_after_s + 1.0:
                    # the camera does not see it and there is no way round: perhaps it is gone. Feel the way
                    self.things.forget_ahead(*self.spot, heading, 0.7)
                    self.no_reading, self.feel_to = True, self.robot.distance() + 0.4
                    is_blocked = from_memory = False
            if hazard:
                is_blocked, why = True, hazard
            if is_blocked:
                if self.blocked_since is None:
                    self.blocked_since = now
                    self._say('info', f'Stopped: {why}. Waiting for the path to clear.', now)
                self.blocked_reason = why
                self.speed = 0.0
                self.robot.drive(0.0, 0.0)
                waited = now - self.blocked_since
                if hazard == 'bumper pressed' and waited >= 1.5 and self.depth_scan is not None \
                        and (self.bumps < 3 or self.state == 'WALK'):
                    self.bumps += 1
                    self.met += 1
                    self.blocked_since = None
                    self._say('info', 'I touched something the camera does not see: backing off.', now)
                    self.things.touched(*self.spot, heading, now)
                    self.stepped_back = False
                    self.back = (self.state, self.robot.distance(), now, self.s.bumper_back_m)
                    self.state = 'BACK'
                    return self.result
                if self.state == 'WALK' and self.last_move and not hazard and waited >= self.s.avoid_after_s \
                        and self._go_around(heading, now, waited):
                    return self.result
                if self.state == 'WALK' and not hazard and waited >= (
                        self.s.wait_for_clear_s if self.walk_home or self.last_move or self._along() < 0.1 else 1.5):
                    self.blocked_since = None                    # as far as it can go: look from here
                    self._end_walk(now, blocked=True)
                    return self.result
                if self.state == 'DRIVE' and self.to_front and waited >= 1.5:
                    self.blocked_since = None       # no way round to the front of the sign: look from here
                    self._enter('SEARCH', now)
                    return self.result
                if self.state == 'APPROACH':
                    if sign is not None and self.last_sign_time == now and sign.distance_m <= 2.5:
                        self.wall_headings.append(heading + sign.wall_deg)       # standing still: sharp pictures
                    wall = self._wall_heading()
                    steep = wall is not None and abs(wrap(self.target_heading - wall)) >= 60.0      # right beside its wall
                    if not hazard and waited >= (0.8 if steep else 2.0) and not self.went_in_front \
                            and self._go_in_front(heading, now):
                        return self.result
                    self.last_sign_time = max(self.last_sign_time, now - 1.0)   # waiting does not count as losing the sign
                    goal = self.s.arrive_at_m if action == 'arrive' else self.s.turn_at_m
                    left_to_go = self.last_sign.forward_m - goal - (self.robot.distance() - self.last_sign_m)
                    if not hazard and waited >= 1.0 and left_to_go <= self.s.side_act_early_m:
                        # something stands just in front of the sign: this is the place, so do what the sign says
                        self.blocked_since = None
                        self._say('info', f'Path blocked {max(0.0, left_to_go):.1f} m before the place to act on '
                                          f'sign {self.next_id}: acting on it here.', now)
                        self._reached(self.last_sign, action, heading, now)
                        return self.result
                    if from_memory and waited >= 1.2 and self._step_back(now):
                        return self.result
                    if not hazard and waited >= self.s.avoid_after_s and self._go_around(heading, now, waited):
                        return self.result
                    if not hazard and self.found_from is not None and waited >= self.s.wait_for_clear_s \
                            and self.leg_block_searches < 4:
                        # seen from a place to the side, but a wall's corner or a thing is in between: go back from here
                        (self.origin_heading, at, spot), self.found_from = self.found_from, None
                        x, y, way = self.spot[0] - spot[0], self.spot[1] - spot[1], math.radians(self.origin_heading)
                        self.at = (at[0] - x * math.sin(way) + y * math.cos(way), at[1] + x * math.cos(way) + y * math.sin(way))
                        self.blocked_since = None
                        self.leg_block_searches += 1
                        self._say('info', f'I can see sign {self.next_id}, but the way to it is blocked from here.', now)
                        self._next_place(now)
                        return self.result
                left_to_go = self.pass_goal - self.robot.distance()
                sign_ahead = left_to_go - self.s.camera_ahead_m
                if self.state == 'PASS' and waited >= 1.0 and (
                        left_to_go <= self.s.side_act_early_m
                        or (sign_ahead <= self.s.stop_distance_m + 0.3 and self.pass_sign is not None
                            and abs(self.pass_sign.bearing_deg) <= 20.0)):   # the sign is on the wall that blocks
                    left_to_go = max(0.0, left_to_go)
                    # something (often the person holding the sign) blocks the last bit before the sign:
                    # the junction is right here, so do what the sign says now instead of waiting
                    self.blocked_since = None
                    self._say('info', f'Path blocked {left_to_go:.1f} m before '
                                      f'sign {self.next_id}: acting on it here.', now)
                    self._act_on_side_sign(action, now)
                    return self.result
                if self.state in ('DRIVE', 'PASS') and from_memory and waited >= 1.2 and self._step_back(now):
                    return self.result
                # it stays there: go round it (not at the junction's board: the sign that is needed should hang there)
                if self.state in ('DRIVE', 'PASS') and not hazard and not self._at_board(now) \
                        and waited >= (1.5 if self.looked_here else self.s.avoid_after_s) and self._go_around(heading, now, waited):
                    return self.result
                # at the junction's board, or already looked all round from here: no reason to wait long
                enough = 2.0 if self.looked_here or self._at_board(now) else self.s.wait_for_clear_s
                if self.state in ('DRIVE', 'APPROACH') and not hazard and self.seen_count == 0 and waited >= enough \
                        and self.leg_block_searches < 4:
                    # still blocked and the next sign not in view: look around for it here
                    self.blocked_since = None
                    self.leg_block_searches += 1
                    self.search_return_heading = self.target_heading
                    self._enter('SEARCH', now)
                    self.search_because_blocked = True
                    if self.looked_here:
                        self.circle_done = True      # the full turn here is done: on to the other places
                        self.hold_until = now
                    else:
                        self._say('info', f'Still blocked after {waited:.0f} s and {self._next_name()} not in view: '
                                          f'searching around.', now)
                elif waited >= self.s.blocked_give_up_s:
                    no_way = ' and there is no room to go round it' if self.no_way_at is not None else ''
                    self._finish('failed', f'FAILED: the path stayed blocked for {waited:.0f} s ({why}){no_way} '
                                           f'while looking for {self._next_name()}.', now)
                return self.result
            self.stepped_back = False
            if self.blocked_since is not None:
                self._say('info', f'Path clear again after {now - self.blocked_since:.1f} s. Going on.', now)
                self.blocked_since = None

        if self.state == 'SEARCH':
            self._search(sign, action, heading, now)
        elif self.state == 'DRIVE':
            self._drive(sign, action, heading, dt, now)
        elif self.state == 'APPROACH':
            self._approach(sign, action, heading, dt, now)
        elif self.state == 'PASS':
            self._pass(sign, action, heading, dt, now)
        elif self.state == 'WALK':
            self._walk(sign, action, heading, dt, now)
        elif self.state == 'AROUND':
            self._around(sign, action, heading, dt, now)
        elif self.state == 'BACK':
            self._back_off(heading, now)
        elif self.state == 'TURN':
            self._turn(heading, now)
        if not self.result and now - self.start_time > 600:
            self._finish('failed', 'FAILED: the delivery took longer than 10 minutes.', now)
        return self.result

    # ---------------------------------------------------------------- the states

    def _read(self, sign, action, now):
        """The next sign has just been read. Reports it and decides what follows."""
        self._say('sign', f'Read sign {sign.id} ({self.layout.describe(sign.id)}) at {sign.distance_m:.2f} m.', now)

    def _search(self, sign, action, heading, now):
        self.search_turned += self.search_dir * wrap(heading - self.search_last_heading)
        self.search_last_heading = heading
        if self.scanning:
            seen = {i: n for i, n in self.scan.items() if n[0] >= 2}
            first = self._first_rank()
            take = [i for i, n in seen.items() if n[1] == first]      # the very next junction: take it at once
            if not take and seen and self._looked_all():
                take = list(seen)
            if take:
                pick = min(take, key=lambda i: (seen[i][1], seen[i][2]))
                others = sorted(i for i in seen if i != pick)
                self.robot.drive(0.0, 0.0)
                self.scanning = False
                self.current = pick
                self.seen_count = 0
                also = f' (also saw {", ".join(map(str, others))}, those come later)' if others else ''
                self._say('info', f'Looked around: following sign {pick} ({self.layout.describe(pick)}) first{also}.', now)
                self.turn_goal = seen[pick][3]
                self.after_turn = 'look'
                self.state = 'TURN'
                return
        if sign is not None:
            self.robot.drive(0.0, 0.0)
            self._say('info', f'Found sign {sign.id} after turning {abs(self.search_turned):.0f} degrees.', now)
            origin, aside = self.origin_heading, self.at[0]           # aside: how far beside the corridor's line it stands
            beside = self.layout.place(sign.id) == 'side' and not self._faces_me(sign)
            if action == 'straight':
                self._read(sign, action, now)
                # carry on in the corridor's direction (where the robot faced before searching), if known
                corridor = self.search_return_heading
                if corridor is None:
                    # the start: a straight-on sign hangs beside the corridor, so do not drive at it. If it is
                    # roughly the way the robot was put down facing, that way is the corridor.
                    towards = heading + sign.bearing_deg
                    corridor = (self.search_start_heading
                                if abs(wrap(towards - self.search_start_heading)) <= 45.0 else towards)
                if origin is not None and abs(aside) > 0.2 and abs(wrap(corridor - origin)) < 5.0:
                    self.straight_on = corridor
                    self._walk_to((0.0, self.at[1]), home=True)
                    return
                self.target_heading = corridor
                self.turn_goal = self.target_heading
                self.after_turn = 'next'
                self.state = 'TURN'
            elif beside and abs(aside) <= 0.2:
                # face along the corridor again, then drive until level with the sign
                corridor = self.search_return_heading
                if corridor is None:
                    corridor = self.corridor_heading if self.corridor_heading is not None else heading + sign.bearing_deg
                along = sign.distance_m * math.cos(math.radians(wrap(heading + sign.bearing_deg - corridor)))
                self.pass_goal = self.robot.distance() + max(0.0, along) + self.s.camera_ahead_m
                self.turn_goal = corridor
                self.after_turn = 'pass'
                self.state = 'TURN'
            else:
                self.target_heading = heading + sign.bearing_deg
                if beside:           # seen from beside the corridor: drive up to it, and turn there from the corridor's way
                    near = abs(wrap(self.target_heading - origin)) <= 45.0 or self.leg_heading is not None
                    self.corridor_heading = origin if near else self.target_heading
                self._enter('APPROACH', now)
                self.seen_count = self.s.sign_confirm_frames
                self.found_from = (origin, self.at, self.spot) if math.hypot(*self.at) >= 0.1 else None
            self.origin_heading, self.at, self.other_at = None, (0.0, 0.0), None      # (the places stay used up)
            return
        if self._sharp_look(heading, now):
            return
        if self._looked_all():
            self.robot.drive(0.0, 0.0)
            if self.search_because_blocked and not self.looked_here:
                # not here: whatever blocked the way may have gone by now, so face the way ahead and check
                self.looked_here = True
                name = 'No sign is' if self.next_id is None else f'Sign {self.next_id} is not'
                self._say('info', f'{name} in view here: facing the way ahead again to see if the path is clear.', now)
                self.turn_goal = self.search_return_heading
                self.after_turn = 'retry'
                self.state = 'TURN'
                return
            self._next_place(now)
            return
        self.robot.drive(0.0, self.search_dir * self.s.search_speed_rad_s)

    def _next_place(self, now, home=False):
        """The sign is not in view from here: back to where the search began, then on to the next of
        settings.search_places. All of them used: the last move. After that: MISSING.
        home: the robot has just come back to where it began (or as near to it as it could)."""
        if self.origin_heading is None:
            self.origin_heading = self.search_start_heading if self.leg_heading is None else self.leg_heading
            self.at = (0.0, 0.0)
            self.looked_from = [self.at]
        name = 'No sign' if self.next_id is None else f'Sign {self.next_id} not'
        if self.place >= len(self.s.search_places):
            self._last_move(name, now)
            return
        way = WAYS[self.s.search_places[self.place][0]]
        # on the far side of where it began, seen from the next place: drive straight through, without stopping there
        through = self.at[0] * way[0] + self.at[1] * way[1] < 0 and abs(self.at[0] * way[1] - self.at[1] * way[0]) < 0.15
        if not home and not through and math.hypot(*self.at) >= 0.1:
            self._say('info', f'{name} found here: going back to where I began to look.', now)
            self._walk_to((0.0, 0.0), home=True)
            return
        self.place_name, metres = self.s.search_places[self.place]
        self.place += 1
        self._say('info', f'{name} found yet: moving {metres:.1f} m {self.place_name} to turn round and look there.', now)
        self._walk_to((way[0] * metres, way[1] * metres))

    def _last_move(self, name, now):
        """Not found from any of the places: once, go last_move_m the way the last sign showed and look there. Before the
        first sign there is no such way: go up to 1 m from another sign of the junction, if one was seen."""
        near = self.s.turn_at_m + 0.2
        if self.last_move:
            self._fail_missing(now)
        elif self.leg_heading is not None:
            self.last_move, self.place_name = True, 'on'
            self._say('info', f'{name} found from any place: going {self.s.last_move_m:.1f} m on, the way the last sign '
                              f'showed, for a last look.', now)
            self._walk_to((0.0, self.s.last_move_m))
        elif self._board_known() and self.other_at is not None and math.dist(self.other_at, self.at) > near + 0.2:
            self.last_move, self.place_name = True, f'towards sign {self.wrong_here[0]}'
            self._say('info', f'{name} found from any place: going closer to sign {self.wrong_here[0]}, which hangs at the '
                              f'same junction, for a last look.', now)
            self._walk_to(self.other_at, short_of=near)
        else:
            self._fail_missing(now)

    def _walk_to(self, target, home=False, short_of=0.0):
        """Turn towards a point (metres to the left, metres forward of where the search began), then drive there."""
        left, forward = target[0] - self.at[0], target[1] - self.at[1]
        self.walk_home = home
        self.walk_length = math.hypot(left, forward) - short_of
        self.turn_goal = self.origin_heading + math.degrees(math.atan2(left, forward))
        self.after_turn = 'walk'
        self.state = 'TURN'

    def _walk(self, sign, action, heading, dt, now):
        if sign is not None and self.straight_on is None:        # read on the way: use it at once
            self.speed = 0.0
            self.robot.drive(0.0, 0.0)
            self._note_walk()
            self.search_turned = 0.0
            self.search_last_heading = heading
            self._search(sign, action, heading, now)
            return
        if self.robot.distance() - self.walk_start >= self.walk_length \
                or self.last_move and self._at_board(now, self.s.turn_at_m + 0.2):
            self._end_walk(now)
            return
        self.robot.drive(self._ramp(self.s.drive_speed_m_s, dt), self._steer_to(self.turn_goal, heading))

    def _spot(self):
        """WALK: where the robot is now, from where the search began: (metres to the left, metres forward)."""
        went = max(0.0, self.robot.distance() - self.walk_start)
        way = math.radians(self.turn_goal - self.origin_heading)
        return self.at[0] + went * math.sin(way), self.at[1] + went * math.cos(way)

    def _along(self):
        """WALK: how far the robot is from where the search began, the way it is going (below 0: not back there yet)."""
        (left, forward), way = self._spot(), WAYS.get(self.place_name, WAYS['forward'])
        return left * way[0] + forward * way[1]

    def _note_walk(self):
        """This walk is over: note where the robot is (self.at). Returns how far it went."""
        went = max(0.0, self.robot.distance() - self.walk_start)
        self.at = self._spot()
        self.walk_start = self.robot.distance()
        return went

    def _end_walk(self, now, blocked=False):
        """At the place, or as near to it as the robot could get: note where it is, then turn round and look."""
        self.speed = 0.0
        self.robot.drive(0.0, 0.0)
        went = self._note_walk()
        if self.straight_on is not None:         # back on the corridor's line: do what the "straight on" sign says
            self.turn_goal, self.straight_on = self.straight_on, None
            self.after_turn = 'next'
            self.state = 'TURN'
            return
        if self.walk_home:
            self._next_place(now, home=True)
            return
        far = went if self.last_move and self.place_name != 'on' else self._along()
        if far < self.s.new_place_m or any(math.dist(self.at, p) < self.s.new_place_m for p in self.looked_from):
            self._say('info', f'No room to move {self.place_name} (only {max(0.0, far):.1f} m): I have already looked from '
                              f'here.', now)
            self._next_place(now)
            return
        if blocked:
            self._say('info', f'The way is blocked after {far:.1f} m: turning round here.', now)
        self.looked_from.append(self.at)
        if self.last_move:
            self.last_text = f', and once more {far:.1f} m {self.place_name}'
        else:
            self.places_tried.append(f'{far:.1f} m {self.place_name}')
        self._enter('SEARCH', now)

    def _looked_all(self):
        """SEARCH: True once the full turn is done."""
        return self.circle_done or self.search_turned >= self.s.search_turn_deg

    def _board_known(self):
        """True if another sign of the next junction was found: its direction is where the needed sign should be."""
        return (self.wrong_here is not None and self.wrong_count >= 2
                and self.layout.place(self.wrong_here[0]) == 'ahead')

    def _sharp_look(self, heading, now):
        """SEARCH: stop turning for a moment when a sharp picture is worth it. Returns True while it does."""
        if self.search_turned >= self.next_stop:
            self.next_stop = (self.search_turned // self.s.search_stop_deg + 1) * self.s.search_stop_deg
            self.hold_until = max(self.hold_until, now + self.s.stop_still_s)
        if self._at_board(now) and not self.board_looked:
            # another sign of this junction is here, so the needed one should hang beside it: face it and look
            self.board_looked = True
            self.face = self.wrong_here[2]
            if not self.wrong_said:
                self.wrong_said = True
                self._say('info', f'{self.layout.signs[self.next_id]["junction"]} is here: I see sign '
                                  f'{self.wrong_here[0]} but not sign {self.next_id} yet. Looking for it beside it.', now)
        if self.face is not None and not (self.seen_count > 0 and now < self.hold_until):
            error = wrap(self.face - heading)
            if abs(error) > 3.0:
                self.robot.drive(0.0, math.copysign(min(self.s.search_speed_rad_s, self._turn_speed(error)), error))
                return True
            self.face = None
            self.hold_until = now + self.s.still_look_s
        if now < self.hold_until:
            self.robot.drive(0.0, 0.0)
            return True
        return False

    def _drive(self, sign, action, heading, dt, now):
        if self.to_front:
            if self.robot.distance() - self.leg_start_m >= self.leg_limit_m:
                self.speed = 0.0
                self.robot.drive(0.0, 0.0)
                self.to_front = False
                self.leg_limit_m = self.s.max_leg_m
                self.turn_goal = self.front_heading
                self.after_turn = 'front look'
                self.state = 'TURN'
                return
            self.robot.drive(self._ramp(self.s.drive_speed_m_s, dt), self._steer_to(self.target_heading, heading))
            return
        if sign is not None:
            if action == 'straight':
                if sign.forward_m <= self.s.straight_read_m:
                    self._read(sign, action, now)
                    self._next_leg(now)
                    return
            elif self.layout.place(sign.id) == 'side' and not self._faces_me(sign):
                if self.corridor_heading is None:
                    self.corridor_heading = self.target_heading
                self.pass_goal = self.robot.distance() + sign.forward_m + self.s.camera_ahead_m
                self._enter('PASS', now)
                self._say('info', f'Sign {sign.id} is beside the corridor {sign.forward_m:.1f} m ahead: '
                                  f'driving until level with it.', now)
                return
            else:
                if self.corridor_heading is None:
                    self.corridor_heading = self.target_heading   # the gyro heading it has been driving along
                self._enter('APPROACH', now)
                self.seen_count = self.s.sign_confirm_frames
                self._approach(sign, action, heading, dt, now)
                return
        driven = self.robot.distance() - self.leg_start_m
        if self.look_began is not None and driven > 0.3:
            self._new_place()                    # going on after a blocked path cleared
        if self._at_board(now, self.s.turn_at_m + 0.2):
            # at the junction, but only another of its signs is in view: do not drive into the board, look for it
            self.speed = 0.0
            self.robot.drive(0.0, 0.0)
            self.search_return_heading = self.target_heading
            self._enter('SEARCH', now)
            return
        in_view = self.last_sign is not None and now - self.last_sign_time < 1.0
        if driven >= self.leg_limit_m and not in_view:
            self.speed = 0.0
            self.robot.drive(0.0, 0.0)
            self._say('info', f'Drove {driven:.1f} m without reading {self._next_name()}: searching around.', now)
            self.search_return_heading = self.target_heading
            self._enter('SEARCH', now)
            return
        wanted = self.s.drive_speed_m_s
        if self.last_sign is not None and now - self.last_sign_time < 1.0:
            # the next sign is in view but not confirmed yet: its distance sets the speed (faster if far)
            goal = self.s.straight_read_m if action == 'straight' else self.s.turn_at_m
            wanted = max(wanted, self._sign_speed(self.last_sign.forward_m - goal))
        speed = self._ramp(wanted, dt)
        self.robot.drive(speed, self._steer_to(self.target_heading, heading))

    def _approach(self, sign, action, heading, dt, now):
        if sign is not None:
            self.target_heading = heading + sign.bearing_deg         # keep pointing at the sign
            self.finishing = False
            if sign.distance_m <= self.s.wall_measure_m and self.last_sign_time == now:      # a new picture
                self.wall_headings.append(heading + sign.wall_deg)
            goal = self.s.arrive_at_m if action == 'arrive' else self.s.turn_at_m
            if sign.forward_m <= goal:
                self._reached(sign, action, heading, now)
                return
            speed = self._ramp(self._sign_speed(sign.forward_m - goal), dt)
            error = math.radians(sign.bearing_deg)
            limit = self.s.max_steer_rad_s
            self.robot.drive(speed, max(-limit, min(limit, self.s.sign_gain * error)))
            return
        gone = now - self.last_sign_time
        goal = self.s.arrive_at_m if action == 'arrive' else self.s.turn_at_m
        to_go = self.last_sign.forward_m - goal                 # how far it still was when the sign was last seen
        if to_go <= self.s.finish_unseen_m:
            # nearly there and the place is known: the wheels count the rest, no need to see the sign
            if self.robot.distance() - self.last_sign_m >= to_go:
                self._reached(self.last_sign, action, heading, now)
                return
            if gone > self.s.lost_sign_stop_s and not self.finishing:
                self.finishing = True
                self._say('info', f'Sign {self.next_id} is out of view, last seen {to_go:.1f} m before the place to act on '
                                  f'it: driving the rest by the wheels.', now)
        # farther away: for a moment keep going the way it was; if it stays away, stop and wait (the person holding it
        # may have lowered or turned it), then search
        elif gone > self.s.lost_sign_search_s:
            if self.things.room(self.spot, self._sign_place(goal)) < 0.2 and self._go_around(heading, now, gone):
                return                       # something stands between the robot and the sign
            self.lost_count += 1
            if self.lost_count >= self.s.lost_sign_tries:
                self._finish('failed', f'FAILED: I found sign {self.next_id} ({self.layout.describe(self.next_id)}) but lost '
                                       f'sight of it {self.lost_count} times on the way to it. Turn it to face the robot, '
                                       f'or take away what hides it.', now)
                return
            self._say('info', f'Lost sight of sign {self.next_id} while driving up to it: searching around.', now)
            self.search_return_heading = None
            self.search_because_blocked = False
            self._enter('SEARCH', now)
            return
        elif gone > self.s.lost_sign_stop_s:
            if self.speed > 0:
                self._say('info', f'Sign {self.next_id} is out of view ({self.last_sign.distance_m:.1f} m away): stopping '
                                  f'and waiting for it.', now)
            self.speed = 0.0
            self.robot.drive(0.0, 0.0)
            return
        speed = self._ramp(self.s.approach_speed_m_s, dt)
        self.robot.drive(speed, self._steer_to(self.target_heading, heading))

    def _reached(self, sign, action, heading, now):
        """At a sign on the wall ahead: do what it says (turn, or stop if it is the destination)."""
        self.speed = 0.0
        self.robot.drive(0.0, 0.0)
        self._read(sign, action, now)
        if action == 'arrive':
            self._finish('arrived', f'ARRIVED at {self._where(sign.id)}.', now)
            return
        # turns are measured from the wall the sign hangs on, not from however the robot came to it; without a good
        # measurement of the wall, from the corridor's direction (known from the gyro since the last turn).
        # A sign meant for beside the corridor may be angled towards the robot, so its wall says nothing.
        base = self._wall_heading() if self.layout.place(sign.id) == 'ahead' else None
        if base is None:
            base = self.corridor_heading if self.corridor_heading is not None else self.target_heading
        elif abs(wrap(self.target_heading - base)) >= 10.0:
            self._say('info', f'I came to sign {sign.id} at an angle of {abs(wrap(self.target_heading - base)):.0f} '
                              f'degrees: turning {abs(TURN_FOR[action]):.0f} degrees from its wall.', now)
        self.turn_goal = base + TURN_FOR[action]
        self.after_turn = 'next'
        self.state = 'TURN'

    def _go_in_front(self, heading, now):
        """Blocked while driving up to a sign: if it is the sign's own wall that is in the way, because the robot comes
        from far to the side, drive round to a place straight in front of the sign. Returns False if it is not."""
        s, sign, wall = self.s, self.last_sign, self._wall_heading()
        if wall is None:
            return False
        towards = heading + sign.bearing_deg
        slant = min(85.0, abs(wrap(towards - wall)))
        half_width = s.robot_width_m / 2 + s.side_margin_m
        if slant < 45.0 or sign.distance_m > s.stop_distance_m + half_width * math.tan(math.radians(slant)) + 0.25:
            return False
        a, b, front = math.radians(towards), math.radians(wall), s.turn_at_m + 0.3
        x = sign.distance_m * math.cos(a) - front * math.cos(b)
        y = sign.distance_m * math.sin(a) - front * math.sin(b)
        self.blocked_since = None
        self._new_place()
        self.went_in_front = True
        self.front_heading = wall
        self.leg_limit_m = math.hypot(x, y)
        self._say('info', f'Sign {sign.id} is turned {slant:.0f} degrees away, so its wall is in my way: driving round '
                          f'to stand in front of it ({self.leg_limit_m:.1f} m).', now)
        self.turn_goal = math.degrees(math.atan2(y, x))
        self.after_turn = 'front'
        self.state = 'TURN'
        return True

    def _wall_heading(self):
        """The heading that faces the sign's wall squarely: the middle value of the last pictures taken near the sign
        (one picture can be a few degrees off). None if there are too few, or they do not agree."""
        last = self.wall_headings[-15:]
        if len(last) < 5:
            return None
        offsets = sorted(wrap(h - last[-1]) for h in last)
        middle = offsets[len(offsets) // 2]
        if sorted(abs(o - middle) for o in offsets)[len(offsets) // 2] > 6.0:
            return None
        base = last[-1] + middle
        return base if abs(wrap(base - self.target_heading)) <= 80.0 else None

    def _pass(self, sign, action, heading, dt, now):
        """A sign beside the corridor: keep driving straight until the robot is level with it, then act.
        While the sign is still in view its distance is measured again; after it leaves the view (it is beside
        the robot by then) the wheel encoders count the rest."""
        if sign is not None and self._faces_me(sign):
            self._say('info', f'Sign {sign.id} is on the wall ahead, facing me: driving up to it and turning there.', now)
            self._enter('APPROACH', now)
            self.seen_count = self.s.sign_confirm_frames
            self._approach(sign, action, heading, dt, now)
            return
        if sign is not None and sign.forward_m > 0.3:
            self.pass_goal = self.robot.distance() + sign.forward_m + self.s.camera_ahead_m
            self.pass_sign = sign
        if self.robot.distance() >= self.pass_goal:
            self._act_on_side_sign(action, now)
            return
        speed = self._ramp(self._sign_speed(self.pass_goal - self.robot.distance()), dt)
        self.robot.drive(speed, self._steer_to(self.target_heading, heading))

    def _act_on_side_sign(self, action, now):
        """The robot is at a side sign (level with it, or blocked just before it): turn, or stop if it is the end."""
        self.speed = 0.0
        self.robot.drive(0.0, 0.0)
        self.pass_sign = None
        self._say('sign', f'At sign {self.next_id} ({self.layout.describe(self.next_id)}).', now)
        if action == 'arrive':
            self._finish('arrived', f'ARRIVED at {self._where(self.next_id)}.', now)
            return
        base = self.corridor_heading if self.corridor_heading is not None else self.target_heading
        self.turn_goal = base + TURN_FOR[action]
        self.after_turn = 'next'
        self.state = 'TURN'

    def _turn(self, heading, now):
        error = wrap(self.turn_goal - heading)
        if abs(error) <= self.s.turn_tolerance_deg:
            self.robot.drive(0.0, 0.0)
            self.target_heading = self.turn_goal
            if not self.after_turn.startswith('around'):
                self.corridor_heading = self.turn_goal
            if self.after_turn == 'next':
                done = self.layout.action(self.next_id)
                self._next_leg(now, done if done in TURN_FOR else None)
            elif self.after_turn == 'pass':
                self._enter('PASS', now)
            elif self.after_turn == 'around':
                self.state = 'AROUND'
                self.detour['look until'] = now + 0.6
            elif self.after_turn == 'around on':
                self._after_detour(heading, now)
            elif self.after_turn in ('look', 'around look'):
                # facing the chosen sign: read it again, then act as usual (a full turn more if it is missed)
                keep = self.current
                self._enter('SEARCH', now)
                self.scanning = False
                self.current = keep
            elif self.after_turn == 'walk':
                self.corridor_heading = None
                self._enter('WALK', now)
                self.walk_start = self.robot.distance()
            elif self.after_turn == 'front':
                self.corridor_heading = None
                self._enter('DRIVE', now)
                self.to_front = True
            elif self.after_turn == 'front look':
                self.corridor_heading = None
                self.search_return_heading = None
                self._enter('SEARCH', now)
            elif self.after_turn == 'retry':
                self._enter('DRIVE', now)
            return
        self.robot.drive(0.0, math.copysign(self._turn_speed(error), error))

    # ---------------------------------------------------------------- going round an obstacle

    def _sign_place(self, goal):
        """Where the robot stands when it has come to the next sign along a straight line from here."""
        x, y = self.sign_spot[0] - self.spot[0], self.sign_spot[1] - self.spot[1]
        part = max(0.0, 1.0 - (goal + self.s.camera_ahead_m) / max(0.01, math.hypot(x, y)))
        return self.spot[0] + part * x, self.spot[1] + part * y

    def _go_around(self, heading, now, waited):
        """Something stands in the way and stays: begin to go round it. Returns False if there is no way round."""
        s = self.s
        if self.depth_scan is None or self.detours >= s.avoid_tries or not len(self.things.solid()) \
                or self.no_way_at is not None and math.dist(self.no_way_at, self.spot) < 0.3:
            return False
        to_sign = self.state == 'APPROACH' and self.sign_spot is not None
        line = self.target_heading
        if to_sign:
            line = math.degrees(math.atan2(self.sign_spot[1] - self.spot[1], self.sign_spot[0] - self.spot[0]))
        elif self.state == 'WALK':
            line = self.turn_goal
        still = None
        if self.state == 'PASS':
            still = self.pass_goal - self.robot.distance()
        elif self.state == 'DRIVE':
            still = self.leg_limit_m - (self.robot.distance() - self.leg_start_m)
        elif self.state == 'WALK':
            still = self.walk_length - (self.robot.distance() - self.walk_start)
            if still < 0.3:
                self.detour = None
                return False
        self.detour = {'state': self.state, 'to sign': to_sign, 'from': self.spot, 'line': line, 'still': still,
                       'corridor': self.corridor_heading, 'began': now, 'plans': 0, 'lean': 0, 'next': None, 'last': False,
                       'look until': now, 'odd since': None, 'at': self._spot() if self.state == 'WALK' else None}
        way = self._way_round(heading)
        if not way:
            self.no_way_at, self.detour = self.spot, None
            self._say('info', 'It stays there, and I see no room to go round it.', now)
            return False
        self.detours += 1
        self.met += 1
        self.blocked_since = None
        self.found_from = None
        if self.state != 'WALK':
            self._new_place()
        side = 'left' if self.detour['lean'] > 0 else 'right'
        self._say('info', f'Still in the way after {waited:.0f} s: going round it on the {side}.', now)
        self.state = 'AROUND'
        return True

    def _close_ahead(self, heading):
        """True if the memory knows something right in front, nearer than the depth camera can see (after a step back to see
        it again: also if it is a little farther away)."""
        way, reach = math.radians(heading), self.s.camera_ahead_m + self.s.min_range_m - 0.05
        if self.stepped_back:
            reach += self.s.step_back_m + 0.1
        half = self.s.robot_width_m / 2
        a, b = ((self.spot[0] + m * math.cos(way), self.spot[1] + m * math.sin(way)) for m in (0.1, reach - half))
        return self.things.room(a, b) < half

    def _way_round(self, heading):
        """Asks for the shortest free way: to a place at the right distance from the sign, or, with no sign to go to, back to
        the straight line behind the obstacle. None: there is no way."""
        s, d = self.s, self.detour
        c, n = math.cos(math.radians(d['line'])), math.sin(math.radians(d['line']))
        if d['to sign']:
            x, y = self.sign_spot[0] - d['from'][0], self.sign_spot[1] - d['from'][1]
            left0, forward0 = -x * n + y * c, x * c + y * n              # the sign, seen from where the detour began
            goal = s.arrive_at_m if self.layout.action(self.next_id) == 'arrive' else s.turn_at_m
            goal += s.camera_ahead_m
            wall = self._wall_heading()
            facing = math.radians(0.0 if wall is None else max(-45.0, min(45.0, wrap(wall - d['line']))))
            forward_m = max(0.1, forward0 - 0.35)

            def stop_here(left, forward):
                x, y = forward0 - forward, left0 - left                  # from there to the sign
                away = np.hypot(x, y)
                square_on = np.abs((np.arctan2(y, x) - facing + np.pi) % (2 * np.pi) - np.pi)
                ring = np.where(np.abs(away - goal + 0.03) <= 0.06, 0.3 * square_on, np.inf)
                near = np.where((away > goal) & (away <= goal + 0.5), 3.0 + 6.0 * (away - goal), np.inf)   # not nearer? here
                return np.where(square_on <= math.radians(55.0), np.minimum(ring, near), np.inf)
        else:
            forward_m = 1.6 if d['state'] == 'DRIVE' else max(0.2, min(1.6, d['still']))      # (no farther than it was to go)

            def stop_here(left, forward):
                return np.where(forward >= forward_m - 0.06, 2.0 * np.abs(left), np.inf)
        way = self.things.way(self.spot, d['from'], d['line'], forward_m, stop_here, d['lean'])
        if way:
            x, y = way[0][0] - d['from'][0], way[0][1] - d['from'][1]
            aside = -x * n + y * c
            if abs(aside) > 0.1:
                d['lean'] = 1 if aside > 0 else -1
        return way

    def _around(self, sign, action, heading, dt, now):
        d, s = self.detour, self.s
        if d['state'] in ('DRIVE', 'WALK') and not d['to sign'] and sign is not None and action != 'straight' \
                and (self.layout.place(sign.id) == 'ahead' or self._faces_me(sign)):
            d['to sign'], d['state'], d['next'] = True, 'APPROACH', None        # the next sign is in view: go to it
            self.speed = 0.0
        if d['next'] is None:
            self.speed = 0.0
            self.robot.drive(0.0, 0.0)
            if now < d['look until']:
                self.blocked()                                    # keeps the obstacle stop up to date
                return
            d['plans'] += 1
            if d['to sign']:
                goal = s.arrive_at_m if action == 'arrive' else s.turn_at_m
                place = self._sign_place(goal)
                if math.dist(place, self.spot) > 0.15 and self.things.room(self.spot, place) >= s.robot_width_m / 2 + 0.12:
                    self._say('info', f'The way to sign {self.next_id} is free now: facing it again.', now)
                    self.turn_goal = math.degrees(math.atan2(self.sign_spot[1] - self.spot[1], self.sign_spot[0] - self.spot[0]))
                    self.after_turn = 'around look'
                    self.state = 'TURN'
                    return
            way = self._way_round(heading) if d['plans'] <= 25 and now - d['began'] <= 90.0 else None
            if way is None:
                self.no_way_at = self.spot
                self._say('info', 'There is no way round it.', now)
                self._leave_detour(now)
                return
            if not way:                                           # it is there already
                self._leave_detour(now, arrived=True)
                return
            towards = math.degrees(math.atan2(way[0][1] - self.spot[1], way[0][0] - self.spot[0]))
            if abs(wrap(towards - heading)) > 8.0 and math.dist(way[0], self.spot) > 0.04:
                self.turn_goal = towards
                self.after_turn = 'around'
                self.state = 'TURN'
                return
            d['next'], d['last'], d['way'], d['odd since'] = way[0], len(way) == 1, towards, None
        left_m = math.dist(d['next'], self.spot)
        if left_m > 0.15:
            d['way'] = math.degrees(math.atan2(d['next'][1] - self.spot[1], d['next'][0] - self.spot[0]))
        c, n = math.cos(math.radians(d['way'])), math.sin(math.radians(d['way']))
        if left_m <= 0.03 or (d['next'][0] - self.spot[0]) * c + (d['next'][1] - self.spot[1]) * n <= 0.02:
            d['next'] = None
            if d['last']:
                self._leave_detour(now, arrived=True)
            return
        # something new on this line, or something the memory does not explain right in front: stop, look, ask again
        ahead = (self.spot[0] + 0.65 * c, self.spot[1] + 0.65 * n)
        is_blocked, _why = self.blocked()
        if not is_blocked or self.things.room(self.spot, ahead) < s.robot_width_m / 2 + s.side_margin_m + 0.03:
            d['odd since'] = None
        elif d['odd since'] is None:
            d['odd since'] = now
        odd = d['odd since'] is not None and now - d['odd since'] > 0.4
        start = min(left_m, 0.1)                                  # (it may begin close beside a thing)
        near = self.things.room((self.spot[0] + start * c, self.spot[1] + start * n), d['next'])
        if odd or near < s.robot_width_m / 2 + 0.03:
            if odd:
                self.things.touched(self.spot[0] + 0.15 * c, self.spot[1] + 0.15 * n, d['way'], now)
            self.speed = 0.0
            self.robot.drive(0.0, 0.0)
            d['next'], d['look until'] = None, now + 0.6
            return
        self.robot.drive(self._ramp(min(s.avoid_speed_m_s, 0.06 + left_m), dt), self._steer_to(d['way'], heading))

    def _leave_detour(self, now, arrived=False):
        """AROUND is over, at the place it wanted to go to or because there is no way: face the sign, or along the line."""
        d = self.detour
        self.speed = 0.0
        self.robot.drive(0.0, 0.0)
        d['arrived'] = arrived
        self.turn_goal = d['line']
        if d['to sign']:
            self.turn_goal = math.degrees(math.atan2(self.sign_spot[1] - self.spot[1], self.sign_spot[0] - self.spot[0]))
        self.after_turn = 'around on'
        self.state = 'TURN'

    def _after_detour(self, heading, now):
        """Facing the sign, or along the line again: go on with what the robot did before."""
        d, self.detour = self.detour, None
        action = self.layout.action(self.next_id) if self.next_id is not None else None
        self.corridor_heading = d['corridor']
        if d['to sign']:
            self.state = 'APPROACH'
            self.seen_count = self.s.sign_confirm_frames
            self.last_sign_time = now
            if d['arrived']:
                self._say('info', f'Something stands in front of sign {self.next_id}: acting on it from beside that.', now)
                self._reached(self.last_sign, action, heading, now)
            return
        went = ((self.spot[0] - d['from'][0]) * math.cos(math.radians(d['line']))
                + (self.spot[1] - d['from'][1]) * math.sin(math.radians(d['line'])))
        if d['arrived']:
            self._say('info', 'Past it: going on.', now)
        if d['state'] == 'WALK':
            # the last move of the search: note where it is now, then do the rest of it
            x, y, way = self.spot[0] - d['from'][0], self.spot[1] - d['from'][1], math.radians(self.origin_heading)
            self.at = (d['at'][0] - x * math.sin(way) + y * math.cos(way), d['at'][1] + x * math.cos(way) + y * math.sin(way))
            self.state = 'WALK'
            self.walk_start = self.robot.distance()
            self.walk_length = max(0.0, d['still'] - went)
            return
        if d['state'] == 'PASS':
            self._enter('PASS', now)
            self.pass_goal = self.robot.distance() + d['still'] - went
            if self.pass_goal - self.robot.distance() <= 0.03:
                self._act_on_side_sign(action, now)
            return
        self._enter('DRIVE', now)
        self.leg_limit_m = max(self.s.max_leg_m, d['still'] - went)

    def _step_back(self, now):
        """The camera cannot see the thing in front any more (low things vanish when they are near). Go back a little, the
        way it came, to see whether it is still there. Returns False if it did that already."""
        if self.stepped_back:
            return False
        self.stepped_back = True
        self.back = (self.state, self.robot.distance(), now, self.s.step_back_m)
        self.state = 'BACK'
        return True

    def _back_off(self, heading, now):
        """BACK: straight back, the way it came. Then round the thing, if the bumper found it."""
        state, wheels, began, far = self.back
        hazard = self.robot.hazard()
        if hazard in (None, 'bumper pressed') and wheels - self.robot.distance() < far and now - began < 5.0:
            self.robot.drive(-0.10, 0.0)
            return
        self.robot.drive(0.0, 0.0)
        self.speed = 0.0
        self.state = state
        if self.stepped_back:
            return                                 # (the obstacle check goes on waiting, now with the thing in sight)
        if state == 'WALK':
            self._end_walk(now, blocked=True)
        elif state == 'AROUND':
            self.detour['next'], self.detour['look until'] = None, now + 0.4
        else:
            self._go_around(heading, now, 0.0)

    def _turn_speed(self, error_deg):
        """How fast to turn when this far from the wanted heading: slower for the last part."""
        return min(self.s.turn_speed_rad_s, max(self.s.turn_slow_rad_s, abs(math.radians(error_deg)) * 1.5))

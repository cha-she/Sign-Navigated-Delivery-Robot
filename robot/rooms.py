"""Adds, changes and deletes rooms in layout.json, for the dashboard's "Rooms & routes" editor.

A room is given as its name and the path from the start: the junctions in order, and the way to go at each
(left, straight or right). Each (junction, way) pair is one sign. A pair that layout.json already has keeps its
sign number; a new pair, and a new room's door, get the lowest free marker number from 10 up. Markers that other people's
signs showed in earlier runs (reports/deliveries.log: "not in layout.json") are never given out, so the robot
cannot mistake a sign of someone else for one of ours.
The changed layout is checked (robot/layout.py) before it is written, and the file before the change is kept as
reports/layout_backup.json.
"""
import json
import os
import re
import shutil

from robot.layout import ACTIONS, DEFAULT_FILE, Layout, normalise

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUT_FILE = DEFAULT_FILE
LOG_FILE = os.path.join(HERE, 'reports', 'deliveries.log')
BACKUP_FILE = os.path.join(HERE, 'reports', 'layout_backup.json')
MARKERS = 50                              # DICT_4X4_50 has markers 0 to 49
WAYS = ('left', 'straight', 'right')
MAX_STEPS = 10


def read(path=None):
    with open(path or LAYOUT_FILE, encoding='utf-8') as f:
        return json.load(f)


def write(data, path=None):
    """Writes layout.json in its usual layout (one sign and one route per line), after checking it."""
    path = path or LAYOUT_FILE
    text = text_of(data)
    Layout(json.loads(text))                       # raises ValueError if anything is wrong; nothing is written
    os.makedirs(os.path.dirname(BACKUP_FILE), exist_ok=True)
    if os.path.exists(path):
        shutil.copyfile(path, BACKUP_FILE)
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(path + '.tmp', path)


def text_of(data):
    parts = []
    for key, value in data.items():
        if key in ('signs', 'routes') and isinstance(value, dict):
            rows = [f'    {json.dumps(k)}: {json.dumps(v)}' for k, v in value.items()]
            parts.append(f'  {json.dumps(key)}: {{\n' + ',\n'.join(rows) + '\n  }')
        else:
            parts.append(f'  {json.dumps(key)}: {json.dumps(value)}')
    return '{\n' + ',\n'.join(parts) + '\n}\n'


def seen_markers():
    """Marker numbers seen in earlier runs that are not ours (other people's signs in the room)."""
    try:
        with open(LOG_FILE, encoding='utf-8', errors='replace') as f:
            text = f.read()
    except OSError:
        return set()
    return {int(n) for n in re.findall(r'sign (\d+)\s*[:(]\s*not in layout', text)}


def clean_name(name):
    """'2', 'Room 2' and 'room2' all become 'room 2'; other names are kept as typed (spaces tidied)."""
    name = ' '.join(str(name or '').split())
    if re.fullmatch(r'\d+', name):
        return f'room {name}'
    m = re.fullmatch(r'(?i)room\s*(\d+)', name)
    return f'room {m.group(1)}' if m else name


def door_of(name):
    return (name[:1].upper() + name[1:]) + ' door'


def tidy_junction(name):
    """'junction d' becomes 'Junction D'; other names start with a capital letter."""
    name = ' '.join(str(name or '').split())
    m = re.fullmatch(r'(?i)junction\s*([a-z0-9]+)', name)
    return f'Junction {m.group(1).upper()}' if m else name[:1].upper() + name[1:]


def overview(data=None):
    """Everything the editor shows: junctions, signs (with the routes using each) and routes."""
    data = data or read()
    layout = Layout(data)
    junctions = list(layout.order)
    for sign in layout.signs.values():
        if sign['do'] != 'arrive' and sign['junction'] not in junctions:
            junctions.append(sign['junction'])
    used = {i: [] for i in layout.signs}
    for name in layout.destinations():
        for i in layout.route(name):
            used[i].append(name)
    return {
        'junctions': junctions,
        'signs': [{'id': i, 'junction': s['junction'], 'do': s['do'], 'at': s['at'], 'text': layout.describe(i),
                   'used_by': used[i]} for i, s in layout.signs.items()],
        'routes': [{'name': n, 'signs': layout.route(n)} for n in layout.destinations()],
        'not_ours': sorted(seen_markers()),
    }


def plan(body, data=None):
    """Works out the room described by body = {'name', 'old' (the name being edited, or ''), 'steps':
    [{'junction', 'do'}, ...]}. Returns (new layout data, report). Raises ValueError with a plain message."""
    data = json.loads(json.dumps(data or read()))          # a copy to change
    signs = data.setdefault('signs', {})
    routes = data.setdefault('routes', {})
    order = data.setdefault('order', [])
    name = clean_name(body.get('name'))
    old = str(body.get('old') or '')
    if not re.search(r'[A-Za-z0-9]', name):
        raise ValueError('Type the room name, for example "room 2".')
    if normalise(name) == 'follow':
        raise ValueError('"follow" is kept for Follow the signs. Choose another name.')
    if len(name) > 30:
        raise ValueError('The name is too long (30 letters at most).')
    for existing in routes:
        if normalise(existing) == normalise(name) and normalise(existing) != normalise(old):
            raise ValueError(f'"{existing}" already exists. Choose another name, or edit that room.')
    if old and not any(normalise(r) == normalise(old) for r in routes):
        raise ValueError(f'"{old}" is not in layout.json any more. Reload the page.')

    steps = body.get('steps') or []
    if len(steps) > MAX_STEPS:
        raise ValueError(f'At most {MAX_STEPS} junctions on one path.')
    taken = {int(k) for k in signs}
    avoid = seen_markers()

    def free_number():                              # 10 and up first (next to our numbers), then 0 to 9
        for i in list(range(10, MARKERS)) + list(range(10)):
            if i not in taken and i not in avoid:
                taken.add(i)
                return i
        raise ValueError('All 50 marker numbers are in use. Delete a room or sign first.')

    def spelled(junction):                          # use the spelling layout.json already has
        for s in signs.values():
            if str(s.get('junction', '')).lower() == junction.lower():
                return s['junction']
        return junction

    def find(junction, do):
        for k, s in signs.items():
            if str(s.get('junction', '')).lower() == junction.lower() and s.get('do') == do:
                return int(k)
        return None

    # a renamed room keeps its door sign (same number, so the sign on the wall still works): give it the new name
    if old and normalise(old) != normalise(name) and find(door_of(name), 'arrive') is None:
        old_route = next(ids for r, ids in routes.items() if normalise(r) == normalise(old))
        door = str(old_route[-1])
        others = [r for r, ids in routes.items() if normalise(r) != normalise(old) and old_route[-1] in ids]
        if door in signs and signs[door].get('junction') == door_of(old) and not others:
            signs[door]['junction'] = door_of(name)

    route, report, new_signs, seen = [], [], [], set()
    wanted = [(tidy_junction(st.get('junction', '')), str(st.get('do', '')).lower()) for st in steps]
    wanted.append((door_of(name), 'arrive'))
    for n, (junction, do) in enumerate(wanted, start=1):
        last = n == len(wanted)
        if not junction:
            raise ValueError(f'Junction {n} has no name.')
        if not last:
            if junction.lower().endswith(' door'):
                raise ValueError(f'"{junction}": a junction name cannot end with "door".')
            if do not in WAYS:
                raise ValueError(f'{junction}: choose the way to go there (left, straight or right).')
            if junction.lower() in seen:
                raise ValueError(f'{junction} is on the path twice. A path passes each junction once.')
            seen.add(junction.lower())
        junction = spelled(junction)
        number = find(junction, do)
        new = number is None
        if new:
            number = free_number()
            sign = {'junction': junction, 'do': do, 'at': 'side' if do == 'straight' else 'ahead'}
            new_signs.append((number, sign))
        route.append(number)
        report.append({'id': number, 'junction': junction, 'do': do, 'new': new,
                       'text': f'{junction}: {ACTIONS[do]}'})

    # new signs go next to the other signs of their junction; door signs at the end
    items = list(signs.items())
    for number, sign in new_signs:
        same = [i for i, (_k, s) in enumerate(items) if s.get('junction') == sign['junction']]
        doors = [i for i, (_k, s) in enumerate(items) if s.get('do') == 'arrive']
        where = same[-1] + 1 if same else (len(items) if sign['do'] == 'arrive' or not doors else doors[0])
        items.insert(where, (str(number), sign))
    data['signs'] = dict(items)

    # follow mode: a new junction comes in "order" right after the junction before it on this path
    for k, (junction, do) in enumerate(wanted[:-1]):
        junction = spelled(junction)
        if junction in order:
            continue
        before = spelled(wanted[k - 1][0]) if k else None
        order.insert(order.index(before) + 1 if before in order else (0 if k == 0 else len(order)), junction)

    kept = [(k, v) for k, v in routes.items() if normalise(k) not in (normalise(old), normalise(name))]
    kept.append((name, route))
    kept.sort(key=room_order)
    data['routes'] = dict(kept)
    Layout(data)                                     # the same checks the robot makes when it starts
    return data, {'name': name, 'route': route, 'signs': report, 'warnings': warnings(data, name)}


def room_order(item):
    m = re.fullmatch(r'room (\d+)', item[0].lower())
    return (0, int(m.group(1)), '') if m else (1, 0, item[0].lower())


def warnings(data, name):
    """A junction that this room reaches by other turns than another room does: the path is probably wrong
    (the robot would look for that junction's sign somewhere else)."""
    layout = Layout(data)
    ways = {}                                        # junction -> {turns before it: [room names]}
    for room in layout.destinations():
        before = []
        for i in layout.route(room):
            sign = layout.signs[i]
            if sign['do'] == 'arrive':
                break
            ways.setdefault(sign['junction'], {}).setdefault(tuple(before), []).append(room)
            before.append(f'{sign["junction"].replace("Junction ", "")} {sign["do"]}')
    out = []
    for junction, by_path in ways.items():
        if len(by_path) > 1 and any(name in rooms for rooms in by_path.values()):
            how = '; '.join(f'{", ".join(rooms)}: {" → ".join(path) or "first junction"}'
                            for path, rooms in by_path.items())
            out.append(f'{junction} is reached in different ways ({how}). Check the path is right.')
    return out


def save(body):
    data, report = plan(body)
    write(data)
    return report


def delete(name):
    data = read()
    routes = data.get('routes', {})
    for existing in list(routes):
        if normalise(existing) == normalise(name):
            del routes[existing]
            if not routes:
                raise ValueError('This is the last room. Add another room before deleting it.')
            write(data)
            return existing
    raise ValueError(f'"{name}" is not in layout.json.')

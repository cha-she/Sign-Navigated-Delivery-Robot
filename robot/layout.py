"""Reads layout.json: what each sign means, and the route (list of signs) to each destination.

This is not a map. There are no positions or distances in it. Each sign says which junction it belongs to and
what to do there; a route only lists which signs to follow, in order.
"""
import json
import os

ACTIONS = {
    'left': 'turn LEFT',
    'right': 'turn RIGHT',
    'straight': 'go STRAIGHT on',
    'back': 'turn AROUND',
    'arrive': 'ARRIVED',
}
# where a sign hangs: on the wall the robot drives towards ("ahead"), or beside the corridor at the junction ("side")
PLACES = ('ahead', 'side')
# layout.json sits in the project folder, one level above this file
DEFAULT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'layout.json')


def normalise(name):
    """'Room 4', 'room4' and ' ROOM  4 ' all mean the same destination."""
    return ''.join(str(name).lower().split())


class Layout:
    def __init__(self, data):
        self.signs = {}
        for key, sign in data.get('signs', {}).items():
            action = str(sign.get('do', '')).lower()
            if action not in ACTIONS:
                raise ValueError(f'Sign {key}: "do" must be one of {", ".join(ACTIONS)}, not "{sign.get("do")}".')
            place = str(sign.get('at', 'side' if action == 'straight' else 'ahead')).lower()
            if place not in PLACES:
                raise ValueError(f'Sign {key}: "at" must be "ahead" or "side", not "{sign.get("at")}".')
            self.signs[int(key)] = {'junction': str(sign.get('junction', f'sign {key}')), 'do': action, 'at': place}
        # follow mode: the order the junctions come in (signs of earlier junctions are obeyed first; door signs last)
        self.order = [str(j) for j in data.get('order', [])]
        self.routes = {}
        self.route_names = {}
        for name, ids in data.get('routes', {}).items():
            ids = [int(i) for i in ids]
            if not ids:
                raise ValueError(f'Route "{name}" has no signs.')
            for i in ids:
                if i not in self.signs:
                    raise ValueError(f'Route "{name}" uses sign {i}, which is not in "signs".')
            if self.signs[ids[-1]]['do'] != 'arrive':
                raise ValueError(f'Route "{name}" must end with an "arrive" sign (sign {ids[-1]} says '
                                 f'"{self.signs[ids[-1]]["do"]}").')
            for i in ids[:-1]:
                if self.signs[i]['do'] == 'arrive':
                    raise ValueError(f'Route "{name}": sign {i} is an "arrive" sign but is not the last one.')
            self.routes[normalise(name)] = ids
            self.route_names[normalise(name)] = name

    @classmethod
    def load(cls, path=DEFAULT_FILE):
        with open(path, encoding='utf-8') as f:
            return cls(json.load(f))

    def route(self, destination):
        """The list of sign IDs to follow, or None if the destination is unknown."""
        return self.routes.get(normalise(destination))

    def name(self, destination):
        return self.route_names.get(normalise(destination), str(destination))

    def destinations(self):
        return list(self.route_names.values())

    def rank(self, sign_id):
        """Follow mode: which sign comes first. Junctions in "order" by their place there, other junctions after
        them, door ("arrive") signs last."""
        sign = self.signs[sign_id]
        if sign['do'] == 'arrive':
            return len(self.order) + 1
        if sign['junction'] in self.order:
            return self.order.index(sign['junction'])
        return len(self.order)

    def action(self, sign_id):
        return self.signs[sign_id]['do']

    def place(self, sign_id):
        return self.signs[sign_id]['at']

    def describe(self, sign_id):
        sign = self.signs.get(sign_id)
        if sign is None:
            return 'not in layout.json'
        return f'{sign["junction"]}: {ACTIONS[sign["do"]]}'

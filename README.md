# Sign-navigated delivery robot

Computer Vision mini project, Category C. Supervisor: Dr. Udaya Wijenayake. The brief is in `docs/project_brief.png`.

Tell the robot "room 4" and it drives there by reading printed signs on the walls. It uses no map and no floor
markings. It reports when it arrives, and reports failure if it cannot find the next sign.

Hardware: Kobuki TurtleBot 2 base and Orbbec Astra camera, both plugged into this laptop by USB. The laptop runs everything.

## Run it

1. Plug in the Kobuki and the Astra camera, and switch the Kobuki on. Put the robot down within about 5 m of the
   first sign (it looks for it from up to 1 m around, but does not drive off to find a sign it cannot see).
2. Open PowerShell in this folder and run:

   ```powershell
   python dashboard.py
   ```

3. The dashboard opens in the browser. Click a room. Press **STOP** (or **Esc**) to stop the robot at any time.

**Route map:** point at a room and the map under the camera draws its path from the start: each junction, the turn
there and the sign number. During a delivery the done part turns green and the current leg moves. The map is drawn
from the turns only (there is no real map), so it is not to scale.

**Add or change a room:** press **Add / edit rooms**.
1. Type the room name (for example `room 2`).
2. Add the junctions on its path, in order, and click the way to go at each: Left, Straight or Right.
   A junction that does not exist yet (for example "Junction D") is fine: type its name.
3. The preview shows the path and the signs to hang. Signs other rooms already use keep their numbers;
   only signs marked **NEW** need printing. Press **Save room**, then **Print new signs** (print at 100 %).

The editor writes `layout.json` (the file before the change is kept in `reports/layout_backup.json`). New sign
numbers skip the markers of other people's signs that the robot saw in earlier runs (17, 32 and 37 so far).
**Edit** changes a room's path or name (a renamed room keeps its door sign). **Delete** removes a room's path.

**Voice:** press the yellow microphone button (or the **V** key) and say **"room four"**. You can also say
"room one", "room five", "follow the signs" or **"stop"**. The dashboard shows what it heard.
- It records with the **laptop's own microphone**, never the Astra's (Windows may have the Astra's as its default).
- **Whisper** (`base.en`) recognises the speech on this laptop, without internet, 1 to 2 seconds after you finish.
  It needs about 10 seconds to load when the dashboard starts; the line under the button says "Whisper ready".
- **Vosk**, also on this laptop, listens along: it notices when you have finished speaking and hears "stop" at once.
  If Whisper cannot start, Vosk does everything. The browser's speech recognition is used only if the laptop cannot
  listen at all.
- Whisper may run in a Python of its own: write the path of that `python.exe` in `models/whisper_python.txt`. Or install
  Whisper as shown at the end; then this file is not needed. Without Whisper, Vosk does everything.

The same without the browser: `python deliver.py "room 4"`. Add `--speak` to hear the reports, or `--dry` to keep
the wheels off and carry the robot by hand.

## Folder

| File or folder | What it is |
|---|---|
| `dashboard.py` | **Start here.** The dashboard: choose a room, watch the camera, route and reports, press STOP |
| `deliver.py` | The same delivery from the terminal, and the code both of them use to run one delivery |
| `layout.json` | **The signs and the routes.** What each sign number means, and which signs lead to each room |
| `settings.py` | All the numbers: speeds, distances, sign size, camera height |
| `robot/` | The robot's code (see below) |
| `web/dashboard.html` | The dashboard page (with the route map and the room editor) |
| `web/print.html` | Prints any sign on A4 at its real size (the room editor opens it for new signs) |
| `models/` | The Vosk speech model for voice commands (small English, 68 MB). Not in the repository: see *Setting up a new laptop* |
| `docs/how_it_works.pdf` | **How the robot works, case by case** (6 pages): normal delivery, search, sign problems, obstacles, voice |
| `docs/project_explained.pdf` | **The project in 4 pages:** objectives, computer vision theory, depth camera, codebase |
| `docs/signs.pdf` | All 12 signs (every turn at each junction, and the room doors), one A4 page each. Print at 100 % |
| `docs/setup_plan.pdf` | Where to put each sign for the three-junction course (also `setup_plan.png`) |
| `docs/project_brief.png` | The project brief |
| `reports/` | `deliveries.log` (every delivery, line by line) and `last_delivery.json`. Made by the first delivery |

Inside `robot/`:

| File | What it does |
|---|---|
| `signs.py` | **Computer vision:** finds the ArUco signs in the colour picture; gets each sign's ID, distance and direction (pose with `solvePnP`) |
| `navigator.py` | **The state machine:** search, drive, approach, turn, go round obstacles, arrive or fail |
| `layout.py` | Reads `layout.json` |
| `rooms.py` | The dashboard's room editor: adds, changes and deletes rooms in `layout.json` and numbers new signs |
| `detector.py` | Obstacle stop from the depth picture, and where the things in it are |
| `around.py` | The way round an obstacle: remembers what the camera saw near the robot, finds the shortest free way (Dijkstra) |
| `kobuki.py` | Kobuki base driver: wheels, gyro, bumpers |
| `astra.py` | Astra colour and depth camera, through OpenNI2 (`C:\orbbec`) |
| `hardware.py` | Joins the base and the camera for the navigator |
| `voice.py` | Voice commands: records from the laptop's microphone, asks Whisper (and Vosk) what was said |
| `whisper_helper.py` | The Whisper program that `voice.py` starts and asks |

## The three-junction course

![setup plan](docs/setup_plan.png)

All the signs (`docs/signs.pdf`). The course above uses 8 of them; the others let you build any other course.

| Junction | Turn left | Turn right | Go straight on | Room door |
|---|---|---|---|---|
| Junction A | **3** | **4** | 2 | |
| Junction B | **8** | 9 | 7 | |
| Junction C | **6** | **5** | 14 | |
| Doors | | | | **10** Room 1, **12** Room 4, **13** Room 5, 11 Room 3, 15 Room 6 |

**Bold** = used in the course above. Turn and door signs hang on the wall ahead. Straight-on signs hang beside the
corridor at the junction, turned towards the robot. The robot reads them within 3 m and drives on.

| Room | Route (signs in order) | Junctions |
|---|---|---|
| **Room 4** | 3, 8, 5, 12 | A left, B left, C right, door |
| Room 5 | 3, 8, 6, 13 | A left, B left, C left, door |
| Room 1 | 4, 10 | A right, door |
| Room 3 | 4, 9, 11 | A right, B right, door |
| Room 6 | 2, 15 | A straight on, door |

Rooms 3 and 6 were added later with the room editor. To print their door signs,
start the dashboard and open <http://localhost:8000/print?ids=11,15>.

Rules for putting up the signs:
- Every sign hangs on the board or wall the robot drives **towards**, facing it.
- The centre of the black square is at camera height (about 30 cm). The black square is 15 cm.
- Two signs of one junction (3 and 4, or 5 and 6) hang side by side, about 30 cm apart.
- Keep each sign within about 5 m of the last turn. A 15 cm sign that faces the robot is read from about 5 m, one that
  is turned 60° to the side from about 4 m, and one that is turned 75° from about 2 m.
- Hang signs flat on the wall. The robot measures its 90° turn from the angle of the sign.
- The robot must be able to read the next sign from the turn, or from 1 m further on. Otherwise it reports it MISSING.
- Keep strong sunlight off the signs and out of the camera's view.

Your space is different? Put up the signs that match your real turns, then change the rooms with **Add / edit
rooms** on the dashboard (or by hand in `layout.json`). For example, Room 4 through A straight on, B right and
C right is `"room 4": [2, 9, 5, 12]`.
"Follow the signs" on the dashboard needs no route at all: put up one sign per junction.

## How it works

1. **Reading a sign** (`signs.py`). The camera finds the ArUco marker and reads its ID. From the corners of the
   15 cm square it works out the distance and direction to the sign. Every picture is read twice: as it is, and with
   its middle strip enlarged, which shows signs that are far away or turned to the side.
2. **What the sign means** (`layout.json`). The marker holds only a number. `layout.json` says what that number means,
   for example 8 = Junction B, turn left.
3. **The route.** For "room 4" the robot follows signs 3, 8, 5, 12 in order. Other signs it sees are ignored and reported.
4. **Driving** (`navigator.py`):
   - It drives straight, holding its heading with the base's gyro, until it reads the next sign.
   - It steers to keep the sign in the middle of the picture (visual servoing).
   - Speed follows distance: up to 0.45 m/s when the sign is 1.5 m or more away, slowing to 0.15 m/s near it
     (0.35 m/s when no sign is in view). It turns at up to 1.2 rad/s, and at 0.9 rad/s while looking for a sign.
     All of these are in `settings.py`.
   - 0.8 m from a junction sign it turns 90° with the gyro. The 90° is measured from the **wall the sign hangs on**
     (the shape of the marker in the picture shows its angle), so the turn is right even if the robot came to the
     sign at an angle. 0.7 m from a door sign it stops and reports **ARRIVED**.
   - After the turn it looks for the next sign before it drives on (see 5). After a "straight on" sign it drives on,
     at most 1 m past the sign (`max_leg_m`), and looks there.
   - If it comes so much from the side that the sign's own wall gets in its way, it drives round to stand in front of
     the sign first.
5. **Looking for a sign.** At the start, and after every turn at a sign, the robot looks ahead, then turns all the way
   round. A turning camera smears the picture, so it stops every 45° for a sharp look. It uses the sign as soon as it
   sees it. Not found:
   - It does the same **1 m to the left, 1 m to the right, 0.5 m forward and 0.5 m back** (`search_places` in
     `settings.py`). If something is in the way, it goes as far as it can and turns round there.
   - It turns all the way round **only once where it began**. On the way from one place to the next it drives straight
     through there; only from the right to the front does it stop, for a quarter turn. If it is blocked less than
     0.3 m from there (`new_place_m`), it does not turn round again but goes on to the next place.
   - Each place is tried **once for each sign**, also if the robot finds the sign and loses it again on the way.
   - Then one last move: **2 m the way the last sign showed** (`last_move_m`), and one last full turn. Before the first
     sign there is no such way: if another sign of the same junction was seen, it looks from 1 m in front of that one.
   - Still not found: it stops and reports **FAILED: cannot find the next sign, 5 (Junction C): it is MISSING**. If it
     found only the other sign, it says so: "at Junction C I can see sign 6, but the route needs sign 5".
     In our runs all this took 2 to 2.5 minutes.
6. **Losing sight of a sign on the way to it.** Last seen less than 0.8 m before the place to act on it
   (`finish_unseen_m`): the wheels count the rest and the robot turns, or arrives, there. Farther away: it stops, waits
   3 s, and looks for it again. Lost 3 times: it stops and says so.
7. **Safety** (`detector.py`, `kobuki.py`). It stops 0.5 m before anything in its way and waits 4 s. A person has
   walked on by then. **If it stays there, the robot goes round it** (`around.py`): the shortest free way, at most 1 m to
   the side, at 0.25 m/s; then it faces the sign again, or goes back to its line. The `avoid_...` numbers are in `settings.py`.
   - It needs about 0.6 m of free space beside the obstacle. No room: it waits, looks for the next sign if that is not in
     view, and after 60 s reports **FAILED: the path stayed blocked**, and that there is no room to go round.
   - Things the camera cannot see (very low, or glass): the bumper touches them, it backs off 20 cm and goes round.
   - Something less than 20 cm before the place to act on a sign: it turns, or arrives, right there.
   - A lifted wheel or a floor edge also stops it.

## Setting up a new laptop

Made and tested on Windows 11 with Python 3.14.6.

1. Install the Python packages:

   ```powershell
   python -m pip install opencv-python==5.1.0.95 numpy==2.5.4 pyserial==3.5 vosk==0.3.45 sounddevice==0.5.6
   ```

2. Put Orbbec's OpenNI2 SDK (it holds `OpenNI2.dll`) in `C:\orbbec`.
3. For voice, download `vosk-model-small-en-us-0.15` from <https://alphacephei.com/vosk/models> and unzip it into `models/`.
   Without it the dashboard still works: click the rooms.
4. For Whisper (optional, better at understanding speech), with internet; the second line downloads its model once:

   ```powershell
   python -m pip install faster-whisper==1.2.1
   python -c "from faster_whisper import WhisperModel; WhisperModel('base.en')"
   ```

## Libraries and models used

These were not written for this project. They are installed separately, and none of their code is in this repository:

| Library or model | Version | Used for |
|---|---|---|
| [OpenCV](https://opencv.org) (`opencv-python`) | 5.1.0.95 | Finding the ArUco markers, and their pose with `solvePnP` |
| [NumPy](https://numpy.org) | 2.5.4 | Calculations on the depth picture |
| [pySerial](https://github.com/pyserial/pyserial) | 3.5 | Talking to the Kobuki base through USB |
| [OpenNI2](https://www.orbbec.com) (Orbbec's SDK) | 2.3.0 | Reading the Astra camera |
| [Vosk](https://alphacephei.com/vosk/) | 0.3.45 | Speech recognition; pre-trained model `vosk-model-small-en-us-0.15` (Alpha Cephei) |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | 1.2.1 | Speech recognition; pre-trained model Whisper `base.en` (Radford et al., 2022) |
| [sounddevice](https://python-sounddevice.readthedocs.io) | 0.5.6 | Recording from the microphone |

"""All numbers for the robot are kept here, so they can be tuned on the real robot without touching the logic.

Distances are in metres, angles in degrees, speeds in metres (or radians) per second.
Values marked MEASURE should be checked on the real robot.
"""
from dataclasses import dataclass


@dataclass
class Settings:
    # --- Astra camera ---
    width: int = 640                 # picture size in pixels (colour and depth)
    height: int = 480
    hfov_deg: float = 60.0           # how wide the camera sees, left to right
    vfov_deg: float = 49.5           # how tall the camera sees, top to bottom
    min_range_m: float = 0.45        # depth: closer than this the camera reports 0 (no reading)
    max_range_m: float = 8.00
    ir_gain: int = 3000              # depth: the camera's own value is 8000; lower copes better with daylight

    # --- how the camera sits on the robot ---
    camera_height_m: float = 0.30    # measured 21 Dec 2026: centre of the lens above the floor
    camera_tilt_deg: float = 0.0     # MEASURE: 0 = looking straight ahead, positive = tilted down

    # --- obstacle stop (depth camera) ---
    robot_width_m: float = 0.36      # Kobuki base is about 35 cm across
    side_margin_m: float = 0.05      # extra room kept on each side
    robot_height_m: float = 1.00     # MEASURE: top of the robot; anything lower can hit it
    floor_clearance_m: float = 0.06  # ignore anything lower than this (the floor)
    stop_distance_m: float = 0.50    # stop when something in the path is this close
    clear_distance_m: float = 0.55   # go again when the nearest thing is farther than this (a gap stops
                                     # the robot creeping forward in stop-go steps)
    min_points: int = 200            # this many pixels must agree before it counts as a real object
    blind_fraction: float = 0.50     # if this share of the path gives no reading, something may be too close...
    near_memory_m: float = 0.65      # ...but only if something was measured this close in front
    blind_memory_s: float = 2.0      # within this many seconds before (dark clothes, black ink, an open hall
                                     # or a window also give no reading, and must not stop the robot)
    view_changed_s: float = 1.0      # no depth picture checked for this long (the robot turned): forget the above
    frames_to_stop: int = 2          # pictures in a row that must say "blocked" before stopping
    frames_to_clear: int = 8         # pictures in a row that must say "clear" before going again
    max_frame_age_s: float = 0.5     # no new depth picture for this long counts as blocked

    # --- reading signs (ArUco markers, colour camera) ---
    marker_dictionary: str = 'DICT_4X4_50'   # the family of printed markers (IDs 0 to 49)
    marker_size_m: float = 0.15      # measured 21 Dec 2026 on the printed signs: 15.0 x 15.1 cm
    distance_scale: float = 1.0      # checked 21 Dec 2026 with a tape: 1 m read 1.03 m, 1.5 m read 1.50 m
    read_range_m: float = 6.0        # signs farther than this are ignored (too small to trust)
    far_rows: tuple = (120, 350)     # the strip of the picture (from row, to row) that is enlarged to read signs that
                                     # are far away or side-on: they hang at camera height, so near the middle row 240
    sign_confirm_frames: int = 3     # a sign must be seen in this many pictures before the robot acts on it

    # --- driving ---
    drive_speed_m_s: float = 0.35    # cruising between signs (a slow walk is about 1.0)
    approach_speed_m_s: float = 0.20 # driving up to a sign while it is briefly out of view
    far_speed_m_s: float = 0.45      # driving to a sign that is far away (1.5 m or more to go); the base's limit in
                                     # robot/kobuki.py is 0.50
    near_speed_m_s: float = 0.15     # ...slowing down smoothly to this as the robot reaches the sign
    slow_down_from_m: float = 1.5    # start slowing down this far before the sign
    acceleration_m_s2: float = 0.45  # how gently the speed changes
    heading_gain: float = 1.5        # how hard to steer back to the wanted heading (per radian of error)
    sign_gain: float = 1.2           # how hard to steer towards a sign while approaching it
    max_steer_rad_s: float = 0.6

    # --- turning on the spot (gyro) ---
    turn_speed_rad_s: float = 1.20   # fastest turn
    turn_slow_rad_s: float = 0.30    # slowest turn, used for the last few degrees
    turn_tolerance_deg: float = 2.0  # close enough

    # --- what to do at each sign ---
    turn_at_m: float = 0.80          # MEASURE: turn when the sign (on the wall ahead) is this far away;
                                     # for a corridor 1.6 m wide this puts the robot in its middle
    arrive_at_m: float = 0.70        # stop this far in front of the destination sign
    wall_measure_m: float = 1.8      # closer than this the sign's own angle shows where its wall is (the nearest pictures
                                     # count, about 1 degree accurate at 1.2 m); the 90 degree turn is measured from it
    camera_ahead_m: float = 0.10     # MEASURE: how far the camera sits in front of the wheels' axle
    side_act_early_m: float = 0.2    # blocked this close before the place to act on a sign: act there, do not wait
    faces_me_deg: float = 20.0       # a "beside the corridor" sign turned less than this towards the robot...
    faces_me_bearing_deg: float = 10.0   # ...and this nearly straight ahead is on the wall ahead: drive up to it
    straight_read_m: float = 3.0     # a "go straight" sign counts as read once it is this close
    lost_sign_stop_s: float = 1.0    # driving up to a sign that went out of view: stop after this long...
    lost_sign_search_s: float = 3.0  # ...and search around if it is still not back after this long
    lost_sign_tries: int = 3         # lost this often on the way to the same sign: stop and report it
    finish_unseen_m: float = 0.8     # ...but if it was last seen this close (or closer) before the place to act on it, do
                                     # not stop: drive the rest by the wheels and act there

    # --- giving up ---
    max_leg_m: float = 1.0           # drive at most this far while the next sign is not in view, then search there
                                     # (signs are read from 5 m, so this suits signs up to 6 m apart; use more
                                     # for longer corridors)
    search_turn_deg: float = 315.0   # search: turn on the spot this far, looking for the next sign (the camera sees 60
                                     # degrees wide, so this looks all the way round)
    search_places: tuple = (('left', 1.0), ('right', 1.0), ('forward', 0.5), ('back', 0.5))   # a sign is not found: go this
                                     # far (metres) each way in turn, turn all the way round there, and come back before
                                     # the next one. Each place once for each sign
    new_place_m: float = 0.3         # blocked before it got this far: too near to the last full turn to see anything new, so
                                     # do not turn round again there, go on to the next place
    last_move_m: float = 2.0         # still not found: go this far the way the last sign showed, turn all the way round
                                     # once more, and stop if it is not there either
    search_stop_deg: float = 45.0    # stop every so many degrees of a full turn for a sharp picture: a turning camera smears
                                     # signs that are far away or turned to the side...
    stop_still_s: float = 0.7        # ...and stand still this long there
    search_speed_rad_s: float = 0.90 # how fast to turn between those stops (the signs are read while it stands still)
    still_look_s: float = 1.0        # stand still this long for a sharp picture: before a search turns, and when
                                     # another sign of the junction is in view but not the one that is needed
    wait_for_clear_s: float = 6.0    # blocked this long with the next sign not in view: look around for it
    blocked_give_up_s: float = 60.0  # an obstacle that stays longer than this, with no way round it, ends the delivery

    # --- going round an obstacle that stays ---
    avoid_after_s: float = 4.0       # wait this long first: a person who walks by is gone by then
    avoid_aside_m: float = 1.0       # go at most this far to the side of the straight way
    avoid_gap_m: float = 0.07        # room to keep between the robot's side and the obstacle (it takes more if it can)
    depth_delay_s: float = 0.10      # MEASURE: a depth picture is about this old when it arrives
    avoid_speed_m_s: float = 0.25    # how fast to drive round it
    feel_speed_m_s: float = 0.12     # the first 0.4 m after a turn if the camera has no reading straight ahead (something may
                                     # be nearer than it can see): slow enough for the bumper
    avoid_tries: int = 5             # go round something at most this often on the way to one sign
    step_back_m: float = 0.15        # something low is out of the camera's sight when it is very near: back off this far to
                                     # see whether it is still there
    bumper_back_m: float = 0.20      # the bumper touched something the camera did not see: back off this far, then go round

    # --- voice commands (the dashboard's microphone button) ---
    # The laptop's own microphone records, Whisper turns it into text (no internet needed). If Whisper cannot start, Vosk
    # does it; if that is missing too, the browser's speech recognition (needs internet, uses Windows' default microphone).
    whisper_model: str = 'base.en'   # which Whisper model of this laptop to use ('small.en' is there too, but 3 times slower)
    voice_model_dir: str = 'models/vosk-model-small-en-us-0.15'   # offline speech model (Vosk)
    voice_listen_s: float = 5.0      # listen at most this long for a command
    voice_mic: str = ''              # part of the microphone's name to use; '' = the laptop's own microphone
                                     # (the Astra camera's microphone is never used: it slows the depth camera)

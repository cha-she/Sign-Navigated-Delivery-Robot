"""The robot's code: camera and base drivers, sign reading, obstacle stop and the navigator.

    kobuki.py     Kobuki base driver (wheels, gyro, bumpers) over USB serial
    astra.py      Orbbec Astra colour and depth camera, through OpenNI2
    hardware.py   joins the base and the camera for the navigator
    signs.py      reads the ArUco signs: ID, distance and direction
    detector.py   depth camera obstacle stop
    layout.py     reads layout.json: what each sign means and the route to each room
    navigator.py  the state machine: search, drive, approach, turn, arrive or fail
"""

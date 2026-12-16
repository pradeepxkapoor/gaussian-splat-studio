"""A subtle camera loop over an existing field. Run with studio.py direct --program."""

import math
from direction import Frame
from cinema import turn


def build(scene):
    def frame(t):
        a = math.tau * t
        cam = turn(
            scene.cam,
            0.033 * math.sin(a),
            0.009 * (1 - math.cos(a)),
            target=scene.config["target"],
            up=scene.config["up"],
        )
        return Frame(scene.pose(t), camera=cam)

    return frame

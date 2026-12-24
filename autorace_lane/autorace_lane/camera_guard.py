"""Tell a camera picture that shows something from a broken one or one through a covered lens."""

import cv2
import numpy as np


# A hand or a sheet on the lens is far out of focus: it leaves no sharp edge in the picture, whether
# the picture is dark or light. Measured on 24 December 2026 in pictures reduced to this size, where
# the noise of a dark picture averages out: edges take 27 % of the emptiest of 1074 pictures of the
# real track, 9 % in the simulator and at most 1.1 % with a covered lens.
REDUCED_SIZE = 80, 60
EDGE_LEVELS = 10  # grey levels between two neighbours in the reduced picture
MIN_EDGE_SHARE = .02


def picture_fault(msg):
    """Why the message is no picture to drive by, or None."""
    if (not (msg.width and msg.height and msg.step >= msg.width)
            or len(msg.data) != msg.height * msg.step):
        return "incomplete_frame"
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    return "camera_covered" if edge_share(rows) < MIN_EDGE_SHARE else None


def edge_share(rows):
    """The share of a picture that sharp edges take, given its rows of bytes.

    A byte is taken as a grey pixel: the reduction averages the colours of a pixel all the same.
    """
    small = cv2.resize(rows, REDUCED_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    across, down = (cv2.Sobel(small, cv2.CV_32F, dx, 1 - dx) for dx in (1, 0))
    return float((cv2.magnitude(across, down) > 4 * EDGE_LEVELS).mean())

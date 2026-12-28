"""Moving face, and hair from AI-made portraits, for an animated MeRiTA character (optional step, see README)."""

import logging


def say(*parts):
    logging.getLogger("MeRiTA.moving_head").debug(" ".join(str(p) for p in parts))

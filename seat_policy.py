"""Departure deadlines approved in the final seat-state diagram (seconds)."""

BAG_PENDING_SECONDS = 20.0
BAG_WARNING_SECONDS = 17.0  # Three seconds before the deadline.
EMPTY_PENDING_SECONDS = 10.0
EMPTY_WARNING_SECONDS = 5.0  # Five seconds before the deadline.


def departure_rule(belongings):
    if belongings:
        return 'belongings', BAG_WARNING_SECONDS, BAG_PENDING_SECONDS
    return 'empty', EMPTY_WARNING_SECONDS, EMPTY_PENDING_SECONDS

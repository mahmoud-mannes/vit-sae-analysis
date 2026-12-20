"""Fixed schedules. Block 11 runs after the patch readout used for segmentation."""

ALL = tuple(range(12))
# "from_11" and "off" differ only after the dense tap. Treat them as one
# observation in the schedule comparison and check exact equality at the tap.
SWEEP = ("normal", *(f"from_{i}" for i in range(1, 11)), "off")
WINDOWS = (*(f"window_{i}" for i in range(6)), "from_6")
SETS = {
    "all": slice(0, 3669),
    "original": slice(0, 768),
    "distance": slice(1152, 1920),
    "gate": slice(1920, 2688),
    "unused": slice(2688, 3669),
}


def conditions():
    """Return the active blocks and any additional *local* edit for each run."""
    yield "normal", ALL, None
    yield "off", (), None
    for i in (5, 6, 4, 11, 1, 2, 3, 7, 8, 9, 10):
        yield f"from_{i}", ALL[i:], None
    for i in range(6):
        yield f"window_{i}", (*range(i, i + 5), 11), None
    # Repeat the original edits separately. No edited run enters a correlation.
    for start in (6, 0):
        for keep in ("", "m", "cz"):
            yield f"edit_{start}_{keep or 'neither'}", ALL[start:], "keep_" + keep

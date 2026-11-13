"""Search for a target out of view (D5, #111): an outward square spiral around the start at a fixed height, legs
growing by one camera footprint every two turns, so that successive passes overlap a little."""


def spiral(start: tuple[float, float], step: float, legs: int) -> list[tuple[float, float]]:
    """Waypoints (x north, y east) of a square spiral: legs of step, step, 2 step, 2 step, ... metres turning right
    (north, east, south, west, ...)."""
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    x, y = start
    out = []
    for i in range(legs):
        n = (i // 2 + 1) * step
        dx, dy = dirs[i % 4]
        x, y = x + dx * n, y + dy * n
        out.append((x, y))
    return out

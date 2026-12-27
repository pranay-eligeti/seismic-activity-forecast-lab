"""Leakage-safe features: every value for target month t uses months < t only."""
import numpy as np

FEATURES = ["n25_1", "n25_3", "n25_12", "n30_12", "n30_60", "occ_12", "long_rate",
            "maxmag_12", "since_m30", "nb25_1", "nb25_12", "nb30_60", "lat_row", "lon_col"]


def neighbourhood(cube):
    """Sum over the 3x3 block around each cell (zero beyond the region edge)."""
    padded = np.pad(cube, ((0, 0), (1, 1), (1, 1)))
    return sum(padded[:, i:i + cube.shape[1], j:j + cube.shape[2]]
               for i in range(3) for j in range(3))


def past_sum(cube, t, window):
    """Sum over months [max(0, t-window), t). Month t itself is never included."""
    return cube[max(0, t - window):t].sum(axis=0)


def occurrence(cubes):
    return (cubes["n30"] > 0).astype(float)


def build(cubes, targets):
    """Features for the given target month indices.

    Returns X with shape (len(targets) * n_cells, len(FEATURES)). A target index
    equal to the number of months is allowed (next, unobserved month).
    """
    n25, n30, max_mag = cubes["n25"], cubes["n30"], cubes["max_mag"]
    months, rows, cols = n25.shape
    occ = occurrence(cubes)
    nb25, nb30 = neighbourhood(n25), neighbourhood(n30)
    lat_row, lon_col = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    blocks = []
    for t in targets:
        if not 1 <= t <= months:
            raise ValueError("Target month needs at least one month of history.")
        since = np.full((rows, cols), float(t))
        for back in range(t, 0, -1):  # ends at the most recent occurrence
            since[occ[t - back] > 0] = back
        columns = [
            past_sum(n25, t, 1), past_sum(n25, t, 3), past_sum(n25, t, 12),
            past_sum(n30, t, 12), past_sum(n30, t, 60), past_sum(occ, t, 12),
            occ[:t].mean(axis=0), max_mag[max(0, t - 12):t].max(axis=0), since,
            past_sum(nb25, t, 1), past_sum(nb25, t, 12), past_sum(nb30, t, 60),
            lat_row, lon_col,
        ]
        blocks.append(np.stack(columns, axis=-1).reshape(rows * cols, len(FEATURES)))
    return np.concatenate(blocks)


def labels(cubes, targets):
    occ = occurrence(cubes)
    return np.concatenate([occ[t].ravel() for t in targets]).astype(int)

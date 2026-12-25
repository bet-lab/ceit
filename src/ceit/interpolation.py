"""Spatial interpolation grid utilities for field reconstruction."""

import numpy as np


def generate_interpolation_grid(grid_points: np.ndarray, n: int = 2) -> np.ndarray:
    """Expand a 3x3 sensor grid into a dense (2n+1)x(2n+1) interpolation grid.

    Parameters
    ----------
    grid_points : ndarray, shape ``(9, 3)``
        Nine 3D positions that form a rectangular 3x3 layout in x and y, in any
        order. The unit of the output is the unit of the input.
    n : int
        Subdivision factor. ``n=2`` yields 5x5, ``n=15`` yields 31x31.

    Returns
    -------
    ndarray, shape ``((2n+1)**2, 3)``
    """
    if grid_points.shape != (9, 3):
        raise ValueError(f"Expected shape (9, 3), got {grid_points.shape}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    grid_points = grid_points[np.lexsort((grid_points[:, 1], grid_points[:, 0]))]
    grid_3d = grid_points.reshape(3, 3, 3)
    x_unique = grid_3d[:, 0, 0]
    y_unique = grid_3d[0, :, 1]
    if (
        (np.diff(x_unique) <= 0).any()
        or (np.diff(y_unique) <= 0).any()
        or not np.allclose(grid_3d[:, :, 0], x_unique[:, None])
        or not np.allclose(grid_3d[:, :, 1], y_unique[None, :])
    ):
        raise ValueError("Expected nine points on a rectangular 3x3 layout in x and y")

    new_size = 2 * n + 1
    x_new = np.linspace(x_unique[0], x_unique[-1], new_size)
    y_new = np.linspace(y_unique[0], y_unique[-1], new_size)
    X, Y = np.meshgrid(x_new, y_new, indexing="ij")

    from scipy.interpolate import griddata

    xy_orig = grid_points[:, :2]
    z_orig = grid_points[:, 2]
    xy_new = np.column_stack([X.ravel(), Y.ravel()])
    Z = griddata(xy_orig, z_orig, xy_new, method="linear", fill_value=0).reshape(new_size, new_size)

    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def create_prediction_grid(
    original_points: np.ndarray, n: int = 2, return_indices: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Wrap :func:`generate_interpolation_grid` for predictor queries.

    Parameters
    ----------
    original_points : ndarray, shape ``(9, 3)``
    n : int
        Subdivision factor.
    return_indices : bool
        If True, also return indices of the original 9 points within the dense grid.
    """
    grid = generate_interpolation_grid(original_points, n)
    if not return_indices:
        return grid
    indices = []
    for pt in original_points:
        dists = np.linalg.norm(grid - pt, axis=1)
        idx = np.argmin(dists)
        if dists[idx] < 1e-6:
            indices.append(idx)
    return grid, np.array(indices)

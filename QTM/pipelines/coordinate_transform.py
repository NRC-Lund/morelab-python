"""Translate and rotate all reconstructed 3D trajectories into a user frame."""

import numpy as np
import qtm
from PyQt5 import QtWidgets


def _coordinate(prompt):
    """Read one XYZ coordinate from the user (in the recording's current units)."""
    # QtWidgets.QInputDialog.getText and QtWidgets.QMessageBox.warning crashes QTM when used with the first argument None.
    # value, accepted = QtWidgets.QInputDialog.getText(
    #     None, "Coordinate transformation", prompt + " (x, y, z):"
    # )
    value=qtm.gui.dialog.show_string_input_dialog("Coordinate transformation", prompt + " (x, y, z):")
    # if not accepted:
    #     return None
    try:
        point = np.asarray([float(part.strip()) for part in value.split(",")], dtype=float)
    except ValueError:
        point = np.asarray([], dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        
    # QtWidgets.QInputDialog.getText and QtWidgets.QMessageBox.warning crashes QTM when used with the first argument None.
        #QtWidgets.QMessageBox.warning(None, "Invalid coordinate", "Enter three finite numbers separated by commas.")
        print("Invalid coordinate", "Enter three finite numbers separated by commas.")
        return False
    return point


def transform_coordinates(origin=None, x_point=None, y_point=None):
    """Transform every QTM 3D trajectory to axes defined by three points.

    Points are expressed in the recording's current coordinate system. The
    resulting frame has ``origin`` at (0, 0, 0), ``x_point`` on +X, and
    ``y_point`` in the +XY half-plane. Existing sample metadata and gaps are
    retained; only reconstructed sample positions are changed.
    """
    if origin is None:
        origin = _coordinate("New origin")
        if origin is False or origin is None:
            return
    if x_point is None:
        x_point = _coordinate("Point defining positive X direction")
        if x_point is False or x_point is None:
            return
    if y_point is None:
        y_point = _coordinate("Point defining positive Y direction")
        if y_point is False or y_point is None:
            return

    origin, x_point, y_point = map(lambda p: np.asarray(p, dtype=float), (origin, x_point, y_point))
    x_axis = x_point - origin
    y_hint = y_point - origin
    if min(np.linalg.norm(x_axis), np.linalg.norm(y_hint)) == 0:
        #QtWidgets.QMessageBox.warning(None, "Invalid frame", "The origin must differ from both direction points.")
        print("Invalid frame", "The origin must differ from both direction points.")
        return
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, y_hint)
    if np.linalg.norm(z_axis) < 1e-10:
        #QtWidgets.QMessageBox.warning(None, "Invalid frame", "The three points must not lie on one line.")
        print("Invalid frame", "The three points must not lie on one line.")
        return
    z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    # Columns are the new axes expressed in the old coordinate system.
    axes = np.column_stack((x_axis, y_axis, z_axis))

    series = qtm.data.series._3d
    ids = series.get_series_ids()
    if not ids:
        print("No 3D trajectories found.")
        return
    updated = 0
    for trajectory_id in ids:
        ranges = series.get_sample_ranges(trajectory_id) or []
        for frame_range in ranges:
            samples = series.get_samples(trajectory_id, frame_range)
            if samples is None:
                continue
            transformed = []
            for sample in samples:
                if sample is None:
                    transformed.append(None)
                    continue
                item = dict(sample)
                position = item.get("position")
                if position is not None:
                    item["position"] = (axes.T @ (np.asarray(position, dtype=float) - origin)).tolist()
                    updated += 1
                transformed.append(item)
            series.set_samples(trajectory_id, frame_range, transformed)
    print(f"Coordinate transformation complete: updated {updated} samples across {len(ids)} trajectories.")

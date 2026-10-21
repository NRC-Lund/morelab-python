import numpy as np
import qtm

from .gap_fill_relational import get_marker_prefix
from .missing_marker_detection import remove_prefix


def get_skeleton_id(prefix):
    # Trajectory prefixes and skeleton names are independent in QTM.
    skeletons = qtm.data.object.skeleton
    skeleton_id = skeletons.find_skeleton(prefix.rstrip("_"))
    if skeleton_id is not None:
        return skeleton_id

    skeleton_ids = skeletons.get_skeleton_ids()
    if len(skeleton_ids) == 1:
        skeleton_id = skeleton_ids[0]
        print(
            f"No skeleton named {prefix.rstrip('_')!r}; using the only available "
            f"skeleton: {skeletons.get_skeleton_name(skeleton_id)!r}")
        return skeleton_id

    names = [skeletons.get_skeleton_name(item) for item in skeleton_ids]
    if names:
        print(
            f"Cannot select skeleton for marker prefix {prefix!r}: "
            f"no matching skeleton name and multiple skeletons available: {names}")
    else:
        print("No skeleton objects available in the current trial.")
    return None


def get_segment_id_by_name(skeleton_id, segment_name):
    for segment_id in qtm.data.object.skeleton.get_segment_ids(skeleton_id):
        if qtm.data.object.skeleton.get_segment_name(segment_id) == segment_name:
            return segment_id
    return None


# Map marker names to skeleton segment names for the currently solved skeleton.
def get_marker_segment_map(prefix):
    skeleton_id = get_skeleton_id(prefix)
    if skeleton_id is None:
        return {}

    marker_segments = {}
    for segment_id in qtm.data.object.skeleton.get_segment_ids(skeleton_id):
        segment_name = qtm.data.object.skeleton.get_segment_name(segment_id)
        markers = qtm.data.object.skeleton.get_segment_markers(segment_id) or []
        for marker in markers:
            name = marker.get("name") if isinstance(marker, dict) else None
            if name:
                marker_segments.setdefault(name, []).append(segment_name)
    return marker_segments


def get_marker_segments(marker_segments, prefix, target):
    return marker_segments.get(target) or marker_segments.get(f"{prefix}{target}") or []


def get_segment_global_transform(segment_id, frame):
    transform = qtm.data.series.skeleton.get_sample(segment_id, frame)
    if transform is None:
        return None

    parent_id = qtm.data.object.skeleton.get_segment_parent_id(segment_id)
    if parent_id is None:
        return np.array(transform)

    parent_transform = get_segment_global_transform(parent_id, frame)
    if parent_transform is None:
        return None
    return np.matmul(parent_transform, np.array(transform))


def transform_point(transform, point):
    point = np.array([point[0], point[1], point[2], 1.0])
    return np.matmul(transform, point)[:3]


# Read calibrated marker positions directly from the project skeleton definition.
# Settings identifiers must not be used to access measurement data series.
def get_skeleton_reconstruction_options(dynamic_prefix, candidates, marker_options):
    static_prefix = get_marker_prefix()
    fallback_labels = [
        label for label in candidates
        if remove_prefix(label, dynamic_prefix) not in marker_options
    ]
    if not fallback_labels:
        return {}

    skeletons = qtm.settings.processing.skeleton
    skeleton_name = static_prefix.rstrip("_")
    skeleton_id = skeletons.find_skeleton("project", skeleton_name)
    if skeleton_id is None:
        names = [
            skeletons.get_skeleton_name("project", item)
            for item in skeletons.get_skeleton_ids("project")
        ]
        qtm.gui.dialog.show_message_box(
            "Skeleton unavailable",
            f"No calibrated project skeleton named {skeleton_name!r} was found. "
            "See the terminal for available skeleton names.",
            ["OK"],
        )
        print(f"Static skeleton {skeleton_name!r} not found in project; available: {names}")
        return {}

    print(f"Using calibrated project skeleton: {skeleton_name}")
    calibrated_markers = {}
    for segment_id in skeletons.get_segment_ids("project", skeleton_id):
        segment_name = skeletons.get_segment_name("project", segment_id)
        for marker in skeletons.get_segment_markers("project", segment_id) or []:
            if marker.get("name") and marker.get("position") is not None:
                calibrated_markers.setdefault(marker["name"], {
                    "segment": segment_name,
                    "local_position": [float(value) for value in marker["position"]],
                })

    options = {}
    for label in fallback_labels:
        target = remove_prefix(label, dynamic_prefix)
        option = (calibrated_markers.get(target)
                  or calibrated_markers.get(f"{static_prefix}{target}"))
        if option is not None:
            options[target] = option
        else:
            print(f"{label}: marker absent from calibrated project skeleton {skeleton_name!r}")
    return options


# Report which reconstruction method is available while the dynamic trial is open.
def report_reconstruction_methods(
        dynamic_prefix, candidates, marker_options, skeleton_options):
    marker_segments = get_marker_segment_map(dynamic_prefix)

    for label in candidates:
        target = remove_prefix(label, dynamic_prefix)
        if target in marker_options:
            references = [
                f"{dynamic_prefix}{marker}"
                for marker in marker_options[target]["references"]
            ]
            print(f"{label}: marker-based reconstruction available using {references}")
            print(f"{label}: static offset mm {marker_options[target]['offset']}")
        elif target in skeleton_options:
            segment = skeleton_options[target]["segment"]
            segment_names = get_marker_segments(marker_segments, dynamic_prefix, target)
            if segment in segment_names:
                print(f"{label}: skeleton reconstruction available using {segment}")
                print(
                    f"{label}: static local position mm "
                    f"{skeleton_options[target]['local_position']}")
            else:
                print(f"{label}: static skeleton rule found, but dynamic segment unavailable")
        else:
            print(f"{label}: no marker-based or skeleton-based reconstruction available")


def confirm_skeleton_reconstructions(dynamic_prefix, candidates, marker_options,
                                     skeleton_options):
    labels = [
        label for label in candidates
        if remove_prefix(label, dynamic_prefix) in skeleton_options
        and remove_prefix(label, dynamic_prefix) not in marker_options
    ]
    if not labels:
        return False

    if get_skeleton_id(dynamic_prefix) is None:
        qtm.gui.dialog.show_message_box(
            "Skeleton unavailable",
            "Skeleton-based reconstruction is needed, but this dynamic trial "
            "has no skeleton that can be selected unambiguously. "
            "See the terminal for available skeleton names.",
            ["OK"],
        )
        print("Skeleton-based reconstruction skipped; skeleton could not be selected.")
        return False

    choice = qtm.gui.dialog.show_message_box(
        "Skeleton reconstruction",
        "The following marker(s) do not have 3 reference markers and will be "
        "reconstructed from the solved skeleton:\n\n"
        f"{', '.join(labels)}\n\n"
        "This may be less accurate if the missing marker affected the skeleton "
        "segment pose.",
        ["Continue", "Cancel"],
    )
    return choice == "Continue"


# Apply skeleton-based reconstruction over the full dynamic measured range.
def apply_skeleton_based_reconstructions(
        dynamic_prefix, candidates, marker_options, skeleton_options):
    measured_range = qtm.gui.timeline.get_measured_range()
    frames = range(measured_range["start"], measured_range["end"] + 1)
    skeleton_id = get_skeleton_id(dynamic_prefix)
    reconstructed = 0

    if skeleton_id is None:
        print("Skeleton-based reconstruction skipped; skeleton could not be selected.")
        return reconstructed

    for label in candidates:
        target = remove_prefix(label, dynamic_prefix)
        if target in marker_options or target not in skeleton_options:
            continue

        target_id = qtm.data.object.trajectory.find_trajectory(label)
        segment_id = get_segment_id_by_name(
            skeleton_id, skeleton_options[target]["segment"])
        if target_id is None or segment_id is None:
            print(f"{label}: skeleton-based reconstruction skipped")
            continue

        local_position = skeleton_options[target]["local_position"]
        samples = []
        for frame in frames:
            transform = get_segment_global_transform(segment_id, frame)
            position = transform_point(transform, local_position)
            samples.append({"position": position.tolist(), "residual": 0.0})

        qtm.data.series._3d.set_samples(target_id, measured_range, samples)
        reconstructed += 1
        print(f"{label}: skeleton-based reconstruction applied")

    return reconstructed

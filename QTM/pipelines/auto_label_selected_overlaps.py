"""Label candidate sections, keeping the better-scoring data in overlaps."""

import qtm
from math import isfinite

from . import auto_label


def gui_auto_label_selected_trajectories_replace_overlaps(fname_npz=None):
    # Check selected labelled trajectories before assigning unidentified data.
    distribution = auto_label.load_distribution_file(fname_npz)
    if distribution is None:
        return
    P_ref, P_labels_ref, edges, labels_ref = distribution
    if not auto_label.check_labels(labels_ref):
        print("Not all reference labels are present, aborting.")
        return

    selections = qtm.gui.selection.get_selections("trajectory")
    ids_selected = list(dict.fromkeys(item["id"] for item in selections if "id" in item))
    if not ids_selected:
        print("No trajectories selected, aborting")
        return

    ids_ref = [qtm.data.object.trajectory.find_trajectory(label) for label in labels_ref]
    ids_selected_labelled = [tid for tid in ids_selected if tid in ids_ref]
    ids_selected_unlabelled = [
        tid for tid in ids_selected if tid in auto_label.get_unlabeled_marker_ids()
    ]
    if ids_selected_labelled:
        print("Relabelling labelled trajectories...")
        auto_label.relabel_labelled_trajectories(
            P_ref=P_ref, P_labels_ref=P_labels_ref, edges=edges,
            labels_ref=labels_ref, ids_labeled=ids_selected_labelled,
        )

    for trajectory_id in ids_selected_unlabelled:
        label_unlabelled_trajectory_replace_overlaps(
            trajectory_id, P_ref, P_labels_ref, edges, labels_ref,
        )


def split_at_range_boundaries(trajectory_id, sample_ranges):
    """Isolate ranges using QTM's last-sample-before-split convention."""
    trajectories = qtm.data.object.trajectory
    for sample_range in sample_ranges:
        for boundary in (sample_range["start"] - 1, sample_range["end"]):
            if any(
                part["range"]["start"] <= boundary < part["range"]["end"]
                for part in trajectories.get_parts(trajectory_id)
            ):
                trajectories.split_part(trajectory_id, boundary)


def move_overlapping_sections(target_id, candidate_ranges):
    """Unlabel intersections, preserving the target's data outside them."""
    trajectories = qtm.data.object.trajectory
    displaced_id = None
    split_at_range_boundaries(target_id, candidate_ranges)
    for candidate_range in candidate_ranges:
        start, end = candidate_range["start"], candidate_range["end"]
        indices = [
            index for index, part in enumerate(trajectories.get_parts(target_id))
            if start <= part["range"]["start"]
            and part["range"]["end"] <= end
        ]
        if indices:
            if displaced_id is None:
                displaced_id = trajectories.add_trajectory()
            trajectories.move_parts(target_id, displaced_id, indices)
    return displaced_id


def subtract_ranges(candidate_ranges, excluded_ranges):
    """Return candidate intervals outside the excluded inclusive ranges."""
    result = []
    for candidate in candidate_ranges:
        start, end = candidate["start"], candidate["end"]
        for excluded in sorted(excluded_ranges, key=lambda item: item["start"]):
            if excluded["end"] < start:
                continue
            if excluded["start"] > end:
                break
            if excluded["start"] > start:
                result.append({"start": start, "end": excluded["start"] - 1})
            start = max(start, excluded["end"] + 1)
            if start > end:
                break
        if start <= end:
            result.append({"start": start, "end": end})
    return result


def score_for_label(trajectory_id, label, sample_range,
                    P_ref, P_labels_ref, edges, labels_ref):
    labels, scores, _ = auto_label.guess_label(
        id_sel=trajectory_id, series_range=sample_range,
        P1=P_ref, P1_labels=P_labels_ref, edges=edges, labels_ref=labels_ref,
    )
    return next((float(score) for name, score in zip(labels, scores)
                 if name == label), float("nan"))


def label_unlabelled_trajectory_replace_overlaps(
        id_sel, P_ref, P_labels_ref, edges, labels_ref, min_score=0.001):
    labels_guess, scores, contrast = auto_label.guess_label(
        id_sel=id_sel, P1=P_ref, P1_labels=P_labels_ref,
        edges=edges, labels_ref=labels_ref,
    )
    if not len(labels_guess):
        raise RuntimeError("No suitable guess found, stopping.")

    label_guess, score = labels_guess[0], scores[0]
    if not isfinite(score) or score < min_score:
        print(f"{id_sel} -> {label_guess}: not inserted; score below {min_score:.4f} or unavailable.")
        qtm.data.object.trajectory.set_is_discarded(id_sel, True)
        return

    trajectories = qtm.data.object.trajectory
    id_guess = trajectories.find_trajectory(label_guess)
    if id_guess is None:
        raise RuntimeError(f"Could not find trajectory for guessed label {label_guess}.")

    # Use individual part ranges so gaps between candidate parts do not
    # displace valid labelled data that the candidate cannot replace.
    candidate_ranges = [part["range"] for part in trajectories.get_parts(id_sel)]
    if not candidate_ranges:
        print(f"{id_sel} -> {label_guess}: not inserted; no candidate parts.")
        return

    # Score the intended label on identical frames before changing either
    # trajectory. Tied or unavailable scores preserve existing labelled data.
    target_parts = trajectories.get_parts(id_guess)
    retained_ranges = []
    for candidate_range in candidate_ranges:
        for part in target_parts:
            overlap = {
                "start": max(candidate_range["start"], part["range"]["start"]),
                "end": min(candidate_range["end"], part["range"]["end"]),
            }
            if overlap["start"] > overlap["end"]:
                continue
            candidate_score = score_for_label(
                id_sel, label_guess, overlap, P_ref, P_labels_ref, edges, labels_ref)
            existing_score = score_for_label(
                id_guess, label_guess, overlap, P_ref, P_labels_ref, edges, labels_ref)
            if (not (isfinite(candidate_score) and isfinite(existing_score))
                    or candidate_score <= existing_score):
                retained_ranges.append(overlap)

    insertion_ranges = subtract_ranges(candidate_ranges, retained_ranges)
    retained_frames = sum(r["end"] - r["start"] + 1 for r in retained_ranges)
    if not insertion_ranges:
        print(f"{id_sel} -> {label_guess}: not inserted; existing data retained in all overlaps.")
        return

    split_at_range_boundaries(id_sel, insertion_ranges)
    indices = [
        index for index, part in enumerate(trajectories.get_parts(id_sel))
        if any(r["start"] <= part["range"]["start"]
               and part["range"]["end"] <= r["end"] for r in insertion_ranges)
    ]
    move_overlapping_sections(id_guess, insertion_ranges)
    trajectories.move_parts(id_sel, id_guess, indices)
    inserted_frames = sum(r["end"] - r["start"] + 1 for r in insertion_ranges)
    print(
        f"{id_sel} -> {label_guess}: inserted {inserted_frames} frames; "
        f"kept existing data in {retained_frames} overlapping frames.")

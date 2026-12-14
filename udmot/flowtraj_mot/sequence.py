"""Shared causal native-ID input packing. History consists only of observations."""
import torch


def build_id_sequence(history, features, boxes, vocabulary, max_history, unknown_labels=None):
    history = history[-max_history:]
    device = features.device
    ids = list(dict.fromkeys(int(i) for row in history for i in row['labels'].tolist()))
    slots = {label: i for i, label in enumerate(ids)}
    t, n, q = max(1, len(history)), max(1, len(ids)), len(features)
    hf = features.new_zeros(t, n, features.shape[-1])
    hb = boxes.new_zeros(t, n, 4)
    labels = torch.tensor(ids or [vocabulary], device=device, dtype=torch.long)[None].expand(t, -1).clone()
    masks = torch.ones(t, n, dtype=torch.bool, device=device)
    for j, row in enumerate(history):
        for i, label in enumerate(row['labels'].tolist()):
            k = slots[int(label)]
            hf[j, k], hb[j, k] = row['features'][i], row['boxes'][i]
            labels[j, k], masks[j, k] = label, False
    times = torch.arange(t, device=device)[:, None].expand(t, n)
    seq = dict(trajectory_features=hf[None, None], trajectory_boxes=hb[None, None],
               trajectory_id_labels=labels[None, None], trajectory_masks=masks[None, None],
               trajectory_times=times[None, None], unknown_features=features[None, None, None],
               unknown_boxes=boxes[None, None, None],
               unknown_masks=torch.zeros(1, 1, 1, q, dtype=torch.bool, device=device),
               unknown_times=torch.full((1, 1, 1, q), t, dtype=torch.long, device=device))
    if unknown_labels is not None:
        seq['unknown_id_labels'] = unknown_labels[None, None, None]
    return seq


def sequence_from_tracker(tracker, features, boxes):
    """Use the persistent native column order, including masked column IDs."""
    t, q = tracker.trajectory_features.shape[0], len(features)
    return dict(trajectory_features=tracker.trajectory_features[None, None],
                trajectory_boxes=tracker.trajectory_boxes[None, None],
                trajectory_id_labels=tracker.trajectory_id_labels[None, None],
                trajectory_times=tracker.trajectory_times[None, None],
                trajectory_masks=tracker.trajectory_masks[None, None],
                unknown_features=features[None, None, None], unknown_boxes=boxes[None, None, None],
                unknown_masks=torch.zeros(1, 1, 1, q, dtype=torch.bool, device=features.device),
                unknown_times=torch.full((1, 1, 1, q), t, dtype=torch.long, device=features.device))

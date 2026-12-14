"""Official UA-DETRAC single-class TrackEval evaluator with IoA > 0.5 ignored-region filtering."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3]
TRACKEVAL_ROOT = ROOT / 'third_party/TrackEval'


def _get_trackeval_metrics():
    np.float = float
    np.int = int
    if str(TRACKEVAL_ROOT) not in sys.path:
        sys.path.insert(0, str(TRACKEVAL_ROOT))
    from trackeval.metrics import CLEAR, HOTA, Identity
    return HOTA(), CLEAR({'PRINT_CONFIG': False}), Identity({'PRINT_CONFIG': False})


def iou_matrix_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[None, :, 0], b[None, :, 1], b[None, :, 2], b[None, :, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-9), 0.0)


def ioa_to_ignored_union(pred_xyxy: np.ndarray, ignored_xyxy: np.ndarray) -> np.ndarray:
    """Compute exact union IoA = Area(pred ∩ ⋃ R_ign) / Area(pred) for each prediction box.

    Uses exact 2D sweep / inclusion over ignored rectangles (typically 1-5 boxes per UA-DETRAC seq).
    """
    n = len(pred_xyxy)
    if n == 0 or len(ignored_xyxy) == 0:
        return np.zeros(n, dtype=np.float64)
    # Fast vectorized upper-bound check against each ignored rect; exact union via pixel grid or
    # coordinate-compressed rectangle union when >1 ignored box overlaps a prediction.
    ax1, ay1, ax2, ay2 = pred_xyxy[:, 0:1], pred_xyxy[:, 1:2], pred_xyxy[:, 2:3], pred_xyxy[:, 3:4]
    bx1, by1, bx2, by2 = ignored_xyxy[None, :, 0], ignored_xyxy[None, :, 1], ignored_xyxy[None, :, 2], ignored_xyxy[None, :, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)  # (N, M)
    area_pred = np.maximum(1e-9, (pred_xyxy[:, 2] - pred_xyxy[:, 0]) * (pred_xyxy[:, 3] - pred_xyxy[:, 1]))

    ioas = np.zeros(n, dtype=np.float64)
    for i in range(n):
        hits = np.flatnonzero(inter[i] > 0.0)
        if len(hits) == 0:
            continue
        if len(hits) == 1:
            ioas[i] = inter[i, hits[0]] / area_pred[i]
        else:
            # Exact union area of clipped rectangles via coordinate compression
            rects = [(float(ix1[i, j]), float(iy1[i, j]), float(ix2[i, j]), float(iy2[i, j])) for j in hits]
            xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
            ys = sorted({r[1] for r in rects} | {r[3] for r in rects})
            union_area = 0.0
            for xi in range(len(xs) - 1):
                xm = 0.5 * (xs[xi] + xs[xi + 1])
                dx = xs[xi + 1] - xs[xi]
                for yi in range(len(ys) - 1):
                    ym = 0.5 * (ys[yi] + ys[yi + 1])
                    if any(r[0] <= xm <= r[2] and r[1] <= ym <= r[3] for r in rects):
                        union_area += dx * (ys[yi + 1] - ys[yi])
            ioas[i] = union_area / area_pred[i]
    return ioas


def filter_ignored_predictions_ua(gt_frames_xyxy: list[np.ndarray],
                                  pred_frames: list[list[dict]],
                                  ignored_boxes: list[list[float]],
                                  ioa_thresh: float = 0.5,
                                  gt_iou_thresh: float = 0.5) -> tuple[list[list[dict]], dict]:
    """Official UA-DETRAC ignored-region filter:
      1. Match predictions to valid GT boxes first (IoU >= 0.5) so valid detections are never dropped.
      2. Remove unmatched predictions with IoA(pred, union(ignored_regions)) > ioa_thresh.
    """
    ign = np.asarray(ignored_boxes, dtype=np.float64).reshape(-1, 4) if ignored_boxes else np.zeros((0, 4))
    total_before = 0
    total_removed = 0
    filtered_frames = []

    for gt_xyxy, preds in zip(gt_frames_xyxy, pred_frames):
        total_before += len(preds)
        if not preds or len(ign) == 0:
            filtered_frames.append(preds)
            continue
        p_xyxy = np.asarray([p['bbox_xyxy'] for p in preds], dtype=np.float64).reshape(-1, 4)
        matched_p = set()
        if len(gt_xyxy) > 0:
            sim = iou_matrix_xyxy(gt_xyxy, p_xyxy)
            valid_cost = np.where(sim >= gt_iou_thresh, 1.0 + sim, 0.0)
            r_idx, c_idx = linear_sum_assignment(-valid_cost)
            for r, c in zip(r_idx, c_idx):
                if sim[r, c] >= gt_iou_thresh:
                    matched_p.add(int(c))
        ioas = ioa_to_ignored_union(p_xyxy, ign)
        kept = []
        for idx, pred in enumerate(preds):
            if idx not in matched_p and ioas[idx] > ioa_thresh:
                total_removed += 1
            else:
                kept.append(pred)
        filtered_frames.append(kept)

    return filtered_frames, dict(before=total_before, after=total_before - total_removed, removed=total_removed)


def evaluate_sequence_ua(seq_meta: dict, tracker_rows: list[dict], ioa_thresh: float = 0.5) -> dict:
    """Evaluate a single UA-DETRAC sequence with official TrackEval HOTA/CLEAR/Identity."""
    num_frames = seq_meta['num_frames']
    # Group predictions by 0-based frame_id
    pred_by_frame: list[list[dict]] = [[] for _ in range(num_frames)]
    for row in tracker_rows:
        fid = int(row['frame_id'])
        if 0 <= fid < num_frames:
            x, y, w, h = (float(v) for v in row['bbox_xywh'])
            if w > 0 and h > 0:
                pred_by_frame[fid].append(dict(
                    track_id=int(row['track_id']),
                    bbox_xyxy=[x, y, x + w, y + h],
                ))

    # Build GT per frame
    gt_xyxy_list = []
    gt_ids_raw_list = []
    for fr in seq_meta['frames']:
        if fr['boxes']:
            arr = np.asarray(fr['boxes'], dtype=np.float64).reshape(-1, 4)
            xyxy = np.column_stack([arr[:, 0], arr[:, 1], arr[:, 0] + arr[:, 2], arr[:, 1] + arr[:, 3]])
            gt_xyxy_list.append(xyxy)
            gt_ids_raw_list.append(fr['ids'])
        else:
            gt_xyxy_list.append(np.zeros((0, 4), dtype=np.float64))
            gt_ids_raw_list.append([])

    # Apply official IoA > 0.5 ignored-region filtering
    pred_filtered, filter_stats = filter_ignored_predictions_ua(
        gt_xyxy_list, pred_by_frame, seq_meta['ignored_boxes'], ioa_thresh=ioa_thresh
    )

    # Remap IDs to contiguous 0..N-1 for TrackEval
    gt_uniq = sorted({tid for ids in gt_ids_raw_list for tid in ids})
    tr_uniq = sorted({p['track_id'] for fr in pred_filtered for p in fr})
    gt_map = {v: i for i, v in enumerate(gt_uniq)}
    tr_map = {v: i for i, v in enumerate(tr_uniq)}

    gt_ids, tr_ids, sims = [], [], []
    num_gt_dets = num_tr_dets = 0
    for gt_xyxy, g_raw, preds in zip(gt_xyxy_list, gt_ids_raw_list, pred_filtered):
        g_arr = np.asarray([gt_map[t] for t in g_raw], dtype=np.int64)
        t_arr = np.asarray([tr_map[p['track_id']] for p in preds], dtype=np.int64)
        p_xyxy = (np.asarray([p['bbox_xyxy'] for p in preds], dtype=np.float64).reshape(-1, 4)
                  if preds else np.zeros((0, 4), dtype=np.float64))
        gt_ids.append(g_arr)
        tr_ids.append(t_arr)
        sims.append(iou_matrix_xyxy(gt_xyxy, p_xyxy))
        num_gt_dets += len(g_arr)
        num_tr_dets += len(t_arr)

    data = dict(
        num_timesteps=num_frames,
        num_gt_dets=num_gt_dets,
        num_tracker_dets=num_tr_dets,
        num_gt_ids=len(gt_uniq),
        num_tracker_ids=len(tr_uniq),
        gt_ids=gt_ids,
        tracker_ids=tr_ids,
        similarity_scores=sims,
    )
    hota_m, clear_m, id_m = _get_trackeval_metrics()
    hota_res = hota_m.eval_sequence(data)
    clear_res = clear_m.eval_sequence(data)
    id_res = id_m.eval_sequence(data)

    # Per-frame error series (FN + FP + IDSW at IoU=0.5) for qualitative cumulative error curves
    tp = int(clear_res['CLR_TP'])
    fn = int(clear_res['CLR_FN'])
    fp = int(clear_res['CLR_FP'])
    idsw = int(clear_res['IDSW'])
    frag = int(clear_res['Frag'])
    mt = int(clear_res['MT'])
    ml = int(clear_res['ML'])
    num_gt_ids = len(gt_uniq)
    recall = 100.0 * tp / max(1, tp + fn)
    precision = 100.0 * tp / max(1, tp + fp)
    mt_pct = 100.0 * mt / max(1, num_gt_ids)

    return dict(
        sequence=seq_meta['sequence'],
        weather=seq_meta['weather'],
        difficulty=seq_meta['difficulty'],
        num_frames=num_frames,
        num_gt_ids=num_gt_ids,
        num_gt_dets=num_gt_dets,
        filter_stats=filter_stats,
        metrics=dict(
            HOTA=float(np.mean(hota_res['HOTA']) * 100.0),
            DetA=float(np.mean(hota_res['DetA']) * 100.0),
            AssA=float(np.mean(hota_res['AssA']) * 100.0),
            IDF1=float(id_res['IDF1'] * 100.0),
            MOTA=float(clear_res['MOTA'] * 100.0),
            Recall=float(recall),
            Precision=float(precision),
            MT_pct=float(mt_pct),
            MT=mt,
            ML=ml,
            TP=tp,
            FN=fn,
            FP=fp,
            IDSW=idsw,
            Frag=frag,
        ),
        raw_trackeval=dict(hota=hota_res, clear=clear_res, identity=id_res),
    )


def aggregate_subset_ua(seq_results: list[dict]) -> dict:
    """Combine sequences using official TrackEval combine_sequences (global micro-combined HOTA/CLEAR/ID)
    as well as macro mean HOTA, matching paper metric conventions."""
    if not seq_results:
        return dict(n=0)
    hota_m, clear_m, id_m = _get_trackeval_metrics()
    hota_comb = hota_m.combine_sequences({r['sequence']: r['raw_trackeval']['hota'] for r in seq_results})
    clear_comb = clear_m.combine_sequences({r['sequence']: r['raw_trackeval']['clear'] for r in seq_results})
    id_comb = id_m.combine_sequences({r['sequence']: r['raw_trackeval']['identity'] for r in seq_results})

    tp = int(clear_comb['CLR_TP'])
    fn = int(clear_comb['CLR_FN'])
    fp = int(clear_comb['CLR_FP'])
    idsw = int(clear_comb['IDSW'])
    frag = int(clear_comb['Frag'])
    mt = int(clear_comb['MT'])
    ml = int(clear_comb['ML'])
    gt_ids = sum(r['num_gt_ids'] for r in seq_results)

    return dict(
        n=len(seq_results),
        HOTA=float(np.mean(hota_comb['HOTA']) * 100.0),
        DetA=float(np.mean(hota_comb['DetA']) * 100.0),
        AssA=float(np.mean(hota_comb['AssA']) * 100.0),
        HOTA_macro=float(np.mean([r['metrics']['HOTA'] for r in seq_results])),
        IDF1=float(id_comb['IDF1'] * 100.0),
        MOTA=float(clear_comb['MOTA'] * 100.0),
        Recall=float(100.0 * tp / max(1, tp + fn)),
        Precision=float(100.0 * tp / max(1, tp + fp)),
        MT_pct=float(100.0 * mt / max(1, gt_ids)),
        MT=mt,
        ML=ml,
        FN=fn,
        FP=fp,
        IDSW=idsw,
        Frag=frag,
        total_filter_before=int(sum(r['filter_stats']['before'] for r in seq_results)),
        total_filter_removed=int(sum(r['filter_stats']['removed'] for r in seq_results)),
    )


def summarize_ua_results(seq_results: list[dict]) -> dict:
    subsets = {
        'Overall': seq_results,
        'Sunny + Cloudy': [r for r in seq_results if r['weather'] in ('Sunny', 'Cloudy')],
        'Rainy': [r for r in seq_results if r['weather'] == 'Rainy'],
        'Night': [r for r in seq_results if r['weather'] == 'Night'],
        'Hard': [r for r in seq_results if r['difficulty'] == 'Hard'],
    }
    return {name: aggregate_subset_ua(items) for name, items in subsets.items()}


def export_summary_tables(model_summaries: dict[str, dict], out_dir: Path):
    """Export structured CSV and publication-ready Markdown summary tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ['Model', 'Subset', 'N', 'HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA', 'Recall', 'Precision', 'MT%', 'FN', 'FP', 'IDSW', 'Frag']
    csv_path = out_dir / 'ua_detrac_summary.csv'
    md_lines = [
        '# UA-DETRAC Real-World Cross-Weather Generalization Results',
        '',
        '| Model | Subset | N | HOTA | DetA | AssA | IDF1 | MOTA | Recall | MT% | FN | FP | IDSW | Frag |',
        '| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    with csv_path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for subset in ('Overall', 'Sunny + Cloudy', 'Rainy', 'Night', 'Hard'):
            for model_name, summ in model_summaries.items():
                s = summ.get(subset, {})
                if not s or s.get('n', 0) == 0:
                    continue
                row = [
                    model_name, subset, s['n'],
                    f"{s['HOTA']:.2f}", f"{s['DetA']:.2f}", f"{s['AssA']:.2f}",
                    f"{s['IDF1']:.2f}", f"{s['MOTA']:.2f}", f"{s['Recall']:.2f}",
                    f"{s['Precision']:.2f}", f"{s['MT_pct']:.2f}",
                    s['FN'], s['FP'], s['IDSW'], s['Frag'],
                ]
                writer.writerow(row)
                md_lines.append(
                    f"| {model_name} | {subset} | {s['n']} | {s['HOTA']:.2f} | {s['DetA']:.2f} | {s['AssA']:.2f} "
                    f"| {s['IDF1']:.2f} | {s['MOTA']:.2f} | {s['Recall']:.2f} | {s['MT_pct']:.2f} "
                    f"| {s['FN']} | {s['FP']} | {s['IDSW']} | {s['Frag']} |"
                )
    md_path = out_dir / 'ua_detrac_summary.md'
    md_path.write_text('\n'.join(md_lines) + '\n')
    return csv_path, md_path

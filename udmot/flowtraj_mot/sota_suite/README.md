# External SOTA baseline suite

This package adds five benchmark runners without changing MOTIP or the existing
FlowTraj implementation. Use the direct `run.py` entry point. It avoids importing
the heavyweight parent package in detection-cache and YOLO-data utilities.

## Current CPU preparation

Only these annotations are read for YOLO training:

- `udmot/data/sev_extrap/carla_all_views/annotations/train.json`
- `udmot/data/sev_extrap/carla_fixed4/annotations/train.json`

The actual files contain **336 mild sequences / 33,600 images**, not 560 sequences.
Sampling `frame_id % 4 == 0` produces **8,400 images**, split into 7,800 training
and 600 internal-monitor images, with 39,295 valid objects. One complete scene
per source is reserved, including every weather/severity variant. The monitor
does not use either external evaluation split. The two scenes are recorded in
`yolo11_dataset/manifest.json`. This is path/split isolation; sevx_unseen is
intentionally an unseen-severity benchmark and can share physical scenes with
the mild training split.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  /home/abc/Mjm/miniconda3/envs/unirestore/bin/python \
  udmot/flowtraj_mot/sota_suite/run.py prepare-yolo-data

CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/abc/Mjm/miniconda3/envs/unirestore/bin/python -m pytest \
  udmot/flowtraj_mot/tests/test_sota_suite.py -q -p no:cacheprovider
```

Preparation creates image symlinks, clipped normalized labels, `dataset.yaml`,
an annotation-hash/image manifest, and `verification.json`. It rejects ignored,
crowd, non-positive-area, and out-of-image boxes, invalid categories, unexpected
severity levels, evaluation paths including symlink targets, and stale output
entries. Empty labels are valid negatives. It never reads `hq_file_name`.

## Run after the four training GPUs become available

No GPU training or benchmark inference was run during implementation. These are
future commands. Both datasets are selected by default: `sevx_unseen` has 224
sequences and `scene32` has 32, each 100 frames. Inventory counts are checked.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 /home/abc/Mjm/miniconda3/envs/unirestore/bin/python \
  udmot/flowtraj_mot/sota_suite/run.py extract-detr --device cuda --num-shards 4

CUDA_VISIBLE_DEVICES="" /home/abc/Mjm/miniconda3/envs/yolov8p2/bin/python \
  udmot/flowtraj_mot/sota_suite/run.py track-detr --workers 4

CUDA_VISIBLE_DEVICES=0,1,2,3 /home/abc/Mjm/miniconda3/envs/yolov8p2/bin/python \
  udmot/flowtraj_mot/sota_suite/run.py train-eval-yolo11 --device cuda --num-shards 4

CUDA_VISIBLE_DEVICES=0,1,2,3 /home/abc/Mjm/miniconda3/envs/unirestore/bin/python \
  udmot/flowtraj_mot/sota_suite/run.py eval-unirestore-motip --device cuda --num-shards 4
```

Select a subset with `--datasets scene32`, or individual cached baselines with
`track-detr --baselines detr_ocsort`. `--artifacts` changes the output root.
`train-eval-yolo11 --best-weights /path/to/best.pt` skips training.
CPU extraction runs in one process regardless of `--num-shards`; CPU tracking
uses a spawn-based `ProcessPoolExecutor` in the required yolov8p2 interpreter.
The CLI switches to the appropriate interpreter automatically when necessary.
An explicitly empty CUDA visibility mask is rejected for CUDA jobs.

Each GPU worker sees only its assigned physical GPU and uses logical `cuda:0`.
Worker specifications and logs are kept in `artifacts/sota_suite/_jobs/`.
Worker failures stop the other workers and prevent evaluation. There is no
silent resume: selected sequences are regenerated. Stale extra result files,
incomplete caches and annotation-signature mismatches fail before evaluation.

## Algorithms and deliberate protocol choices

| Baseline | Implementation |
| --- | --- |
| `detr_bytetrack` | Native `build_native(load_native_config(), base1.pth)` detector plus installed official Ultralytics `BYTETracker` |
| `detr_ocsort` | Pinned official OC-SORT filter and ORU, with the requested GIoU+OCM first stage, IoU BYTE second stage and last-observation IoU OCR |
| `detr_ucmctrack` | Official external `tracker.ucmc.UCMCTrack`, `detector.mapper.Mapper`, and `Detection` |
| `yolo11_bytetrack` | Official YOLO11-L, fine-tuned for five epochs, plus the same ByteTrack adapter |
| `unirestore_motip` | Frozen vendored DiffUIE and official stage checkpoints, then native MOTIP through `load_evaluation_model(base1.pth)` / `ARMS['ctrl']` / `FlowTrajRuntimeTracker` |

DETR uses exactly the PIL/torchvision v2 `eval_pilot` resize (short side 800,
long side at most 1440), ImageNet normalization, sigmoid max-class scores,
and threshold 0.05. Boxes are converted to original-image pixels without NMS,
top-k truncation or clipping. Trackers preserve the detection class as `cls+1`.

ByteTrack receives `.conf`, `.cls`, `.xyxy`, `.xywh`, length and boolean slicing.
Its returned columns are `[xyxy, track_id, score, cls, detection_index]`.
Thresholds are high/new 0.6, low 0.1, match 0.8, score fusion enabled, and
`track_buffer=30`. Installed **Ultralytics 8.4.115** no longer accepts
`frame_rate`. The adapter explicitly sets `max_frames_lost=10` to reproduce the
canonical `int(10 / 30 * 30)` at 10 FPS. It does not reimplement association.

OC-SORT upstream is pinned to
[`8462e7e729a93ccd3bd995c0a79a890336cb3a0b`](https://github.com/noahcao/OC_SORT/tree/8462e7e729a93ccd3bd995c0a79a890336cb3a0b).
`vendor/ocsort/{ocsort,association,kalmanfilter}.py` are unmodified upstream files,
with their MIT license and embedded FilterPy attribution retained. The wrapper
uses the actual seven-state Kalman filter and freeze/unfreeze virtual-observation
updates. Defaults are det 0.6, low 0.1, age 30, hits 2, overlap 0.3, delta 3,
inertia 0.2, BYTE enabled. Low/high thresholds include their lower boundaries.
**The requested GIoU first stage is a protocol adaptation**: upstream's canonical
first stage uses IoU. Here GIoU uses upstream's `(GIoU+1)/2` normalization for
both assignment and overlap gating. BYTE and OCR always use IoU. The optional
IoU first-stage mode is regression-tested against upstream. This is not claimed
to reproduce the paper's exact default settings or published scores.

UCMC uses the requested `a1=a2=100`, `wx=wy=5`, `vmax=10`, age 30, FPS 10,
dataset MOT, high score 0.6, CMC disabled; candidates below 0.1 are removed.
The official global `KalmanTracker.count` is reset to 1 for every sequence.
The supplied **demo/cam_para.txt is demo calibration, not CARLA camera-specific
calibration**. This requested setting is reproducible but should be identified
as such in any scientific comparison. Upstream tracking logic is not patched.

YOLO training uses `epochs=5, imgsz=960, batch=32, device='0,1,2,3', workers=8`,
the specified local `yolo11l.pt`, and `exist_ok=True`. Inference uses the resulting
`best.pt`, `conf=0.1`, `imgsz=960`, `verbose=False`. No model auto-download fallback
is allowed for a missing supplied checkpoint.

UniRestore sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and redirects the
vendored resolver to the supplied local sd-turbo directory before construction.
All four vendor `from_pretrained` calls use `local_files_only=True`. The null
embedding is redirected to `artifacts/checkpoints/initialization/sd_null_emb.pt`.
Stage subsets load strictly, with the same prefixes as
`tools/run_unirestore_reference.py`. A private import namespace prevents the
UniRestore/MOTIP `modules` name collision. No vendor file is edited.

Restoration defaults to FP32, batch size 4 and an input long-edge cap of 768.
Use `--precision fp16`, `--max-long-edge 896`, or `--restore-batch-size 1` as needed.
The official model can internally upscale a short edge to 512 and pads to 64,
so its internal dimensions can exceed the input cap. Its VAE and diffusion
sample random noise. Batches are frame-independent, but changing batch size
changes random-number ordering and floating-point behavior; bitwise equality
or a fixed speedup is not asserted. Sequence seeds are stable across shard counts.
Restored tensors are resized to the original image's `eval_pilot` target shape,
normalized, and passed sequentially through a fresh native tracker per sequence.

## Artifacts and verification

```
artifacts/sota_suite/
  detr_cache/<dataset>/<source>/<sequence>.npz
  detr_cache/<dataset>/manifest.json
  yolo11_dataset/{images,labels}/{train,val}/...
  yolo11_dataset/{dataset.yaml,manifest.json,verification.json}
  yolo11_training/finetune/weights/best.pt
  <baseline>/<dataset>/result/tracking/<source>/<sequence>.json
  <baseline>/<dataset>/{summary.json,report_combined.json,evaluation.log,run_manifest.json}
```

Compressed caches have `frame_ids[T]`, `hw[T,2]`, `boxes_xyxy[N,4]`, `scores[N]`,
`labels[N]` and `offsets[T+1]`. This retains empty frames without object arrays or
pickle. Every tracking record has exactly `frame_id`, `track_id`, `category_id`,
`bbox_xywh`, `score`; records are checked for finite values, positive dimensions,
valid classes and unique `(frame_id, track_id)` pairs before atomic writes.

`udmot/eval_track.py` runs unchanged in the unirestore interpreter with an empty
CUDA mask, `--split val`, the correct `--data-root`, and complete sequence coverage.
Only that evaluator produces the reported metrics. Its missing-condition groups
may contain NaN, following the existing evaluator's behavior.

Tests include real tracker execution in the yolov8p2 environment, short occlusion
and low-score recovery, per-sequence ID reset, ORU freeze/unfreeze, forced OCR,
OCM ambiguity resolution, upstream parity, real checkpoint CPU DETR inference,
real asset/config resolution with network calls blocked, full prepared-data
validation, cache empty-frame preservation, CPU shard safety, multiprocessing,
and official evaluator output on synthetic sequences. Full GPU baseline scores
require the future benchmark commands above.

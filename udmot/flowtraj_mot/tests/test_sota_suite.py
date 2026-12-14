"""CPU-only contracts and real external-tracker integration. Never touches GPUs."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch
from PIL import Image

from sota_suite import io, paths, runner
from sota_suite.inference import decode_detr, pilot_size, pilot_transform
from sota_suite.restoration import RestoreAssets, offline_assets
from sota_suite.yolo_data import normalized_label, prepare_yolo_data, verify_yolo_data


@pytest.fixture(autouse=True)
def cpu_and_no_network(monkeypatch):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''

    def forbidden(*args, **kwargs):
        raise AssertionError('Tests must not initialize CUDA or access the network')

    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(socket, 'create_connection', forbidden)


def tiny_dataset(root, split='train'):
    for source in paths.SOURCES:
        images, annotations = [], []
        for scene in (1, 2):
            seq = f'camera__scene_{scene:02d}__Fog_{10 if split == "train" else 70}'
            for frame in range(8):
                image_id = len(images)
                filename = f'{seq}/{frame:06d}.png'
                target = root / source / split / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (100, 80), (30, 60, 90)).save(target)
                images.append(dict(id=image_id, file_name=filename, frame_id=frame,
                                   height=80, width=100, sequence_name=seq))
                annotations.append(dict(id=image_id, image_id=image_id, category_id=2,
                                        bbox=[10, 20, 30, 40], area=1200,
                                        iscrowd=0, ignore=False, track_id=1))
        io.atomic_json(root / source / 'annotations' / f'{split}.json',
                       dict(images=images, annotations=annotations,
                            categories=[dict(id=i, name=str(i)) for i in range(1, 5)]))
    return root


def test_prepare_yolo_training_only_and_scene_split(tmp_path):
    root = tiny_dataset(tmp_path / 'training')
    # Invalid validation JSON must never be read by training preparation.
    for source in paths.SOURCES:
        (root / source / 'annotations/val.json').write_text('NEVER READ THIS')
    output = tmp_path / 'yolo'
    report = prepare_yolo_data(root, output)
    assert report['selected_images'] == 8
    assert report['counts'] == {'train': 4, 'val': 4}
    assert report['evaluation_path_leakage'] == 0
    for label in output.glob('labels/*/*.txt'):
        np.testing.assert_allclose(np.loadtxt(label), [1, .25, .5, .3, .5])
    assert prepare_yolo_data(root, output) == report  # Safe deterministic rerun.


@pytest.mark.parametrize('changes', [{'ignore': True}, {'iscrowd': 1}, {'area': 0},
                                    {'bbox': [0, 0, -1, 20]}, {'bbox': [101, 0, 10, 10]}])
def test_invalid_annotations_are_filtered(changes):
    ann = dict(category_id=1, bbox=[0, 0, 10, 10], area=100, **{})
    ann.update(changes)
    assert normalized_label(ann, 100, 80) is None


def test_labels_clip_partial_boxes_and_reject_bad_classes():
    assert normalized_label(dict(category_id=4, bbox=[-20, -30, 150, 120]), 100, 80) == [3, .5, .5, 1., 1.]
    with pytest.raises(ValueError, match='category'):
        normalized_label(dict(category_id=5, bbox=[0, 0, 10, 10]), 100, 80)


def test_training_rejects_evaluation_symlinks(tmp_path):
    root = tiny_dataset(tmp_path / 'training')
    target = next((root / paths.SOURCES[0] / 'train').glob('*/*.png'))
    forbidden = tmp_path / 'sevx_unseen' / 'frame.png'
    forbidden.parent.mkdir()
    target.rename(forbidden)
    target.symlink_to(forbidden)
    with pytest.raises(ValueError, match='forbidden'):
        prepare_yolo_data(root, tmp_path / 'out')


def test_real_prepared_yolo_dataset():
    report = verify_yolo_data(paths.ARTIFACTS / 'yolo11_dataset')
    assert report['input_sequences'] == 336
    assert report['input_images'] == 33600
    assert report['selected_images'] == 8400
    assert report['counts'] == {'train': 7800, 'val': 600}
    assert report['objects'] == 39295
    assert report['evaluation_path_leakage'] == 0


def test_real_eval_inventory_and_shards():
    jobs = runner.dataset_jobs(['sevx_unseen', 'scene32'])
    assert len(jobs) == 256
    shards = runner.partition_jobs(jobs, 4)
    assert [len(s) for s in shards] == [64] * 4
    names = [(j['dataset'], j['source'], j['sequence']) for s in shards for j in s]
    assert len(set(names)) == 256
    assert all(len(j['frames']) == 100 for j in jobs)
    with pytest.raises(ValueError, match='visible GPUs'):
        runner.gpu_ids(4)


def test_cache_roundtrip_retains_empty_frames(tmp_path):
    frames = [dict(frame_id=i, hw=(80, 100), boxes_xyxy=np.array([[1, 2, 11, 22]]) if i == 1 else np.empty((0, 4)),
                   scores=[.7] if i == 1 else [], labels=[3] if i == 1 else []) for i in range(3)]
    cache = tmp_path / 'seq.npz'
    io.save_cache(cache, frames)
    result = io.load_cache(cache, frames)
    assert [len(f['scores']) for f in result] == [0, 1, 0]
    with np.load(cache, allow_pickle=False) as arrays:
        assert set(arrays.files) == {'frame_ids', 'boxes_xyxy', 'scores', 'labels', 'hw', 'offsets'}
        assert all(arr.dtype != object for arr in arrays.values())
    with pytest.raises(ValueError, match='mismatch'):
        io.load_cache(cache, frames[:2])


def test_detr_sigmoid_classes_box_scaling_and_filter():
    probabilities = torch.tensor([[[.01, .7, .03, .02], [.04, .03, .02, .01],
                                   [.8, .01, .01, .01], [.01, .01, .01, .05]]])
    output = dict(pred_logits=torch.logit(probabilities),
                  pred_boxes=torch.tensor([[[.5, .5, .2, .4], [.5, .5, .2, .4],
                                            [.5, .5, 0., .4], [.5, .5, .2, .4]]]))
    result = decode_detr(output, (100, 200))
    np.testing.assert_array_equal(result['labels'], [1, 3])
    np.testing.assert_allclose(result['boxes_xyxy'], [[80, 30, 120, 70]] * 2, atol=1e-5)
    np.testing.assert_allclose(result['scores'], [.7, .05], atol=1e-7)


@pytest.mark.parametrize('hw', [(720, 1280), (900, 1600), (100, 400), (400, 100)])
def test_exact_eval_pilot_resize_and_normalization(hw):
    from torchvision.transforms import v2
    image = Image.new('RGB', (hw[1], hw[0]), (128, 64, 32))
    result = pilot_transform()(image)
    reference = v2.Compose([v2.Resize(size=800, max_size=1440), v2.ToImage(),
                            v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])(image)
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    assert tuple(result.shape[-2:]) == pilot_size(hw)


@pytest.mark.parametrize('baseline', ['detr_bytetrack', 'detr_ocsort', 'detr_ucmctrack'])
def test_official_trackers_occlusion_recovery_and_class(baseline):
    # Use the explicitly required interpreter: these are real implementations, not mocks.
    code = r'''
import os, sys, socket
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
def forbidden(*a, **k): raise AssertionError('network forbidden')
socket.socket.connect = forbidden
socket.create_connection = forbidden
import numpy as np
import torch
torch.cuda._lazy_init = forbidden
sys.path.insert(0, sys.argv[1])
from sota_suite.trackers import make_tracker
from sota_suite.io import validate_rows
name = sys.argv[2]
def sequence():
    tracker = make_tracker(name)
    frames = []
    for i in range(9):
        boxes = np.array([[100+i,200,140+i,250], [500-i,300,560-i,350]], dtype=float)
        scores = np.array([.4 if i == 3 else .9, .85])
        labels = np.array([0, 3])
        if i in (4,5): boxes, scores, labels = boxes[:0], scores[:0], labels[:0]
        frames.append(tracker.update(i, boxes, scores, labels))
    validate_rows([r for f in frames for r in f], 9)
    assert frames[4] == frames[5] == []
    before = {r['category_id']: r['track_id'] for r in frames[2]}
    after = {r['category_id']: r['track_id'] for r in frames[8]}
    assert before == after and set(before) == {1,4}, (before, after)
    assert any(r['category_id'] == 1 and abs(r['score']-.4) < 1e-6 for r in frames[3])
    if name == 'detr_bytetrack': assert tracker.tracker.max_frames_lost == 10
    return before
assert sequence() == sequence()  # Global counters reset between sequences.
assert not torch.cuda.is_initialized()
print('REAL_TRACKER_OK')
'''
    result = subprocess.run([str(paths.YOLO_PYTHON), '-c', code, str(paths.ROOT / 'udmot/flowtraj_mot'), baseline],
                            env=runner.cpu_environment(), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'REAL_TRACKER_OK' in result.stdout


def test_ocsort_oru_freeze_unfreeze_and_ocr(monkeypatch):
    from sota_suite.ocsort import OCSort
    tracker = OCSort()
    for i in range(3):
        tracker.update(np.array([[100+i, 200, 140+i, 250, .9, 2]]))
    track = tracker.trackers[0]
    original_id = track.id
    assert track.kf.x.shape == (7, 1)
    tracker.update(np.empty((0, 6)))
    assert track.kf.attr_saved is not None and not track.kf.observed
    saved_x = track.kf.attr_saved['x'].copy()
    tracker.update(np.empty((0, 6)))
    np.testing.assert_array_equal(track.kf.attr_saved['x'], saved_x)
    calls = []
    original_unfreeze = track.kf.unfreeze

    def record_unfreeze():
        calls.append(True)
        original_unfreeze()

    monkeypatch.setattr(track.kf, 'unfreeze', record_unfreeze)
    # Force the Kalman prediction far away: only OCR can recover the last real box.
    track.kf.x[0, 0] += 10000
    tracker.update(np.array([[102, 200, 142, 250, .95, 3]]))
    assert len(tracker.trackers) == 1 and tracker.trackers[0].id == original_id
    assert calls and track.kf.observed and track.kf.attr_saved is None
    assert track.cls == 3 and track.score == .95
    np.testing.assert_allclose(track.last_observation[:4], [102, 200, 142, 250])
    assert np.isfinite(track.kf.x).all() and abs(track.kf.x[0, 0]) < 1000


def test_ocsort_ocm_direction_affects_ambiguous_assignment():
    from sota_suite.ocsort import associate
    dets = np.array([[0, 0, 10, 10, .9, 0], [10, 0, 20, 10, .9, 0]])
    predictions = np.array([[5, 0, 15, 10, 0], [5, 0, 15, 10, 0]])
    previous = np.array([[5, 0, 15, 10, .9], [5, 0, 15, 10, .9]])
    matches, _, _ = associate(dets, predictions, np.array([[0, 1], [0, -1]]), previous, .3, .2)
    assert {tuple(m) for m in matches} == {(0, 1), (1, 0)}


def test_ocsort_iou_mode_matches_pinned_upstream():
    from sota_suite.ocsort import OCSort
    from sota_suite.vendor.ocsort.ocsort import OCSort as Upstream
    inputs = [np.array([[100+i, 200, 140+i, 250, .4 if i == 3 else .9]])
              if i not in (4,5) else np.empty((0,5)) for i in range(10)]
    reference = Upstream(det_thresh=.6, min_hits=2, use_byte=True)
    expected = [reference.update(x.copy(), (1,1), (1,1)) for x in inputs]
    adapted = OCSort(first_similarity='iou')
    actual = [adapted.update(np.column_stack((x, np.zeros(len(x)))))[:, :5] for x in inputs]
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b)


def test_ocsort_max_age_and_no_low_confidence_birth():
    from sota_suite.ocsort import OCSort
    t = OCSort()
    assert len(t.update([[10, 10, 20, 20, .4, 0]])) == 0
    assert not t.trackers
    t.update([[10, 10, 20, 20, .9, 0]])
    for _ in range(31):
        t.update(np.empty((0, 6)))
    assert not t.trackers


def test_offline_assets_real_configs_and_null_embedding():
    assets = RestoreAssets().validate()
    with offline_assets(assets):
        assert os.environ['HF_HUB_OFFLINE'] == '1'
        assert assets.resolve('stabilityai/sd-turbo') == str(paths.SD_TURBO.resolve())
        assert Path(assets.resolve('/missing/sd_null_emb.pt')).samefile(paths.NULL_EMBEDDING)
        from sota_suite.restoration import load_diffuie_module
        resolve_sd_turbo_path = load_diffuie_module().resolve_sd_turbo_path
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        assert Path(resolve_sd_turbo_path()).samefile(paths.SD_TURBO)
        for cls, folder in [(AutoencoderKL, 'vae'), (UNet2DConditionModel, 'unet'), (DDIMScheduler, 'scheduler')]:
            assert cls.load_config(str(paths.SD_TURBO), subfolder=folder, local_files_only=True)
        embedding = torch.load(assets.resolve('sd_null_emb.pt'), map_location='cpu', weights_only=True)
        assert embedding.device.type == 'cpu' and tuple(embedding.shape) == (1, 77, 1024)
    assert assets.stage1.is_file() and assets.stage2.is_file()
    assert not torch.cuda.is_initialized()


def test_missing_offline_asset_fails_without_network(tmp_path):
    with pytest.raises(FileNotFoundError):
        RestoreAssets(sd_turbo=tmp_path / 'missing').validate()


def test_result_schema_rejects_duplicate_ids():
    row = io.tracking_row(0, 1, [1, 2, 11, 22], .9, 2)
    io.validate_rows([row], 1)
    with pytest.raises(ValueError, match='duplicate'):
        io.validate_rows([row, row], 1)


def test_official_evaluator_outputs(tmp_path, monkeypatch):
    root = tiny_dataset(tmp_path / 'eval_data', 'val')
    monkeypatch.setitem(runner.DATASETS, 'fixture', root)
    jobs = io.sequence_inventory(root)
    for job in jobs:
        rows = [io.tracking_row(f['frame_id'], 1, [10, 20, 40, 60], .9, 1) for f in job['frames']]
        io.atomic_json(tmp_path / 'artifacts/test/fixture/result/tracking' / job['source'] / (job['sequence'] + '.json'), rows)
    runner.evaluate(tmp_path / 'artifacts', 'test', 'fixture', jobs)
    out = tmp_path / 'artifacts/test/fixture'
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['summary']['all']['n'] == 4
    assert summary['summary']['all']['HOTA'] == pytest.approx(100.)
    assert (out / 'report_combined.json').is_file()


def test_cpu_sharding_is_single_process(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(runner, 'execute_worker', lambda spec: calls.append(spec))
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('CPU extraction must not spawn'))
    runner.run_shards('extract', [{'sequence': 'test'}], tmp_path, 'cpu', 4, paths.NATIVE_PYTHON, checkpoint=paths.CHECKPOINT)
    assert len(calls) == 1 and calls[0]['device'] == 'cpu'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''


def test_native_checkpoint_cpu_detr_forward():
    from udmot.flowtraj_mot.native import build_native, load_native_config
    from udmot.flowtraj_mot.model import as_nested
    model, _ = build_native(load_native_config(), paths.CHECKPOINT)
    model.requires_grad_(False).eval()
    with torch.inference_mode():
        output = model(part='detr', frames=as_nested(torch.zeros(3, 128, 160)))
    assert output['pred_logits'].shape[-1] == 4
    decoded = decode_detr(output, (720, 1280))
    io.detections(decoded['boxes_xyxy'], decoded['scores'], decoded['labels'])
    assert not torch.cuda.is_initialized()


def test_pool_cache_tracking_and_official_evaluation(tmp_path):
    root = tiny_dataset(tmp_path / 'dataset', 'val')
    artifacts = tmp_path / 'artifacts'
    for job in io.sequence_inventory(root):
        frames = [dict(frame_id=f['frame_id'], hw=f['hw'], boxes_xyxy=[[10, 20, 40, 60]],
                       scores=[.9], labels=[1]) for f in job['frames']]
        io.save_cache(artifacts / 'detr_cache/fixture' / job['source'] / (job['sequence'] + '.npz'), frames)
    # A guarded real script is required by multiprocessing's spawn context.
    script = tmp_path / 'pool_check.py'
    script.write_text('''
import os, sys
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from sota_suite import runner
from sota_suite.io import atomic_json
if __name__ == '__main__':
    runner.DATASETS['fixture'] = Path(sys.argv[2])
    runner.EXPECTED_SEQUENCES['fixture'] = 4
    artifacts = Path(sys.argv[3])
    atomic_json(artifacts / 'detr_cache/fixture/manifest.json',
                dict(complete=True, dataset=runner.dataset_signature('fixture')))
    runner.track_detr(['fixture'], artifacts,
                      ['detr_bytetrack', 'detr_ocsort', 'detr_ucmctrack'], workers=2)
''')
    result = subprocess.run([str(paths.YOLO_PYTHON), str(script), str(paths.ROOT / 'udmot/flowtraj_mot'),
                             str(root), str(artifacts)], env=runner.cpu_environment(),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    for baseline in ('detr_bytetrack', 'detr_ocsort', 'detr_ucmctrack'):
        out = artifacts / baseline / 'fixture'
        summary = json.loads((out / 'summary.json').read_text())
        assert summary['summary']['all']['n'] == 4
        assert summary['summary']['all']['IDSW'] == 0
        assert (out / 'report_combined.json').is_file()
        assert json.loads((out / 'run_manifest.json').read_text())['complete']

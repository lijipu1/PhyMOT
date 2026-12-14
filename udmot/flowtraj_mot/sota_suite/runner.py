"""Subprocess boundaries, CPU pools, completeness checks and official evaluation."""
import hashlib
import json
import multiprocessing
import os
import subprocess
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .io import atomic_json, sequence_inventory, validate_rows
from .paths import DATASETS, EXPECTED_SEQUENCES, NATIVE_PYTHON, ROOT, RUNNER, SOURCES


def cpu_environment():
    return dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')


def dataset_jobs(keys):
    jobs = []
    for key in keys:
        sequences = sequence_inventory(DATASETS[key])
        if len(sequences) != EXPECTED_SEQUENCES[key]:
            raise ValueError(f'{key}: expected {EXPECTED_SEQUENCES[key]} sequences, got {len(sequences)}')
        jobs.extend(dict(dataset=key, **seq) for seq in sequences)
    return jobs


def dataset_signature(key):
    return dict(root=str(DATASETS[key].resolve()), annotations={source: hashlib.sha256(
        (DATASETS[key] / source / 'annotations/val.json').read_bytes()).hexdigest() for source in SOURCES})


def partition_jobs(jobs, count):
    if count < 1:
        raise ValueError('num_shards must be positive')
    return [jobs[rank::count] for rank in range(count)]


def gpu_ids(count):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        devices = [x.strip() for x in visible.split(',') if x.strip()]
        if len(devices) < count:
            raise ValueError(f'Need {count} visible GPUs; CUDA_VISIBLE_DEVICES={visible!r}')
        return devices[:count]
    return [str(i) for i in range(count)]


def execute_worker(spec):
    from .inference import extract_sequences, restore_sequences, yolo_sequences
    common = dict(jobs=spec['jobs'], artifacts=spec['artifacts'], device=spec['device'])
    if spec['kind'] == 'extract':
        extract_sequences(**common, checkpoint=spec['checkpoint'])
    elif spec['kind'] == 'restore':
        restore_sequences(**common, checkpoint=spec['checkpoint'], batch_size=spec['batch_size'],
                          max_long_edge=spec['max_long_edge'], precision=spec['precision'], seed=spec['seed'])
    elif spec['kind'] == 'yolo':
        yolo_sequences(**common, weights=spec['weights'])
    else:
        raise ValueError(f'Unknown worker kind: {spec["kind"]}')


def run_shards(kind, jobs, artifacts, device, num_shards, python, **options):
    base = dict(kind=kind, artifacts=str(artifacts), **{k: str(v) if isinstance(v, Path) else v for k, v in options.items()})
    if device == 'cpu':
        # No subprocess fan-out or CUDA discovery for CPU extraction/restoration.
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        execute_worker(dict(base, jobs=jobs, device='cpu'))
        return
    devices = gpu_ids(num_shards)
    directory = Path(artifacts) / '_jobs' / (kind + '_' + uuid.uuid4().hex)
    directory.mkdir(parents=True)
    children, logs = [], []
    try:
        for rank, shard in enumerate(partition_jobs(jobs, num_shards)):
            spec = directory / f'shard_{rank}.json'
            atomic_json(spec, dict(base, jobs=shard, device='cuda:0'))
            log = (directory / f'shard_{rank}.log').open('w')
            logs.append(log)
            env = dict(cpu_environment(), CUDA_VISIBLE_DEVICES=devices[rank])
            children.append(subprocess.Popen([str(python), str(RUNNER), '_worker', '--spec', str(spec)],
                                             cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                raise RuntimeError(f'{kind} worker failed; inspect {directory}')
            time.sleep(.2)
        if any(child.returncode != 0 for child in children):
            raise RuntimeError(f'{kind} worker failed; inspect {directory}')
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for log in logs:
            log.close()


def check_results(artifacts, baseline, key, jobs):
    result = Path(artifacts) / baseline / key / 'result'
    for source in SOURCES:
        expected = {job['sequence'] + '.json' for job in jobs if job['source'] == source}
        actual = {p.name for p in (result / 'tracking' / source).glob('*.json')}
        if actual != expected:
            raise ValueError(f'Incomplete/stale {baseline}/{key}/{source}: missing={expected-actual}, extra={actual-expected}')
    for job in jobs:
        path = result / 'tracking' / job['source'] / (job['sequence'] + '.json')
        validate_rows(json.loads(path.read_text()), len(job['frames']))
    return result


def evaluate(artifacts, baseline, key, jobs):
    result = check_results(artifacts, baseline, key, jobs)
    out = Path(artifacts) / baseline / key
    cmd = [str(NATIVE_PYTHON), str(ROOT / 'udmot/eval_track.py'), '--data-root', str(DATASETS[key]),
           '--result-root', str(result), '--out-dir', str(out), '--split', 'val']
    with (out / 'evaluation.log').open('w') as log:
        subprocess.run(cmd, cwd=ROOT, env=cpu_environment(), stdout=log, stderr=subprocess.STDOUT, check=True)
    for filename in ('summary.json', 'report_combined.json'):
        if not (out / filename).is_file():
            raise RuntimeError(f'Official evaluator did not create {out / filename}')
    return cmd


def track_detr(keys, artifacts, baselines, workers):
    from .inference import track_cached_sequence
    os.environ.update(cpu_environment())
    jobs = dataset_jobs(keys)
    # Fail before starting any partial benchmark if extraction is incomplete/stale.
    from .io import load_cache
    for key in keys:
        manifest = json.loads((Path(artifacts) / 'detr_cache' / key / 'manifest.json').read_text())
        if not manifest['complete'] or manifest['dataset'] != dataset_signature(key):
            raise ValueError(f'Incomplete/stale extraction manifest for {key}')
    for job in jobs:
        load_cache(Path(artifacts) / 'detr_cache' / job['dataset'] / job['source'] / (job['sequence'] + '.npz'), job['frames'])
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for baseline in baselines:
            reports = list(pool.map(track_cached_sequence, [(j, str(artifacts), baseline) for j in jobs]))
            for key in keys:
                selected = [j for j in jobs if j['dataset'] == key]
                cmd = evaluate(artifacts, baseline, key, selected)
                atomic_json(Path(artifacts) / baseline / key / 'run_manifest.json',
                            dict(baseline=baseline, dataset=dataset_signature(key), complete=True,
                                 python=os.sys.executable, evaluator=cmd,
                                 sequences=[r for r, j in zip(reports, jobs) if j['dataset'] == key]))


def train_yolo(dataset_yaml, artifacts, weights, epochs=5, device='0,1,2,3'):
    from ultralytics import YOLO
    from .yolo_data import verify_yolo_data
    verify_yolo_data(Path(dataset_yaml).parent)
    if not Path(weights).is_file():
        raise FileNotFoundError(weights)  # Never auto-download a different pretrained model.
    model = YOLO(str(weights))
    model.train(data=str(dataset_yaml), epochs=epochs, imgsz=960, batch=32,
                device=device, workers=8, project=str(Path(artifacts) / 'yolo11_training'),
                name='finetune', exist_ok=True, seed=42)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise FileNotFoundError(best)
    return best

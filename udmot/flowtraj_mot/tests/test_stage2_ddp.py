"""CPU-only real FlowTraj/gloo acceptance tests; all artifacts live in pytest tmpdir.

The native network uses one encoder/decoder layer and six queries to keep
the test affordable, but retains ResNet50, all full-arm modules, the native
ID decoder, actual chunked backwards, AdamW and the benchmark evaluator.
"""
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import textwrap
import time

# Also applies to fresh multiprocessing spawn interpreters, before torch import.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

from udmot.flowtraj_mot import stage2_ddp as runner
from udmot.flowtraj_mot.data_paired import PairedGeometry, PairedJointCarlaDataset
from udmot.flowtraj_mot.losses import FlowTrajTrainingObjective
from udmot.flowtraj_mot.model import FlowTrajMOT
from udmot.flowtraj_mot.native import build_native, load_native_config
from udmot.flowtraj_mot.stage1_runner import ARMS, build_stage1_optimizer
from udmot.flowtraj_mot.train_pilot import seed_training
from models.motip.id_criterion import IDCriterion


SEED = next(seed for seed in range(42, 1000)
            if [random.Random(runner.step_seed(seed, clip, 'geometry')).randrange(2)
                for clip in range(2)] == [0, 1])


def _config():
    config = load_native_config()
    config.update(DETR_ENC_LAYERS=1, DETR_DEC_LAYERS=1, DETR_NUM_QUERIES=6,
                  DETR_DIM_FEEDFORWARD=256, NUM_ID_DECODER_LAYERS=1,
                  NUM_ID_VOCABULARY=8, LR_BACKBONE_SCALE=0., DETR_DROPOUT=.1)
    return config


def _model(evaluation=False, seed=SEED):
    seed_training(seed)  # BEFORE both native and FlowTraj initialization.
    native, criterion = build_native(_config())
    if evaluation:
        # Produce actual detections/history from a random tiny model.
        with torch.no_grad():
            for head in native.detr.class_embed:
                head.weight.zero_()
                head.bias.fill_(-4.)
                head.bias[0] = 3.
    config = ARMS['full'].override(use_hq_teacher=False) if evaluation else ARMS['full']
    return FlowTrajMOT(native, config), criterion


def _dataset(root):
    return PairedJointCarlaDataset(root, clip_length=4, frame_interval=1,
                                  transform=PairedGeometry((64, 96), crop_fraction=(1., 1.),
                                                           use_linear_attenuation=True))


def _hash(value):
    """Hash actual bytes, including every parameter/buffer/optimizer tensor."""
    digest = hashlib.sha256()

    def visit(item):
        if torch.is_tensor(item):
            digest.update(str((item.dtype, item.shape)).encode())
            digest.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for element in item:
                visit(element)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


@pytest.fixture(scope='module')
def tiny_joint_root(tmp_path_factory):
    root = tmp_path_factory.mktemp('stage2_data')
    for index, source in enumerate(('carla_all_views', 'carla_fixed4')):
        base = f'scene{index}'
        sequence = base + '__Fog_90'
        images, annotations = [], []
        for frame in range(4):
            filename = f'{sequence}/{frame + 1:06d}.png'
            images.append(dict(id=frame + 1, file_name=filename, sequence_name=sequence,
                               frame_id=frame, height=64, width=96))
            if index:  # Entire first source has empty GT; second has two identities.
                for identity in range(2):
                    annotations.append(dict(id=frame * 2 + identity + 1, image_id=frame + 1,
                                            track_id=identity + 1, category_id=identity + 1,
                                            bbox=[10 + frame + identity * 32, 15, 18, 24],
                                            area=432, iscrowd=0, visibility=1.))
            pixels = bytes((x * 3 + y * 7 + frame * 13 + c * 29 + index * 11) % 256
                           for y in range(64) for x in range(96) for c in range(3))
            image = Image.frombytes('RGB', (96, 64), pixels)
            for split in ('train', 'val'):
                path = root / source / split / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path)
            offset = 2 if index == 0 else 0
            anchor = root / source / 'hq' / base / f'{frame + 1 + offset:06d}.png'
            anchor.parent.mkdir(parents=True, exist_ok=True)
            image.save(anchor)
        payload = dict(images=images, annotations=annotations,
                       categories=[dict(id=i + 1, name=name) for i, name in
                                   enumerate(('bus', 'car', 'motorcycle', 'pedestrian'))])
        for split in ('train', 'val'):
            path = root / source / 'annotations' / f'{split}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload))
    return root


def _launch(worker, root, out, *extra):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    processes = mp.spawn(worker, args=(port, str(root), str(out), *extra), nprocs=2, join=False)
    deadline = time.monotonic() + 300
    try:
        while not processes.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail('Two-rank CPU test timed out (possible collective deadlock)')
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.terminate()
        for process in processes.processes:
            process.join(timeout=10)


def _env(rank, port):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='2',
                      MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port), CUDA_VISIBLE_DEVICES='')
    torch.set_num_threads(1)


@pytest.mark.parametrize('fail_inside', [False, True])
def test_torchrun_import_time_process_group_reuse_and_cleanup(fail_inside):
    script = textwrap.dedent('''
        import os
        import torch
        import torch.distributed as dist

        assert not dist.is_initialized()
        from udmot.flowtraj_mot import stage2_ddp as runner
        assert dist.is_initialized(), 'Import must initialize the process group'
        rank = int(os.environ['RANK'])
        assert (dist.get_rank(), dist.get_world_size(), str(dist.get_backend())) == (rank, 2, 'gloo')
        group = dist.distributed_c10d._get_default_group()

        def forbidden(*args, **kwargs):
            raise AssertionError('Session must reuse the group without touching CUDA')

        dist.init_process_group = forbidden
        torch.cuda.set_device = forbidden
        torch.cuda.is_available = forbidden
        fail_inside = os.environ['FAIL_INSIDE'] == '1'
        try:
            with runner.distributed_session('cpu', timeout_seconds=30) as context:
                assert (context.rank, context.local_rank, context.world_size,
                        str(context.device)) == (rank, rank, 2, 'cpu')
                assert dist.distributed_c10d._get_default_group() is group
                value = torch.tensor(rank + 1)
                dist.all_reduce(value)
                assert value.item() == 3
                if fail_inside:
                    raise ValueError('cleanup')
        except ValueError as exc:
            assert fail_inside and str(exc) == 'cleanup'
        else:
            assert not fail_inside
        assert not dist.is_initialized(), 'Session must destroy the imported group'
    ''')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port),
               WORLD_SIZE='2', LOCAL_WORLD_SIZE='2', MOTIP_DISTRIBUTED_BACKEND='gloo',
               CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', FAIL_INSIDE=str(int(fail_inside)),
               PYTHONPATH=os.pathsep.join(str(path) for path in sys.path))
    processes = []
    deadline = time.monotonic() + 90
    try:
        for rank in range(2):
            processes.append(subprocess.Popen(
                [sys.executable, '-c', script],
                env=dict(env, RANK=str(rank), LOCAL_RANK=str(rank)),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        for rank, process in enumerate(processes):
            output, _ = process.communicate(timeout=max(1, deadline - time.monotonic()))
            assert process.returncode == 0, f'Rank {rank} failed:\n{output}'
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
        for process in processes:
            process.communicate(timeout=10)


def _train_worker(rank, port, root, out):
    torch.set_num_threads(1)
    dataset = _dataset(root)
    model, criterion = _model()
    optimizer = build_stage1_optimizer(model)
    params = [p for g in optimizer.param_groups for p in g['params']]
    model.train()
    # Independent oracle: the ORIGINAL objective, with no process group,
    # two separately computed gradients at the exact same initial weights.
    objective = FlowTrajTrainingObjective(criterion, model.config)
    manual, unused = None, []
    for clip in range(2):
        optimizer.zero_grad(set_to_none=True)
        sample = runner.get_deterministic_clip(dataset, SEED, clip)
        assert bool(sum(len(t['boxes']) for t in sample['targets'])) == bool(clip)
        generator = runner.seed_clip(SEED, clip, torch.device('cpu'))
        _, details = objective.forward_chunked(model, sample, 2, generator=generator)
        assert len(details['chunks']) == 2
        unused.append([p.grad is None for p in params])
        gradients = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in params]
        if manual is None:
            manual = gradients
        else:
            for expected, gradient in zip(manual, gradients):
                expected.add_(gradient).div_(2)
        del gradients
    assert any(a and not b for a, b in zip(*unused)), 'Must exercise rank-asymmetric missing gradients'
    _env(rank, port)
    with runner.distributed_session('cpu', timeout_seconds=60):
        assert dist.get_backend() == 'gloo'
        runner.broadcast_model(model)
        optimizer.zero_grad(set_to_none=True)
        objective = runner.build_training_objective(criterion, model.config)
        sample = runner.get_deterministic_clip(dataset, SEED, rank)
        generator = runner.seed_clip(SEED, rank, torch.device('cpu'))
        loss, _ = objective.forward_chunked(model, sample, 2, generator=generator)
        runner.check_finite_loss(loss)
        missing = runner.average_gradients(params)
        assert missing == sum(unused[rank])
        assert all(torch.equal(p.grad, expected) for p, expected in zip(params, manual)), \
            'All distributed gradients must equal the manual mean bit-for-bit'
        del objective, params, optimizer, model, criterion, manual
        gc.collect()

        kwargs = dict(arm='full', seed=SEED, steps=2, chunk_size=2, save_every=1,
                      native_config=_config(), data_protocol=dict(root=root, clip_length=4))
        model, criterion = _model()
        report = runner.train_steps_distributed(model, criterion, dataset, out_dir=Path(out) / 'whole', **kwargs)
        expected = _hash(model.state_dict())
        hashes = [None, None]
        dist.all_gather_object(hashes, expected)
        assert hashes[0] == hashes[1], 'Every parameter and buffer must match exactly across ranks'
        whole_checkpoint = torch.load(Path(out) / 'whole/latest_resume.pth', map_location='cpu', weights_only=False)
        optimizer_hash = _hash(whole_checkpoint['optimizer'])
        rng_hash = _hash(whole_checkpoint['rank_rng'])
        del whole_checkpoint, model, criterion
        gc.collect()

        model, criterion = _model()
        runner.train_steps_distributed(model, criterion, dataset, out_dir=Path(out) / 'resume',
                                       stop_after=1, **kwargs)
        del model, criterion
        gc.collect()
        model, criterion = _model(seed=999)  # Restoration cannot rely on initialization.
        resumed = runner.train_steps_distributed(model, criterion, dataset, out_dir=Path(out) / 'resume',
                         resume=Path(out) / 'resume/latest_resume.pth', **kwargs)
        assert _hash(model.state_dict()) == expected
        saved = torch.load(Path(out) / 'resume/latest_resume.pth', map_location='cpu', weights_only=False)
        assert _hash(saved['optimizer']) == optimizer_hash
        assert _hash(saved['rank_rng']) == rng_hash
        assert len(saved['rank_rng']) == 2 and saved['global_step'] == 2
        if rank == 0:
            assert [r['loss'] for r in report['steps']] == [r['loss'] for r in resumed['steps']]
            assert [[r['global_clip'] for r in row['ranks']] for row in report['steps']] == [[0, 1], [2, 3]]
            assert report['steps'][0]['ranks'][0]['missing_gradients'] > report['steps'][0]['ranks'][1]['missing_gradients']
        (Path(out) / f'verified_rank{rank}.json').write_text(json.dumps(dict(
            parameter_hash=expected, gradient_mean_exact=True, resume_exact=True, optimizer_hash=optimizer_hash)))
    assert not dist.is_initialized()


def test_full_training_gradient_mean_parity_and_exact_resume(tiny_joint_root, tmp_path):
    _launch(_train_worker, tiny_joint_root, tmp_path)
    results = [json.loads((tmp_path / f'verified_rank{rank}.json').read_text()) for rank in range(2)]
    assert results[0] == results[1]
    assert (tmp_path / 'whole/final_model.pth').is_file()
    assert (tmp_path / 'resume/training_report.json').is_file()


def _eval_worker(rank, port, root, out, reference):
    _env(rank, port)
    model, _ = _model(evaluation=True)
    original = runner.run_sequence
    calls = []

    def observed(*args, **kwargs):
        calls.append(str(args[1][0]))
        return original(*args, **kwargs)

    runner.run_sequence = observed
    with runner.distributed_session('cpu', timeout_seconds=60):
        refs = runner.parse_sota_refs([f'tiny:baseline={reference}',
                                      f'tiny:second={Path(reference).parent / "alternate"}'])
        runner.evaluate_roots_distributed(model, {'tiny': Path(root)}, out, checkpoint='synthetic',
                    size=(64, 96), io_workers=1, refs=refs, bootstrap_samples=100, resume_existing=True)
        assert len(calls) == 1
        assert ('carla_all_views' if rank == 0 else 'carla_fixed4') in calls[0]
        runner.evaluate_roots_distributed(model, {'tiny': Path(root)}, out, checkpoint='synthetic',
                    size=(64, 96), io_workers=1, refs=refs, bootstrap_samples=100, resume_existing=True)
        assert len(calls) == 1, 'Valid cached JSON must not be inferred again'
    assert not dist.is_initialized()


def test_sharded_evaluation_matches_single_rank_and_multiple_sotas(tiny_joint_root, tmp_path):
    torch.set_num_threads(1)
    model, _ = _model(evaluation=True)
    reference = tmp_path / 'reference'
    checkpoint = tmp_path / 'evaluation.pth'
    runner.save_inference_checkpoint(checkpoint, model, _config())
    del model
    gc.collect()
    runner.main(['zero-eval', '--checkpoint', str(checkpoint), '--out-dir', str(reference),
                 '--eval-roots', f'tiny={tiny_joint_root}', '--height', '64', '--width', '96',
                 '--device', 'cpu', '--cpu-threads', '1', '--io-workers', '1', '--no-resume-existing'])
    alternate = json.loads((reference / 'tiny/summary.json').read_text())
    for index, row in enumerate(alternate['sequences']):
        for metric in ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA'):
            row[metric] -= 1 + 2 * index
    runner.write_json(reference / 'alternate/summary.json', alternate)
    output = tmp_path / 'distributed'
    tracking = output / 'tiny/result/tracking/carla_all_views'
    tracking.mkdir(parents=True)
    (tracking / 'interrupted.rank0.json.tmp').write_text('partial')
    (tracking / 'scene0__Fog_90.json').write_text('{corrupt')
    _launch(_eval_worker, tiny_joint_root, output, str(reference / 'tiny'))
    first, second = reference / 'tiny', output / 'tiny'
    for path in first.glob('result/tracking/*/*.json'):
        assert path.read_bytes() == (second / path.relative_to(first)).read_bytes()
        assert json.loads(path.read_text()), 'Exercise real detections, not only empty output'
    a, b = [json.loads((p / 'summary.json').read_text()) for p in (first, second)]
    assert a['summary'] == b['summary'] and a['sequences'] == b['sequences']
    assert (first / 'report_combined.json').read_bytes() == (second / 'report_combined.json').read_bytes()
    pairs = json.loads((second / 'paired_comparisons.json').read_text())
    assert set(pairs) == {'baseline', 'second'}
    for name, comparison in pairs.items():
        for metrics in comparison['groups'].values():
            for row in metrics.values():
                assert row['mean_difference'] == (0 if name == 'baseline' else 2)
                assert row['ci95'] == ([0, 0] if name == 'baseline' else [1, 3])
                assert row['scenes'] == 2
    assert not list(second.rglob('*.tmp'))
    manifest = json.loads((second / 'result/inference_manifest.json').read_text())
    assert manifest['complete']
    assert all(row['reused'] for seqs in manifest['sequences'].values() for row in seqs.values())


def _failure_worker(rank, port, root, out):
    _env(rank, port)
    with pytest.raises(ValueError, match='cleanup'), runner.distributed_session('cpu', timeout_seconds=30):
        # One rank returns NaN; both must fail before gradient reduction.
        with pytest.raises(FloatingPointError):
            runner.check_finite_loss(torch.tensor(float('nan') if rank else 1.))
        # forward_chunked raises on a bad chunk before it can return a loss.
        with pytest.raises(FloatingPointError):
            with runner.collective_phase(torch.device('cpu'), 'forward'):
                if rank:
                    raise FloatingPointError('bad chunk')
        parameters = [torch.nn.Parameter(torch.ones(3, dtype=dtype))
                      for dtype in (torch.float32, torch.float64)]
        parameters[0].grad = torch.tensor([2., 4., 6.]) if rank == 0 else None
        parameters[1].grad = torch.tensor([4., 8., 12.], dtype=torch.float64) if rank else None
        assert runner.average_gradients(parameters) == 1
        assert torch.equal(parameters[0].grad, torch.tensor([1., 2., 3.]))
        assert torch.equal(parameters[1].grad, torch.tensor([2., 4., 6.], dtype=torch.float64))
        tiny = torch.nn.Linear(2, 1)
        runner.broadcast_model(tiny)
        runner.assert_weight_parity(tiny)
        if rank:
            with torch.no_grad():
                tiny.weight.add_(10)
        with pytest.raises(AssertionError):
            runner.assert_weight_parity(tiny)
        # A rank-zero filesystem validation error must not strand rank one.
        tiny.config = ARMS['full']
        with pytest.raises(ValueError, match='Stale extra'):
            runner.evaluate_roots_distributed(tiny, {'tiny': Path(root)}, out, checkpoint='unused')
        raise ValueError('cleanup')
    assert not dist.is_initialized()


def test_collective_failures_missing_gradients_dtypes_and_cleanup(tiny_joint_root, tmp_path):
    stale = tmp_path / 'tiny/result/tracking/carla_all_views/extra.json'
    stale.parent.mkdir(parents=True)
    stale.write_text('[]')
    _launch(_failure_worker, tiny_joint_root, tmp_path)


@pytest.mark.parametrize('focal', [False, True])
def test_local_id_loss_matches_native_single_process(focal):
    seed_training(12)
    logits = torch.randn(1, 2, 3, 4, 5, requires_grad=True)
    labels = torch.randint(0, 5, (1, 2, 3, 4))
    masks = torch.rand(1, 2, 3, 4) > .7
    native, local = IDCriterion(1., focal), runner.ClipLocalIDCriterion(1., focal)
    expected = native(logits, labels, masks)
    actual = local(logits, labels, masks)
    assert torch.equal(expected, actual)
    assert torch.equal(torch.autograd.grad(expected, logits)[0], torch.autograd.grad(actual, logits)[0])


def test_cli_defaults_reference_validation_and_cpu_fallback(monkeypatch, tmp_path):
    args = runner.build_parser().parse_args(['run', '--out-dir', str(tmp_path)])
    assert (args.steps, args.chunk_size, args.arm, args.seed) == (400, 2, 'full', 42)
    assert args.train_root == 'udmot/data/sev_extrap'
    assert args.eval_roots == runner.DEFAULT_EVAL_ROOTS and args.device == 'cpu'
    zero = runner.build_parser().parse_args(['zero-eval', '--out-dir', str(tmp_path), '--sota-refs',
                                            'sevx_unseen:a=/a', 'sevx_unseen:b=/b', 'scene32:c=/c'])
    assert set(runner.parse_sota_refs(zero.sota_refs)['sevx_unseen']) == {'a', 'b'}
    for values in (['missing-colon=x'], ['tiny:a=x', 'tiny:a=y'], ['../escape:a=x'], ['tiny:a=']):
        with pytest.raises(ValueError):
            runner.parse_sota_refs(values)
    for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'):
        monkeypatch.delenv(key, raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError('CPU path must not touch CUDA')

    monkeypatch.setattr(torch.cuda, 'set_device', forbidden)
    monkeypatch.setattr(torch.cuda, 'is_available', forbidden)
    with runner.distributed_session('cpu') as context:
        assert (context.rank, context.local_rank, context.world_size, str(context.device)) == (0, 0, 1, 'cpu')
        assert not dist.is_initialized()
    monkeypatch.setenv('RANK', '0')
    with pytest.raises(ValueError, match='together'):
        with runner.distributed_session('cpu'):
            pass


def test_prefetch_order_and_rng_isolation(tiny_joint_root):
    dataset = _dataset(tiny_joint_root)
    seed_training(SEED)
    before = torch.random.get_rng_state().clone()
    with runner.prefetch_rank_clips(dataset, SEED, 1, 3, rank=1, world_size=2) as clips:
        rows = list(clips)
    assert [(step, clip) for step, clip, _ in rows] == [(1, 3), (2, 5)]
    for _, clip, sample in rows:
        expected = runner.get_deterministic_clip(dataset, SEED, clip)
        assert torch.equal(sample['lq'], expected['lq'])
        assert sample['pair_step'] == clip
    assert torch.equal(before, torch.random.get_rng_state())

"""Stage 2 synchronous clip training and sequence-sharded evaluation.

Set ``PYTHONPATH=udmot/MOTIP:udmot/MOTIP/models/ops`` from the repository root,
then launch ``torchrun --nproc_per_node=N -m udmot.flowtraj_mot.stage2_ddp
run --device cuda --out-dir ...`` (CPU is the default). No DDP wrapper is
used: forward_chunked invokes custom model methods and several backwards.
One update averages WORLD_SIZE independently sampled clips, including zero
gradients for parameters unused on a rank. Resume requires the same world
size, data protocol and total scheduler budget. All ranks share out_dir.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from models.motip.id_criterion import IDCriterion, sigmoid_focal_loss
from utils.misc import labels_to_one_hot

from .data_paired import PairedGeometry, PairedJointCarlaDataset, get_deterministic_clip, step_seed
from .eval_pilot import run_sequence, sequence_inventory
from .losses import FlowTrajTrainingObjective
from .model import FlowTrajMOT
from .native import build_native, load_native_config
from .stage1_runner import (ARMS, build_stage1_optimizer, learning_rate_factor,
                            load_evaluation_model, load_external_module, named_paths,
                            save_inference_checkpoint, write_json)
from .train_pilot import seed_training

DEFAULT_EVAL_ROOTS = ['sevx_unseen=udmot/data_dev/sevx_unseen',
                      'scene32=udmot/data_dev/ces_v2_scene_val32']


class ClipLocalIDCriterion(IDCriterion):
    """Native ID loss with local normalization and no conditional collectives.

    Native IDCriterion all-reduces its denominator, but empty clips skip ID
    loss entirely. That deadlocks across asymmetric ranks and also changes
    the requested mean-of-single-clip-gradients objective. Keep its exact
    single-process arithmetic, including the native focal reduction.
    """
    def forward(self, id_logits, id_labels, id_masks):
        logits = id_logits[:, :, 1:, :, :].reshape(-1, id_logits.shape[-1])
        labels = id_labels[:, :, 1:, :].reshape(-1)
        valid = ~id_masks[:, :, 1:, :].reshape(-1)
        logits, labels = logits[valid], labels[valid]
        if self.use_focal_loss:
            targets = torch.tensor(labels_to_one_hot(labels, class_num=logits.shape[-1]),
                                   device=id_logits.device)
            loss = sigmoid_focal_loss(inputs=logits, targets=targets).sum()
        else:
            loss = self.ce_loss(logits, labels).sum()
        return loss / max(1, len(logits))


def build_training_objective(criterion, config):
    objective = FlowTrajTrainingObjective(criterion, config)
    objective.id_criterion = ClipLocalIDCriterion(config.id_weight, config.id_use_focal)
    return objective


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device


@contextmanager
def distributed_session(device='cpu', *, timeout_seconds=1800):
    """Own the process group, including teardown on exceptions; never probe CUDA on CPU."""
    if device not in ('cpu', 'cuda'):
        raise ValueError('--device must be cpu or cuda; torchrun selects the CUDA index')
    keys = ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')
    launched = any(key in os.environ for key in keys)
    if launched and not all(key in os.environ for key in keys):
        raise ValueError('torchrun requires RANK, LOCAL_RANK and WORLD_SIZE together')
    rank, local_rank, world = (tuple(int(os.environ[k]) for k in keys) if launched else (0, 0, 1))
    if world < 1 or not 0 <= rank < world or local_rank < 0:
        raise ValueError('Invalid distributed rank/world size')
    expected_backend = os.environ.get('FLOWTRAJ_DDP_BACKEND') or ('nccl' if device == 'cuda' else 'gloo')
    if not launched and dist.is_initialized():
        raise RuntimeError('Unexpected process group without RANK/LOCAL_RANK/WORLD_SIZE')
    created = False
    try:
        if device == 'cuda':
            torch.cuda.set_device(local_rank)
        target = torch.device(f'cuda:{local_rank}' if device == 'cuda' else 'cpu')
        if launched:
            if dist.is_initialized():
                if (dist.get_rank(), dist.get_world_size(), str(dist.get_backend())) != (rank, world, expected_backend):
                    if os.environ.get('FLOWTRAJ_DDP_BACKEND') and (dist.get_rank(), dist.get_world_size()) == (rank, world):
                        dist.destroy_process_group()
                        dist.init_process_group(expected_backend, rank=rank, world_size=world,
                                                timeout=timedelta(seconds=timeout_seconds))
                        created = True
                    else:
                        raise RuntimeError('Pre-initialized process group mismatches rank, world_size, or backend')
            else:
                dist.init_process_group(expected_backend, rank=rank, world_size=world,
                                        timeout=timedelta(seconds=timeout_seconds))
                created = True
        yield DistributedContext(rank, local_rank, world, target)
    finally:
        if dist.is_initialized() and (created or launched):
            dist.destroy_process_group()


def _world():
    return dist.get_world_size() if dist.is_initialized() else 1


def _rank():
    return dist.get_rank() if dist.is_initialized() else 0


def _barrier():
    if _world() > 1:
        dist.barrier()


@contextmanager
def collective_phase(device, label):
    """Propagate local Python failures before peers enter their next collective.

    The body must not itself contain collectives. A hard process crash is
    handled by torchrun/process-group timeout, rather than this guard.
    """
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    if _world() == 1:
        if error is not None:
            raise error
        return
    ok = torch.tensor(int(error is None), device=device, dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        messages = [None] * _world()
        dist.all_gather_object(messages, None if error is None else (type(error).__name__, str(error)))
        kind = next(item[0] for item in messages if item is not None)
        exception = {'FloatingPointError': FloatingPointError, 'ValueError': ValueError,
                     'AssertionError': AssertionError}.get(kind, RuntimeError)
        raise exception(f'{label} failed across ranks: {messages}') from error


@torch.no_grad()
def broadcast_model(model):
    if _world() > 1:
        for tensor in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(tensor.data, src=0)


def check_finite_loss(loss):
    finite = torch.isfinite(loss.detach()).all().to(dtype=torch.int32)
    if _world() > 1:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError('Nonfinite chunked objective on at least one rank')


@torch.no_grad()
def average_gradients(active_parameters):
    """One SUM collective per dtype, with deterministic parameter ordering.

    Materialize missing gradients even in single-process mode so AdamW has
    the same semantics as a distributed mean with zero local contributions.
    Return the local missing count for diagnostics.
    """
    groups, missing = {}, 0
    for parameter in active_parameters:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
            missing += 1
        groups.setdefault(parameter.grad.dtype, []).append(parameter.grad)
    for gradients in groups.values():
        buffer = torch.cat([g.reshape(-1) for g in gradients]).contiguous()
        if _world() > 1:
            dist.all_reduce(buffer, op=dist.ReduceOp.SUM)
            buffer.div_(_world())
        offset = 0
        for gradient in gradients:
            count = gradient.numel()
            gradient.copy_(buffer[offset:offset + count].view_as(gradient))
            offset += count
    return missing


@torch.no_grad()
def assert_weight_parity(model, tolerance=1e-5):
    checksums = torch.stack([p.detach().double().norm() for p in model.parameters()])
    high, low = checksums.clone(), checksums.clone()
    if _world() > 1:
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
    difference = (high - low).abs().max().item()
    if not torch.isfinite(high).all() or not difference < tolerance:
        raise AssertionError(f'Cross-rank parameter norm mismatch: {difference}')
    return difference


@contextmanager
def prefetch_rank_clips(dataset, seed, start, stop, rank=None, world_size=None):
    rank = _rank() if rank is None else rank
    world_size = _world() if world_size is None else world_size
    with ThreadPoolExecutor(max_workers=1) as pool:
        def submit(step):
            return pool.submit(get_deterministic_clip, dataset, seed, step * world_size + rank)
        future = submit(start) if start < stop else None

        def samples():
            nonlocal future
            for step in range(start, stop):
                sample = future.result()
                future = submit(step + 1) if step + 1 < stop else None
                yield step, step * world_size + rank, sample

        iterator = samples()
        try:
            yield iterator
        finally:
            iterator.close()
            if future is not None:
                future.cancel()


def seed_clip(seed, global_clip, device):
    seed_training(step_seed(seed, global_clip, 'forward') % (2**32))
    if device.type == 'cuda':
        with torch.cuda.device(device):
            torch.cuda.manual_seed(step_seed(seed, global_clip, 'cuda'))
    return torch.Generator(device='cpu').manual_seed(step_seed(seed, global_clip, 'ghost'))


def _rng_state(device):
    return dict(torch=torch.random.get_rng_state(), numpy=np.random.get_state(),
                python=random.getstate(),
                cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def _save_resume(path, model, optimizer, step, native_config, settings, report, device):
    local = _rng_state(device)
    states = [None] * _world()
    if _world() > 1:
        dist.all_gather_object(states, local)
    else:
        states[0] = local
    with collective_phase(device, 'checkpoint write'):
        if _rank() == 0:
            payload = dict(format_version='stage2_ddp_v1', model=model.state_dict(),
                           optimizer=optimizer.state_dict(), global_step=step,
                           native_config=native_config, flow_config=model.config.to_dict(),
                           training_settings=settings, rank_rng=states, report=report)
            temporary = path.with_suffix('.pth.tmp')
            torch.save(payload, temporary)
            os.replace(temporary, path)


def _restore_resume(path, model, optimizer, settings, device):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if (saved.get('format_version') != 'stage2_ddp_v1' or
            saved['training_settings'] != settings or saved['flow_config'] != model.config.to_dict()):
        raise ValueError('Exact resume requires identical world size, device type, config, data and scheduler budget')
    if len(saved['rank_rng']) != _world():
        raise ValueError('Resume rank RNG count differs from world size')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    rng = saved['rank_rng'][_rank()]
    torch.random.set_rng_state(rng['torch'])
    np.random.set_state(rng['numpy'])
    random.setstate(rng['python'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(rng['cuda'], device)
    return saved['global_step'], saved['report']


def train_steps_distributed(model, criterion, dataset, *, arm='full', seed=42, steps=400,
                            out_dir, chunk_size=2, base_lr=1e-5, lr_new_scale=10.,
                            warmup_fraction=.1, minimum_lr_ratio=.1, save_every=50,
                            resume=None, native_config=None, data_protocol=None, stop_after=None):
    """Train with manual synchronous reduction. Build/seed the model before calling.

    stop_after is an absolute checkpoint-and-return boundary for preemption;
    steps remains the total scheduler budget, also when resuming.
    """
    device = next(model.parameters()).device
    with collective_phase(device, 'training setup'):
        if steps < 1 or chunk_size < 1 or save_every < 1:
            raise ValueError('Steps, chunk size and save interval must be positive')
        if arm not in ARMS or model.config != ARMS[arm]:
            raise ValueError('Model configuration must exactly match the requested arm')
        if stop_after is not None and not 1 <= stop_after <= steps:
            raise ValueError('stop_after must be within the total budget')
        native_config = load_native_config() if native_config is None else native_config
        optimizer = build_stage1_optimizer(model, base_lr, lr_new_scale)
        parameters = [p for group in optimizer.param_groups for p in group['params']]
        settings = dict(arm=arm, seed=seed, steps=steps, chunk_size=chunk_size, base_lr=base_lr,
                        lr_new_scale=lr_new_scale, warmup_fraction=warmup_fraction,
                        minimum_lr_ratio=minimum_lr_ratio, data_protocol=data_protocol,
                        native_config=native_config, world_size=_world(), device_type=device.type)
        report = dict(phase=2, settings=settings, steps=[], completed_steps=0,
                      optimizer_groups=[{k: g[k] for k in ('name', 'initial_lr', 'parameter_names')}
                                        for g in optimizer.param_groups])
        start = 0
        if resume:
            start, report = _restore_resume(resume, model, optimizer, settings, device)
        stop = steps if stop_after is None else stop_after
        if not 0 <= start <= stop:
            raise ValueError('Resume exceeds the requested stop/budget')
        out = Path(out_dir)
        if _rank() == 0:
            out.mkdir(parents=True, exist_ok=True)
    broadcast_model(model)
    model.train()
    objective = build_training_objective(criterion, model.config)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    with prefetch_rank_clips(dataset, seed, start, stop) as samples:
        for step in range(start, stop):
            tick = time.perf_counter()
            with collective_phase(device, 'clip forward/backward'):
                _, global_clip, sample = next(samples)
                generator = seed_clip(seed, global_clip, device)
                factor = learning_rate_factor(step, steps, warmup_fraction, minimum_lr_ratio)
                for group in optimizer.param_groups:
                    group['lr'] = group['initial_lr'] * factor
                optimizer.zero_grad(set_to_none=True)
                loss, details = objective.forward_chunked(model, sample, chunk_size, generator=generator)
            # forward_chunked can itself raise before returning a nonfinite loss;
            # the guard above makes that path collective as well.
            check_finite_loss(loss)
            missing = average_gradients(parameters)
            with collective_phase(device, 'optimizer step'):
                norm = torch.nn.utils.clip_grad_norm_(parameters, model.config.grad_clip_norm,
                                                     error_if_nonfinite=True)
                optimizer.step()
            scalars = torch.tensor([float(loss.detach()),
                                    torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0],
                                   device=device, dtype=torch.float64)
            if _world() > 1:
                dist.all_reduce(scalars, op=dist.ReduceOp.SUM)
                scalars.div_(_world())
            local_row = dict(rank=_rank(), global_clip=global_clip, missing_gradients=missing,
                             dataset=sample.get('dataset'), sequence=sample.get('sequence'),
                             dataset_index=sample.get('dataset_index'), frame_indices=sample.get('frame_indices'),
                             loss=float(loss.detach()))
            rank_rows = [None] * _world()
            if _world() > 1:
                dist.all_gather_object(rank_rows, local_row)
            else:
                rank_rows[0] = local_row
            save = (step + 1) % save_every == 0 or step + 1 == stop
            if save:
                assert_weight_parity(model)
            with collective_phase(device, 'training report'):
                if _rank() == 0:
                    report['steps'].append(dict(step=step, loss=scalars[0].item(),
                                               peak_cuda_bytes=scalars[1].item(), ranks=rank_rows,
                                               global_grad_norm_before=float(norm),
                                               lrs={g['name']: g['lr'] for g in optimizer.param_groups},
                                               seconds=time.perf_counter() - tick, details=details))
                    report['completed_steps'] = step + 1
                    write_json(out / 'training_report.json', report)
                    print(f'{arm} step={step + 1}/{steps} loss={scalars[0].item():.6f}', flush=True)
            if save:
                _save_resume(out / 'latest_resume.pth', model, optimizer, step + 1,
                             native_config, settings, report, device)
                _barrier()
    assert_weight_parity(model)
    with collective_phase(device, 'final checkpoint'):
        if _rank() == 0 and stop == steps:
            save_inference_checkpoint(out / 'final_model.pth', model, native_config)
    _barrier()
    return report if _rank() == 0 else None


def parse_sota_refs(values):
    """dataset:reference=directory, allowing several references per dataset."""
    result = {}
    for value in values or []:
        key, equal, path = value.partition('=')
        dataset, colon, name = key.partition(':')
        if (not equal or not colon or not path or
                any(not s or Path(s).name != s or s in ('.', '..') for s in (dataset, name))):
            raise ValueError(f'Expected dataset:reference=directory, got {value}')
        if name in result.setdefault(dataset, {}):
            raise ValueError(f'Duplicate reference: {key}')
        result[dataset][name] = Path(path)
    return result


def _json_list(path):
    try:
        def reject_constant(value):
            raise ValueError(f'Nonfinite JSON constant: {value}')
        rows = json.loads(path.read_text(), parse_constant=reject_constant)
        return rows if isinstance(rows, list) else None
    except (ValueError, UnicodeError, FileNotFoundError):
        return None


def _paired_comparisons(out, references, split, complete, bootstrap_samples):
    if not complete:
        raise ValueError('Paired comparisons require complete sequences')
    comparison = load_external_module('compare_track')
    run = comparison.load(out)
    results = {}
    for name, path in references.items():
        payload = json.loads((Path(path) / 'summary.json').read_text())
        if payload.get('complete') is False or payload.get('split', split) != split:
            raise ValueError(f'Reference {name} is partial or uses a different split')
        ref = comparison.load(path)
        if set(ref) != set(run) or len(ref) != len(payload['sequences']):
            raise ValueError(f'Reference {name} must have the identical source/sequence set')
        groups = {}
        for group, pred in {'all': lambda row: True, **comparison.GROUPS}.items():
            if not any(pred(row) for row in ref.values()):
                continue
            groups[group] = {}
            for metric in comparison.METRICS:
                mean, low, high, count = comparison.compare(ref, run, metric, pred,
                                                            n_boot=bootstrap_samples, seed=0)
                groups[group][metric] = dict(mean_difference=mean, ci95=[low, high], scenes=count)
        results[name] = dict(reference_dir=str(path), groups=groups)
    write_json(out / 'paired_comparisons.json', results)
    return results


def evaluate_roots_distributed(model, roots, out_dir, *, checkpoint, split='val', max_frames=None,
                               size=None, max_shorter=800, max_longer=1440, refs=None,
                               bootstrap_samples=10000, io_workers=4, resume_existing=True):
    """Shard whole sorted sequences; only rank zero evaluates/compares results."""
    device = next(model.parameters()).device
    with collective_phase(device, 'evaluation validation'):
        if max_frames is not None and max_frames < 1 or io_workers < 1 or bootstrap_samples < 1:
            raise ValueError('Frame cap, I/O workers and bootstrap samples must be positive')
        if refs and set(refs) - set(roots):
            raise ValueError('SOTA reference dataset keys must occur in eval roots')
        for name in roots:
            if not name or Path(name).name != name or name in ('.', '..'):
                raise ValueError(f'Invalid dataset name: {name}')
    broadcast_model(model)
    model.eval()
    reports = {}
    for name, root in sorted(roots.items()):
        out = Path(out_dir) / name
        result = out / 'result'
        with collective_phase(device, 'evaluation inventory/preparation'):
            inventory = sequence_inventory(root, split)
            items = sorted((source, sequence, frames) for source, sequences in inventory.items()
                           for sequence, frames in sequences.items())
            if _rank() == 0:
                for source, sequences in inventory.items():
                    directory = result / 'tracking' / source
                    directory.mkdir(parents=True, exist_ok=True)
                    for temporary in directory.glob('*.tmp'):
                        if temporary.is_file():
                            temporary.unlink()
                expected = {f'{source}/{sequence}.json' for source, sequence, _ in items}
                extras = {str(p.relative_to(result / 'tracking'))
                          for p in (result / 'tracking').rglob('*.json')} - expected
                if extras:
                    raise ValueError(f'Stale extra sequences: {sorted(extras)}')
        _barrier()
        reused = []
        with collective_phase(device, 'sharded inference'):
            with torch.inference_mode():
                for source, sequence, frames in items[_rank()::_world()]:
                    dest = result / 'tracking' / source / f'{sequence}.json'
                    if resume_existing and dest.is_file() and _json_list(dest) is not None:
                        reused.append((source, sequence))
                        continue
                    selected = frames if max_frames is None else frames[:max_frames]
                    rows = run_sequence(model, [r['path'] for r in selected], frames[0]['hw'],
                                        size, max_shorter, max_longer, io_workers=io_workers)
                    temporary = dest.with_suffix(f'.rank{_rank()}.json.tmp')
                    temporary.write_text(json.dumps(rows, indent=2, allow_nan=False))
                    os.replace(temporary, dest)
        _barrier()
        reused_by_rank = [None] * _world()
        if _world() > 1:
            dist.all_gather_object(reused_by_rank, reused)
        else:
            reused_by_rank[0] = reused
        with collective_phase(device, 'evaluation summary/comparison'):
            if _rank() == 0:
                reused_set = {key for keys in reused_by_rank for key in keys}
                manifest = dict(dataset_root=str(Path(root).resolve()), split=split, max_frames=max_frames,
                                complete=True, resize=dict(size=size, max_shorter=max_shorter, max_longer=max_longer),
                                thresholds=dict(det=.3, newborn=.6, identity=.2),
                                assignment_protocol=model.config.assignment_protocol,
                                miss_tolerance=model.config.miss_tolerance, sequences={})
                for source, sequence, frames in items:
                    dest = result / 'tracking' / source / f'{sequence}.json'
                    rows = _json_list(dest)
                    if rows is None:
                        raise ValueError(f'Missing or invalid tracking JSON: {dest}')
                    processed = len(frames) if max_frames is None else min(max_frames, len(frames))
                    manifest['complete'] &= processed == len(frames)
                    manifest['sequences'].setdefault(source, {})[sequence] = dict(
                        total_frames=len(frames), processed_frames=processed, detections=len(rows),
                        reused=(source, sequence) in reused_set)
                write_json(result / 'inference_manifest.json', manifest)
                evaluator = load_external_module('eval_track')
                evaluator.DATA = Path(root).resolve()
                summary, rows, report = evaluator.summarize(result.resolve(), split)
                write_json(out / 'summary.json', dict(summary=summary, sequences=rows,
                           checkpoint=str(checkpoint), result_root=str(result.resolve()),
                           complete=manifest['complete'], split=split, dataset_root=str(Path(root).resolve())))
                write_json(out / 'report_combined.json', report['combined'])
                reports[name] = dict(summary=summary, summary_file=str(out / 'summary.json'),
                                     complete=manifest['complete'])
                if refs and name in refs:
                    reports[name]['paired_comparisons'] = _paired_comparisons(
                        out, refs[name], split, manifest['complete'], bootstrap_samples)
        _barrier()
    return reports if _rank() == 0 else None


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('run', 'zero-eval'):
        p = commands.add_parser(command)
        p.add_argument('--checkpoint', default='udmot/ckpt_links/lin1.pth')
        p.add_argument('--native-config')
        p.add_argument('--out-dir', required=True)
        p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
        p.add_argument('--cpu-threads', type=int, default=4)
        p.add_argument('--io-workers', type=int, default=4)
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--height', type=int)
        p.add_argument('--width', type=int)
        p.add_argument('--eval-roots', nargs='+', default=DEFAULT_EVAL_ROOTS)
        p.add_argument('--split', default='val')
        p.add_argument('--no-resume-existing', action='store_true')
        p.add_argument('--max-frames', type=int)
        p.add_argument('--max-shorter', type=int, default=800)
        p.add_argument('--max-longer', type=int, default=1440)
        p.add_argument('--sota-refs', nargs='+', help='dataset:reference=directory (repeat dataset for multiple SOTAs)')
        p.add_argument('--bootstrap-samples', type=int, default=10000)
        if command == 'run':
            p.add_argument('--arm', choices=ARMS, default='full')
            p.add_argument('--train-root', default='udmot/data/sev_extrap')
            p.add_argument('--train-split', default='train')
            p.add_argument('--steps', type=int, default=400)
            p.add_argument('--chunk-size', type=int, default=2)
            p.add_argument('--clip-length', type=int, default=12)
            p.add_argument('--frame-interval', type=int, default=2)
            p.add_argument('--short-sizes', type=int, nargs='+', default=[480, 512, 544, 576, 608, 640])
            p.add_argument('--max-size', type=int, default=1088)
            p.add_argument('--random-crop', action='store_true')
            p.add_argument('--no-linear-attenuation', action='store_true')
            p.add_argument('--lr', type=float, default=1e-5)
            p.add_argument('--lr-new-scale', type=float, default=10.)
            p.add_argument('--warmup-fraction', type=float, default=.1)
            p.add_argument('--minimum-lr-ratio', type=float, default=.1)
            p.add_argument('--resume')
            p.add_argument('--save-every', type=int, default=50)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if ((args.height is None) != (args.width is None) or
            args.height is not None and min(args.height, args.width) <= 0):
        parser.error('--height and --width must be positive and supplied together')
    if args.cpu_threads < 1 or not 0 < args.max_shorter < args.max_longer:
        parser.error('Positive CPU threads and 0 < max-shorter < max-longer are required')
    roots, refs = named_paths(args.eval_roots), parse_sota_refs(args.sota_refs)
    if set(refs) - set(roots):
        parser.error('SOTA reference dataset keys must occur in --eval-roots')
    torch.set_num_threads(args.cpu_threads)
    size = (args.height, args.width) if args.height else None
    with distributed_session(args.device) as context:
        with collective_phase(context.device, 'model/data construction'):
            # This must precede native AND FlowTraj construction on every rank.
            seed_training(args.seed)
            if args.command == 'zero-eval':
                model = load_evaluation_model(args.checkpoint, context.device, args.native_config)
            else:
                config = load_native_config(args.native_config)
                if args.resume and args.native_config is None:
                    saved = torch.load(args.resume, map_location='cpu', weights_only=False)
                    config = saved['native_config']
                    del saved
                native, criterion = build_native(config, None if args.resume else args.checkpoint)
                model = FlowTrajMOT(native, ARMS[args.arm]).to(context.device)
                transform = PairedGeometry(size=size, short_sizes=args.short_sizes, max_size=args.max_size,
                                           crop_fraction=(.8, 1.) if args.random_crop else (1., 1.),
                                           use_linear_attenuation=not args.no_linear_attenuation)
                dataset = PairedJointCarlaDataset(args.train_root, args.train_split, args.clip_length,
                                                  args.frame_interval, transform=transform)
                protocol = dict(root=str(Path(args.train_root).resolve()), split=args.train_split,
                                clip_length=args.clip_length, frame_interval=args.frame_interval,
                                size=size, short_sizes=args.short_sizes, max_size=args.max_size,
                                crop=args.random_crop, linear_attenuation=not args.no_linear_attenuation,
                                clips=len(dataset))
        training = None
        if args.command == 'run':
            training = train_steps_distributed(model, criterion, dataset, arm=args.arm, seed=args.seed,
                        steps=args.steps, out_dir=args.out_dir, chunk_size=args.chunk_size,
                        base_lr=args.lr, lr_new_scale=args.lr_new_scale, warmup_fraction=args.warmup_fraction,
                        minimum_lr_ratio=args.minimum_lr_ratio, save_every=args.save_every, resume=args.resume,
                        native_config=config, data_protocol=protocol)
            model.hq_teacher = None
            args.checkpoint = str(Path(args.out_dir) / 'final_model.pth')
        evaluations = evaluate_roots_distributed(model, roots, args.out_dir, checkpoint=args.checkpoint,
                      split=args.split, max_frames=args.max_frames, size=size, max_shorter=args.max_shorter,
                      max_longer=args.max_longer, refs=refs, bootstrap_samples=args.bootstrap_samples,
                      io_workers=args.io_workers, resume_existing=not args.no_resume_existing)
        summary = dict(checkpoint=args.checkpoint, evaluations=evaluations)
        with collective_phase(context.device, 'experiment report'):
            if context.rank == 0:
                if args.command == 'run':
                    summary.update(arm=args.arm, seed=args.seed, training=training)
                write_json(Path(args.out_dir) / 'experiment_summary.json', summary)
        _barrier()
        return summary if context.rank == 0 else None


if __name__ == '__main__':
    main()

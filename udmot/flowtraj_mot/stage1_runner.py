"""Budget-matched Stage 1 training, deterministic paired clips and native evaluation.

No subprocesses or device selection are implicit. The default device is CPU.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import argparse
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import torch

from .config import FlowTrajConfig
from .data_paired import PairedJointCarlaDataset, PairedGeometry, get_deterministic_clip, step_seed
from .eval_pilot import run_dataset
from .losses import FlowTrajTrainingObjective
from .model import FlowTrajMOT
from .native import build_native, load_native_config
from .train_pilot import MODULES, gradient_stats, seed_training, save_training_checkpoint, restore_training_checkpoint

ARMS = {
    'ctrl': FlowTrajConfig(clfr_mode='off', tpsft_mode='off', pcdev_mode='off', use_hq_teacher=False),
    'full': FlowTrajConfig(clfr_mode='flow', tpsft_mode='ssm_gated', pcdev_mode='counterfactual', use_hq_teacher=True),
    'full_v10': FlowTrajConfig(clfr_mode='flow', tpsft_mode='ssm_gated', pcdev_mode='counterfactual',
                               use_hq_teacher=True, use_bg_contrast=True, protect_bbox_embed=True),
    'only_clfr': FlowTrajConfig(clfr_mode='flow', tpsft_mode='off', pcdev_mode='off', use_hq_teacher=True),
    'clfr_tpsft': FlowTrajConfig(clfr_mode='flow', tpsft_mode='ssm_gated', pcdev_mode='off', use_hq_teacher=True),
    'ablate_l2_distill': FlowTrajConfig(clfr_mode='l2_distill', tpsft_mode='ssm_gated', pcdev_mode='counterfactual', use_hq_teacher=True),
    'ablate_const_gate': FlowTrajConfig(clfr_mode='flow', tpsft_mode='const_gate', pcdev_mode='counterfactual', use_hq_teacher=True),
    'ablate_concat_score': FlowTrajConfig(clfr_mode='flow', tpsft_mode='ssm_gated', pcdev_mode='concat_score', use_hq_teacher=True),
}
DEFAULT_EVAL_ROOTS = ['dev64=udmot/data_dev/sevx_unseen_small', 'scene32=udmot/data_dev/ces_v2_scene_val32']


def active_new_parameter(name, config):
    module, _, local = name.partition('.')
    if module == 'degradation_probe':
        if local.startswith('code_head.'):
            return config.clfr_mode != 'off'
        if local.startswith('alpha_head.'):
            return config.use_hq_teacher or config.clfr_mode == 'flow'
        return config.use_hq_teacher or any((config.clfr_mode != 'off', config.tpsft_mode != 'off', config.pcdev_mode != 'off'))
    if module == 'clfr':
        return config.clfr_mode != 'off'
    if module == 'ssm_predictor':
        return config.tpsft_mode == 'ssm_gated' or (config.tpsft_mode == 'const_gate' and local.startswith('update_gate.'))
    if module == 'tp_sft':
        return config.tpsft_mode != 'off' and (config.tpsft_mode == 'ssm_gated' or not local.startswith('gates.'))
    if module == 'pc_dev':
        if local.startswith('bg_contrast_head.'):
            return config.pcdev_mode == 'counterfactual' and config.use_bg_contrast
        return ((config.pcdev_mode == 'counterfactual' and not local.startswith('concat_head.')) or
                (config.pcdev_mode == 'concat_score' and local.startswith('concat_head.')))
    return False


def build_stage1_optimizer(model, base_lr=1e-5, lr_new_scale=10.):
    """Only active parameters; preserve the native backbone's requires_grad policy."""
    if any(not math.isfinite(v) or v <= 0 for v in (base_lr, lr_new_scale)):
        raise ValueError('Learning rates must be finite and positive')
    scales = dict(backbone=.1, linear_proj=.05, native=1., new=lr_new_scale)
    buckets = {name: [] for name in scales}
    names = {name: [] for name in scales}
    low_lr_keys = ('reference_points', 'sampling_offsets', 'bbox_embed') if model.config.protect_bbox_embed else ('reference_points', 'sampling_offsets')
    for name, parameter in model.named_parameters():
        if name.startswith('native.'):
            if not parameter.requires_grad:
                continue
            group = ('backbone' if 'backbone.0' in name else
                     'linear_proj' if any(key in name for key in low_lr_keys) else 'native')
        else:
            active = active_new_parameter(name, model.config)
            parameter.requires_grad_(active)
            if not active:
                continue
            group = 'new'
        buckets[group].append(parameter)
        names[group].append(name)
    groups = [dict(params=parameters, name=name, parameter_names=names[name], lr=base_lr * scales[name],
                   initial_lr=base_lr * scales[name], lr_scale=scales[name])
              for name, parameters in buckets.items() if parameters]
    return torch.optim.AdamW(groups, lr=base_lr, weight_decay=5e-4)


def learning_rate_factor(step, steps, warmup_fraction=.1, minimum=.1):
    """Zero-based update index; warmup reaches 1, final update reaches minimum."""
    if not 0 <= step < steps or not 0 <= warmup_fraction < 1 or not 0 < minimum <= 1:
        raise ValueError('Invalid scheduler budget, step or ratios')
    warmup = min(steps, math.ceil(steps * warmup_fraction))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup + 1) / max(1, steps - warmup)
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2


def write_json(path, payload):
    """Strict JSON, including null for empty native metric groups."""
    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean(payload), indent=2, allow_nan=False))
    temporary.replace(path)


def save_inference_checkpoint(path, model, native_config):
    """Inference needs neither HQ teacher nor optimizer/RNG state."""
    payload = dict(format_version=3, native_config=native_config, flow_config=model.config.to_dict(),
                   model={k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith('hq_teacher.')})
    path = Path(path)
    temporary = path.with_suffix('.pth.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


@contextmanager
def prefetch_step_clips(dataset, seed, start, stop):
    """One current and at most one future clip; close workers on errors/resume."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(get_deterministic_clip, dataset, seed, start) if start < stop else None
        def samples():
            nonlocal future
            for step in range(start, stop):
                sample = future.result()
                future = (pool.submit(get_deterministic_clip, dataset, seed, step + 1)
                          if step + 1 < stop else None)
                yield step, sample
        iterator = samples()
        try:
            yield iterator
        finally:
            iterator.close()
            if future is not None:
                future.cancel()


def train_steps(model, criterion, dataset, *, arm, seed, steps, out_dir, chunk_size=2,
                base_lr=1e-5, lr_new_scale=10., warmup_fraction=.1, minimum_lr_ratio=.1,
                preflight=False, save_every=50, resume=None, native_config=None, data_protocol=None):
    if steps < 1 or chunk_size < 1 or save_every < 1:
        raise ValueError('Steps, chunk size and checkpoint interval must be positive')
    if arm not in ARMS or model.config != ARMS[arm]:
        raise ValueError('Model configuration must exactly match the requested Stage 1 arm')
    native_config = load_native_config() if native_config is None else native_config
    optimizer = build_stage1_optimizer(model, base_lr, lr_new_scale)
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    settings = dict(arm=arm, seed=seed, steps=steps, chunk_size=chunk_size, base_lr=base_lr,
                    lr_new_scale=lr_new_scale, warmup_fraction=warmup_fraction, minimum_lr_ratio=minimum_lr_ratio,
                    data_protocol=data_protocol, native_config=native_config)
    start, previous = 0, []
    if resume:
        saved = restore_training_checkpoint(resume, model, optimizer, settings)
        start, previous = saved['global_step'], saved['report']['steps']
        del saved
    if start > steps:
        raise ValueError('Resume exceeds the requested budget')
    device = next(model.parameters()).device
    model.train()
    objective = FlowTrajTrainingObjective(criterion, model.config)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad and not n.startswith('native.')}
    report = dict(phase=2, arm=arm, seed=seed, device=str(device), settings=settings, steps=previous,
                  optimizer_groups=[dict(name=g['name'], initial_lr=g['initial_lr'], weight_decay=g['weight_decay'],
                                         parameter_count=sum(p.numel() for p in g['params']), parameter_names=g['parameter_names'])
                                    for g in optimizer.param_groups])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    began = time.perf_counter()
    with prefetch_step_clips(dataset, seed, start, steps) as samples:
        for step in range(start, steps):
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            tick = time.perf_counter()
            _, sample = next(samples)
            # Forward stochasticity and ghost sampling have separate reproducible streams.
            seed_training(step_seed(seed, step, 'forward') % (2**32))
            if device.type == 'cuda':
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(step_seed(seed, step, 'cuda'))
            generator = torch.Generator(device='cpu').manual_seed(step_seed(seed, step, 'ghost'))
            factor = learning_rate_factor(step, steps, warmup_fraction, minimum_lr_ratio)
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr'] * factor
            optimizer.zero_grad(set_to_none=True)
            loss, details = objective.forward_chunked(model, sample, chunk_size, generator=generator)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite chunked objective')
            norms, _ = gradient_stats(model)
            global_before = torch.nn.utils.clip_grad_norm_(parameters, model.config.grad_clip_norm, error_if_nonfinite=True)
            clipped_norms, _ = gradient_stats(model)
            global_after = sum(float(p.grad.norm()) ** 2 for p in parameters if p.grad is not None) ** .5
            optimizer.step()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            row = dict(step=step, seconds=time.perf_counter()-tick, loss=float(loss), gradient_norms=norms,
                       clipped_gradient_norms=clipped_norms, global_grad_norm_before=float(global_before),
                       global_grad_norm_after=global_after, lrs={g['name']: g['lr'] for g in optimizer.param_groups},
                       dataset=sample.get('dataset'), sequence=sample['sequence'], frame_indices=sample['frame_indices'],
                       geometry=sample['geometry'], dataset_index=sample['dataset_index'],
                       peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0, **details)
            report['steps'].append(row)
            report['completed_steps'] = step + 1
            print(f'{arm} seed={seed} step={step+1}/{steps} loss={float(loss):.6f} seconds={row["seconds"]:.3f}', flush=True)
            # Persist small reports every step, including partial preflight diagnostics.
            write_json(out / ('preflight_report.json' if preflight else 'training_report.json'), report)
            if not preflight and (step + 1) % save_every == 0:
                save_training_checkpoint(out / 'latest_resume.pth', model, optimizer, step+1, native_config, settings, report)
    report['seconds'] = time.perf_counter()-began
    report['updates'] = {module: math.sqrt(sum(float((p.detach()-before[n]).norm())**2
                                              for n, p in model.named_parameters() if n in before and n.startswith(module+'.')))
                         for module in MODULES}
    report['peak_cuda_bytes'] = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
    if not preflight:
        save_inference_checkpoint(out / 'final_model.pth', model, native_config)
        (out / 'latest_resume.pth').unlink(missing_ok=True)
    write_json(out / ('preflight_report.json' if preflight else 'training_report.json'), report)
    return report


def load_external_module(name):
    """Read-only reuse of repository evaluator implementations; never launch torchrun."""
    spec = importlib.util.spec_from_file_location(f'flowtraj_{name}', Path(__file__).resolve().parents[1] / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def named_paths(values):
    result = {}
    for value in values:
        name, separator, path = value.partition('=')
        if not separator:
            path, name = value, Path(value).name
        if not name or Path(name).name != name or name in ('.', '..') or name in result:
            raise ValueError(f'Invalid or duplicate dataset key: {name}')
        result[name] = Path(path)
    return result


def evaluate_roots(model, roots, out_dir, *, checkpoint, split='val', max_frames=None,
                   size=None, max_shorter=800, max_longer=1440, refs=None, bootstrap_samples=10000, io_workers=4, resume_existing=True):
    evaluator = load_external_module('eval_track')
    comparison = load_external_module('compare_track') if refs else None
    reports = {}
    model.eval()
    for name, root in roots.items():
        out = Path(out_dir) / name
        result, manifest = run_dataset(model, root, split, out, max_frames, size, max_shorter, max_longer,
                                       resume_existing=resume_existing, io_workers=io_workers)
        evaluator.DATA = Path(root).resolve()
        summary, rows, report = evaluator.summarize(result.resolve(), split)
        payload = dict(summary=summary, sequences=rows, checkpoint=str(checkpoint), result_root=str(result.resolve()),
                       complete=manifest['complete'], split=split, dataset_root=str(root.resolve()))
        write_json(out / 'summary.json', payload)
        write_json(out / 'report_combined.json', report['combined'])
        reports[name] = dict(summary=summary, summary_file=str(out / 'summary.json'), complete=manifest['complete'])
        if refs and name in refs:
            if not manifest['complete']:
                raise ValueError('Paired comparisons require complete sequences')
            reference_payload = json.loads((Path(refs[name]) / 'summary.json').read_text())
            if reference_payload.get('complete') is False or reference_payload.get('split', split) != split:
                raise ValueError('Reference inference is partial or uses a different split')
            ref, run = comparison.load(refs[name]), comparison.load(out)
            if set(ref) != set(run):
                raise ValueError('Paired comparison requires identical source/sequence sets')
            pairs = {}
            for group, pred in comparison.GROUPS.items():
                if not any(pred(row) for row in ref.values()):
                    continue
                pairs[group] = {}
                for metric in comparison.METRICS:
                    mean, low, high, count = comparison.compare(ref, run, metric, pred, n_boot=bootstrap_samples, seed=0)
                    pairs[group][metric] = dict(mean_difference=mean, ci95=[low, high], scenes=count)
            reports[name]['paired_comparison'] = pairs
            write_json(out / 'paired_comparison.json', pairs)
    return reports


def load_evaluation_model(checkpoint, device='cpu', native_config=None):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if 'flow_config' in saved:
        native, _ = build_native(saved['native_config'])
        config = FlowTrajConfig(**saved['flow_config']).override(use_hq_teacher=False)
        model = FlowTrajMOT(native, config)
        if config.clfr_mode == config.tpsft_mode == config.pcdev_mode == 'off':
            model.native.load_state_dict({k[len('native.'):]: v for k, v in saved['model'].items()
                                          if k.startswith('native.')}, strict=True)
        else:
            model.load_state_dict({k: v for k, v in saved['model'].items() if not k.startswith('hq_teacher.')}, strict=True)
    else:
        del saved
        native, _ = build_native(load_native_config(native_config), checkpoint)
        model = FlowTrajMOT(native, ARMS['ctrl'].override(use_hq_teacher=False))
    return model.to(device).eval()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('zero-eval', 'preflight', 'run'):
        p = commands.add_parser(command)
        p.add_argument('--checkpoint', default='udmot/ckpt_links/lin1.pth')
        p.add_argument('--native-config')
        p.add_argument('--out-dir', required=True)
        p.add_argument('--device', default='cpu')
        p.add_argument('--cpu-threads', type=int, default=4)
        p.add_argument('--io-workers', type=int, default=4)
        p.add_argument('--height', type=int)
        p.add_argument('--width', type=int)
        if command != 'zero-eval':
            p.add_argument('--arm', choices=ARMS, default='full')
            p.add_argument('--seed', type=int, default=7)
            p.add_argument('--steps', type=int, default=5 if command == 'preflight' else 300)
            p.add_argument('--train-root', default='udmot/data/ces_v4_balanced112')
            p.add_argument('--train-split', default='train')
            p.add_argument('--clip-length', type=int, default=12)
            p.add_argument('--chunk-size', type=int, default=2)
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
        if command != 'preflight':
            p.add_argument('--eval-roots', nargs='+', default=DEFAULT_EVAL_ROOTS)
            p.add_argument('--split', default='val')
            p.add_argument('--no-resume-existing', action='store_true')
            p.add_argument('--max-frames', type=int, help='Explicit smoke-test cap; omitted means full sequences')
            p.add_argument('--max-shorter', type=int, default=800)
            p.add_argument('--max-longer', type=int, default=1440)
            p.add_argument('--ref-eval-dirs', nargs='+', help='Dataset keys mapped to reference summary directories: dev64=... scene32=...')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.height is None) != (args.width is None) or (args.height is not None and min(args.height, args.width) <= 0):
        parser.error('--height and --width must be positive and supplied together')
    torch.set_num_threads(args.cpu_threads)
    size = (args.height, args.width) if args.height else None
    if args.command == 'zero-eval':
        model = load_evaluation_model(args.checkpoint, args.device, args.native_config)
    else:
        seed_training(args.seed)
        config = load_native_config(args.native_config)
        if args.resume and args.native_config is None:
            saved = torch.load(args.resume, map_location='cpu', weights_only=False)
            config = saved['native_config']
            del saved
        native, criterion = build_native(config, None if args.resume else args.checkpoint)
        model = FlowTrajMOT(native, ARMS[args.arm]).to(args.device)
        transform = PairedGeometry(size=size, short_sizes=args.short_sizes, max_size=args.max_size,
                                   crop_fraction=(.8, 1.) if args.random_crop else (1., 1.),
                                   use_linear_attenuation=not args.no_linear_attenuation)
        dataset = PairedJointCarlaDataset(args.train_root, args.train_split, args.clip_length,
                                          args.frame_interval, transform=transform)
        protocol = dict(root=str(Path(args.train_root).resolve()), split=args.train_split, clip_length=args.clip_length,
                        frame_interval=args.frame_interval, size=size, short_sizes=args.short_sizes, max_size=args.max_size,
                        crop=args.random_crop, linear_attenuation=not args.no_linear_attenuation, clips=len(dataset))
        training = train_steps(model, criterion, dataset, arm=args.arm, seed=args.seed, steps=args.steps,
                                out_dir=args.out_dir, chunk_size=args.chunk_size, base_lr=args.lr,
                                lr_new_scale=args.lr_new_scale, warmup_fraction=args.warmup_fraction,
                                minimum_lr_ratio=args.minimum_lr_ratio, preflight=args.command == 'preflight',
                                save_every=args.save_every, resume=args.resume, native_config=config, data_protocol=protocol)
        if args.command == 'preflight':
            return training
        # Release the teacher before evaluation; it is never used by inference.
        model.hq_teacher = None
        args.checkpoint = str(Path(args.out_dir) / 'final_model.pth')
    roots = named_paths(args.eval_roots)
    refs = named_paths(args.ref_eval_dirs) if args.ref_eval_dirs else None
    if refs and set(refs) - set(roots):
        parser.error('Reference dataset keys must occur in --eval-roots')
    evaluations = evaluate_roots(model, roots, args.out_dir, checkpoint=args.checkpoint, split=args.split,
                                 max_frames=args.max_frames, size=size, max_shorter=args.max_shorter,
                                 max_longer=args.max_longer, refs=refs, io_workers=args.io_workers,
                                 resume_existing=not args.no_resume_existing)
    summary = dict(checkpoint=args.checkpoint, evaluations=evaluations)
    if args.command == 'run':
        summary.update(arm=args.arm, seed=args.seed, training=training)
    write_json(Path(args.out_dir) / 'experiment_summary.json', summary)
    return summary


if __name__ == '__main__':
    main()

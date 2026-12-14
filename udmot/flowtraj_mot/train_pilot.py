"""CPU pilot by default; explicit step budgets and resumable Stage 1 fine-tuning."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from .config import FlowTrajConfig
from .native import build_native, load_native_config
from .model import FlowTrajMOT
from .data_paired import PairedCarlaDataset, PairedGeometry
from .losses import FlowTrajTrainingObjective

MODULES = ('degradation_probe', 'clfr', 'ssm_predictor', 'tp_sft', 'pc_dev')


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    # Seed the CPU generator directly: no enumeration/initialization of CUDA.
    torch.random.default_generator.manual_seed(seed)


def build_optimizer(model, lr=1e-5, lr_new_scale=10., native_config=None):
    """ft_ctrl learning rates, retaining native backbone/projection/dictionary scales."""
    if any(not math.isfinite(v) or v <= 0 for v in (lr, lr_new_scale)):
        raise ValueError('Learning rate and new-module scale must be finite and positive')
    cfg = load_native_config() if native_config is None else native_config
    scales = {'backbone': cfg.get('LR_BACKBONE_SCALE', .1),
              'linear_proj': cfg.get('LR_LINEAR_PROJ_SCALE', .05),
              'dictionary': cfg.get('LR_DICTIONARY_SCALE', 1.), 'native': 1., 'new': lr_new_scale}
    buckets = {name: [] for name in scales}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        prefix, _, native_name = name.partition('.')
        if prefix in MODULES:
            group = 'new'
        elif prefix == 'native':
            group = 'native'
            for candidate, key, default in [('backbone', 'LR_BACKBONE_NAMES', ['backbone.0']),
                                             ('linear_proj', 'LR_LINEAR_PROJ_NAMES', ['reference_points', 'sampling_offsets']),
                                             ('dictionary', 'LR_DICTIONARY_NAMES', ['word_to_embed', 'embed_to_word'])]:
                if any(token in native_name for token in cfg.get(key, default)):
                    group = candidate
                    break
        else:
            raise ValueError(f'Unclassified trainable parameter: {name}')
        buckets[group].append(p)
    groups = [dict(params=params, name=name, lr=lr * scales[name], lr_scale=scales[name])
              for name, params in buckets.items() if params]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=cfg.get('WEIGHT_DECAY', .0005))


def gradient_stats(model):
    norms, entries = {}, {}
    for name in MODULES:
        values = {k: float(p.grad.norm()) for k, p in getattr(model, name).named_parameters() if p.grad is not None}
        entries[name] = values
        norms[name] = sum(v * v for v in values.values()) ** .5
    return norms, entries


def save_training_checkpoint(path, model, optimizer, step, native_config, settings, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = dict(torch=torch.random.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
    cuda_devices = {p.device for p in model.parameters() if p.is_cuda}
    rng['cuda'] = {str(d): torch.cuda.get_rng_state(d) for d in cuda_devices}
    payload = dict(format_version=2, model=model.state_dict(), optimizer=optimizer.state_dict(),
                   global_step=step, native_config=native_config, flow_config=model.config.to_dict(),
                   training_settings=settings, rng=rng, report=report)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def restore_training_checkpoint(path, model, optimizer, settings):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('format_version') != 2:
        raise ValueError('Resume requires a Phase 1.5 checkpoint with optimizer/RNG state')
    if payload['flow_config'] != model.config.to_dict() or payload['training_settings'] != settings:
        raise ValueError('Resume config, data protocol, seed or optimizer settings differ from checkpoint')
    model.load_state_dict(payload['model'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    rng = payload['rng']
    torch.random.set_rng_state(rng['torch'])
    np.random.set_state(rng['numpy'])
    random.setstate(rng['python'])
    devices = {str(p.device) for p in model.parameters() if p.is_cuda}
    if set(rng.get('cuda', {})) != devices:
        raise ValueError('Exact resume requires the same CPU/CUDA device set')
    for device, state in rng.get('cuda', {}).items():
        torch.cuda.set_rng_state(state, device)
    return payload


def run_pilot(model, criterion, clip, steps=2, lr=1e-5, lr_new_scale=10., *, max_steps=None,
              native_config=None, resume=None, checkpoint_path=None, save_every=0, seed=7,
              data_protocol=None):
    """`clip` is one clip or a deterministic step-indexed clip provider.

    max_steps is the absolute budget (including already completed resumed updates).
    Without max_steps, retain the original 1..10-step foreground pilot limit.
    """
    budget = steps if max_steps is None else max_steps
    if budget < 1 or (max_steps is None and steps > 10) or save_every < 0:
        raise ValueError('Use 1..10 pilot steps, or an explicit positive max_steps budget')
    cfg = load_native_config() if native_config is None else native_config
    optimizer = build_optimizer(model, lr, lr_new_scale, cfg)
    settings = dict(lr=lr, lr_new_scale=lr_new_scale, seed=seed, data_protocol=data_protocol,
                    groups=[{k: g[k] for k in ('name', 'lr', 'weight_decay')} for g in optimizer.param_groups])
    start, previous_steps = 0, []
    if resume:
        payload = restore_training_checkpoint(resume, model, optimizer, settings)
        start, previous_steps = payload['global_step'], payload['report']['steps']
    else:
        seed_training(seed)
    if start >= budget:
        raise ValueError(f'Checkpoint already completed {start} steps; budget must be larger')
    model.train()
    objective = FlowTrajTrainingObjective(criterion, model.config)
    before = {name: {k: v.detach().clone() for k, v in getattr(model, name).named_parameters()} for name in MODULES}
    teacher_before = {k: v.clone() for k, v in model.hq_teacher.state_dict().items()} if model.hq_teacher else {}
    report = dict(phase='1.5', grad_clip_norm=model.config.grad_clip_norm,
                  cfm_weight=model.config.cfm_weight, deg_calib_weight=model.config.deg_calib_weight,
                  steps=list(previous_steps), updates={}, teacher_max_change=0., start_step=start,
                  budget=budget, optimizer_groups=settings['groups'], updates_scope='this_invocation')
    begin = time.perf_counter()
    parameters = [p for p in model.parameters() if p.requires_grad]
    for step in range(start, budget):
        optimizer.zero_grad(set_to_none=True)
        sample = clip(step) if callable(clip) else clip
        loss, details = objective(model, sample)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        grads, per_parameter = gradient_stats(model)
        global_before = torch.nn.utils.clip_grad_norm_(parameters, model.config.grad_clip_norm, error_if_nonfinite=True)
        clipped, _ = gradient_stats(model)
        global_after = sum(float(p.grad.norm()) ** 2 for p in parameters if p.grad is not None) ** .5
        optimizer.step()
        report['steps'].append(dict(step=step, loss=float(loss.detach()), gradient_norms=grads,
                                    clipped_gradient_norms=clipped, global_grad_norm_before=float(global_before),
                                    global_grad_norm_after=global_after, parameter_gradient_norms=per_parameter,
                                    sequence=sample.get('sequence'), start=sample.get('start'), **details))
        report['completed_steps'] = step + 1
        if checkpoint_path and save_every and (step + 1) % save_every == 0:
            save_training_checkpoint(checkpoint_path, model, optimizer, step + 1, cfg, settings, report)
    for name in MODULES:
        changes = {k: float((p.detach() - before[name][k]).norm()) for k, p in getattr(model, name).named_parameters()}
        report['updates'][name] = dict(l2=sum(x * x for x in changes.values()) ** .5, parameters=changes)
    if model.hq_teacher:
        report['teacher_max_change'] = max(float((v - teacher_before[k]).abs().max())
                                          for k, v in model.hq_teacher.state_dict().items())
    report['seconds'] = time.perf_counter() - begin
    if checkpoint_path:
        save_training_checkpoint(checkpoint_path, model, optimizer, budget, cfg, settings, report)
    return report


class StepClipProvider:
    """Stable shuffled sample order independent of model/augmentation random draws."""
    def __init__(self, dataset, seed):
        if not len(dataset):
            raise ValueError('Dataset has no clips')
        self.dataset, self.seed = dataset, seed
        self.epoch, self.order = None, None

    def __call__(self, step):
        epoch, offset = divmod(step, len(self.dataset))
        if epoch != self.epoch:
            self.order = list(range(len(self.dataset)))
            random.Random(self.seed + epoch).shuffle(self.order)
            self.epoch = epoch
        return self.dataset[self.order[offset]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-config')
    parser.add_argument('--flow-config')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--checkpoint', help='Clean native initialization weights')
    source.add_argument('--resume', help='Exact model/optimizer/RNG resume')
    parser.add_argument('--data-root', default='benchmark/data/v1')
    parser.add_argument('--dataset', choices=['CARLAAllViews', 'CARLAFixed4'], default='CARLAAllViews')
    parser.add_argument('--split', default='train')
    parser.add_argument('--sequence')
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--max-steps', type=int, help='Absolute update budget, including resumed steps')
    parser.add_argument('--save-every', type=int, default=0)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--lr-new-scale', type=float, default=10.)
    parser.add_argument('--frames', type=int, default=4)
    parser.add_argument('--height', type=int, default=96)
    parser.add_argument('--width', type=int, default=160)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', default='udmot/flowtraj_mot/artifacts/pilot')
    args = parser.parse_args(argv)
    if not 2 <= args.frames <= 16:
        parser.error('Pilot clips must contain 2 to 16 frames')
    torch.set_num_threads(2)
    seed_training(args.seed)
    cfg = load_native_config(args.native_config)
    config = FlowTrajConfig.from_yaml(args.flow_config) if args.flow_config else FlowTrajConfig()
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        if args.native_config is None:
            cfg = saved['native_config']
        if args.flow_config is None:
            config = FlowTrajConfig(**saved['flow_config'])
        del saved
    native, criterion = build_native(cfg, args.checkpoint)
    model = FlowTrajMOT(native, config).to(args.device)
    data = PairedCarlaDataset(args.data_root, args.dataset, args.split, args.frames,
                             PairedGeometry((args.height, args.width)), args.sequence)
    protocol = dict(root=str(Path(args.data_root).resolve()), dataset=args.dataset, split=args.split,
                    sequence=args.sequence, frames=args.frames, size=[args.height, args.width], clips=len(data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = run_pilot(model, criterion, StepClipProvider(data, args.seed), args.steps, args.lr, args.lr_new_scale,
                       max_steps=args.max_steps, native_config=cfg, resume=args.resume,
                       checkpoint_path=out / 'checkpoint.pth', save_every=args.save_every,
                       seed=args.seed, data_protocol=protocol)
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in report.items() if k not in ('steps', 'updates')}, indent=2))


if __name__ == '__main__':
    main()

"""Six acceptance areas, including real checkpoint/data, with recorded measurements."""
import copy
import inspect
import itertools
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from udmot.flowtraj_mot import FlowTrajConfig, FlowTrajMOT, FlowTrajRuntimeTracker
from udmot.flowtraj_mot.native import build_native, load_native_config
from udmot.flowtraj_mot.degradation_probe import PhysicalDegradationProbe
from udmot.flowtraj_mot.clfr import ConditionalLatentFlowRectifier, target_region_mask
from udmot.flowtraj_mot.ssm_predictor import SelectiveKinematicSSM
from udmot.flowtraj_mot.tp_sft import TrajectoryFeatureTransporter
from udmot.flowtraj_mot.pc_dev import PredictiveCounterfactualVerifier, sample_box_features, sample_map
from udmot.flowtraj_mot.data_paired import PairedCarlaDataset, PairedGeometry, DATASETS
from udmot.flowtraj_mot.losses import make_ghost_tracks, FlowTrajTrainingObjective, ghost_objective
from udmot.flowtraj_mot.train_pilot import run_pilot, MODULES
from udmot.flowtraj_mot.sequence import build_id_sequence
from utils.nested_tensor import nested_tensor_from_tensor_list

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = Path(__file__).resolve().parents[1] / 'artifacts'
REPORT = {}


@pytest.fixture(scope='session', autouse=True)
def record_report(request, tmp_path_factory):
    global ARTIFACTS
    # Acceptance runs must never overwrite saved checkpoints or prior reports.
    ARTIFACTS = tmp_path_factory.mktemp('flowtraj_artifacts')
    begin = time.perf_counter()
    torch.manual_seed(7)
    random.seed(7)
    yield
    REPORT['total_seconds'] = time.perf_counter() - begin
    REPORT['device'] = 'cpu'
    REPORT['torch_version'] = torch.__version__
    ARTIFACTS.mkdir(exist_ok=True)
    io_only = any(name in request.config.option.keyword for name in ('test_21_io', 'test_22_io'))
    structural = any(name in request.config.option.keyword for name in ('test_24_', 'test_25_'))
    cf_only = 'test_23_counterfactual' in request.config.option.keyword
    v3 = 'test_26_v3' in request.config.option.keyword
    v4 = 'test_27_v4' in request.config.option.keyword or 'test_28_v4' in request.config.option.keyword
    anti = 'test_29_' in request.config.option.keyword
    filename = ('acceptance_anti_deception_metrics.json' if anti else
                'acceptance_v4_metrics.json' if v4 else
                'acceptance_v3_metrics.json' if v3 else
                'acceptance_structural_metrics.json' if structural else
                'acceptance_counterfactual_metrics.json' if cf_only else
                'acceptance_io_metrics.json' if io_only else 'acceptance_metrics.json')
    (ARTIFACTS / filename).write_text(json.dumps(REPORT, indent=2, allow_nan=False))


@pytest.fixture(scope='session')
def real_clips():
    clips = {}
    for name in DATASETS:
        data = PairedCarlaDataset(ROOT / 'benchmark/data/v1', name, 'train', 4,
                                 PairedGeometry((64, 96), 0, (1., 1.)))
        clip = data[0]
        assert len(clip['targets']) == 4 and all(len(t['boxes']) for t in clip['targets'])
        assert all(clip['anchor_is_hq'])
        clips[name] = clip
        del data
    REPORT['real_data'] = {k: {f: v[f] for f in ('sequence', 'lq_paths', 'hq_paths')} for k, v in clips.items()}
    return clips


@pytest.fixture(scope='session')
def full_native():
    cfg = load_native_config()
    cfg['NUM_CLASSES'] = 4
    model, criterion = build_native(cfg, ROOT / 'udmot/ckpt_links/lin1.pth')
    model.eval()
    assert len(model.detr.transformer.encoder.layers) == 6
    assert len(model.detr.transformer.decoder.layers) == 6
    assert len(model.id_decoder.cross_attn_layers) == 6
    assert model.detr.num_queries == 300
    assert all(x.device.type == 'cpu' for x in model.parameters())
    return model, criterion


def synthetic_encoder(batch=2):
    shapes = [(8, 12), (4, 6), (2, 3), (1, 2)]
    srcs = [torch.randn(batch, 256, h, w, requires_grad=True) for h, w in shapes]
    masks = [torch.zeros(batch, h, w, dtype=torch.bool) for h, w in shapes]
    for mask in masks[:-1]:
        mask[1, -1] = True
    shapes_t = torch.tensor(shapes)
    ratios = torch.stack([torch.stack([(~m[:, 0]).sum(1) / m.shape[2],
                                      (~m[:, :, 0]).sum(1) / m.shape[1]], -1) for m in masks], 1)
    enc = dict(memory=torch.cat([x.flatten(2).transpose(1, 2) for x in srcs], 1),
               spatial_shapes=shapes_t, level_start_index=torch.cat([torch.zeros(1, dtype=torch.long), shapes_t.prod(1).cumsum(0)[:-1]]),
               valid_ratios=ratios, mask_flatten=torch.cat([m.flatten(1) for m in masks], 1))
    return srcs, masks, enc


def active_tracks(ssm, batch=1):
    states = [ssm.new_state(torch.tensor([.4, .4, .2, .2]), torch.randn(256), .9, .1),
              ssm.new_state(torch.tensor([.7, .6, .12, .2]), torch.randn(256), .8, .2)]
    states[0] = replace(states[0], vel=torch.tensor([.01, 0., 0., 0.]))
    pred = ssm.predict_step(states)
    return {k: v.expand(batch, *v.shape[1:]) for k, v in pred.items()}, states


MODES = list(itertools.product(('flow', 'l2_distill', 'off'), ('ssm_gated', 'const_gate', 'off'),
                               ('counterfactual', 'concat_score', 'off')))


@pytest.mark.parametrize('flow,transport,verifier', MODES)
def test_01_all_modes_shapes_forward_backward(flow, transport, verifier):
    torch.manual_seed(11)
    cfg = FlowTrajConfig(clfr_mode=flow, tpsft_mode=transport, pcdev_mode=verifier)
    probe, clfr = PhysicalDegradationProbe(), ConditionalLatentFlowRectifier(cfg)
    ssm, tp, pc = SelectiveKinematicSSM(), TrajectoryFeatureTransporter(cfg), PredictiveCounterfactualVerifier(cfg, 4)
    assert sum(p.numel() for p in probe.parameters()) < 200000
    srcs, masks, enc = synthetic_encoder()
    image = torch.randn(2, 3, 32, 48, requires_grad=True)
    padding = torch.zeros(2, 32, 48, dtype=torch.bool)
    padding[1, -4:] = True
    alpha, code, maps = probe(image, padding, enc['spatial_shapes'])
    assert alpha.shape == (2, 1) and code.shape == (2, 64)
    assert ((alpha > 0) & (alpha < 1)).all()
    assert all((m >= 0).all() and (m < 1).all() for m in maps)
    assert maps[0][1, :, -1].count_nonzero() == 0
    rect = clfr(srcs, alpha, code, maps)
    assert all(torch.equal(a, b) for a, b in zip(rect, srcs))
    enc = {**enc, 'memory': torch.cat([x.flatten(2).transpose(1, 2) for x in rect], 1)}
    pred, states = active_tracks(ssm, 2)
    cv = ssm.predict_step(states, mode='const_gate')
    assert torch.allclose(cv['mu'][0, 0], states[0].box + states[0].vel)
    assert torch.equal(tp(enc, maps, None)['memory'], enc['memory'])
    trans = tp(enc, maps, pred)
    assert torch.equal(trans['memory'], enc['memory'])
    boxes = torch.tensor([[[.41, .4, .2, .2], [.1, .1, .04, .04]]]).expand(2, -1, -1)
    raw = torch.randn(2, 2, 4, requires_grad=True)
    result = pc(enc, trans, boxes, raw, maps, pred, enc)
    assert result['z_obs'].shape == (2, 2, 256)
    assert torch.equal(result['logits'], raw)
    ids = torch.randn(2, 2, 51)
    fused = pc.fuse_id_logits(ids, result['local_deg'], result['d2'], torch.tensor([1, 7]))
    assert torch.equal(fused, ids)
    targets = [dict(boxes=boxes[i, :1], labels=torch.tensor([1])) for i in range(2)]
    cfm = clfr.compute_cfm_loss(srcs, [x.detach() + .1 for x in srcs], alpha, code, maps, targets, masks, rect)
    loss = result['logits'].square().mean() + trans['memory'].square().mean() + sum(cfm.values())
    loss = loss + pred['mu'].square().mean() + pred['sigma'].mean() + fused.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    for module in (probe, clfr, ssm, tp, pc):
        assert all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None)
    # Turn on trained residuals, ensuring the finite check isn't only zero-init.
    with torch.no_grad():
        for block in clfr.blocks:
            block.out.weight.normal_(0, .005)
        for block in tp.residuals:
            block[-1].weight.normal_(0, .005)
        for head in (pc.cf_head, pc.concat_head, pc.newborn_head):
            head[-1].weight.normal_(0, .005)
    alpha, code, maps = probe(image, padding, enc['spatial_shapes'])
    srcs2 = [x.detach().requires_grad_() for x in srcs]
    rect = clfr(srcs2, alpha, code, maps)
    enc2 = {**enc, 'memory': torch.cat([x.flatten(2).transpose(1, 2) for x in rect], 1)}
    pred = {k: v.detach() for k, v in pred.items()}
    trans2 = tp(enc2, maps, pred)
    result2 = pc(enc2, trans2, boxes, raw.detach(), maps, pred, {k: v.detach() for k, v in enc.items()})
    value = result2['logits'].square().mean() + trans2['memory'].square().mean()
    value.backward()
    assert torch.isfinite(value)
    for module in (probe, clfr, ssm, tp, pc):
        assert all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None)
    assert all(torch.isfinite(x.grad).all() for x in srcs2)
    assert torch.equal(trans2['memory'][enc2['mask_flatten']], enc2['memory'][enc2['mask_flatten']])


def test_01_physics_padding_sampling_motion_and_configuration(tmp_path):
    probe = PhysicalDegradationProbe()
    assert sum(p.numel() for p in probe.parameters()) < 200000
    ssm = SelectiveKinematicSSM()
    _, states = active_tracks(ssm)
    sigmas = [ssm.predict_step([replace(states[0], miss_count=i)])['sigma'] for i in range(12)]
    assert all((b >= a).all() for a, b in zip(sigmas, sigmas[1:]))
    new_feat = torch.randn(256)
    clean = ssm.update_step(states[0], states[0].box, new_feat, .9, .0)
    dark = ssm.update_step(states[0], states[0].box, new_feat, .9, .99)
    assert (dark.proto_feat - states[0].proto_feat).norm() < (clean.proto_feat - states[0].proto_feat).norm()
    feature = (torch.arange(10).float() + .5).view(1, 1, 1, 10).expand(1, 1, 6, 10)
    got = sample_map(feature, torch.tensor([[[.5, .5, .1, .1]]]), torch.tensor([[.6, 1.]]))
    assert torch.allclose(got, torch.tensor([[[3.]]]), atol=1e-5)
    cfg = FlowTrajConfig()
    clfr = ConditionalLatentFlowRectifier(cfg)
    assert clfr.horizon(torch.tensor([[0.], [1.]])).flatten().tolist() == pytest.approx([1., 1.275])
    file = tmp_path / 'config.yaml'
    file.write_text('clfr_mode: "off"\nclfr_steps: 3\n')
    assert FlowTrajConfig.from_yaml(file, pcdev_mode='off').clfr_steps == 3
    with pytest.raises(ValueError):
        FlowTrajConfig(tpsft_mode='unknown')


def test_02_step_zero_real_checkpoint_and_active_history(full_native, real_clips):
    native, _ = full_native
    model = FlowTrajMOT(native, FlowTrajConfig(use_hq_teacher=False)).eval()
    frames = real_clips['CARLAAllViews']['lq']
    pred, _ = active_tracks(model.ssm_predictor)
    errors = []
    with torch.no_grad():
        for t, prior in enumerate((None, pred)):
            # Variable image sizes exercise valid ratios and padding, too.
            image = nested_tensor_from_tensor_list([frames[t], frames[t, :, :-8, :-8]])
            if prior is not None:
                prior = {k: v.expand(2, *v.shape[1:]) for k, v in prior.items()}
            baseline = native(part='detr', frames=image)
            wrapped = model(image, pred_tracks=prior)
            assert wrapped['pred_logits'].shape == (2, 300, 4)
            assert torch.equal(wrapped['context']['enc_trans']['memory'], wrapped['context']['enc_rect']['memory'])
            row = {key: float((baseline[key] - wrapped[key]).abs().max()) for key in ('pred_logits', 'pred_boxes', 'outputs')}
            features, boxes = baseline['outputs'][0, :2], baseline['pred_boxes'][0, :2]
            history = [] if t == 0 else [dict(features=features, boxes=boxes, labels=torch.tensor([1, 7]))]
            seq = build_id_sequence(history, features, boxes, 50, 29)
            native_seq = native(part='trajectory_modeling', seq_info=dict(seq))
            base_id, _, _ = native(part='id_decoder', seq_info=native_seq)
            final_id, _, _ = model.decode_ids(seq, torch.ones(1, 1, 1, 2), pred, torch.tensor([1, 7]))
            row['id_logits'] = float((base_id - final_id).abs().max())
            assert max(row.values()) < 1e-5
            errors.append(row)
    REPORT['step_zero'] = dict(checkpoint='udmot/ckpt_links/lin1.pth', frames=errors, max_error=max(max(r.values()) for r in errors))
    # Direct native checkpoint load through wrapper, including teacher synchronization.
    other = FlowTrajMOT(copy.deepcopy(native))
    result = other.load_native_checkpoint(ROOT / 'udmot/ckpt_links/lin1.pth')
    assert not result.missing_keys and not result.unexpected_keys
    assert all(torch.equal(v, other.hq_teacher.state_dict()[k]) for k, v in other.detr.state_dict().items())
    with pytest.raises(ValueError):
        bad = copy.deepcopy(native)
        bad.detr.pofg = torch.nn.Identity()
        FlowTrajMOT(bad)


def test_03_runtime_no_gt_hq_leakage(full_native, real_clips):
    native, _ = full_native
    torch.manual_seed(12)
    model = FlowTrajMOT(native).eval()
    # Nonzero transport/verifier heads make the leakage test meaningful after training.
    with torch.no_grad():
        for block in model.tp_sft.residuals:
            block[-1].weight.normal_(0, .002)
        model.pc_dev.cf_head[-1].weight.normal_(0, .002)
    tracker = FlowTrajRuntimeTracker(model, (1080, 1920))
    assert list(inspect.signature(tracker.update).parameters) == ['image']
    assert not {'gt', 'hq', 'targets', 'severity'} & set(inspect.signature(model.forward).parameters)
    teacher_calls = []
    hook = model.hq_teacher.register_forward_pre_hook(lambda *args: teacher_calls.append(True))
    original = real_clips['CARLAAllViews']
    images = original['lq'][:3]
    def run():
        tracker.reset()
        # Causal seed is a detector observation, never a GT state.
        with torch.no_grad():
            first = model(images[:1])
            box, feat = first['pred_boxes'][0, 0], first['outputs'][0, 0]
            # Model confirmed detector history so the leakage check exercises transport under v8.
            tracker.states[0] = replace(model.ssm_predictor.new_state(box, feat), hit_count=2)
            tracker.track_ids[0] = 0
            tracker.next_id = 1
            tracker._update_trajectory_infos(box[None], feat[None], torch.tensor([0]))
        for image in images:
            tracker.update(image)
        return copy.deepcopy(tracker.tracker_json), {k: v.detached() for k, v in tracker.states.items()}, tracker.prev_enc_rect['memory'].clone()
    before = run()
    # Mutate every training-side target/HQ tensor and the frozen teacher weights.
    poisoned = copy.deepcopy(original)
    poisoned['hq'].fill_(float('nan'))
    for target in poisoned['targets']:
        target['boxes'].fill_(float('nan'))
        target['ids'].fill_(-1000)
    with torch.no_grad():
        for p in model.hq_teacher.parameters():
            p.fill_(float('nan'))
    after = run()
    assert before[0] == after[0] and torch.equal(before[2], after[2])
    assert before[1].keys() == after[1].keys()
    for label in before[1]:
        for field in ('box', 'vel', 'hidden', 'proto_feat', 'proto_snr'):
            assert torch.equal(getattr(before[1][label], field), getattr(after[1][label], field))
    assert not teacher_calls
    hook.remove()
    with pytest.raises(TypeError):
        tracker.update(images[0], gt=poisoned['targets'])
    with pytest.raises(RuntimeError):
        model.teacher_features(poisoned['hq'])
    assert not model.hq_teacher.training
    assert tracker.last_diagnostics['transport_norm'] > 0
    REPORT['leakage'] = dict(identical=True, teacher_calls=0, transport_norm=tracker.last_diagnostics['transport_norm'])


def test_04_pair_offsets_and_synchronous_geometry(real_clips, tmp_path):
    for name, offset in [('CARLAAllViews', 2), ('CARLAFixed4', 0)]:
        clip = real_clips[name]
        assert [Path(p).name for p in clip['hq_paths']] == [f'{i + 1 + offset:06d}.png' for i in range(4)]
        # The actual native adapter's documented fallback is tested independently.
        adapter = DATASETS[name].__new__(DATASETS[name])
        adapter.data_dir, adapter.split = str(tmp_path), 'train'
        seq = 'test_scene__Snow_90'
        adapter.image_paths = {seq: ['000001.png']}
        fallback = adapter._load_anchor_paths({})[seq][0]
        assert fallback.endswith('train/test_scene__Snow_10/000001.png')
    yy, xx = np.mgrid[:40, :60]
    pixels = np.stack([xx * 3, yy * 4, (xx + yy) * 2], -1).astype(np.uint8)
    im = Image.fromarray(pixels)
    ann = dict(bbox=torch.tensor([[15., 10., 20., 15.]]), category=torch.tensor([1]), id=torch.tensor([42]))
    geo = dict(top=5, left=10, height=30, width=40, flip=True)
    transform = PairedGeometry((24, 32))
    pair = transform([im, im], [im, im], [ann, ann], geo)
    assert torch.equal(pair['lq'], pair['hq'])
    assert pair['lq'].shape == (2, 3, 24, 32)
    assert torch.allclose(pair['targets'][0]['boxes'], torch.tensor([[.625, 12.5 / 30, .5, .5]]))
    photometric = PairedGeometry((24, 32), lq_brightness=.4)([im], [im], [ann], geo)
    assert torch.equal(photometric['hq'][0], pair['hq'][0])
    assert not torch.equal(photometric['lq'], photometric['hq'])
    # True file loading with intentionally aligned synthetic images proves offsets
    # are actually used rather than merely returned as metadata.
    for name, offset in [('CARLAAllViews', 2), ('CARLAFixed4', 0)]:
        root = tmp_path / DATASETS[name].sub_dir
        seq = 'test_scene__Snow_90'
        (root / 'annotations').mkdir(parents=True)
        (root / 'train' / seq).mkdir(parents=True)
        (root / 'hq' / 'test_scene').mkdir(parents=True)
        im.save(root / 'train' / seq / '000001.png')
        im.save(root / 'hq' / 'test_scene' / f'{1 + offset:06d}.png')
        payload = dict(images=[dict(id=1, frame_id=0, sequence_name=seq, file_name=f'{seq}/000001.png', width=60, height=40)],
                       annotations=[dict(image_id=1, track_id=42, category_id=2, bbox=[15, 10, 20, 15])])
        (root / 'annotations/train.json').write_text(json.dumps(payload))
        ds = PairedCarlaDataset(tmp_path, name, clip_length=1, transform=lambda a, b, c: transform(a, b, c, geo))
        loaded = ds[0]
        assert torch.equal(loaded['lq'], loaded['hq'])
        assert torch.equal(loaded['targets'][0]['boxes'], pair['targets'][0]['boxes'])
    REPORT['pairing'] = {'CARLAAllViews_offset': 2, 'CARLAFixed4_offset': 0, 'geometry_identical': True}


def test_05_explicit_ghost_and_two_real_adamw_updates(full_native, real_clips):
    torch.manual_seed(7)
    native, criterion = full_native
    model = FlowTrajMOT(copy.deepcopy(native), FlowTrajConfig(counterfactual_ghost_prob=1.))
    teacher = model.hq_teacher
    assert not any(p.requires_grad for p in teacher.parameters())
    clip = real_clips['CARLAAllViews']
    beta_gradients = []
    hook = model.pc_dev.beta_scale.weight.register_hook(lambda g: beta_gradients.append(g.detach().clone()))
    report = run_pilot(model, criterion, clip, steps=2)
    hook.remove()
    report['beta_raw_gradients'] = [g.tolist() for g in beta_gradients]
    report['beta_final_weight'] = model.pc_dev.beta_scale.weight.detach().tolist()
    assert len(beta_gradients) == 2 and all(-g[0, 0] > .05 for g in beta_gradients)
    assert model.pc_dev.beta_scale.weight[0, 0] > 0
    assert report['teacher_max_change'] == 0
    for step in report['steps']:
        assert step['global_grad_norm_before'] > model.config.grad_clip_norm
        assert step['global_grad_norm_after'] <= model.config.grad_clip_norm + 1e-6
        assert all(0 < v <= model.config.grad_clip_norm for v in step['clipped_gradient_norms'].values())
        for frame in step['frames']:
            if 'id' in frame:
                assert frame['id_main_hard_negatives'] == 0
                assert frame['id_main_positives'] > 0
            assert 0 < frame['deg_calibration'] and 0 < frame['deg_anchor_loss']
            assert 0 <= frame['alpha_target'] <= 1
            assert frame['alpha_hq'] is not None and 1 <= frame['calibration_rounds'] <= 4
    for name in ('miss_rate_head.weight', 'miss_rate_head.bias'):
        assert report['steps'][1]['parameter_gradient_norms']['ssm_predictor'][name] > 0
    assert all(p.grad is None for p in teacher.parameters())
    for name in MODULES:
        assert math.isfinite(report['steps'][1]['gradient_norms'][name])
        assert report['steps'][1]['gradient_norms'][name] > 0
        assert report['updates'][name]['l2'] > 0
        active = report['steps'][1]['parameter_gradient_norms'][name]
        # Every participating parameter, not just the zero-initialized output head.
        assert active and all(math.isfinite(v) and v > 0 for v in active.values()), (name, active)
        assert all(report['updates'][name]['parameters'][k] > 0 for k in active)
    ghosts = report['steps'][1]['ghosts']
    assert sum(g['count'] for g in ghosts) > 0
    assert all(g['max_iou'] < .05 for g in ghosts)
    assert any(g.get('evidence_difference', 0) > 0 and g['transport_norm'] > 0 for g in ghosts)
    pred, _ = active_tracks(model.ssm_predictor)
    assert make_ghost_tracks(pred, [clip['targets'][0]], 0) is None
    # Teacher remains frozen after recursive train() calls.
    model.train()
    assert not teacher.training
    assert all(0 < frame['verified_candidates'] < 300 for step in report['steps'] for frame in step['frames'])
    context = model.encode_observation(clip['lq'][:1])
    ghost_loss, isolated, ghost_delta = ghost_objective(model, context, pred, [clip['targets'][0]])
    protected = [p for module in (model.native, model.clfr, model.degradation_probe, model.ssm_predictor)
                 for p in module.parameters() if p.requires_grad]
    blocked = torch.autograd.grad(ghost_loss, protected, allow_unused=True, retain_graph=True)
    assert all(g is None for g in blocked)
    transport_grad = torch.autograd.grad(ghost_loss, list(model.tp_sft.parameters()), allow_unused=True, retain_graph=True)
    assert any(g is not None and g.norm() > 0 for g in transport_grad)
    report['ghost_gradient_isolation'] = dict(native_clfr_probe_ssm_disconnected=True, transport_gradient_nonzero=True)
    direction = torch.autograd.grad(ghost_loss, model.pc_dev.cf_head[-1].bias)[0]
    assert isolated['count'] > 0 and (direction >= 0).all() and (direction > 0).any()
    assert ghost_delta.requires_grad and ghost_delta.numel() == isolated['count']
    report['isolated_ghost_bias_gradient'] = direction.tolist()
    for step in report['steps']:
        assert any(f['cf_rescue'] > 0 and f['cf_rank'] > 0 for f in step['frames'])
        assert all(math.isfinite(f[k]) for f in step['frames']
                   for k in ('cf_rescue', 'cf_rank', 'cf_background_cf', 'cf_background_nb', 'cf_drift'))
    REPORT['training'] = report


def test_06_four_real_frames_benchmark_tracker_json(full_native, real_clips):
    native, _ = full_native
    model = FlowTrajMOT(native, FlowTrajConfig(use_hq_teacher=False)).eval()
    clip = real_clips['CARLAAllViews']
    with Image.open(clip['lq_paths'][0]) as im:
        hw = (im.height, im.width)
    tracker = FlowTrajRuntimeTracker(model, hw)
    begin = time.perf_counter()
    diagnostics = []
    for path in clip['lq_paths']:
        with Image.open(path) as im:
            image = TF.normalize(TF.to_tensor(TF.resize(im.convert('RGB'), [256, 448])),
                                 [.485, .456, .406], [.229, .224, .225])
        tracker.update(image)
        diagnostics.append({k: v for k, v in tracker.last_diagnostics.items() if k != 'id_logits'})
    assert tracker.frame_idx == 4
    rows = tracker.tracker_json
    assert len(rows) > 0, 'Real checkpoint must produce nonempty results; empty JSON is not a format test'
    assert all(set(row) == {'frame_id', 'track_id', 'score', 'category_id', 'bbox_xywh'} for row in rows)
    assert len({(r['frame_id'], r['track_id']) for r in rows}) == len(rows)
    assert all(0 <= r['frame_id'] < 4 and r['score'] > .3 and 1 <= r['category_id'] <= 4 for r in rows)
    assert all(len(r['bbox_xywh']) == 4 and all(math.isfinite(x) for x in r['bbox_xywh']) for r in rows)
    ARTIFACTS.mkdir(exist_ok=True)
    dest = ARTIFACTS / 'tracker_json'
    dest.mkdir(exist_ok=True)
    path = dest / (clip['sequence'] + '.json')
    path.write_text(json.dumps(rows, indent=2, allow_nan=False))
    # Use the actual parser called by udmot/eval_track.py, not a copied schema.
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from fullfusion.evaluation.external_benchmark import _prediction_frames
    parsed = _prediction_frames(path, 4)
    assert len(parsed) == 4 and sum(map(len, parsed)) == len(rows)
    assert (tracker.det_thresh, tracker.newborn_thresh, tracker.id_thresh) == (.3, .6, .2)
    assert any(d['active_tracks'] > 0 for d in diagnostics)
    REPORT['tracking'] = dict(frames=4, detections=len(rows), per_frame=[len(x) for x in parsed],
                              seconds=time.perf_counter() - begin, diagnostics=diagnostics, output=str(path))


def test_07_nonnegative_geometry_gate_and_exact_boundary_gradients():
    from udmot.flowtraj_mot.pc_dev import NonNegZeroInitSoftplus
    x = torch.tensor([-1000., -20., -1., 0., 1., 50.], dtype=torch.float64, requires_grad=True)
    y = NonNegZeroInitSoftplus.apply(x)
    assert (y >= 0).all() and y[3].item() == 0.
    gradient = torch.tensor([-1., 1., -2., -3., 2., -4.], dtype=x.dtype)
    y.backward(gradient)
    shifted = torch.nn.functional.softplus(x.detach()) - math.log(2)
    expected = gradient * x.detach().sigmoid() * ((shifted > 0) | (gradient < 0))
    assert torch.equal(x.grad, expected)
    pc = PredictiveCounterfactualVerifier(FlowTrajConfig(), 4).double()
    inputs = torch.tensor([[1., .25], [1., .75]], dtype=torch.float64)
    beta = NonNegZeroInitSoftplus.apply(pc.beta_scale(inputs))
    assert torch.equal(beta, torch.zeros_like(beta))
    (-beta.sum()).backward()
    assert torch.equal(pc.beta_scale.weight.grad, torch.tensor([[-1., -.5]], dtype=torch.float64))
    pc.zero_grad(set_to_none=True)
    NonNegZeroInitSoftplus.apply(pc.beta_scale(inputs)).sum().backward()
    assert torch.count_nonzero(pc.beta_scale.weight.grad) == 0
    with torch.no_grad():
        pc.beta_scale.weight.fill_(-1000)
    logits = torch.randn(1, 2, 51, dtype=torch.float64)
    fused = pc.fuse_id_logits(logits, torch.ones(1, 2, dtype=torch.float64),
                              torch.tensor([[[1., 25.], [4., 10.]]], dtype=torch.float64), torch.tensor([1, 7]))
    assert torch.equal(fused, logits)
    REPORT['nonnegative_gate'] = dict(zero=0., zero_negative_upstream_weight_gradient=[-1., -.5],
                                      blocked_positive_upstream_gradient=0., minimum=float(y.min().detach()))


def test_08_detached_physical_calibration_padding_and_fallback():
    from udmot.flowtraj_mot.losses import degradation_calibration_loss
    probe = PhysicalDegradationProbe()
    assert probe.alpha_head.bias.item() == 0.
    lq = torch.zeros(2, 256, 2, 3)
    hq = torch.zeros_like(lq)
    lq[:, 0] = 1
    hq[0, 0] = 1  # clean aligned features -> target 0
    hq[1, 1] = 1  # orthogonal features -> target 1
    lq.requires_grad_(); hq.requires_grad_()
    masks = [torch.tensor([[[False, False, True], [False, False, True]]]).expand(2, -1, -1) for _ in range(4)]
    maps = [torch.full((2, 1, 2, 3), .5, requires_grad=True) for _ in range(4)]
    alpha = torch.tensor([[.5], [.5]], requires_grad=True)
    clean_alpha = torch.tensor([[.5], [.9]], requires_grad=True)
    result = degradation_calibration_loss([lq] * 4, [hq] * 4, maps, alpha, masks, clean_alpha, [True, False])
    assert torch.equal(result['target_alpha'], torch.tensor([[0.], [1.]]))
    assert result['rank_loss'].item() == pytest.approx(.05)
    assert result['anchor_loss'].item() == pytest.approx(.25)
    result['total'].backward()
    assert lq.grad is None and hq.grad is None
    assert clean_alpha.grad[0].item() > 0 and clean_alpha.grad[1].item() == 0
    assert alpha.grad[1].item() < 0  # task wants to raise degraded alpha
    assert all(torch.count_nonzero(m.grad[:, :, :, 2]) == 0 for m in maps)
    assert maps[0].grad[0, 0, 0, 0] > 0 and maps[0].grad[1, 0, 0, 0] < 0
    fallback = degradation_calibration_loss([lq] * 4, [hq] * 4, maps, alpha, masks, clean_alpha, False)
    assert fallback['rank_loss'].item() == fallback['anchor_loss'].item() == 0
    assert fallback['total'].item() == pytest.approx((fallback['map_loss'] + fallback['alpha_loss']).item())
    padded_lq, padded_hq = lq.detach().clone(), hq.detach().clone()
    padded_lq[:, :, :, 2] = -100
    padded_hq[:, :, :, 2] = 100
    masked = degradation_calibration_loss([padded_lq] * 4, [padded_hq] * 4, maps, alpha, masks, clean_alpha, False)
    assert torch.equal(masked['total'], fallback['total'])
    REPORT['physical_calibration_unit'] = dict(target_alpha=[0., 1.], rank=float(result['rank_loss'].detach()),
                                               anchor=float(result['anchor_loss'].detach()),
                                               hq_gradient=clean_alpha.grad.flatten().tolist(), detached_targets=True)


def test_09_ssm_constant_work_monotonicity_and_positive_rate():
    ssm = SelectiveKinematicSSM()
    _, states = active_tracks(ssm)
    state = replace(states[0], hidden=torch.randn(128))
    with torch.no_grad():
        ssm.std_head.weight.normal_(0, .001)
        ssm.miss_rate_head.weight.normal_(0, .001)
    calls = []
    hook = ssm.delta.register_forward_pre_hook(lambda module, args: calls.append(tuple(args[0].shape)))
    predictions, work = [], []
    for miss in (0, 1, 5, 25, 1000000):
        calls.clear()
        predictions.append(ssm.predict_step([replace(state, miss_count=miss)]))
        work.append(list(calls))
    hook.remove()
    assert all(row == [(1, 24), (1, 24)] for row in work)
    assert all((b['sigma'] >= a['sigma']).all() for a, b in zip(predictions, predictions[1:]))
    assert (predictions[1]['sigma'] > predictions[0]['sigma']).all()
    assert predictions[-1]['sigma'].max().item() == pytest.approx(math.exp(-.7), rel=1e-6)
    from udmot.flowtraj_mot.losses import motion_nll
    loss = motion_nll(predictions[1], predictions[1]['mu'].detach() + .02)
    loss.backward()
    for p in ssm.miss_rate_head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
    REPORT['uncertainty'] = dict(miss_counts=[0, 1, 5, 25, 1000000],
                                 sigma=[p['sigma'].detach().flatten().tolist() for p in predictions],
                                 selective_delta_calls=[len(row) for row in work])


def test_10_cfm_rms_normalization_and_bounded_matching():
    cfg = FlowTrajConfig()
    assert cfg.cfm_weight == .25 and cfg.deg_calib_weight == .2 and cfg.grad_clip_norm == 1.
    model = ConditionalLatentFlowRectifier(cfg)
    lq = [torch.zeros(1, 256, 2, 3) for _ in range(4)]
    masks = [torch.zeros(1, 2, 3, dtype=torch.bool) for _ in range(4)]
    maps = [torch.ones(1, 1, 2, 3) * .5 for _ in range(4)]
    def value(magnitude):
        return model.compute_cfm_loss(lq, [x + magnitude for x in lq], torch.tensor([[.5]]),
                                      torch.zeros(1, 64), maps, [dict(boxes=torch.zeros(0, 4))], masks, lq)['cfm']
    assert value(3.).item() == pytest.approx(1.)
    assert value(30.).item() == pytest.approx(1.)
    from udmot.flowtraj_mot.losses import calibrate_training_candidates
    class ChangingMatcher:
        def __init__(self):
            self.calls = 0
        def matcher(self, outputs, targets):
            self.calls += 1
            return [(torch.tensor([self.calls % 10]), torch.tensor([0]))]
    class Calibrator:
        config = cfg.override(candidate_topk=1)
        def __init__(self):
            self.indices = []
        def calibrate(self, raw, context, pred, previous, indices):
            self.indices.append(indices[0])
            return raw
    calibrator, criterion = Calibrator(), ChangingMatcher()
    raw = dict(pred_logits=torch.arange(10.).view(1, 10, 1), pred_boxes=torch.ones(1, 10, 4))
    _, stats = calibrate_training_candidates(calibrator, criterion, raw, {}, None, None, [{}])
    assert stats['calibration_rounds'] == 4 and stats['calibration_dense_fallback']
    assert len(calibrator.indices) == 4 and torch.equal(calibrator.indices[-1], torch.arange(10))
    REPORT['cfm_and_matching'] = dict(normalized_loss_at_rms_3=1., normalized_loss_at_rms_30=1., **stats)


def test_11_optimizer_groups_exact_resume_rng_and_sample_order(full_native, tmp_path):
    from udmot.flowtraj_mot.train_pilot import (build_optimizer, save_training_checkpoint,
                                              restore_training_checkpoint, seed_training, StepClipProvider)
    native, _ = full_native
    wrapper = FlowTrajMOT(copy.deepcopy(native), FlowTrajConfig(use_hq_teacher=False))
    optimizer = build_optimizer(wrapper)
    rates = {g['name']: g['lr'] for g in optimizer.param_groups}
    assert rates == pytest.approx(dict(backbone=1e-6, linear_proj=5e-7, dictionary=1e-5, native=1e-5, new=1e-4))
    allocated = [id(p) for g in optimizer.param_groups for p in g['params']]
    assert len(allocated) == len(set(allocated))
    assert set(allocated) == {id(p) for p in wrapper.parameters() if p.requires_grad}
    del optimizer, wrapper
    # Exercise real AdamW moments and RNG restoration using a small algebraic model.
    # Full detector optimization is independently exercised in test_05.
    class SmallModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FlowTrajConfig()
            self.native = torch.nn.Linear(3, 3)
            for name in MODULES:
                setattr(self, name, torch.nn.Linear(3, 3))
        def forward(self, x):
            for name in ('native', *MODULES):
                x = getattr(self, name)(x).tanh()
            return x
    seed_training(21)
    model = SmallModel()
    opt = build_optimizer(model)
    def update(net, optim):
        optim.zero_grad(set_to_none=True)
        x = torch.rand(2, 3) + random.random() + float(np.random.rand())
        loss = net(x).square().sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        return loss.detach()
    update(model, opt)
    path = tmp_path / 'checkpoint.pth'
    settings = dict(seed=21, lr=1e-5, lr_new_scale=10.)
    save_training_checkpoint(path, model, opt, 1, {}, settings, dict(steps=[dict(step=0)]))
    expected_loss = update(model, opt)
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    seed_training(999)
    resumed = SmallModel()
    resumed_opt = build_optimizer(resumed)
    payload = restore_training_checkpoint(path, resumed, resumed_opt, settings)
    assert payload['global_step'] == 1
    actual_loss = update(resumed, resumed_opt)
    assert torch.equal(actual_loss, expected_loss)
    assert all(torch.equal(v, resumed.state_dict()[k]) for k, v in expected.items())
    with pytest.raises(ValueError):
        restore_training_checkpoint(path, resumed, resumed_opt, dict(seed=999))
    assert not path.with_name('checkpoint.pth.tmp').exists()
    provider = StepClipProvider(list(range(5)), 21)
    order = [provider(i) for i in range(12)]
    restart = StepClipProvider(list(range(5)), 21)
    assert [restart(i) for i in range(7, 12)] == order[7:]
    assert order[:5] != [StepClipProvider(list(range(5)), 22)(i) for i in range(5)]
    REPORT['optimizer_resume'] = dict(learning_rates=rates, resumed_parameter_max_error=0.,
                                      resumed_loss=float(actual_loss), restored_rng=['torch', 'numpy', 'python'])


def test_12_dataset_cli_two_frames_native_evaluator_layout(real_clips, tmp_path):
    from udmot.flowtraj_mot.eval_pilot import main, sequence_inventory
    clip = real_clips['CARLAAllViews']
    root, out = tmp_path / 'dataset', tmp_path / 'inference'
    source, seq = 'carla_all_views', 'tiny_scene__Fog_70'
    rows = []
    for t, path in enumerate(clip['lq_paths'][:2]):
        destination = root / source / 'val' / seq / f'{t+1:06d}.png'
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Link only actual LQ files. No HQ or GT boxes exist in this fixture.
        destination.symlink_to(Path(path).resolve())
        with Image.open(path) as im:
            rows.append(dict(id=t, frame_id=t, sequence_name=seq, file_name=f'{seq}/{t+1:06d}.png',
                             width=im.width, height=im.height))
    for name in ('carla_all_views', 'carla_fixed4'):
        ann = root / name / 'annotations'
        ann.mkdir(parents=True)
        (ann / 'val.json').write_text(json.dumps(dict(images=rows if name == source else [],
                                                     annotations='deliberately not ground-truth records')))
    inventory = sequence_inventory(root, 'val')
    assert len(inventory[source][seq]) == 2
    result, report = main(['--dataset-root', str(root), '--split', 'val', '--max-frames', '2',
                           '--height', '256', '--width', '448', '--checkpoint', str(ROOT / 'udmot/ckpt_links/lin1.pth'),
                           '--out', str(out)])
    path = result / 'tracking' / source / f'{seq}.json'
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from fullfusion.evaluation.external_benchmark import _prediction_frames
    parsed = _prediction_frames(path, 2)
    assert result == out / 'result' and (result / 'tracking/carla_fixed4').is_dir()
    assert len(parsed) == 2 and sum(map(len, parsed)) > 0
    assert report['complete'] and report['sequences'][source][seq]['processed_frames'] == 2
    assert (result / 'inference_manifest.json').is_file()
    REPORT['dataset_cli'] = dict(frames=2, sequences=1, per_frame=list(map(len, parsed)),
                                 relative_output=f'result/tracking/{source}/{seq}.json', complete=report['complete'])


def test_13_six_real_frames_native_object_max_exact_equivalence(full_native, real_clips):
    from models.runtime_tracker import RuntimeTracker
    from data.seq_dataset import SeqDataset
    from udmot.flowtraj_mot.eval_pilot import run_sequence
    native, _ = full_native
    model = FlowTrajMOT(native, FlowTrajConfig(use_hq_teacher=False)).eval()
    paths = sorted(Path(real_clips['CARLAAllViews']['lq_paths'][0]).parent.glob('*.png'))[:6]
    assert len(paths) == 6
    with Image.open(paths[0]) as im:
        hw = (im.height, im.width)
    dataset = SeqDataset(dict(height=hw[0], width=hw[1]), paths, max_shorter=256, max_longer=448)
    baseline = RuntimeTracker(native, hw, use_sigmoid=False, assignment_protocol='object-max',
                              miss_tolerance=30, det_thresh=.3, newborn_thresh=.6, id_thresh=.2)
    tracker = FlowTrajRuntimeTracker(model, hw)
    records = []
    begin = time.perf_counter()
    for t in range(6):
        image, _ = dataset[t]
        baseline.update(image)
        tracker.update(image)
        ref, got = baseline.get_track_results(), tracker.get_track_results()
        assert torch.equal(ref['id'], got['id']) and torch.equal(ref['category'], got['category'])
        errors = {key: float((ref[key]-got[key]).abs().max()) if ref[key].numel() else 0. for key in ('score', 'bbox')}
        assert max(errors.values()) < 1e-5
        assert list(baseline.id_queue) == list(tracker.id_queue)
        for field in ('features', 'boxes', 'id_labels', 'times', 'masks'):
            assert torch.equal(getattr(baseline, 'trajectory_'+field), getattr(tracker, 'trajectory_'+field))
        records.append(dict(frame=t, detections=len(ref['id']), ids=ref['id'].tolist(), **errors))
    assert sum(row['detections'] for row in records) > 0
    assert tracker.last_diagnostics['id_logits'] is not None
    # Also exercise eval_pilot's default aspect-preserving v2 path against SeqDataset.
    rows = run_sequence(model, paths[:2], hw, size=None, max_shorter=256, max_longer=448)
    assert rows == [row for row in tracker.tracker_json if row['frame_id'] < 2]
    REPORT['native_runtime_six_frames'] = dict(checkpoint='udmot/ckpt_links/lin1.pth', protocol='object-max',
                                             resize=[256, 448], frames=records, max_error=max(max(r['score'], r['bbox']) for r in records),
                                             seconds=time.perf_counter()-begin, exact_histories=True)


@pytest.mark.parametrize('protocol', ['object-max', 'id-max', 'hungarian'])
def test_14_native_assignments_queue_and_29_frame_history(full_native, protocol):
    from models.runtime_tracker import RuntimeTracker
    from udmot.flowtraj_mot.sequence import sequence_from_tracker
    native, _ = full_native
    model = FlowTrajMOT(native, FlowTrajConfig(assignment_protocol=protocol, use_hq_teacher=False))
    tracker = FlowTrajRuntimeTracker(model, (64, 96))
    reference = RuntimeTracker(native, (64, 96), assignment_protocol=protocol, miss_tolerance=30, id_thresh=.2)
    # Newborn appearance order, including a gap and a new column, matches native.
    for labels in ([7, 1], [1, 9], []):
        labels = torch.tensor(labels, dtype=torch.long)
        boxes, features = torch.rand(len(labels), 4), torch.randn(len(labels), 256)
        for obj in (tracker, reference):
            obj._update_trajectory_infos(boxes, features, labels)
            obj._filter_out_inactive_tracks()
    assert tracker.trajectory_id_labels[0].tolist() == [7, 1, 9]
    assert tracker.trajectory_masks[-1].all()
    assert torch.equal(tracker.trajectory_id_labels, reference.trajectory_id_labels)
    for q in (0, 1, 8, 60):
        probs = torch.rand(q, 51).softmax(-1)
        if q:
            probs[:, 7] = .8  # shared-best conflicts/ties, newborn and unavailable ID rules
        method = '_' + protocol.replace('-', '_') + '_assignment'
        if q == 0 and protocol == 'id-max':
            # Upstream helper rejects empty reductions; runtime bypasses assignment for Q=0.
            for obj in (tracker, reference):
                with pytest.raises(IndexError):
                    getattr(obj, method)(probs)
        else:
            assert getattr(tracker, method)(probs) == getattr(reference, method)(probs)
    # Recycling takes FIFO/LRU slots and drops their historical columns first.
    for obj in (tracker, reference):
        obj.id_queue.add(0)
        obj.id_label_to_id[1] = 88
        assigned = obj._assign_newborn_id_labels(torch.tensor([50, 50]))
        assert assigned.tolist() == [1, 2]
        assert 1 not in obj.trajectory_id_labels[0].tolist()
        for label in assigned.tolist():
            obj.id_queue.add(label)
    assert list(tracker.id_queue) == list(reference.id_queue)
    for _ in range(31):
        for obj in (tracker, reference):
            obj._update_trajectory_infos(torch.empty(0, 4), torch.empty(0, 256), torch.empty(0, dtype=torch.long))
            obj._filter_out_inactive_tracks()
    assert tracker.trajectory_masks.shape == (29, 0)
    seq = sequence_from_tracker(tracker, torch.randn(2, 256), torch.rand(2, 4))
    assert seq['unknown_times'].max() == 29
    assert torch.equal(tracker.trajectory_masks, reference.trajectory_masks)


@pytest.fixture(scope='session')
def tiny_joint_root(tmp_path_factory, real_clips):
    """24 genuine consecutive LQ/HQ frames per source; native annotations unchanged."""
    root = tmp_path_factory.mktemp('flowtraj_joint')
    for name, clip in real_clips.items():
        source = DATASETS[name].sub_dir
        origin = ROOT / 'benchmark/data/v1' / source
        payload = json.loads((origin / 'annotations/train.json').read_text())
        images = sorted([row for row in payload['images'] if row.get('sequence_name') == clip['sequence']], key=lambda x: x['frame_id'])[:24]
        assert len(images) == 24
        image_ids = {row['id'] for row in images}
        annotations = [row for row in payload['annotations'] if row['image_id'] in image_ids]
        directory = root / source
        (directory / 'annotations').mkdir(parents=True)
        for split, selected in [('train', images), ('val', images[:2])]:
            ids = {row['id'] for row in selected}
            subset = {**{k: v for k, v in payload.items() if k not in ('images', 'annotations')},
                      'images': selected, 'annotations': [row for row in annotations if row['image_id'] in ids]}
            (directory / 'annotations' / f'{split}.json').write_text(json.dumps(subset))
            for row in selected:
                path = directory / split / row['file_name']
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to((origin / 'train' / row['file_name']).resolve())
        base = clip['sequence'].rsplit('__', 1)[0]
        (directory / 'hq').mkdir()
        (directory / 'hq' / base).symlink_to((origin / 'hq' / base).resolve(), target_is_directory=True)
    return root


def assert_same_clip(a, b):
    assert torch.equal(a['lq'], b['lq']) and torch.equal(a['hq'], b['hq'])
    assert a['geometry'] == b['geometry'] and a['frame_indices'] == b['frame_indices']
    assert a['sequence'] == b['sequence'] and a['dataset'] == b['dataset']
    for ta, tb in zip(a['targets'], b['targets']):
        assert ta.keys() == tb.keys()
        assert all(torch.equal(ta[k], tb[k]) for k in ta)


def test_15_joint_deterministic_attenuation_and_clean_hq(tiny_joint_root, full_native):
    from udmot.flowtraj_mot.data_paired import PairedJointCarlaDataset, get_deterministic_clip
    from udmot.flowtraj_mot.stage1_runner import ARMS
    ds = PairedJointCarlaDataset(tiny_joint_root, short_sizes=(48, 64), max_size=112, random_crop=True)
    clean = PairedJointCarlaDataset(tiny_joint_root, short_sizes=(48, 64), max_size=112,
                                    random_crop=True, use_linear_attenuation=False)
    assert len(ds.datasets) == 2 and len(ds) == 4
    native, _ = full_native
    # Different model constructors and global RNG consumption cannot alter pairing.
    ctrl = FlowTrajMOT(native, ARMS['ctrl'])
    a = get_deterministic_clip(ds, 21, 0)
    del ctrl
    torch.rand(471)
    random.seed(987)
    full = FlowTrajMOT(native, ARMS['full'])
    b = get_deterministic_clip(ds, 21, 0)
    del full
    assert_same_clip(a, b)
    seen, lq_changes, gamma_values = set(), [], []
    for step in range(8):
        rng_before, python_before = torch.random.get_rng_state().clone(), random.getstate()
        sample = get_deterministic_clip(ds, 21, step)
        clear = get_deterministic_clip(clean, 21, step)
        assert torch.equal(rng_before, torch.random.get_rng_state()) and python_before == random.getstate()
        assert torch.equal(sample['hq'], clear['hq'])
        assert sample['geometry'] == clear['geometry']
        assert sample['frame_indices'][-1] - sample['frame_indices'][0] == 22
        assert len(sample['lq']) == 12 and max(sample['lq'].shape[-2:]) <= 112
        assert all(sample['anchor_is_hq'])
        seen.add(sample['dataset'])
        lq_changes.append(float((sample['lq'] - clear['lq']).abs().max()))
        gamma_values.extend(sample['attenuation_gamma'].flatten().tolist())
    assert seen == set(DATASETS) and max(lq_changes) > .01 and min(gamma_values) < .99
    REPORT['step_deterministic_pairing'] = dict(max_error=0., hq_contamination_error=0., frames=12,
                                               frame_interval=2, span=23, sources=sorted(seen),
                                               maximum_lq_attenuation_change=max(lq_changes), min_gamma=min(gamma_values))


def test_16_chunked_continuity_weighting_backward_and_ghost_rng(full_native, real_clips):
    native, criterion = full_native
    torch.manual_seed(31)
    model = FlowTrajMOT(copy.deepcopy(native), FlowTrajConfig(counterfactual_ghost_prob=1.)).train()
    objective = FlowTrajTrainingObjective(criterion, model.config)
    clip = real_clips['CARLAAllViews']
    def seed():
        torch.manual_seed(42)
        return torch.Generator().manual_seed(133)
    loss, baseline = objective(model, clip, generator=seed())
    loss.backward()
    expected = float(loss.detach())
    gradient = model.clfr.blocks[0].out.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    got, whole = objective.forward_chunked(model, clip, chunk_size=4, loss_scale=.5, generator=seed())
    assert float(got) == pytest.approx(expected, abs=2*torch.finfo(got.dtype).eps*abs(expected))
    assert torch.allclose(model.clfr.blocks[0].out.weight.grad, gradient * .5, atol=1e-5, rtol=1e-5)
    model.zero_grad(set_to_none=True)
    got, split = objective.forward_chunked(model, clip, chunk_size=2, generator=seed())
    assert float(got) == pytest.approx(expected, abs=2*torch.finfo(got.dtype).eps*abs(expected))
    assert [row['weight'] for row in split['chunks']] == [.5, .5]
    assert split['chunks'][1]['history_frames'] == 4 and split['chunks'][0]['states'] > 0
    assert 'id' in split['frames'][2] and 'motion' in split['frames'][2]
    assert split['ghosts'] == baseline['ghosts']
    assert split['frames'] == baseline['frames']  # only FP32 summation grouping may differ
    states, history, prev = objective.last_carry
    assert states and history and prev is not None
    assert all(not v.requires_grad for row in history for v in row.values())
    assert all(not getattr(state, key).requires_grad for state in states.values()
               for key in ('box', 'vel', 'hidden', 'proto_feat', 'proto_snr'))
    assert all(not v.requires_grad for v in prev.values())
    model.zero_grad(set_to_none=True)
    value, uneven = objective.forward_chunked(model, clip, chunk_size=3, backward=False, generator=seed())
    assert value.requires_grad and float(value.detach()) == pytest.approx(expected, abs=2*torch.finfo(value.dtype).eps*abs(expected))
    assert [row['weight'] for row in uneven['chunks']] == [.75, .25]
    assert all(p.grad is None for p in model.parameters())
    value.backward()
    assert torch.isfinite(model.clfr.blocks[0].out.weight.grad).all()
    REPORT['chunked_tbptt'] = dict(full_loss=expected, chunked_loss=float(got), loss_error=abs(float(got)-expected),
                                 history_continuous=True, carry_detached=True, ghost_rng_equal=True)


@pytest.mark.parametrize('arm', ['ctrl', 'full', 'only_clfr', 'clfr_tpsft', 'ablate_l2_distill',
                                 'ablate_const_gate', 'ablate_concat_score'])
def test_17_stage1_active_optimizer_groups_and_scheduler(full_native, arm):
    from udmot.flowtraj_mot.stage1_runner import ARMS, build_stage1_optimizer, learning_rate_factor
    native, _ = full_native
    model = FlowTrajMOT(native, ARMS[arm])
    optimizer = build_stage1_optimizer(model)
    names = {name for group in optimizer.param_groups for name in group['parameter_names']}
    assert not any(n.startswith('hq_teacher.') for n in names)
    assert len(names) == sum(len(g['params']) for g in optimizer.param_groups)
    expected_modules = {
        'ctrl': set(), 'only_clfr': {'degradation_probe', 'clfr'},
        'clfr_tpsft': {'degradation_probe', 'clfr', 'ssm_predictor', 'tp_sft'},
    }.get(arm, set(MODULES))
    assert {n.partition('.')[0] for n in names if not n.startswith('native.')} == expected_modules
    for name, parameter in model.named_parameters():
        assert (name in names) == parameter.requires_grad
    for group in optimizer.param_groups:
        assert group['lr'] == pytest.approx({'backbone': 1e-6, 'linear_proj': 5e-7, 'native': 1e-5, 'new': 1e-4}[group['name']])
        assert group['weight_decay'] == 5e-4
        for name in group['parameter_names']:
            if 'backbone.0' in name:
                assert group['name'] == 'backbone'
            elif name.startswith('native.') and ('sampling_offsets' in name or 'reference_points' in name):
                assert group['name'] == 'linear_proj'
    if arm == 'ablate_const_gate':
        assert not any(n.startswith('tp_sft.gates.') for n in names)
        assert all(n.startswith('ssm_predictor.update_gate.') for n in names if n.startswith('ssm_predictor.'))
    if arm == 'ablate_concat_score':
        assert all(n.startswith('pc_dev.concat_head.') for n in names if n.startswith('pc_dev.'))
    elif 'pc_dev' in expected_modules:
        assert not any(n.startswith('pc_dev.concat_head.') for n in names)
    factors = [learning_rate_factor(s, 300) for s in range(300)]
    assert factors[0] == pytest.approx(1/30) and factors[29] == 1 and factors[-1] == .1
    assert all(b >= a for a, b in zip(factors[:29], factors[1:30]))
    assert all(b <= a for a, b in zip(factors[29:-1], factors[30:]))


@pytest.mark.parametrize('arm', ['ctrl', 'full'])
def test_18_stage1_two_cpu_steps_on_real_joint_clips(full_native, tiny_joint_root, tmp_path, arm):
    from udmot.flowtraj_mot.stage1_runner import ARMS, train_steps, build_parser
    from udmot.flowtraj_mot.data_paired import PairedJointCarlaDataset
    native, criterion = full_native
    torch.manual_seed(7)
    model = FlowTrajMOT(copy.deepcopy(native), ARMS[arm])
    before = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith('native.id_decoder.embed_to_word')}
    assert before
    teacher_before = {n: v.clone() for n, v in model.hq_teacher.state_dict().items()} if model.hq_teacher else {}
    disabled_before = {n: p.detach().clone() for n, p in model.named_parameters() if arm == 'ctrl' and not n.startswith('native.')}
    dataset = PairedJointCarlaDataset(tiny_joint_root, clip_length=12, frame_interval=2,
                                      short_sizes=(48,), max_size=96, random_crop=True)
    calls = []
    hook = model.degradation_probe.register_forward_pre_hook(lambda *unused: calls.append(True))
    report = train_steps(model, criterion, dataset, arm=arm, seed=7, steps=2, out_dir=tmp_path,
                          chunk_size=4, preflight=True, data_protocol=dict(root=str(tiny_joint_root)))
    hook.remove()
    assert len(report['steps']) == 2 and report['peak_cuda_bytes'] == 0
    assert (tmp_path / 'preflight_report.json').is_file() and not list(tmp_path.glob('*.pth'))
    assert any(not torch.equal(p, before[n]) for n, p in model.named_parameters() if n in before)
    for row in report['steps']:
        assert math.isfinite(row['loss']) and row['seconds'] > 0
        assert len(row['frames']) == 12 and len(row['chunks']) == 3
        assert row['chunks'][-1]['history_frames'] == 12
        assert row['global_grad_norm_after'] <= 1.000001
    if arm == 'ctrl':
        assert not calls
        assert all(torch.equal(p, disabled_before[n]) for n, p in model.named_parameters() if n in disabled_before)
        assert all(group['name'] != 'new' for group in report['optimizer_groups'])
        for row in report['steps']:
            assert row['loss'] == pytest.approx(sum(f['detection']+f.get('id', 0.) for f in row['frames'])/12, abs=2e-5)
            assert all(f['counterfactual'] == 0 and 'motion' not in f and 'cfm' not in f for f in row['frames'])
            assert not any(row['gradient_norms'].values())
    else:
        assert calls and all(v > 0 for v in report['updates'].values())
        assert all(v > 0 and math.isfinite(v) for row in report['steps'] for v in row['gradient_norms'].values())
        assert sum(g['count'] for row in report['steps'] for g in row['ghosts']) > 0
        assert all(torch.equal(v, teacher_before[n]) for n, v in model.hq_teacher.state_dict().items())
    args = build_parser().parse_args(['preflight', '--arm', arm, '--out-dir', str(tmp_path)])
    assert (args.steps, args.clip_length, args.chunk_size, args.frame_interval, args.device) == (5, 12, 2, 2, 'cpu')
    REPORT.setdefault('stage1_cpu_preflight', {})[arm] = report


def test_19_stage1_zero_eval_summary_and_scene_bootstrap(full_native, tiny_joint_root, tmp_path):
    from udmot.flowtraj_mot.stage1_runner import evaluate_roots, ARMS, main as stage1_main
    native, _ = full_native
    model = FlowTrajMOT(native, ARMS['ctrl']).eval()
    roots = {'tiny': tiny_joint_root}
    first = stage1_main(['zero-eval', '--checkpoint', str(ROOT / 'udmot/ckpt_links/lin1.pth'),
                         '--eval-roots', f'tiny={tiny_joint_root}', '--out-dir', str(tmp_path / 'reference'),
                         '--height', '64', '--width', '96', '--device', 'cpu'])
    assert (tmp_path / 'reference/experiment_summary.json').is_file()
    ref = tmp_path / 'reference/tiny'
    second = evaluate_roots(model, roots, tmp_path / 'run', checkpoint='udmot/ckpt_links/lin1.pth',
                             size=(64, 96), refs={'tiny': ref}, bootstrap_samples=100)
    summary = json.loads((tmp_path / 'run/tiny/summary.json').read_text())
    assert summary['complete'] and len(summary['sequences']) == 2
    assert summary['summary']['all']['n'] == 2
    for source in ('carla_all_views', 'carla_fixed4'):
        files = list((tmp_path / 'run/tiny/result/tracking' / source).glob('*.json'))
        assert len(files) == 1
        rows = json.loads(files[0].read_text())
        assert all(set(row) == {'frame_id', 'track_id', 'score', 'category_id', 'bbox_xywh'} for row in rows)
        assert all(row['frame_id'] in (0, 1) for row in rows)
    comparisons = second['tiny']['paired_comparison']
    assert comparisons
    for group in comparisons.values():
        for cell in group.values():
            assert cell['mean_difference'] == 0 and cell['ci95'] == [0, 0] and cell['scenes'] == 2
    REPORT['stage1_evaluation'] = dict(native_summarize=True, native_scene_bootstrap=True, sequences=2, frames_per_sequence=2,
                                      identical_comparison_delta=0.)


def test_20_stage1_exact_resume_and_final_checkpoint_cleanup(full_native, tiny_joint_root, tmp_path, monkeypatch):
    import hashlib
    import udmot.flowtraj_mot.stage1_runner as runner
    from udmot.flowtraj_mot.data_paired import PairedJointCarlaDataset
    native, criterion = full_native
    dataset = PairedJointCarlaDataset(tiny_joint_root, clip_length=2, frame_interval=1,
                                      short_sizes=(48,), max_size=96)
    def create():
        torch.manual_seed(55)
        return FlowTrajMOT(copy.deepcopy(native), runner.ARMS['ctrl'])
    def digest(model):
        h = hashlib.sha256()
        for key, value in model.state_dict().items():
            h.update(key.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    kwargs = dict(arm='ctrl', seed=55, steps=2, chunk_size=1, save_every=1,
                  data_protocol=dict(root=str(tiny_joint_root), clip_length=2, frame_interval=1))
    expected = create()
    reference = runner.train_steps(expected, criterion, dataset, out_dir=tmp_path/'reference', preflight=True, **kwargs)
    expected_digest = digest(expected)
    expected_native_digest = digest(expected.native)
    del expected
    out = tmp_path/'resumed'
    real_save = runner.save_training_checkpoint
    def interrupt_after_checkpoint(*args, **kwargs):
        real_save(*args, **kwargs)
        raise InterruptedError('Simulated interruption after a durable optimizer checkpoint')
    monkeypatch.setattr(runner, 'save_training_checkpoint', interrupt_after_checkpoint)
    interrupted = create()
    with pytest.raises(InterruptedError):
        runner.train_steps(interrupted, criterion, dataset, out_dir=out, **kwargs)
    del interrupted
    latest = out/'latest_resume.pth'
    assert latest.is_file() and not (out/'final_model.pth').exists()
    monkeypatch.setattr(runner, 'save_training_checkpoint', real_save)
    resumed = create()
    result = runner.train_steps(resumed, criterion, dataset, out_dir=out, resume=latest, **kwargs)
    assert [r['loss'] for r in result['steps']] == [r['loss'] for r in reference['steps']]
    assert digest(resumed) == expected_digest
    final = out/'final_model.pth'
    assert final.is_file() and not latest.exists() and not list(out.glob('*.tmp'))
    saved = torch.load(final, weights_only=False, map_location='cpu')
    assert 'optimizer' not in saved and not any(k.startswith('hq_teacher.') for k in saved['model'])
    del saved, resumed
    loaded = runner.load_evaluation_model(final)
    # Ctrl evaluation restores only native weights; full resume still matches above.
    assert loaded.hq_teacher is None and digest(loaded.native) == expected_native_digest
    final_bytes = final.stat().st_size
    final.unlink()  # Acceptance leaves no heavyweight checkpoint garbage.
    REPORT['stage1_resume'] = dict(exact_state_hash=True, exact_native_eval_hash=True, exact_losses=True, final_bytes=final_bytes,
                                   teacher_and_optimizer_excluded=True, resume_removed=True)


def test_21_io_parallel_sequence_exact_and_resume(full_native, tmp_path, monkeypatch):
    import udmot.flowtraj_mot.eval_pilot as evaluation
    from udmot.flowtraj_mot.stage1_runner import build_parser
    native, _ = full_native
    model = FlowTrajMOT(native, FlowTrajConfig(use_hq_teacher=False)).eval()
    directory = ROOT / 'benchmark/data/v1/carla_all_views/train/A1_road_17__scene_01__Fog_Custom_10'
    paths = [directory / f'{i:06d}.png' for i in (1, 2)]
    with Image.open(paths[0]) as im:
        hw = (im.height, im.width)
    # Exercise native v2 resize/normalization, genuine weights and nonempty outputs.
    sync = evaluation.run_sequence(model, paths, hw, max_shorter=256, max_longer=448, io_workers=1)
    parallel = evaluation.run_sequence(model, paths, hw, max_shorter=256, max_longer=448, io_workers=4)
    assert sync and parallel == sync
    root, out, seq = tmp_path/'data', tmp_path/'out', 'tiny__Fog_10'
    for source in evaluation.SOURCES:
        ann = root/source/'annotations'
        ann.mkdir(parents=True)
        images = [dict(id=i, frame_id=i, sequence_name=seq, file_name=f'{seq}/{i+1:06d}.png',
                       width=hw[1], height=hw[0]) for i in range(2)] if source == evaluation.SOURCES[0] else []
        (ann/'val.json').write_text(json.dumps(dict(images=images)))
    dest = out/'result/tracking'/evaluation.SOURCES[0]
    dest.mkdir(parents=True)
    saved = dest/(seq+'.json')
    saved.write_text(json.dumps(sync))
    before = saved.read_bytes(), saved.stat().st_mtime_ns
    (dest/'interrupted.json.tmp').write_text('incomplete')
    def forbidden(*args, **kwargs):
        raise AssertionError('Completed sequence was decoded again')
    monkeypatch.setattr(evaluation, 'run_sequence', forbidden)
    _, report = evaluation.run_dataset(model, root, 'val', out, resume_existing=True, io_workers=4)
    assert (saved.read_bytes(), saved.stat().st_mtime_ns) == before
    assert not list(dest.glob('*.tmp'))
    row = report['sequences'][evaluation.SOURCES[0]][seq]
    assert row['reused'] and row['detections'] == len(sync)
    # Invalid JSON or a non-list is recomputed, while a valid empty list is reused.
    calls = []
    monkeypatch.setattr(evaluation, 'run_sequence', lambda *a, **kw: calls.append(kw['io_workers']) or sync)
    for content in ('{broken', '{}'):
        saved.write_text(content)
        evaluation.run_dataset(model, root, 'val', out)
        assert json.loads(saved.read_text()) == sync
    saved.write_text('[]')
    evaluation.run_dataset(model, root, 'val', out)
    assert calls == [4, 4] and saved.read_text() == '[]'
    evaluation.run_dataset(model, root, 'val', out, resume_existing=False, io_workers=1)
    assert calls == [4, 4, 1]
    args = build_parser().parse_args(['preflight', '--out-dir', str(out)])
    assert (args.chunk_size, args.cpu_threads, args.io_workers) == (2, 4, 4)
    REPORT['io_sequence'] = dict(output_max_error=0., detections=len(sync), reused_without_rewrite=True)


def test_22_io_async_step_prefetch_exact_and_private_rng(tmp_path):
    from udmot.flowtraj_mot.data_paired import PairedJointCarlaDataset, get_deterministic_clip
    from udmot.flowtraj_mot.stage1_runner import prefetch_step_clips
    # Tiny PNGs exercise the actual two-source native adapters and attenuation.
    yy, xx = np.mgrid[:48, :64]
    pixels = np.stack([xx*3, yy*4, (xx+yy)*2], -1).astype(np.uint8)
    for name, adapter in DATASETS.items():
        source = tmp_path/adapter.sub_dir
        (source/'annotations').mkdir(parents=True)
        (source/'train/scene__Snow_90').mkdir(parents=True)
        (source/'hq/scene').mkdir(parents=True)
        images, annotations = [], []
        for i in range(6):
            im = Image.fromarray(np.roll(pixels, i, axis=1))
            im.save(source/'train/scene__Snow_90'/f'{i+1:06d}.png')
            im.save(source/'hq/scene'/f'{i+1+adapter.hq_frame_offset:06d}.png')
            images.append(dict(id=i, frame_id=i, sequence_name='scene__Snow_90',
                               file_name=f'scene__Snow_90/{i+1:06d}.png', width=64, height=48))
            annotations.append(dict(image_id=i, track_id=42, category_id=1, bbox=[10, 8, 20, 15]))
        (source/'annotations/train.json').write_text(json.dumps(dict(images=images, annotations=annotations)))
    dataset = PairedJointCarlaDataset(tmp_path, clip_length=3, frame_interval=2,
                                      short_sizes=(32, 40), max_size=64, random_crop=True)
    before_torch, before_python = torch.random.get_rng_state().clone(), random.getstate()
    expected = [get_deterministic_clip(dataset, 19, step) for step in range(4)]
    with prefetch_step_clips(dataset, 19, 0, 4) as samples:
        for step, actual in samples:
            assert_same_clip(expected[step], actual)
            assert torch.equal(expected[step]['attenuation_gamma'], actual['attenuation_gamma'])
    assert torch.equal(before_torch, torch.random.get_rng_state()) and before_python == random.getstate()
    # Global RNG activity in the consumer cannot change a concurrently read clip.
    with prefetch_step_clips(dataset, 19, 2, 4) as samples:
        for step, actual in samples:
            torch.rand(11)
            random.random()
            assert_same_clip(expected[step], actual)
    before_torch, before_python = torch.random.get_rng_state().clone(), random.getstate()
    dataset[0]  # Legacy/direct geometry also must not use global RNG fallback.
    assert torch.equal(before_torch, torch.random.get_rng_state()) and before_python == random.getstate()
    with prefetch_step_clips(dataset, 19, 4, 4) as samples:
        assert list(samples) == []
    REPORT['io_step_prefetch'] = dict(lq_max_error=0., hq_max_error=0., target_max_error=0., global_rng_unchanged=True)


def test_23_counterfactual_symmetric_directions_and_empty_cases(monkeypatch):
    from types import SimpleNamespace
    import torch.nn.functional as F
    import udmot.flowtraj_mot.losses as losses
    idx = torch.tensor([4, 0, 3, 1, 5, 2])
    cf = torch.zeros(1, 6, 2, requires_grad=True)
    nb = torch.zeros_like(cf, requires_grad=True)
    raw = torch.zeros(1, 7, 2)
    raw[0, 5] = -3.
    raw.requires_grad_()
    deg = torch.full((1, 7), .3, requires_grad=True)
    prior = torch.tensor([[0., 1., 1., 0., 1., 1.]])
    evidence = dict(delta_cf=cf, delta_nb=nb, has_prior=prior)
    out = dict(raw_logits=raw, local_deg=deg, evidence=[(idx, evidence)])
    qi, ti, labels = torch.tensor([0, 1, 6]), torch.tensor([1, 0, 2]), torch.tensor([0, 1, 0])
    ghosts = torch.zeros(2, requires_grad=True)
    loss, terms, counts = losses.symmetric_counterfactual_loss(out, qi, ti, labels, ghosts, frame_in_clip=1,
                                                                          born_ids=set(), target_ids=torch.tensor([10, 11, 12]))
    assert counts == dict(positives=1, background_cf=2, background_nb=1, newborn_positives=1)
    assert float(terms['rank'].detach()) == pytest.approx(F.softplus(torch.tensor(.5)).item())
    assert float(terms['background_cf'].detach()) == pytest.approx(.1)
    assert float(terms['background_nb'].detach()) == pytest.approx(.25 * (math.log(2) + F.softplus(torch.tensor(1.5)).item()))
    assert terms['drift'] == 0
    rescue_grad = torch.autograd.grad(terms['rescue'], cf, retain_graph=True)[0]
    assert rescue_grad[0, 1, 1] < 0 and rescue_grad.count_nonzero() == 1
    pos_grad, ghost_grad = torch.autograd.grad(terms['rank'], (cf, ghosts), retain_graph=True)
    assert pos_grad[0, 1, 1] < 0 and (ghost_grad > 0).all()
    # A common shift cannot improve ranking; it distinguishes evidence instead.
    shifted = {**out, 'evidence': [(idx, {**evidence, 'delta_cf': cf - .6})]}
    _, shifted_terms, _ = losses.symmetric_counterfactual_loss(shifted, qi, ti, labels, ghosts - .6)
    assert torch.equal(shifted_terms['rank'], terms['rank'])
    assert shifted_terms['rescue'] > terms['rescue'] and shifted_terms['drift'] > 0
    loss.backward()
    assert cf.grad[0, 1, 1] < 0 and (cf.grad[0, [2, 5]] > 0).all()
    assert (nb.grad[0, 0] > 0).all()
    assert cf.grad[0, [0, 3, 4]].count_nonzero() == 0
    assert nb.grad[0, 3, 0] < 0 and nb.grad[0, 3, 1] == 0
    assert nb.grad[0, [1, 2, 4, 5]].count_nonzero() == 0
    assert (raw.grad is None or not raw.grad.count_nonzero()) and deg.grad is None  # detached weights/selection
    empty = torch.empty(0, dtype=torch.long)
    for matches, target_ids, ghost_delta in ((empty, empty, ghosts), (qi, ti, ghosts[:0])):
        value, pieces, _ = losses.symmetric_counterfactual_loss(out, matches, target_ids, labels, ghost_delta)
        assert torch.isfinite(value) and pieces['rank'] == 0
    value, _, _ = losses.symmetric_counterfactual_loss({**out, 'evidence': []}, empty, empty, labels[:0], ghosts[:0])
    assert value == 0 and torch.isfinite(value)

    # Ghost loss is max-foreground classification only; deltas remain live for ranking.
    fake_ghost = dict(mu=torch.tensor([[[.2, .2, .1, .1], [.7, .7, .1, .1]]]),
                      valid=torch.tensor([[True, False]]))
    monkeypatch.setattr(losses, 'make_ghost_tracks', lambda *a: fake_ghost)
    ghost_logits = torch.tensor([[[-5., -3.], [20., 30.]]], requires_grad=True)
    delta = torch.tensor([[[-.8, -.4], [10., 12.]]], requires_grad=True)
    enc = dict(memory=torch.zeros(1, 2, 256))
    fake_evidence = dict(logits=ghost_logits, delta_cf=delta, z_joint=enc['memory'], z_obs=enc['memory'])
    fake = SimpleNamespace(config=FlowTrajConfig(counterfactual_ghost_prob=1.),
                           tp_sft=lambda *a: enc, pc_dev=lambda *a: fake_evidence,
                           detr=SimpleNamespace(forward_pred=lambda **kw: dict(pred_boxes=fake_ghost['mu'], pred_logits=ghost_logits)))
    negative, stats, ghost_delta = losses.ghost_objective(fake, dict(enc_rect=enc, m_deg_maps=[]), {},
                                                        [dict(boxes=torch.empty(0, 4))])
    assert negative.item() == pytest.approx(F.softplus(torch.tensor(-1.)).item())
    assert ghost_delta.requires_grad and ghost_delta.tolist() == pytest.approx([-.4])
    assert stats['count'] == 1
    assert torch.autograd.grad(negative, delta, allow_unused=True, retain_graph=True)[0] is None
    gradient = torch.autograd.grad(negative, ghost_logits)[0]
    assert gradient[0, 0, 1] > 0 and gradient.count_nonzero() == 1
    REPORT['symmetric_counterfactual_unit'] = dict(rescue_gradient_negative=True, ghost_rank_gradient_positive=True,
                                                 common_bias_cannot_improve_ranking=True, ghost_hard_delta_penalty_removed=True)


def test_24_scale_aware_exclusive_ownership_and_parasitic_suppression(monkeypatch):
    import torch.nn.functional as F
    import udmot.flowtraj_mot.pc_dev as pc_module
    from udmot.flowtraj_mot.losses import symmetric_counterfactual_loss
    _, _, enc = synthetic_encoder()
    cfg = FlowTrajConfig(use_hq_teacher=False)
    assert cfg.mahalanobis_gate == 14.
    pc = PredictiveCounterfactualVerifier(cfg, 2)
    monkeypatch.setattr(pc_module, 'sample_box_features',
                        lambda enc, boxes: boxes.new_ones(*boxes.shape[:2], 256))
    boxes = torch.tensor([[[.4, .4, .04, .03], [.42, .4, .04, .03], [.95, .95, .04, .03]]]).expand(2, -1, -1)
    pred = dict(mu=boxes[:, :1].clone(), sigma=torch.full((2, 1, 4), .04),
                proto=torch.ones(2, 1, 256), valid=torch.ones(2, 1, dtype=torch.bool))
    maps = [torch.full((2, 1, int(h), int(w)), .5) for h, w in enc['spatial_shapes']]
    raw = torch.tensor([[[2., 1.], [-1., -2.], [-2., -3.]]]).expand(2, -1, -1).clone()
    result = pc(enc, enc, boxes, raw, maps, pred)
    assert torch.equal(result['logits'], raw)
    assert result['exclusive_prior'][0, :, 0].tolist() == [1., 0., 0.]
    assert result['parasitic_dup'][0, :, 0].tolist() == [0., 1., 0.]
    assert result['has_prior'][0].tolist() == [1., 1., 0.]
    assert result['exclusive_prior'].shape == (2, 3, 1)
    expected_d2 = .02**2 / ((.35*.04+.04)**2 + 1e-6)
    assert result['d2'][0, 1, 0].item() == pytest.approx(expected_d2, rel=1e-5)
    # Changing the competing detector score changes the unique owner, not the prior count.
    other = raw.clone()
    other[:, 1] = 5
    swapped = pc(enc, enc, boxes, other, maps, pred)
    assert swapped['exclusive_prior'][0, :, 0].tolist() == [0., 1., 0.]
    empty = pc(enc, enc, boxes[:, :0], raw[:, :0], maps, pred)
    assert empty['parasitic_dup'].shape == (2, 0, 1)
    invalid = pc(enc, enc, boxes, raw, maps, {**pred, 'valid': torch.zeros_like(pred['valid'])})
    assert invalid['exclusive_prior'].count_nonzero() == invalid['parasitic_dup'].count_nonzero() == 0
    out = dict(raw_logits=raw[:1], pred_logits=result['logits'][:1], local_deg=result['local_deg'][:1],
               evidence=[(torch.arange(3), {k: v[:1] for k, v in result.items()})])
    _, terms, counts = symmetric_counterfactual_loss(out, torch.tensor([0]), torch.tensor([0]),
                                                    torch.tensor([0]), torch.empty(0))
    assert counts['positives'] == 1
    assert 'parasitic' not in terms
    # Even a trained positive OR negative CF head cannot alter the second host.
    with torch.no_grad():
        for bias in (-.8, .8):
            pc.cf_head[-1].bias.fill_(bias)
            trained = pc(enc, enc, boxes, raw, maps, pred, enc)
            assert trained['delta_cf'][:, 1].count_nonzero() == 0
            assert torch.equal(trained['logits'][:, 1], raw[:, 1])
            expected = 1.5 * torch.tanh(torch.tensor(bias) / 1.5)
            assert (trained['delta_cf'][:, 0] == expected).all()
        pc.cf_head[-1].bias.zero_()
    # A matched duplicate is never mislabeled as a background parasite or rescued.
    _, terms2, counts2 = symmetric_counterfactual_loss(out, torch.tensor([0, 1]), torch.tensor([0, 1]),
                                                       torch.tensor([0, 0]), torch.empty(0))
    assert 'parasitic' not in terms2 and counts2['positives'] == 1
    # The requested TP-SFT kernel is narrower for a distant small target.
    transport = TrajectoryFeatureTransporter(cfg.override(tpsft_mode='const_gate'))
    with torch.no_grad():
        for block in transport.residuals:
            block[-1].bias.fill_(1.)
        h = w = 32
        memory = torch.zeros(1, 4*h*w, 256)
        cache = dict(memory=memory, spatial_shapes=torch.tensor([[h, w]]*4),
                     level_start_index=torch.arange(4)*h*w, valid_ratios=torch.ones(1, 4, 2),
                     mask_flatten=torch.zeros(1, 4*h*w, dtype=torch.bool))
        tiny = dict(mu=torch.tensor([[[.5, .5, .02, .02]]]), sigma=torch.full((1, 1, 4), .04),
                    proto=torch.ones(1, 1, 256), valid=torch.ones(1, 1, dtype=torch.bool),
                    miss_count=torch.zeros(1, 1), conf=torch.ones(1, 1))
        got = transport(cache, [torch.zeros(1, 1, h, w)]*4, tiny)['memory'][0, :h*w, 0].reshape(h, w)
        assert got[15, 15] > 0 and got[15, 19] == 0
    REPORT['exclusive_prior'] = dict(owner=[1, 0, 0], parasitic=[0, 1, 0], step_zero_error=0.,
                                      nonexclusive_delta_zero=True, narrow_transport=True)


def test_25_id_permutation_hard_candidates_and_ambiguity_gradient_isolation(full_native):
    from udmot.flowtraj_mot.losses import hard_id_candidates, decode_ambiguous_ids
    from udmot.flowtraj_mot.stage1_runner import ARMS
    native, criterion = full_native
    model = FlowTrajMOT(copy.deepcopy(native), FlowTrajConfig(use_hq_teacher=False)).train()
    objective = FlowTrajTrainingObjective(criterion, model.config)
    clip = dict(lq=torch.zeros(2, 3, 32, 32), targets=[dict(ids=torch.tensor([51, 71, 99]))]*2)
    generator = torch.Generator().manual_seed(42)
    state = generator.get_state().clone()
    mapping = objective._initialize(model, clip, generator)
    torch.rand(101)  # unrelated model work cannot perturb the vocabulary stream
    assert objective._initialize(model, clip, generator) == mapping
    assert torch.equal(state, generator.get_state())
    ctrl = FlowTrajMOT(native, ARMS['ctrl']).train()
    assert FlowTrajTrainingObjective(criterion, ctrl.config)._initialize(ctrl, clip, generator) == mapping
    assert objective._initialize(model, clip, torch.Generator().manual_seed(43)) != mapping
    assert len(set(mapping.values())) == 3 and any(i > 2 for i in mapping.values())
    scores = torch.tensor([-.2, -3., 1., .8, .6, .4, .2, 2.])[None, :, None]
    out = dict(raw_logits=scores, evidence=[(torch.tensor([6, 4, 1, 3, 2, 5, 7]), {})])
    assert hard_id_candidates(out, torch.tensor([7])).tolist() == [2, 3, 4, 5]
    assert hard_id_candidates({**out, 'evidence': []}, torch.tensor([7])).numel() == 0
    # Two identical appearances with separate physical positions stress the ID gate.
    labels = torch.tensor([mapping[51], mapping[71]])
    features = torch.ones(2, 256, requires_grad=True)
    boxes = torch.tensor([[.2, .4, .04, .06], [.38, .4, .04, .06]], requires_grad=True)
    seq = build_id_sequence([dict(features=features, boxes=boxes, labels=labels)], features, boxes, 50, 29, labels)
    local_deg = torch.full((1, 1, 1, 2), .8, requires_grad=True)
    ssm = model.ssm_predictor
    states = [ssm.new_state(b.detach(), f.detach()) for b, f in zip(boxes, features)]
    optimizer = torch.optim.AdamW([model.pc_dev.beta_scale.weight], lr=1e-3, weight_decay=0.)
    gradients = []
    before_native = {n: p.detach().clone() for n, p in model.native.id_decoder.named_parameters()}
    for step in range(2):
        model.zero_grad(set_to_none=True)
        pred = ssm.predict_step([s.detached() for s in states])
        decoded = decode_ambiguous_ids(model, seq, 2, local_deg, pred, labels, torch.Generator().manual_seed(42))
        loss = .5 * objective._id_loss(decoded)
        loss.backward()
        grad = model.pc_dev.beta_scale.weight.grad.detach().clone()
        assert -grad[0, 0] > .05  # descent increases beta; dL/dweight must be negative
        gradients.append(grad.tolist())
        assert all(p.grad is None for p in model.native.parameters())
        assert all(p.grad is None for p in model.degradation_probe.parameters())
        assert features.grad is None and boxes.grad is None and local_deg.grad is None
        optimizer.step()
    assert model.pc_dev.beta_scale.weight[0, 0] > 0
    assert any(p.grad is not None and p.grad.norm() > 0 for p in ssm.parameters())
    assert all(torch.equal(p, before_native[n]) for n, p in model.native.id_decoder.named_parameters())
    REPORT['id_ambiguity'] = dict(permutation=mapping, reproducible=True, same_across_arms=True,
                                   raw_beta_gradients=gradients, beta_weight=model.pc_dev.beta_scale.weight.detach().tolist(),
                                   native_id_unchanged=True)


def test_26_v3_single_positive_hard_only_in_frozen_branch(full_native, real_clips, monkeypatch):
    import udmot.flowtraj_mot.losses as losses
    native, criterion = full_native
    torch.manual_seed(42)
    model = FlowTrajMOT(copy.deepcopy(native), FlowTrajConfig(clfr_mode='off', use_hq_teacher=False,
                                                           counterfactual_ghost_prob=0.)).train()
    clip = real_clips['CARLAAllViews']
    clip = {**clip, 'lq': clip['lq'][:2], 'targets': [{k: v[:1] for k, v in t.items()} for t in clip['targets'][:2]]}
    calls = []
    def observe(module, args, kwargs):
        seq = kwargs['seq_info'] if 'seq_info' in kwargs else args[0]
        calls.append((torch.is_grad_enabled(), seq['unknown_features'].shape[-2],
                      seq['unknown_id_labels'].detach().clone()))
    hook = model.native.id_decoder.register_forward_pre_hook(observe, with_kwargs=True)
    auxiliary_calls = []
    original = losses.decode_ambiguous_ids
    def auxiliary(net, seq, positive_count, *args):
        assert positive_count == 1
        assert not seq['unknown_features'].requires_grad and not seq['unknown_boxes'].requires_grad
        assert (seq['unknown_id_labels'][..., 1:] == model.num_id_vocabulary).all()
        auxiliary_calls.append(seq['unknown_features'].shape[-2])
        return original(net, seq, positive_count, *args)
    monkeypatch.setattr(losses, 'decode_ambiguous_ids', auxiliary)
    objective = FlowTrajTrainingObjective(criterion, model.config)
    value, details = objective(model, clip, generator=torch.Generator().manual_seed(42))
    hook.remove()
    assert torch.isfinite(value) and len(calls) == 2
    assert calls[0][0] and calls[0][1] == 1
    assert not calls[1][0] and 1 < calls[1][1] <= 5
    assert auxiliary_calls == [calls[1][1]]
    assert details['frames'][1]['id_main_hard_negatives'] == 0
    assert details['frames'][1]['id_hard_negatives'] == calls[1][1]-1
    assert 'id_ambiguous' in details['frames'][1]
    value.backward()
    assert torch.isfinite(model.pc_dev.beta_scale.weight.grad).all()
    # Check the newborn focal boundary and absence of extra BCE/parasitic terms.
    cf = torch.zeros(1, 3, 2, requires_grad=True)
    nb = torch.zeros_like(cf, requires_grad=True)
    out = dict(raw_logits=torch.tensor([[[-1.6, -3.], [-1.5, -3.], [-1.4, -3.]]]),
               local_deg=torch.zeros(1, 3), evidence=[(torch.arange(3), dict(
                   delta_cf=cf, delta_nb=nb, has_prior=torch.zeros(1, 3)))])
    empty = torch.empty(0, dtype=torch.long)
    loss, terms, counts = losses.symmetric_counterfactual_loss(out, empty, empty, empty, torch.empty(0), frame_in_clip=1)
    assert counts['background_nb'] == 1 and 'parasitic' not in terms
    loss.backward()
    assert nb.grad[0, :2].count_nonzero() == 0 and nb.grad[0, 2, 0] > 0 and nb.grad[0, 2, 1] == 0
    assert 'binary_cross_entropy_with_logits' not in inspect.getsource(losses.FlowTrajTrainingObjective._forward_range)
    # Preserve the architect's beta scale and cap, including nonzero behavior.
    pc = model.pc_dev
    with torch.no_grad():
        pc.beta_scale.weight.fill_(.01)
        logits = torch.zeros(1, 1, 51)
        fused = pc.fuse_id_logits(logits, torch.ones(1, 1), torch.full((1, 1, 1), 15.), torch.tensor([3]))
        expected = -.5 * (torch.nn.functional.softplus(torch.tensor(.4)) - math.log(2))
        assert fused[0, 0, 3] == pytest.approx(expected.item())
        pc.beta_scale.weight.fill_(100.)
        assert pc.fuse_id_logits(logits, torch.ones(1, 1), torch.full((1, 1, 1), 15.), torch.tensor([3]))[0, 0, 3] == -.75
    REPORT['v3_id_routing'] = dict(main_unknowns=calls[0][1], frozen_unknowns=calls[1][1],
                                    single_positive_triggers=True, risky_newborn_logit=-1.5,
                                    beta_scale=20., beta_cap=1.5)


@pytest.mark.parametrize('with_previous', [False, True])
def test_27_v4_semantic_newborn_focal_gradient_isolation(full_native, real_clips, with_previous):
    from udmot.flowtraj_mot.losses import symmetric_counterfactual_loss
    from torchvision.ops import sigmoid_focal_loss
    native, _ = full_native
    torch.manual_seed(9)
    model = FlowTrajMOT(copy.deepcopy(native), FlowTrajConfig(use_hq_teacher=False)).train()
    frames = real_clips['CARLAAllViews']['lq']
    pred, _ = active_tracks(model.ssm_predictor)
    raw, context = model.detect(frames[1:2], pred)
    previous = model.encode_observation(frames[:1])['enc_rect'] if with_previous else None
    boxes = raw['pred_boxes'][:, :3]
    # Controlled zero logits retain real DETR dependencies, which must be blocked.
    logits = raw['pred_logits'][:, :3] - raw['pred_logits'][:, :3].detach()
    captured = []
    hook = model.pc_dev.newborn_head.register_forward_pre_hook(lambda m, args: captured.append(args[0]))
    observations = []
    for trained in (False, True):
        if trained:
            with torch.no_grad():
                model.pc_dev.newborn_head[-1].weight.normal_(0, .01)
        evidence = model.pc_dev(context['enc_rect'], context['enc_trans'], boxes, logits,
                                context['m_deg_maps'], None, previous)
        if not trained:
            assert torch.equal(evidence['logits'], logits)
        inp = captured[-1]
        assert inp.shape == (1, 3, 520) and not inp.requires_grad
        assert torch.equal(inp[..., :256], evidence['z_obs'].detach())
        assert (inp[..., 514] == int(with_previous)).all()
        if not with_previous:
            assert inp[..., 256:515].count_nonzero() == 0
        else:
            shifted = [boxes + boxes.new_tensor([dx, dy, 0, 0])
                       for dy in (-.025, 0., .025) for dx in (-.025, 0., .025)]
            sampled = sample_box_features(previous, torch.cat(shifted, 1)).reshape(1, 9, 3, 256)
            corr = torch.nn.functional.cosine_similarity(sampled, evidence['z_obs'][:, None], dim=-1, eps=1e-6)
            best = sampled.gather(1, corr.argmax(1)[:, None, :, None].expand(-1, 1, -1, 256)).squeeze(1)
            assert torch.equal(inp[..., 256:512], (evidence['z_obs']-best).detach())
        out = dict(raw_logits=logits, local_deg=evidence['local_deg'], evidence=[(torch.arange(3), evidence)])
        _, terms, counts = symmetric_counterfactual_loss(out, torch.tensor([0, 1]), torch.tensor([0, 1]),
                                                        torch.tensor([0, 1]), torch.empty(0), frame_in_clip=1,
                                                        born_ids=set(), target_ids=torch.tensor([10, 11]))
        assert counts['newborn_positives'] == 2 and counts['background_nb'] == 1
        calibrated = logits[0].detach() + evidence['delta_nb'][0]
        positive = calibrated[torch.tensor([0, 1]), torch.tensor([0, 1])]
        expected = .25 * (torch.nn.functional.binary_cross_entropy_with_logits(positive, torch.ones_like(positive)) +
                          torch.nn.functional.softplus(calibrated[2].amax() + 1.5))
        assert torch.equal(terms['background_nb'], expected)
        direction = torch.autograd.grad(terms['background_nb'], evidence['delta_nb'], retain_graph=True)[0]
        assert direction[0, 0, 0] < 0 and direction[0, 1, 1] < 0
        assert direction[0, 2].sum() > 0 and (direction[0, 2] >= 0).all()
        protected = [p for module in (model.native, model.clfr, model.tp_sft, model.degradation_probe, model.ssm_predictor)
                     for p in module.parameters() if p.requires_grad]
        protected += [logits, boxes, context['enc_rect']['memory']]
        if previous is not None:
            protected.append(previous['memory'])
        blocked = torch.autograd.grad(terms['background_nb'], protected, allow_unused=True, retain_graph=True)
        assert all(g is None for g in blocked)
        grads = torch.autograd.grad(terms['background_nb'], list(model.pc_dev.newborn_head.parameters()))
        assert all(torch.isfinite(g).all() for g in grads)
        assert grads[-2].norm() > 0 and grads[-1].norm() > 0
        observations.append(dict(trained=trained, loss=float(expected.detach()),
                                 head_grad_l2=sum(float(g.norm())**2 for g in grads)**.5))
    hook.remove()
    # First clip frame has no newborn supervision; later empty GT retains negatives.
    empty = torch.empty(0, dtype=torch.long)
    _, first, counts = symmetric_counterfactual_loss(out, empty, empty, empty, torch.empty(0))
    assert first['background_nb'] == 0 and counts['newborn_positives'] == 0
    _, terms, counts = symmetric_counterfactual_loss(out, empty, empty, empty, torch.empty(0), frame_in_clip=1)
    expected = .25 * torch.nn.functional.softplus((logits[0].detach()+evidence['delta_nb'][0]).amax(-1)+1.5).mean()
    assert torch.equal(terms['background_nb'], expected) and counts['newborn_positives'] == 0
    REPORT.setdefault('v4_newborn', {})[str(with_previous)] = dict(observations=observations, upstream_disconnected=True)


def test_28_v4_monotonic_maturity_and_transport_weight():
    ssm = SelectiveKinematicSSM()
    _, states = active_tracks(ssm)
    hits = [0, 1, 3, 5, 20]
    pred = ssm.predict_step([replace(states[0], hit_count=i) for i in hits])
    expected = (1 - torch.exp(-.7 * torch.tensor(hits))).clamp(.1, 1.)
    assert pred['maturity'].shape == (1, 5)
    assert torch.equal(pred['maturity'][0], expected)
    assert (pred['maturity'][0, 1:] > pred['maturity'][0, :-1]).all()
    _, _, enc = synthetic_encoder()
    maps = [torch.zeros(2, 1, int(h), int(w)) for h, w in enc['spatial_shapes']]
    tp = TrajectoryFeatureTransporter(FlowTrajConfig())
    tracks, _ = active_tracks(ssm, 2)
    tracks = {k: v for k, v in tracks.items() if k != 'maturity'}
    projected = []
    hook = tp.residuals[0].register_forward_pre_hook(lambda m, args: projected.append(args[0][:, 256:512].detach()))
    full = tp(enc, maps, tracks)['memory']
    explicit = tp(enc, maps, {**tracks, 'maturity': torch.ones_like(tracks['conf'])})['memory']
    half = tp(enc, maps, {**tracks, 'maturity': .5*torch.ones_like(tracks['conf'])})['memory']
    hook.remove()
    assert torch.equal(full, enc['memory']) and torch.equal(explicit, full) and torch.equal(half, full)
    assert projected[0].norm() > 0 and torch.equal(projected[0], projected[1])
    assert torch.equal(projected[2], .5 * projected[0])
    REPORT['v4_maturity'] = dict(hits=hits, maturity=expected.tolist(), transport_half_weight_exact=True,
                                 zero_step_error=0.)


def test_29_v5_anti_deception_beer_lambert_and_fair_concat(full_native, real_clips):
    from udmot.flowtraj_mot.losses import degradation_calibration_loss, symmetric_counterfactual_loss
    from udmot.flowtraj_mot.model import extract_projected
    from udmot.flowtraj_mot.stage1_runner import load_evaluation_model

    native, _ = full_native
    torch.manual_seed(7)
    model = FlowTrajMOT(copy.deepcopy(native), FlowTrajConfig(
        use_hq_teacher=False, pcdev_mode='concat_score')).eval()
    probe = model.degradation_probe
    assert (probe.alpha_head.in_features, probe.alpha_head.out_features) == (72, 1)
    assert (probe.code_head.in_features, probe.code_head.out_features) == (72, 64)
    assert (probe.map_head.in_channels, probe.map_head.out_channels) == (68, 1)
    assert all(layer.bias.count_nonzero() == 0 for layer in probe.cnn.modules()
               if isinstance(layer, torch.nn.Conv2d))
    assert not any(isinstance(layer, torch.nn.GroupNorm) for layer in probe.cnn.modules())

    clip = real_clips['CARLAAllViews']
    hq = clip['hq']
    # Apply 10% transmittance in RGB space to real LQ frames, before normalization.
    rgb = (clip['lq'] * probe.std + probe.mean).clamp(0, 1)
    severe = (0.1 * rgb - probe.mean) / probe.std
    padding = torch.zeros(len(hq), *hq.shape[-2:], dtype=torch.bool)
    with torch.no_grad():
        clean_phys = probe.physical_features(hq, padding)
        severe_phys = probe.physical_features(severe, padding)
        assert ((clean_phys >= 0) & (clean_phys <= 1)).all()
        assert ((severe_phys >= 0) & (severe_phys <= 1)).all()
        feature_gain = (severe_phys - clean_phys).mean((2, 3))[:, 1:3]
        assert (feature_gain > .25).all(), feature_gain
        padded = padding.clone()
        padded[:, -8:] = True
        assert probe.physical_features(severe, padded)[:, :, -8:].count_nonzero() == 0
        # Targets come from the real pretrained backbone, never fabricated features.
        f_hq, masks, _ = extract_projected(model.detr, hq)
        f_severe, _, _ = extract_projected(model.detr, severe)
    shapes = [feature.shape[-2:] for feature in f_hq]
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    calibration_losses = []
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        alpha, _, maps = probe(severe, padding, shapes)
        alpha_hq, _, _ = probe(hq, padding, shapes)
        calibration = degradation_calibration_loss(f_severe, f_hq, maps, alpha, masks, alpha_hq)
        assert torch.isfinite(calibration['total'])
        calibration['total'].backward()
        optimizer.step()
        calibration_losses.append(float(calibration['total'].detach()))
    with torch.no_grad():
        alpha_severe = probe(severe, padding, shapes)[0]
        alpha_hq = probe(hq, padding, shapes)[0]
        horizon_severe = model.clfr.horizon(alpha_severe)
        horizon_hq = model.clfr.horizon(alpha_hq)

    # Both supported matches must train concat, including the nonexclusive match.
    _, _, enc = synthetic_encoder()
    pred, _ = active_tracks(model.ssm_predictor, 2)
    pred = {key: value.detach() for key, value in pred.items()}
    boxes = pred['mu'][:, :1].expand(-1, 2, -1).clone()
    boxes[:, 1, 0] += .01
    raw = torch.full((2, 2, 4), -2.)
    maps = [torch.full((2, 1, int(h), int(w)), .8) for h, w in enc['spatial_shapes']]
    evidence = model.pc_dev(enc, enc, boxes, raw, maps, pred)
    assert evidence['has_prior'][0].tolist() == [1., 1.]
    assert evidence['exclusive_prior'][0].sum() == 1
    ghost_boxes = boxes.clone()
    ghost_boxes[..., :2] = .9
    ghost_evidence = model.pc_dev(enc, enc, ghost_boxes, raw - 1, maps, pred)
    ghost_delta = ghost_evidence['delta_cf'][0, :, 0]
    out = dict(raw_logits=raw[:1], local_deg=evidence['local_deg'][:1],
               evidence=[(torch.arange(2), {key: value[:1] for key, value in evidence.items()})])
    _, terms, counts = symmetric_counterfactual_loss(
        out, torch.arange(2), torch.arange(2), torch.zeros(2, dtype=torch.long),
        ghost_delta, pcdev_mode='concat_score')
    assert counts['positives'] == 2
    gradients = {}
    for name in ('rescue', 'rank'):
        assert terms[name] > 0
        grads = torch.autograd.grad(terms[name], tuple(model.pc_dev.concat_head.parameters()),
                                    retain_graph=True)
        assert all(torch.isfinite(grad).all() for grad in grads)
        gradients[name] = sum(float(grad.square().sum()) for grad in grads) ** .5
        assert gradients[name] > 0

    # This is the existing artifact, not the temporary report directory.
    checkpoint = ROOT / 'udmot/flowtraj_mot/artifacts/stage1_runs/ctrl_v4_seed3407/final_model.pth'
    checkpoint_loaded = False
    if checkpoint.is_file():
        loaded = load_evaluation_model(checkpoint, device='cpu')
        assert loaded.config.clfr_mode == loaded.config.tpsft_mode == loaded.config.pcdev_mode == 'off'
        assert not loaded.training
        assert all(parameter.device.type == 'cpu' for parameter in loaded.parameters())
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        expected = {key[len('native.'):]: value for key, value in saved['model'].items()
                    if key.startswith('native.')}
        actual = loaded.native.state_dict()
        assert actual.keys() == expected.keys()
        assert all(torch.equal(actual[key], value) for key, value in expected.items())
        checkpoint_loaded = True

    metrics = dict(contrast_grad_gain=feature_gain.tolist(), alpha_hq=alpha_hq.flatten().tolist(),
                   alpha_severe=alpha_severe.flatten().tolist(),
                   alpha_gap=(alpha_severe-alpha_hq).flatten().tolist(),
                   horizon_hq=horizon_hq.flatten().tolist(), horizon_severe=horizon_severe.flatten().tolist(),
                   calibration_losses=calibration_losses, calibration_steps=8,
                   target_alpha=calibration['target_alpha'].flatten().tolist(),
                   concat_terms={key: float(terms[key].detach()) for key in gradients},
                   concat_grad_norms=gradients, ctrl_checkpoint_loaded=checkpoint_loaded)
    REPORT['v5_anti_deception'] = metrics
    print('v5 probe: ' + json.dumps(metrics, allow_nan=False))
    assert (alpha_severe - alpha_hq > .20).all(), metrics
    assert (horizon_severe > 1.01).all(), metrics
    assert torch.equal(horizon_hq, torch.ones_like(horizon_hq)), metrics


def test_30_v6_clfr_antithetic_endpoint_and_fg_extrap(monkeypatch):
    torch.manual_seed(30)
    cfg = FlowTrajConfig()
    model = ConditionalLatentFlowRectifier(cfg).cpu()
    lq = [torch.zeros(1, 256, 2, 3) for _ in range(4)]
    maps = [torch.full((1, 1, 2, 3), .5) for _ in range(4)]
    masks = [torch.zeros(1, 2, 3, dtype=torch.bool) for _ in range(4)]
    code = torch.zeros(1, 64)
    empty_targets = [dict(boxes=torch.zeros(0, 4))]
    for magnitude in (3., 30.):
        loss = model.compute_cfm_loss(lq, [x + magnitude for x in lq], torch.tensor([[.85]]),
                                      code, maps, empty_targets, masks, lq)['cfm']
        assert loss.item() == 1.0
    assert all(torch.equal(z, x) for z, x in zip(model.integrate_unit(lq, code, maps), lq))

    # Real, nonzero VelocityBlocks with a bright foreground and a dim background.
    with torch.no_grad():
        for block in model.blocks:
            block.out.weight.normal_(0, .005)
            block.out.bias.fill_(.2)
    lq = [torch.full((3, 256, 4, 6), .1) for _ in range(4)]
    for x in lq:
        x[:, :, 1:3, 2:4] = 4.
    hq = [x + .5 for x in lq]
    maps = [torch.full((3, 1, 4, 6), .8) for _ in range(4)]
    masks = [torch.zeros(3, 4, 6, dtype=torch.bool) for _ in range(4)]
    code = torch.zeros(3, 64)
    targets = [dict(boxes=torch.tensor([[.5, .5, 1 / 3, .5]])) for _ in range(3)]
    obj = target_region_mask(targets, masks[0])
    alpha = torch.tensor([[0.], [.45], [.85]])
    with torch.no_grad():
        units = model.integrate_unit(lq, code, maps)
        low = model.rectify(lq, alpha.clamp_max(.45), code, maps)
        mixed = model.rectify(lq, alpha, code, maps)
        for unit, clean, rect in zip(units, low, mixed):
            assert torch.equal(clean, unit)
            assert torch.equal(rect[:2], unit[:2])
            displacement = (rect - unit).square().mean(1).sqrt()[2]
            foreground = displacement[obj[2]].mean()
            background = displacement[~obj[2]].mean()
            assert foreground > 2 * background > 0

    # Check both time strata, the shared clipped velocity, and endpoint weighting.
    calls = [[] for _ in model.blocks]
    hooks = [block.register_forward_pre_hook(
        lambda module, args, level=level: calls[level].append(args[1].detach().clone()))
        for level, block in enumerate(model.blocks)]
    losses = model.compute_cfm_loss(lq, hq, alpha, code, maps, targets, masks, mixed)
    for hook in hooks:
        hook.remove()
    expected = []
    with torch.no_grad():
        for level, times in enumerate(calls):
            assert len(times) == 2 * cfg.clfr_steps + 2
            tau1, tau2 = times[-2:]
            assert ((tau1 >= 0) & (tau1 < .5)).all()
            assert torch.equal(tau2, tau1 + .5)
            assert torch.equal(tau1, calls[0][-2])
            scale = (hq[level] - lq[level]).square().mean().sqrt().clamp_min(1.)
            mse = .5 * ((units[level] - hq[level]) / scale).square().mean(1)
            for tau in (tau1, tau2):
                t = tau[:, :, None, None]
                z = (1 - t) * lq[level] + t * hq[level]
                velocity = ((.05 + .95 * maps[level]) * cfg.clfr_soft_clip
                            * torch.tanh(model.blocks[level](z, tau, code, maps[level]) / cfg.clfr_soft_clip))
                mse += .25 * ((velocity - (hq[level] - lq[level])) / scale).square().mean(1)
            weights = (~masks[level]).float() * (1 + 2 * obj.float())
            expected.append((mse * weights).sum() / weights.sum())
        assert torch.allclose(losses['cfm'], torch.stack(expected).mean())

    # Remove endpoint gradients only: the difference isolates their contribution
    # inside compute_cfm_loss, independently of velocity and cosine supervision.
    parameters = tuple(model.parameters())
    integrate_unit = model.integrate_unit
    with monkeypatch.context() as patch:
        patch.setattr(model, 'integrate_unit', lambda *args: [z.detach() for z in integrate_unit(*args)])
        rng = torch.random.get_rng_state()
        torch.manual_seed(300)
        detached_loss = model.compute_cfm_loss(lq, hq, alpha, code, maps, targets, masks, mixed)['cfm']
    # Use identical antithetic samples for the live and detached endpoint losses.
    torch.manual_seed(300)
    live_loss = model.compute_cfm_loss(lq, hq, alpha, code, maps, targets, masks, mixed)['cfm']
    torch.random.set_rng_state(rng)
    full_grads = torch.autograd.grad(live_loss, parameters)
    detached_grads = torch.autograd.grad(detached_loss, parameters)
    offset = 0
    for block in model.blocks:
        count = len(tuple(block.parameters()))
        endpoint_grads = [a - b for a, b in zip(full_grads[offset:offset + count],
                                               detached_grads[offset:offset + count])]
        assert all(torch.isfinite(grad).all() for grad in endpoint_grads)
        assert sum(grad.square().sum() for grad in endpoint_grads) > 0
        offset += count

    # Train on the endpoint term alone, so velocity fitting cannot hide a
    # disconnected endpoint. Both regions must improve at every feature level.
    def region_errors(endpoints):
        return torch.stack([torch.stack([(z - target).permute(0, 2, 3, 1)[region].norm()
                                         for region in (obj, ~obj)])
                            for z, target in zip(endpoints, hq)])

    before = region_errors(units)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        endpoints = model.integrate_unit(lq, code, maps)
        endpoint_loss = .5 * torch.stack([(z - target).square().mean()
                                         for z, target in zip(endpoints, hq)]).mean()
        endpoint_loss.backward()
        for block in model.blocks:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
            assert sum(p.grad.square().sum() for p in block.parameters()) > 0
        optimizer.step()
    with torch.no_grad():
        after = region_errors(model.integrate_unit(lq, code, maps))
    assert (after < before).all(), (before, after)


@torch.no_grad()
def test_31_v7_bounded_transport_and_newborn_neutral_maha():
    torch.manual_seed(31)
    cfg = FlowTrajConfig()
    _, _, enc = synthetic_encoder()
    # Include low-energy tokens to exercise the RMS floor as well.
    enc['memory'] = enc['memory'].detach().clone()
    enc['memory'][:, ::2] *= .01
    tracks, _ = active_tracks(SelectiveKinematicSSM(), 2)
    maps = [torch.full((2, 1, int(h), int(w)), .8) for h, w in enc['spatial_shapes']]
    token_rms = enc['memory'].square().mean(-1).sqrt().clamp_min(.1)
    for mode in ('ssm_gated', 'const_gate'):
        tp_sft = TrajectoryFeatureTransporter(cfg.override(tpsft_mode=mode))
        assert torch.equal(tp_sft(enc, maps, tracks)['memory'], enc['memory'])
        for block in tp_sft.residuals:
            block[-1].weight.fill_(50.)
        delta = tp_sft(enc, maps, tracks)['memory'] - enc['memory']
        # The cap is per channel, so it also bounds each token's RMS.
        assert (delta.abs().amax(-1) <= .25 * token_rms + 1e-5).all()
        assert (delta.square().mean(-1).sqrt() <= .25 * token_rms + 1e-5).all()
        assert delta[enc['mask_flatten']].count_nonzero() == 0
        for shape, start in zip(enc['spatial_shapes'], enc['level_start_index']):
            assert delta[:, int(start):int(start + shape.prod())].count_nonzero() > 0

    pc = PredictiveCounterfactualVerifier(cfg, 4)
    ids = torch.randn(1, 4, 51)
    deg = torch.ones(1, 4)
    labels = torch.tensor([7, 3])
    # Compatible, incompatible, exactly on the gate, and a capped far competitor.
    d2 = torch.tensor([[[2., 10.], [18., 26.], [14., 22.], [18., 100.]]])
    assert torch.equal(pc.fuse_id_logits(ids, deg, d2, labels), ids)
    pc.beta_scale.weight.fill_(.01)
    beta = torch.nn.functional.softplus(torch.tensor(.4)) - math.log(2)
    fused = pc.fuse_id_logits(ids, deg, d2, labels)
    correction = fused - ids
    expected = -.5 * beta * torch.tensor([[[0., 8.], [4., 12.], [0., 8.], [4., 25.]]])
    assert torch.allclose(correction[..., labels], expected, atol=1e-6)
    untouched = torch.ones(51, dtype=torch.bool)
    untouched[labels] = False
    assert torch.equal(fused[..., untouched], ids[..., untouched])  # Includes newborn column 50.
    assert correction[0, 0, 7] == correction[0, 0, 50] == 0
    assert correction[0, 0, 3] < 0
    assert (correction[0, 1, labels] < correction[0, 1, 50]).all()
    # The implicit contiguous-label path must have the same neutral newborn.
    compact_ids = torch.zeros(1, 4, 3)
    compact = pc.fuse_id_logits(compact_ids, deg, d2)
    assert torch.allclose(compact[..., :2], expected)
    assert compact[..., 2].count_nonzero() == 0

    boxes = torch.cat([tracks['mu'][:, :1],
                       torch.tensor([[[.99, .99, .01, .01]]]).expand(2, -1, -1)], 1)
    raw = torch.randn(2, 2, 4)
    initial = pc(enc, enc, boxes, raw, maps, tracks)
    assert torch.equal(initial['logits'], raw)
    assert initial['exclusive_prior'][..., 0].tolist() == [[1., 0.], [1., 0.]]
    assert initial['has_prior'].tolist() == [[1., 0.], [1., 0.]]
    for sign in (-1., 1.):
        for head in (pc.cf_head, pc.newborn_head):
            head[-1].weight.fill_(sign * 50.)
            head[-1].bias.fill_(sign * 1e6)
        result = pc(enc, enc, boxes, raw, maps, tracks)
        for key, query in (('delta_cf', 0), ('delta_nb', 1)):
            delta = result[key]
            assert torch.isfinite(delta).all() and (delta.abs() <= 1.5).all()
            assert (delta[:, query] == sign * 1.5).all()
            assert delta[:, 1 - query].count_nonzero() == 0

    concat = PredictiveCounterfactualVerifier(cfg.override(pcdev_mode='concat_score'), 4)
    assert torch.equal(concat(enc, enc, boxes, raw, maps, tracks)['logits'], raw)
    for sign in (-1., 1.):
        concat.concat_head[-1].weight.fill_(sign * 50.)
        concat.concat_head[-1].bias.fill_(sign * 1e6)
        result = concat(enc, enc, boxes, raw, maps, tracks)
        assert torch.isfinite(result['delta_cf']).all()
        assert (result['delta_cf'] == sign * 1.5).all()
        assert result['delta_nb'].count_nonzero() == 0


@torch.no_grad()
def test_32_v8_confirmed_trajectory_gate_blocks_one_hit_zombies(full_native, monkeypatch):
    torch.manual_seed(32)
    native, _ = full_native
    model = FlowTrajMOT(native, FlowTrajConfig(use_hq_teacher=False)).cpu().eval()
    for block in model.tp_sft.residuals:
        block[-1].weight.normal_(0, .005)
    model.pc_dev.beta_scale.weight.fill_(.05)
    model.pc_dev.cf_head[-1].bias.fill_(1.)
    tracker = FlowTrajRuntimeTracker(model, (64, 96))
    # Interleave tentative/confirmed labels so original and filtered indices differ.
    labels = torch.tensor([7, 3, 1, 9])
    boxes = torch.tensor([[.15, .15, .08, .08], [.4, .4, .12, .12],
                          [.8, .15, .08, .08], [.7, .7, .12, .12]])
    features = torch.randn(4, 256)
    for label, box, feature in zip(labels.tolist(), boxes, features):
        tracker.states[label] = model.ssm_predictor.new_state(box, feature)
        tracker.id_label_to_id[label] = label
        tracker.id_queue.add(label)
    tracker.next_id = 10
    tracker._update_trajectory_infos(boxes, features, labels)
    initial = dict(tracker.states)
    assert all(state.hit_count == 1 and state.vel.count_nonzero() == 0
               for state in initial.values())

    # Control observations and native ID preferences, while running real transport,
    # calibration, native decoding, ID fusion, assignment and SSM updates.
    observed_labels = [3, 9]
    forward_pred = model.detr.forward_pred
    native_decode = native.id_decoder.forward
    forward = model.forward
    decode_ids = model.decode_ids
    update_step = model.ssm_predictor.update_step
    calls, decoded, updates = [], [], []

    def detections(*args, **kwargs):
        out = forward_pred(*args, **kwargs)
        observed_boxes = torch.stack([initial[label].box for label in observed_labels]).clone()
        observed_boxes[:, 0] += .01
        return {**out, 'pred_logits': out['pred_logits'].new_full((1, 2, 4), 5.),
                'pred_boxes': observed_boxes[None], 'outputs': out['outputs'][:, :2]}

    def native_preferences(*args, **kwargs):
        logits, targets, masks = native_decode(*args, **kwargs)
        logits = torch.full_like(logits, -20.)
        for query, label in enumerate(observed_labels):
            logits[..., query, label] = 20.
        return logits, targets, masks

    def capture_forward(*args, **kwargs):
        out = forward(*args, **kwargs)
        calls.append((kwargs['pred_tracks'], out))
        return out

    def capture_decode(seq, deg, pred, track_labels):
        baseline = decode_ids(seq)[0]
        result = decode_ids(seq, deg, pred, track_labels)
        decoded.append((track_labels, baseline, result[0]))
        return result

    def capture_update(state, *args, **kwargs):
        updates.append((state, kwargs['predicted_hidden']))
        return update_step(state, *args, **kwargs)

    monkeypatch.setattr(model.detr, 'forward_pred', detections)
    monkeypatch.setattr(native.id_decoder, 'forward', native_preferences)
    monkeypatch.setattr(model, 'forward', capture_forward)
    monkeypatch.setattr(model, 'decode_ids', capture_decode)
    monkeypatch.setattr(model.ssm_predictor, 'update_step', capture_update)
    image = torch.randn(3, 64, 96)

    result = tracker.update(image)
    assert result['id'].tolist() == [3, 9]
    pred, out = calls[-1]
    assert pred is None
    assert tracker.last_diagnostics['transport_norm'] == 0.0
    assert all(evidence['delta_cf'].count_nonzero() == 0 for _, evidence in out['evidence'])
    track_labels, baseline, fused = decoded[-1]
    assert track_labels is None and torch.equal(fused, baseline)
    # The empty-prior fusion path is neutral even with a nonzero penalty weight.
    assert torch.equal(model.pc_dev.fuse_id_logits(
        baseline, torch.ones_like(baseline[..., 0]), baseline.new_empty(*baseline.shape[:-1], 0)), baseline)
    assert [tracker.states[label].hit_count for label in labels.tolist()] == [1, 2, 1, 2]
    assert all(torch.equal(hidden, state.hidden) for state, hidden in updates)
    for label in (7, 1):
        assert tracker.states[label].miss_count == 1
        assert torch.equal(tracker.states[label].box, initial[label].box)
        assert torch.equal(tracker.states[label].hidden, initial[label].hidden)

    before = dict(tracker.states)
    expected = model.ssm_predictor.predict_step([before[3], before[9]])
    observed_labels[:] = [7, 9]
    updates.clear()
    result = tracker.update(image)
    assert result['id'].tolist() == [7, 9]
    pred, _ = calls[-1]
    assert pred is not None and pred['mu'].shape[1] == 2
    assert all(torch.equal(pred[key], value) for key, value in expected.items())
    assert tracker.last_diagnostics['transport_norm'] > 0.0
    track_labels, baseline, fused = decoded[-1]
    assert track_labels.dtype == torch.long and track_labels.tolist() == [3, 9]
    assert torch.equal(fused[..., [7, 1, model.num_id_vocabulary]],
                       baseline[..., [7, 1, model.num_id_vocabulary]])
    assert (fused[..., 0, track_labels] < baseline[..., 0, track_labels]).all()
    assert [tracker.states[label].hit_count for label in labels.tolist()] == [2, 2, 1, 3]
    assert updates[0][0] is before[7] and torch.equal(updates[0][1], before[7].hidden)
    assert updates[1][0] is before[9] and torch.equal(updates[1][1], pred['hidden'][0, 1])
    for label, ci in ((1, None), (3, 0)):
        state, old = tracker.states[label], before[label]
        assert state.miss_count == old.miss_count + 1
        assert torch.equal(state.box, old.box if ci is None else pred['mu'][0, ci])
        assert torch.equal(state.hidden, old.hidden if ci is None else pred['hidden'][0, ci])


def test_33_v9_paired_extrapolation_and_confirmation_veto(full_native, monkeypatch):
    import udmot.flowtraj_mot.data_paired as paired
    from udmot.flowtraj_mot.pc_dev import mahalanobis_matrix

    cfg = FlowTrajConfig()
    assert (cfg.confirm_obs_thresh, cfg.tentative_max_jump, cfg.confirmed_max_d2) == (.45, .22, 49.)
    for options in (dict(confirm_obs_thresh=-.01), dict(confirm_obs_thresh=1.01),
                    dict(tentative_max_jump=0.), dict(tentative_max_jump=-.1),
                    dict(confirmed_max_d2=13.), dict(mahalanobis_gate=50.)):
        with pytest.raises(ValueError):
            FlowTrajConfig(**options)
    assert FlowTrajConfig(confirm_obs_thresh=0., confirmed_max_d2=14.).confirm_obs_thresh == 0.
    assert FlowTrajConfig(confirm_obs_thresh=1.).confirm_obs_thresh == 1.

    # Inspect the input to real attenuation, including clipping in both directions.
    hq_images = [Image.new('RGB', (12, 8), (100, 100, 100)) for _ in range(2)]
    lq_images = [Image.new('RGB', (12, 8), color) for color in ((120, 90, 240), (130, 80, 0))]
    annotations = [dict(bbox=torch.tensor([[2., 2., 4., 4.]]), category=torch.tensor([0]),
                        id=torch.tensor([1])) for _ in range(2)]
    lq, hq = (torch.stack([TF.to_tensor(im) for im in images]) for images in (lq_images, hq_images))
    geometry = dict(top=0, left=0, height=8, width=12, flip=False)
    augment = PairedGeometry((8, 12), use_linear_attenuation=True)
    attenuate = paired.attenuate
    inputs = []

    def capture_attenuation(value, valid, **kwargs):
        inputs.append(value.clone())
        assert valid.all() and kwargs['group'] == 2
        assert {k: v for k, v in kwargs.items() if k != 'generator'} == dict(
            prob=.45, gamma_min=.25, dark_prob=.3, beta_min=.002, linear=True, noise_max=1., group=2)
        return attenuate(value, valid, **kwargs)

    monkeypatch.setattr(paired, 'attenuate', capture_attenuation)
    clean = augment(lq_images, hq_images, annotations, geometry,
                    generator=torch.Generator().manual_seed(0), anchor_is_hq=[True, True])
    expected_rng = torch.Generator().manual_seed(0)
    assert torch.rand((), generator=expected_rng).item() < .55
    k = .25 + torch.rand((), generator=expected_rng).item()
    assert clean['extrapolation_k'] == k
    assert torch.equal(inputs[-1], (hq + (1. + k) * (lq - hq)).clamp(0., 1.))
    # The unclipped channels retain exactly the same residual multiplier per frame.
    ratio = (inputs[-1][:, :2] - hq[:, :2]) / (lq[:, :2] - hq[:, :2])
    assert torch.allclose(ratio, torch.full_like(ratio, 1. + k), atol=1e-6)
    expected_lq, expected_gamma = attenuate(inputs[-1], torch.ones(2, 8, 12, dtype=torch.bool),
        prob=.45, gamma_min=.25, dark_prob=.3, beta_min=.002, linear=True, noise_max=1.,
        group=2, generator=expected_rng)
    assert torch.equal(clean['lq'], TF.normalize(expected_lq, [.485, .456, .406], [.229, .224, .225]))
    assert torch.equal(clean['attenuation_gamma'], expected_gamma)
    for flags in ([False, False], [True, False], [True], None):
        rng = torch.Generator().manual_seed(0)
        fallback = augment(lq_images, hq_images, annotations, geometry, generator=rng, anchor_is_hq=flags)
        assert fallback['extrapolation_k'] == 0. and torch.equal(inputs[-1], lq)
        assert torch.equal(clean['hq'], fallback['hq'])
        for a, b in zip(clean['targets'], fallback['targets']):
            assert all(torch.equal(a[key], b[key]) for key in a)
        # Skipped anchors consume no residual-extrapolation random draws.
        reference_rng = torch.Generator().manual_seed(0)
        attenuate(lq, torch.ones(2, 8, 12, dtype=torch.bool), prob=.45, gamma_min=.25,
                  dark_prob=.3, beta_min=.002, linear=True, noise_max=1., group=2, generator=reference_rng)
        assert torch.equal(rng.get_state(), reference_rng.get_state())
    skipped = augment(lq_images, hq_images, annotations, geometry,
                      generator=torch.Generator().manual_seed(1), anchor_is_hq=True)
    assert skipped['extrapolation_k'] == 0. and torch.equal(inputs[-1], lq)
    legacy = PairedGeometry((8, 12))
    before = len(inputs)
    default = legacy(lq_images, hq_images, annotations, geometry)
    rng = torch.Generator().manual_seed(0)
    state = rng.get_state().clone()
    flagged = legacy(lq_images, hq_images, annotations, geometry, generator=rng, anchor_is_hq=True)
    assert torch.equal(flagged['lq'], default['lq']) and torch.equal(flagged['hq'], default['hq'])
    assert flagged.keys() == default.keys() and len(inputs) == before
    assert torch.equal(rng.get_state(), state)

    torch.manual_seed(33)
    native, _ = full_native
    model = FlowTrajMOT(copy.deepcopy(native), FlowTrajConfig(use_hq_teacher=False,
                                                           counterfactual_ghost_prob=1.)).cpu().eval()
    image = torch.randn(1, 3, 64, 96)
    context = model.encode_observation(image)
    origin = torch.tensor([.15, .4, .04, .06])
    nearby, distant = origin + torch.tensor([.01, 0., 0., 0.]), origin + torch.tensor([.60, 0., 0., 0.])
    label = 7
    observation = {}

    def detections(*args, **kwargs):
        return dict(pred_boxes=observation['boxes'][None],
                    pred_logits=torch.logit(observation['scores'])[None, :, None],
                    raw_logits=torch.logit(observation['raw_scores'])[None, :, None],
                    outputs=torch.zeros(1, len(observation['boxes']), 256),
                    local_deg=torch.zeros(1, len(observation['boxes'])),
                    context={**context, 'enc_trans': context['enc_rect']})

    def prefer_existing(seq, *args):
        logits = torch.full((*seq['unknown_boxes'].shape[:-1], model.num_id_vocabulary + 1), -20.)
        logits[..., label] = 20.
        return logits, None, None

    monkeypatch.setattr(model, 'forward', detections)
    monkeypatch.setattr(model, 'decode_ids', prefer_existing)

    def seeded_tracker(protocol, hits=1):
        tracker = FlowTrajRuntimeTracker(model, (64, 96))
        tracker.assignment_protocol = protocol
        feature = torch.randn(256)
        tracker.states[label] = replace(model.ssm_predictor.new_state(origin, feature), hit_count=hits)
        tracker.id_label_to_id[label] = label
        tracker.id_queue.add(label)
        tracker.next_id = label + 1
        tracker._update_trajectory_infos(origin[None], feature[None], torch.tensor([label]))
        return tracker

    for protocol in ('object-max', 'hungarian', 'id-max'):
        observation.update(boxes=distant[None], scores=torch.tensor([.5]), raw_scores=torch.tensor([.99]))
        tracker = seeded_tracker(protocol)
        assert tracker.update(image)['id'].numel() == 0
        assert tracker.states[label].hit_count == 1 and tracker.states[label].miss_count == 1
        assert torch.equal(tracker.states[label].box, origin)
        # A confirmed track also cannot be hijacked outside its Mahalanobis gate.
        tracker = seeded_tracker(protocol, hits=2)
        pred = model.ssm_predictor.predict_step([tracker.states[label]])
        assert mahalanobis_matrix(distant[None, None], pred).item() > cfg.confirmed_max_d2
        assert tracker.update(image)['id'].numel() == 0
        assert tracker.states[label].hit_count == 2
        for raw_score, expected_hits in ((.35, 1), (.5, 2), (.8, 2)):
            tracker = seeded_tracker(protocol)
            # First query fails DET_THRESH, second fails NEWBORN_THRESH after
            # its teleport is vetoed. The surviving raw score must stay aligned.
            observation.update(boxes=torch.stack([origin, distant, nearby]),
                               scores=torch.tensor([.2, .5, .8]), raw_scores=torch.tensor([.99, .99, raw_score]))
            assert tracker.update(image)['id'].tolist() == [label]
            assert tracker.states[label].hit_count == expected_hits
            assert torch.equal(tracker.states[label].box, nearby)
            assert tracker.states[label].miss_count == 0

    # Nonzero transport with a zero verifier head isolates the new regularizer's
    # gate gradients from classification gradients, using real encoder/SSM graphs.
    with torch.no_grad():
        for block in model.tp_sft.residuals:
            block[-1].bias.fill_(.05)
    pred, _ = active_tracks(model.ssm_predictor)
    captured = {}

    def capture_evidence(module, args, result):
        captured.update(evidence=result, ghost=args[5])

    hook = model.pc_dev.register_forward_hook(capture_evidence)
    model.zero_grad(set_to_none=True)
    loss, stats, _ = ghost_objective(model, context, pred, [dict(boxes=origin[None])],
                                    generator=torch.Generator().manual_seed(33))
    hook.remove()
    evidence, ghost = captured['evidence'], captured['ghost']
    valid = ghost['valid']
    assert stats['count'] == 2 and stats['max_iou'] < .05
    assert torch.equal(ghost['proto'][0, 0], pred['proto'][0, 0])
    expected_proto = torch.nn.functional.normalize(
        sample_box_features(context['enc_rect'], ghost['mu']).detach()[0, 1], dim=-1, eps=1e-6)
    assert torch.allclose(ghost['proto'][0, 1], expected_proto)
    transport_reg = .20 * ((1. - evidence['local_deg'][valid].detach()).clamp(0., 1.) *
                          (evidence['z_joint'][valid] - evidence['z_obs'][valid]).norm(dim=-1)).mean()
    assert torch.isfinite(loss) and transport_reg > 0
    gates = list(model.tp_sft.gates.parameters())
    reg_grad = torch.autograd.grad(transport_reg, gates, retain_graph=True)
    total_grad = torch.autograd.grad(loss, gates, retain_graph=True)
    assert all(torch.isfinite(g).all() for g in reg_grad)
    assert sum(g.abs().sum() for g in reg_grad) > 0
    assert all(torch.equal(a, b) for a, b in zip(reg_grad, total_grad))
    loss.backward()
    assert all(p.grad is None for module in (model.native, model.clfr, model.degradation_probe,
                                             model.ssm_predictor) for p in module.parameters())
    assert sum(p.grad.abs().sum() for p in gates) > 0
    assert (model.pc_dev.cf_head[-1].bias.grad >= 0).all()
    assert (model.pc_dev.cf_head[-1].bias.grad > 0).any()

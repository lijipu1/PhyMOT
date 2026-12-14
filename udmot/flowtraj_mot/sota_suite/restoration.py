"""Frozen official DiffUIE with explicit offline runtime assets."""
import os
import sys
import importlib
import importlib.util
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from .paths import NULL_EMBEDDING, ROOT, SD_TURBO, STAGE1, STAGE2


@dataclass(frozen=True)
class RestoreAssets:
    sd_turbo: Path = SD_TURBO
    stage1: Path = STAGE1
    stage2: Path = STAGE2
    null_embedding: Path = NULL_EMBEDDING

    def validate(self):
        for name in ('sd_turbo', 'stage1', 'stage2', 'null_embedding'):
            path = Path(getattr(self, name))
            if not (path.is_dir() if name == 'sd_turbo' else path.is_file()):
                raise FileNotFoundError(path)
        for relative in ('model_index.json', 'vae/config.json', 'unet/config.json', 'scheduler/scheduler_config.json'):
            if not (self.sd_turbo / relative).is_file():
                raise FileNotFoundError(self.sd_turbo / relative)
        for folder in ('vae', 'unet'):
            if not any((self.sd_turbo / folder).glob('*.safetensors')) and not any((self.sd_turbo / folder).glob('*.bin')):
                raise FileNotFoundError(f'Missing local weights: {self.sd_turbo / folder}')
        return self

    def resolve(self, identifier):
        if str(identifier) == 'stabilityai/sd-turbo':
            return str(self.sd_turbo.resolve())
        if Path(identifier).name == 'sd_null_emb.pt':
            return str(self.null_embedding.resolve())
        return str(identifier)


@contextmanager
def offline_assets(assets):
    """Scoped environment redirection, before importing diffusers/HuggingFace."""
    assets.validate()
    values = dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                  UNIRESTORE_SD_TURBO_PATH=str(assets.sd_turbo.resolve()))
    with patch.dict(os.environ, values):
        yield assets


def _load_subset(module, state, prefix):
    subset = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not subset:
        raise ValueError(f'Checkpoint has no {prefix} tensors')
    module.load_state_dict(subset, strict=True)


def load_diffuie_module():
    """Namespace-isolate UniRestore from MOTIP's unrelated top-level modules."""
    name = '_sota_unirestore_diffuie'
    if name not in sys.modules:
        spec = importlib.util.spec_from_loader(name, loader=None, is_package=True)
        module = importlib.util.module_from_spec(spec)
        module.__path__ = [str(ROOT / 'vendor/UniRestore-main/src/modules/diffuie')]
        sys.modules[name] = module
    return importlib.import_module(name + '.unifie')


def build_restorer(assets=RestoreAssets(), device='cpu'):
    import torch
    with offline_assets(assets):
        unifie = load_diffuie_module()
        DiffUIE = unifie.DiffUIE
        original_load = torch.load

        def runtime_load(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)) and Path(path).name == 'sd_null_emb.pt':
                path = assets.null_embedding
            return original_load(path, *args, **kwargs)

        # The local vendor already passes local_files_only=True at all four calls.
        # Patching its resolver also prevents snapshot_download if already imported.
        with patch.object(unifie, 'resolve_sd_turbo_path', lambda: str(assets.sd_turbo.resolve())), \
                patch.object(torch, 'load', runtime_load):
            model = DiffUIE(frenc={'type': 'CFRM', 'train': False},
                            cnet={'type': 'scedit', 'train': False, 'num_inference_steps': 1},
                            tedit={'type': 'TFA', 'task': ['ir'], 'prompt_len': 1,
                                   'train': False, 'min_input_size': 512})
        state = original_load(assets.stage1, map_location='cpu', weights_only=False)['state_dict']
        _load_subset(model.ae.vae.encoder.fr_blocks, state, 'model.ae.vae.encoder.fr_blocks.')
        _load_subset(model.controller, state, 'model.controller.')
        _load_subset(model.base_model.csc_editors, state, 'model.base_model.csc_editors.')
        del state
        state = original_load(assets.stage2, map_location='cpu', weights_only=False)['state_dict']
        model.ae.vae.decoder.task_prompts.load_state_dict({'ir': state['model.ae.vae.decoder.task_prompts.ir']}, strict=True)
        _load_subset(model.ae.vae.decoder.task_editors, state, 'model.ae.vae.decoder.task_editors.')
        del state
    return model.requires_grad_(False).eval().to(device)


def restoration_size(hw, max_long_edge):
    h, w = hw
    scale = min(1., max_long_edge / max(h, w))
    return max(64, round(h * scale)), max(64, round(w * scale))


def restore_batch(model, images, device, max_long_edge=768, precision='fp32'):
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import to_tensor
    frames = torch.stack([to_tensor(image) for image in images]).to(device)
    size = restoration_size(frames.shape[-2:], max_long_edge)
    frames = F.interpolate(frames, size, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
    with torch.inference_mode(), torch.autocast(device_type=torch.device(device).type, dtype=torch.float16,
                                               enabled=precision == 'fp16' and str(device).startswith('cuda')):
        restored = model(frames, 'ir')
    if not torch.isfinite(restored).all():
        raise FloatingPointError('DiffUIE returned non-finite pixels; retry with --precision fp32')
    return restored.float().clamp(0, 1)

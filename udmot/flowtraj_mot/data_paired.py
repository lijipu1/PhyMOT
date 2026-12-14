"""Native CARLA anchor paths, clip-synchronous geometry, LQ-only photometry."""
from pathlib import Path
import random
import hashlib
import bisect
from udm import attenuate, extrapolate
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import functional as TF
from data.carla import CARLAAllViews, CARLAFixed4

DATASETS = {'CARLAAllViews': CARLAAllViews, 'CARLAFixed4': CARLAFixed4}


class PairedGeometry:
    def __init__(self, size=(128, 192), flip_prob=.5, crop_fraction=(.8, 1.), lq_brightness=0.,
                 short_sizes=(480, 512, 544, 576, 608, 640), max_size=1088, use_linear_attenuation=False):
        self.size = None if size is None else tuple(size)
        self.short_sizes, self.max_size = tuple(short_sizes), max_size
        self.use_linear_attenuation = use_linear_attenuation
        self.flip_prob = flip_prob
        self.crop_fraction = crop_fraction
        self.lq_brightness = lq_brightness

    def __call__(self, lq_images, hq_images, annotations, geometry=None, rng=None, generator=None, *, seed=0, step=0,
                 anchor_is_hq=None):
        # Even direct/legacy calls use private RNGs. The Stage 1 path supplies
        # its existing step-derived streams, without any extra random draws.
        rng = random.Random(step_seed(seed, step, 'geometry')) if rng is None else rng
        if generator is None:
            generator = torch.Generator(device='cpu').manual_seed(step_seed(seed, step, 'attenuation'))
        if len(lq_images) != len(hq_images) or not lq_images:
            raise ValueError('One aligned HQ image is required for every LQ frame')
        w, h = lq_images[0].size
        if any(im.size != (w, h) for im in lq_images + hq_images):
            raise ValueError('Paired images must have identical source geometry')
        if geometry is None:
            f = rng.uniform(*self.crop_fraction)
            ch, cw = max(1, round(h * f)), max(1, round(w * f))
            geometry = dict(top=rng.randint(0, h - ch), left=rng.randint(0, w - cw),
                            height=ch, width=cw, flip=rng.random() < self.flip_prob)
        g = dict(geometry)
        size = self.size
        if size is None:
            short = rng.choice(self.short_sizes)
            height, width = g['height'], g['width']
            short = min(short, int(self.max_size * min(height, width) / max(height, width)))
            size = ((short, int(short * width / height)) if height <= width else
                    (int(short * height / width), short))
        g['resize_hw'] = list(size)
        def transform(im, lq):
            im = TF.crop(im, g['top'], g['left'], g['height'], g['width'])
            if g['flip']:
                im = TF.hflip(im)
            im = TF.resize(im, list(size))
            if lq and self.lq_brightness:
                im = TF.adjust_brightness(im, rng.uniform(1 - self.lq_brightness, 1 + self.lq_brightness))
            return TF.to_tensor(im)
        lq = torch.stack([transform(im, True) for im in lq_images])
        hq = torch.stack([transform(im, False) for im in hq_images])
        attenuation_gamma = None
        extrapolation_k = 0.0
        if self.use_linear_attenuation:
            clean_anchor = (anchor_is_hq is True or
                            (isinstance(anchor_is_hq, (list, tuple)) and
                             len(anchor_is_hq) == len(lq_images) and all(anchor_is_hq)))
            if clean_anchor:
                do_extrap = torch.rand((), generator=generator).item() < 0.55
                extrapolation_k = 0.25 + torch.rand((), generator=generator).item() if do_extrap else 0.0
                if do_extrap:
                    lq = (hq + (1.0 + extrapolation_k) * (lq - hq)).clamp(0.0, 1.0)
            valid = torch.ones(lq.shape[0], *lq.shape[-2:], dtype=torch.bool)
            lq, attenuation_gamma = attenuate(lq, valid, prob=.45, gamma_min=.25, dark_prob=.3,
                                              beta_min=.002, linear=True, noise_max=1.,
                                              group=len(lq_images), generator=generator)
        lq = TF.normalize(lq, [.485, .456, .406], [.229, .224, .225])
        hq = TF.normalize(hq, [.485, .456, .406], [.229, .224, .225])
        targets = []
        for ann in annotations:
            box = ann['bbox'].clone()  # Native CARLA annotations are absolute xywh.
            box[:, 2:] += box[:, :2]
            box -= box.new_tensor([g['left'], g['top']] * 2)
            box[:, 0::2].clamp_(0, g['width'])
            box[:, 1::2].clamp_(0, g['height'])
            keep = (box[:, 2:] > box[:, :2]).all(-1)
            box = box[keep]
            if g['flip']:
                box[:, [0, 2]] = g['width'] - box[:, [2, 0]]
            box = torch.cat([(box[:, :2] + box[:, 2:]) / 2, box[:, 2:] - box[:, :2]], -1)
            box /= box.new_tensor([g['width'], g['height']] * 2)
            targets.append(dict(boxes=box, labels=ann['category'][keep].clone(), ids=ann['id'][keep].clone()))
        result = dict(lq=lq, hq=hq, targets=targets, geometry=g, attenuation_gamma=attenuation_gamma)
        if self.use_linear_attenuation:
            result['extrapolation_k'] = extrapolation_k
        return result


class PairedCarlaDataset(Dataset):
    def __init__(self, data_root, dataset='CARLAAllViews', split='train', clip_length=4,
                 transform=None, sequence=None, stride=1, frame_interval=1):
        self.native = DATASETS[dataset](str(data_root), split, load_annotation=True)
        self.transform = transform or PairedGeometry()
        self.clip_length = clip_length
        self.frame_interval = frame_interval
        self.span = (clip_length - 1) * frame_interval + 1
        if clip_length < 1 or stride < 1 or frame_interval < 1:
            raise ValueError('clip_length and stride must be positive')
        names = [sequence] if sequence else sorted(self.native.image_paths)
        self.index = [(name, t) for name in names
                      for t in range(0, len(self.native.image_paths[name]) - self.span + 1, stride)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        return self.get_clip(index)

    def get_clip(self, index, rng=None, generator=None):
        seq, start = self.index[index]
        indices = list(range(start, start + self.span, self.frame_interval))
        lq_paths = [self.native.image_paths[seq][i] for i in indices]
        hq_paths = [self.native.anchor_paths[seq][i] for i in indices]
        anchor_flags = ['hq' in Path(p).parts for p in hq_paths]
        def read(paths):
            images = []
            for path in paths:
                with Image.open(path) as im:
                    images.append(im.convert('RGB'))
            return images
        kwargs = {} if rng is None else dict(rng=rng, generator=generator)
        if isinstance(self.transform, PairedGeometry):
            kwargs['anchor_is_hq'] = anchor_flags
        result = self.transform(read(lq_paths), read(hq_paths), [self.native.annotations[seq][i] for i in indices], **kwargs)
        result.update(sequence=seq, start=start, frame_indices=indices, frame_interval=self.frame_interval, lq_paths=lq_paths, hq_paths=hq_paths,
                      anchor_is_hq=anchor_flags)
        return result


class PairedJointCarlaDataset(Dataset):
    """Concatenated CARLA sources with true interval sampling and shared geometry."""
    def __init__(self, data_root, split='train', clip_length=12, frame_interval=2,
                 transform=None, short_sizes=(480, 512, 544, 576, 608, 640), max_size=1088,
                 random_crop=False, use_linear_attenuation=True):
        transform = transform or PairedGeometry(size=None, short_sizes=short_sizes, max_size=max_size,
                                                crop_fraction=(.8, 1.) if random_crop else (1., 1.),
                                                use_linear_attenuation=use_linear_attenuation)
        self.datasets = [PairedCarlaDataset(data_root, name, split, clip_length, transform,
                                           frame_interval=frame_interval) for name in DATASETS]
        self.cumulative = []
        for dataset in self.datasets:
            self.cumulative.append(len(dataset) + (self.cumulative[-1] if self.cumulative else 0))
        if not self.cumulative[-1]:
            raise ValueError('No sequences span the requested clip_length/frame_interval')

    def __len__(self):
        return self.cumulative[-1]

    def __getitem__(self, index):
        return self.get_clip(index)

    def get_clip(self, index, rng=None, generator=None):
        if not 0 <= index < len(self):
            raise IndexError(index)
        source = bisect.bisect_right(self.cumulative, index)
        local = index - (self.cumulative[source - 1] if source else 0)
        clip = self.datasets[source].get_clip(local, rng, generator)
        clip['dataset'] = tuple(DATASETS)[source]
        return clip


def step_seed(seed, step, stream='data'):
    if step < 0:
        raise ValueError('step must be nonnegative')
    digest = hashlib.blake2b(f'{seed}:{step}:{stream}'.encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'little') % (2**63 - 1)


def get_deterministic_clip(dataset, seed, step):
    """Independent RNGs; never read or mutate model/global Python or Torch RNG."""
    rng = random.Random(step_seed(seed, step, 'geometry'))
    generator = torch.Generator(device='cpu').manual_seed(step_seed(seed, step, 'attenuation'))
    index = rng.randrange(len(dataset))
    clip = dataset.get_clip(index, rng=rng, generator=generator)
    clip.update(pair_seed=int(seed), pair_step=int(step), dataset_index=index)
    return clip

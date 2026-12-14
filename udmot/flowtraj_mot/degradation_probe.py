"""Label-free, mask-aware physical degradation statistics and learned descriptor."""
import torch
from torch import nn
import torch.nn.functional as F


class SeparableConv(nn.Sequential):
    def __init__(self, cin, cout, groups=8):
        super().__init__(nn.Conv2d(cin, cin, 3, padding=1, groups=cin),
                         nn.Conv2d(cin, cout, 1), nn.GroupNorm(groups, cout), nn.SiLU())


class MagPreservingSepConv(nn.Sequential):
    """Keep absolute physical amplitude; no per-image normalization."""
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cin, 3, padding=1, groups=cin),
                         nn.Conv2d(cin, cout, 1), nn.SiLU())
        for layer in self:
            if isinstance(layer, nn.Conv2d) and layer.bias is not None:
                nn.init.zeros_(layer.bias)


class PhysicalDegradationProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(MagPreservingSepConv(4, 32), MagPreservingSepConv(32, 48), MagPreservingSepConv(48, 64))
        self.alpha_head = nn.Linear(72, 1)
        nn.init.zeros_(self.alpha_head.weight)
        nn.init.zeros_(self.alpha_head.bias)
        self.code_head = nn.Linear(72, 64)
        self.map_head = nn.Conv2d(68, 1, 1)
        nn.init.zeros_(self.map_head.weight)
        nn.init.zeros_(self.map_head.bias)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.register_buffer('sobel', torch.tensor([[[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                                  [[-1., -2, -1], [0, 0, 0], [1, 2, 1]]]).unsqueeze(1) / 8)

    def physical_features(self, images, padding_mask):
        rgb = (images * self.std + self.mean).clamp(0, 1)
        lum = (rgb * rgb.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        valid = (~padding_mask[:, None]).to(lum.dtype)
        denom = F.avg_pool2d(valid, 7, 1, 3).clamp_min(1e-6)
        avg = lambda x: F.avg_pool2d(x * valid, 7, 1, 3) / denom
        mu = avg(lum)
        std = (avg(lum.square()) - mu.square()).clamp_min(0).add(1e-6).sqrt()
        grad = F.conv2d(lum * valid, self.sobel, padding=1).square().sum(1, keepdim=True).add(1e-6).sqrt()
        contrast_loss = torch.sigmoid((-torch.log(std.clamp_min(1e-4)) - 3.6) * 1.5)
        grad_loss = torch.sigmoid((-torch.log(avg(grad).clamp_min(1e-4)) - 4.1) * 1.5)
        dark_loss = torch.sigmoid((0.08 - mu) * 25.0)
        return torch.cat([mu, contrast_loss, grad_loss, dark_loss], dim=1) * valid

    def forward(self, images, padding_mask, spatial_shapes):
        valid = (~padding_mask[:, None]).to(images.dtype)
        phys = self.physical_features(images, padding_mask)
        features = self.cnn(phys) * valid
        count = valid.sum((2, 3)).clamp_min(1)
        pooled = features.sum((2, 3)) / count
        phys_mean = phys.sum((2, 3)) / count
        variance = ((phys - phys_mean[:, :, None, None]).square() * valid).sum((2, 3)) / count
        phys_std = variance.clamp_min(1e-12).sqrt()
        descriptor = torch.cat([pooled, phys_mean, phys_std], dim=1)
        maps = []
        phys_score = torch.maximum(0.5 * (phys[:, 1:2] + phys[:, 2:3]), phys[:, 3:4])
        mean_score = torch.maximum(0.5 * (phys_mean[:, 1:2] + phys_mean[:, 2:3]), phys_mean[:, 3:4])
        dense = torch.sigmoid(6.0 * (phys_score - 0.72) + 4.0 * self.map_head(torch.cat([features, phys], dim=1)))
        alpha = torch.sigmoid(6.0 * (mean_score - 0.72) + 4.0 * self.alpha_head(descriptor))
        for size in spatial_shapes:
            size = tuple(int(x) for x in size)
            mask = F.interpolate(padding_mask[:, None].float(), size, mode='nearest').bool()
            maps.append(F.interpolate(dense, size, mode='bilinear', align_corners=False).masked_fill(mask, 0))
        return alpha, self.code_head(descriptor), maps

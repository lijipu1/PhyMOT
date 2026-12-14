"""Instance-local CPU attention adapter. No changes to the native source/globals."""
import torch
from models.ops.modules.ms_deform_attn import MSDeformAttn
from models.ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch


class DeviceAwareMSDeformAttn(MSDeformAttn):
    def forward(self, query, reference_points, input_flatten, input_spatial_shapes,
                input_level_start_index, input_padding_mask=None):
        if query.is_cuda:
            return super().forward(query, reference_points, input_flatten, input_spatial_shapes,
                                   input_level_start_index, input_padding_mask)
        batch, nq, _ = query.shape
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], 0.)
        value = value.reshape(batch, -1, self.n_heads, self.d_model // self.n_heads)
        offsets = self.sampling_offsets(query).reshape(batch, nq, self.n_heads, self.n_levels, self.n_points, 2)
        attn = self.attention_weights(query).reshape(batch, nq, self.n_heads, -1).softmax(-1)
        attn = attn.reshape(batch, nq, self.n_heads, self.n_levels, self.n_points)
        if reference_points.shape[-1] == 2:
            scale = input_spatial_shapes[:, [1, 0]]
            locations = reference_points[:, :, None, :, None] + offsets / scale[None, None, None, :, None]
        elif reference_points.shape[-1] == 4:
            locations = (reference_points[:, :, None, :, None, :2] + offsets / self.n_points
                         * reference_points[:, :, None, :, None, 2:] * .5)
        else:
            raise ValueError('Reference points must have 2 or 4 coordinates')
        dtype = value.dtype
        if dtype in (torch.float16, torch.bfloat16):
            value, locations, attn = value.float(), locations.float(), attn.float()
        out = ms_deform_attn_core_pytorch(value, input_spatial_shapes, locations, attn)
        return self.output_proj(out.to(dtype))


def install_cpu_attention(model):
    # Class substitution preserves the original Parameter objects and state_dict names.
    for module in model.modules():
        if type(module) is MSDeformAttn:
            module.__class__ = DeviceAwareMSDeformAttn
    return model

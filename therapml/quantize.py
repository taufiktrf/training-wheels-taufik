import copy
import torch
import torch.nn as nn


def quantize_int8(weight):
    abs_max = weight.abs().max()
    scale = abs_max / 127 if abs_max != 0 else torch.tensor(1.0)
    scale = scale.float()
    w_q = torch.round(weight / scale).clamp(-127, 127).to(torch.int8)
    return w_q, scale


def dequantize_int8(w_q, scale):
    return w_q.float() * scale


class QuantizedLinear(nn.Module):
    """Stores weights as int8."""

    def __init__(self, w_q, scale):
        super().__init__()
        self.register_buffer("w_q", w_q)
        self.register_buffer("scale", scale)

    @property
    def weight(self):
        return dequantize_int8(self.w_q, self.scale)

    def forward(self, x):
        return x @ self.weight.T


class QuantizedEmbedding(nn.Module):
    """Stores weights as int8."""

    def __init__(self, w_q, scale):
        super().__init__()
        self.register_buffer("w_q", w_q)
        self.register_buffer("scale", scale)

    @property
    def weight(self):
        return dequantize_int8(self.w_q, self.scale)

    def forward(self, idx):
        return dequantize_int8(self.w_q, self.scale)[idx]


def quantize_model_int8(model):
    qmodel = copy.deepcopy(model)

    # quantize token embeddings
    w_q, scale = quantize_int8(qmodel.token_embeddings.weight.data)
    qmodel.token_embeddings = QuantizedEmbedding(w_q, scale)

    # quantize lm_head (tied = share the same QuantizedEmbedding's buffers)
    if qmodel.tie_weights:
        qmodel.lm_head = QuantizedLinear(
            qmodel.token_embeddings.w_q, qmodel.token_embeddings.scale
        )
    else:
        w_q, scale = quantize_int8(qmodel.lm_head.weight.data)
        qmodel.lm_head = QuantizedLinear(w_q, scale)

    # quantize transformer layers
    for layer in qmodel.layers:
        for name in ["q_proj", "k_proj", "v_proj", "output_proj"]:
            orig = getattr(layer.attn, name)
            w_q, scale = quantize_int8(orig.weight.data)
            setattr(layer.attn, name, QuantizedLinear(w_q, scale))

        for name in ["w1", "w2", "w3"]:
            orig = getattr(layer.ffn, name)
            w_q, scale = quantize_int8(orig.weight.data)
            setattr(layer.ffn, name, QuantizedLinear(w_q, scale))

    return qmodel

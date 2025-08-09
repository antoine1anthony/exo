from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.cache import KVCache
from mlx_lm.models.deepseek_v3 import (
    ModelArgs as V3ModelArgs,
    DeepseekV3DecoderLayer,
)
from .base import IdentityBlock
from exo.inference.shard import Shard


@dataclass
class ModelArgs(V3ModelArgs):
    shard: Shard = field(default_factory=lambda: Shard("", 0, 0, 0))

    def __post_init__(self):
        # Accept dict shard from config and convert into Shard
        if isinstance(self.shard, Shard):
            return
        if not isinstance(self.shard, dict):
            raise TypeError(
                f"Expected shard to be a Shard instance or a dict, got {type(self.shard)} instead")
        self.shard = Shard(**self.shard)

        # Ensure head dimension attributes exist for DeepSeekV3 attention
        # GPT-OSS configs usually specify `head_dim` and not the V3 split dims
        if not hasattr(self, 'qk_nope_head_dim'):
            setattr(self, 'qk_nope_head_dim', 0)
        if not hasattr(self, 'qk_rope_head_dim'):
            # Fallback to provided head_dim if present, else derive from hidden_size/num_heads
            hd = getattr(self, 'head_dim', None)
            if hd is None and getattr(self, 'hidden_size', None) and getattr(self, 'num_attention_heads', None):
                hd = self.hidden_size // self.num_attention_heads
            setattr(self, 'qk_rope_head_dim', hd or 64)
        if not hasattr(self, 'v_head_dim'):
            setattr(self, 'v_head_dim', getattr(self, 'qk_rope_head_dim'))


class GPTOSSModel(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.args = config
        self.num_hidden_layers = config.num_hidden_layers
        self.vocab_size = config.vocab_size
        if self.args.shard.is_first_layer():
            self.embed_tokens = nn.Embedding(
                config.vocab_size, config.hidden_size)

        self.layers = []
        for i in range(self.num_hidden_layers):
            if self.args.shard.start_layer <= i <= self.args.shard.end_layer:
                self.layers.append(DeepseekV3DecoderLayer(config, i))
            else:
                self.layers.append(IdentityBlock())

        if self.args.shard.is_last_layer():
            self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        if self.args.shard.is_first_layer():
            h = self.embed_tokens(x)
        else:
            h = x

        mask = None
        T = h.shape[1]
        if T > 1:
            mask = nn.MultiHeadAttention.create_additive_causal_mask(T)
            mask = mask.astype(h.dtype)

        if cache is None:
            cache = [None]*len(self.layers)

        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)

        if self.args.shard.is_last_layer():
            h = self.norm(h)
        return h


class Model(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.args = config
        self.model_type = "gpt_oss"
        self.model = GPTOSSModel(config)
        if self.args.shard.is_last_layer():
            self.lm_head = nn.Linear(
                config.hidden_size, config.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[KVCache] = None,
    ):
        out = self.model(inputs, cache)
        if self.args.shard.is_last_layer():
            return self.lm_head(out)
        return out

    def sanitize(self, weights):
        """
        Adapt GPT-OSS exported parameter names into the structure expected by our
        DeepSeekV3-style decoder blocks. Also drop unsupported keys (e.g., singular
        biases, router params, sinks) that don't exist in our modules.
        """
        shard_state_dict = {}

        # First, select weights for our shard
        for key, value in weights.items():
            # drop unsupported artifacts early
            if key.endswith(".bias") or ".sinks" in key:
                continue
            if ".mlp.router." in key:
                continue

            if key.startswith('model.layers.'):
                layer_num = int(key.split('.')[2])
                if self.args.shard.start_layer <= layer_num <= self.args.shard.end_layer:
                    shard_state_dict[key] = value
            elif self.args.shard.is_first_layer() and key.startswith('model.embed_tokens'):
                shard_state_dict[key] = value
            elif self.args.shard.is_last_layer() and (key.startswith('model.norm') or key.startswith('lm_head')):
                shard_state_dict[key] = value

        # Merge per-expert MLP tensors into switch_mlp.* stacks expected by DeepSeekV3
        for l in range(self.args.num_hidden_layers):
            prefix = f"model.layers.{l}"
            for m in ["gate_proj", "down_proj", "up_proj"]:
                for k in ["weight", "scales", "biases"]:
                    expert_key = f"{prefix}.mlp.experts.0.{m}.{k}"
                    if expert_key in shard_state_dict:
                        to_join = []
                        # Some exports include up to num_local_experts; we use n_routed_experts
                        for e in range(getattr(self.args, 'n_routed_experts', 4)):
                            ek = f"{prefix}.mlp.experts.{e}.{m}.{k}"
                            if ek in shard_state_dict:
                                to_join.append(shard_state_dict.pop(ek))
                        if to_join:
                            shard_state_dict[f"{prefix}.mlp.switch_mlp.{m}.{k}"] = mx.stack(
                                to_join)

        return shard_state_dict

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self):
        return (
            self.args.qk_nope_head_dim + self.args.qk_rope_head_dim,
            self.args.v_head_dim,
        )

    @property
    def n_kv_heads(self):
        return self.args.num_key_value_heads

import math
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import checkpoint_policies as cpp


@dataclass
class ModelConfig:
    num_hidden_layers: int = 36
    num_experts: int = 128
    experts_per_token: int = 4
    vocab_size: int = 201088
    hidden_size: int = 2880
    intermediate_size: int = 2880
    swiglu_limit: float = 7.0
    head_dim: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    sliding_window: int = 128
    initial_context_length: int = 4096
    rope_theta: float = 150000.0
    rope_scaling_factor: float = 32.0
    rope_ntk_alpha: float = 1.0
    rope_ntk_beta: float = 32.0
    causal: bool = True
    learning_rate: float = 1e-3
    checkpoint_dir: str = './checkpoints'


class RMSNorm(nn.Module):
    num_features: int
    eps: float = 1e-5

    def setup(self):
        self.scale = self.param('scale', nn.initializers.ones, (self.num_features,), jnp.float32)

    def __call__(self, x):
        t = x.astype(jnp.float32)
        mean = jnp.mean(t**2, axis=-1, keepdims=True)
        t = t * jax.lax.rsqrt(mean + self.eps)
        return (t * self.scale).astype(x.dtype)


def apply_rotary_emb(x, cos, sin):
    cos = jnp.expand_dims(cos, axis=-2).astype(x.dtype)
    sin = jnp.expand_dims(sin, axis=-2).astype(x.dtype)
    x1, x2 = jnp.split(x, 2, axis=-1)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return jnp.concatenate((o1, o2), axis=-1)


class RotaryEmbedding(nn.Module):
    head_dim: int
    base: float
    initial_context_length: int = 4096
    scaling_factor: float = 1.0
    ntk_alpha: float = 1.0
    ntk_beta: float = 32.0

    def _compute_concentration_and_inv_freq(self):
        freq = self.base ** (jnp.arange(0, self.head_dim, 2, dtype=jnp.float32) / self.head_dim)
        if self.scaling_factor > 1.0:
            concentration = 0.1 * jnp.log(self.scaling_factor) + 1.0
            d_half = self.head_dim / 2.0
            low = d_half * jnp.log(self.initial_context_length / (self.ntk_beta * 2 * math.pi)) / jnp.log(self.base)
            high = d_half * jnp.log(self.initial_context_length / (self.ntk_alpha * 2 * math.pi)) / jnp.log(self.base)
            interpolation = 1.0 / (self.scaling_factor * freq)
            extrapolation = 1.0 / freq
            ramp = (jnp.arange(d_half, dtype=jnp.float32) - low) / (high - low)
            mask = 1 - jnp.clip(ramp, 0, 1)
            inv_freq = interpolation * (1 - mask) + extrapolation * mask
        else:
            concentration = 1.0
            inv_freq = 1.0 / freq
        return concentration, inv_freq

    def _compute_cos_sin(self, num_tokens):
        concentration, inv_freq = self._compute_concentration_and_inv_freq()
        t = jnp.arange(num_tokens, dtype=jnp.float32)
        freqs = jnp.outer(t, inv_freq)
        cos = jnp.cos(freqs) * concentration
        sin = jnp.sin(freqs) * concentration
        return cos, sin

    def __call__(self, query, key):
        num_tokens = query.shape[0]
        cos, sin = self._compute_cos_sin(num_tokens)
        query_shape = query.shape
        query = query.reshape(num_tokens, -1, self.head_dim)
        query = apply_rotary_emb(query, cos, sin)
        query = query.reshape(query_shape)
        key_shape = key.shape
        key = key.reshape(num_tokens, -1, self.head_dim)
        key = apply_rotary_emb(key, cos, sin)
        key = key.reshape(key_shape)
        return query, key


def create_attention_mask(n_tokens, sliding_window=0, padding_mask=None, causal=True):
    if causal:
        mask = jnp.triu(jnp.full((n_tokens, n_tokens), -jnp.inf), k=1)
        if sliding_window > 0:
            mask += jnp.tril(jnp.full((n_tokens, n_tokens), -jnp.inf), k=-sliding_window)
    else:
        mask = jnp.zeros((n_tokens, n_tokens))
    if padding_mask is not None:
        assert padding_mask.shape == (n_tokens,), padding_mask.shape
        padding_mask = padding_mask.astype(jnp.float32)  # Convert to 0/1
        padding_mask = padding_mask[None, :].repeat(padding_mask.shape[0], axis=0)  # (n, 1) * (1, n) -> (n, n)
        padding_mask = jnp.where(padding_mask > 0, 0.0, -jnp.inf)
        mask = mask + padding_mask[None, None, :, :]  # Broadcast to (1, 1, n, n)
    return mask


def sdpa(Q, K, V, S, sm_scale, sliding_window=0, padding_mask=None, causal=True):
    n_tokens, n_heads, q_mult, d_head = Q.shape
    mask = create_attention_mask(n_tokens, sliding_window=sliding_window, padding_mask=padding_mask, causal=causal)
    K = jnp.expand_dims(K, axis=2).repeat(q_mult, axis=2)
    V = jnp.expand_dims(V, axis=2).repeat(q_mult, axis=2)
    S = S.reshape(n_heads, q_mult, 1, 1).repeat(n_tokens, axis=2)
    QK = jnp.einsum("qhmd,khmd->hmqk", Q, K)
    QK = QK * sm_scale
    QK = QK + mask
    QK = jnp.concatenate([QK, S], axis=-1)
    W = jax.nn.softmax(QK, axis=-1)
    W = W[..., :-1]
    attn = jnp.einsum("hmqk,khmd->qhmd", W, V)
    return attn.reshape(n_tokens, -1)


class AttentionBlock(nn.Module):
    config: ModelConfig
    layer_idx: int = 0

    def setup(self):
        self.sliding_window = self.config.sliding_window if self.layer_idx % 2 == 0 else 0
        self.sinks = self.param(
            'sinks', nn.initializers.zeros, (self.config.num_attention_heads,), jnp.bfloat16
        )
        self.norm = RMSNorm(self.config.hidden_size)
        qkv_dim = self.config.head_dim * (
            self.config.num_attention_heads + 2 * self.config.num_key_value_heads
        )
        self.qkv = nn.Dense(
            qkv_dim,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=lambda key, shape, dtype: jnp.array(
                jax.random.uniform(
                    key, shape, dtype,
                    minval=-1.0 / jnp.sqrt(self.config.hidden_size),
                    maxval=1.0 / jnp.sqrt(self.config.hidden_size)
                )
            ),
        )
        self.out = nn.Dense(
            self.config.hidden_size,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=lambda key, shape, dtype: jnp.array(
                jax.random.uniform(
                    key, shape, dtype,
                    minval=-1.0 / jnp.sqrt(self.config.head_dim * self.config.num_attention_heads),
                    maxval=1.0 / jnp.sqrt(self.config.head_dim * self.config.num_attention_heads)
                )
            ),
        )
        self.sm_scale = 1 / math.sqrt(self.config.head_dim)
        self.rope = RotaryEmbedding(
            head_dim=self.config.head_dim,
            base=self.config.rope_theta,
            initial_context_length=self.config.initial_context_length,
            scaling_factor=self.config.rope_scaling_factor,
            ntk_alpha=self.config.rope_ntk_alpha,
            ntk_beta=self.config.rope_ntk_beta,
        )

    def __call__(self, x, padding_mask=None):
        t = self.norm(x)
        qkv = self.qkv(t)
        head_dim = self.config.head_dim
        num_attention_heads = self.config.num_attention_heads
        num_key_value_heads = self.config.num_key_value_heads
        q_end = num_attention_heads * head_dim
        k_end = q_end + num_key_value_heads * head_dim
        v_end = k_end + num_key_value_heads * head_dim
        q = qkv[:, :q_end]
        k = qkv[:, q_end:k_end]
        v = qkv[:, k_end:v_end]
        q_mult = num_attention_heads // num_key_value_heads
        q = q.reshape(-1, num_key_value_heads, q_mult, head_dim)
        k = k.reshape(-1, num_key_value_heads, head_dim)
        v = v.reshape(-1, num_key_value_heads, head_dim)
        q, k = self.rope(q, k)
        t = sdpa(q, k, v, self.sinks, self.sm_scale, self.sliding_window, padding_mask, self.config.causal)
        t = self.out(t)
        t = x + t
        return t


def swiglu(x, alpha: float = 1.702, limit: float = 7.0):
    x_glu, x_linear = x[..., ::2], x[..., 1::2]
    x_glu = jnp.clip(x_glu, max=limit)
    x_linear = jnp.clip(x_linear, min=-limit, max=limit)
    out_glu = x_glu * jax.nn.sigmoid(alpha * x_glu)
    return out_glu * (x_linear + 1)


# class MLPBlock(nn.Module):
#     config: ModelConfig

#     def setup(self):
#         self.num_experts = self.config.num_experts
#         self.experts_per_token = self.config.experts_per_token
#         self.swiglu_limit = self.config.swiglu_limit
#         self.world_size = 1
#         self.norm = RMSNorm(self.config.hidden_size)  # Ones for scale
#         self.gate = nn.Dense(
#             self.config.num_experts,
#             dtype=jnp.bfloat16,
#             param_dtype=jnp.bfloat16,
#             kernel_init=nn.initializers.xavier_uniform(),
#             bias_init=lambda key, shape, dtype: jnp.array(
#                 jax.random.uniform(
#                     key, shape, dtype,
#                     minval=-1.0 / jnp.sqrt(self.config.hidden_size),
#                     maxval=1.0 / jnp.sqrt(self.config.hidden_size)
#                 )
#             ),
#         )
#         inter = self.config.intermediate_size // self.world_size
#         self.mlp1_weight = self.param(
#             'mlp1_weight',
#             nn.initializers.xavier_uniform(),
#             (self.num_experts, inter * 2, self.config.hidden_size),
#             jnp.bfloat16,
#         )
#         self.mlp1_bias = self.param(
#             'mlp1_bias',
#             nn.initializers.zeros,
#             (self.num_experts, inter * 2),
#             jnp.bfloat16,
#         )
#         self.mlp2_weight = self.param(
#             'mlp2_weight',
#             nn.initializers.xavier_uniform(),
#             (self.num_experts, self.config.hidden_size, inter),
#             jnp.bfloat16,
#         )
#         self.mlp2_bias = self.param(
#             'mlp2_bias',
#             nn.initializers.zeros,
#             (self.num_experts, self.config.hidden_size),
#             jnp.bfloat16,
#         )

#     def __call__(self, x):
#         t = self.norm(x)
#         g = self.gate(t)
#         experts_values, expert_indices = jax.lax.top_k(g, k=self.experts_per_token)
#         expert_weights = jax.nn.softmax(experts_values, axis=1)
#         mlp1_weight = self.mlp1_weight[expert_indices]
#         mlp1_bias = self.mlp1_bias[expert_indices]
#         t = jnp.einsum("beck,bk->bec", mlp1_weight, t) + mlp1_bias
#         t = swiglu(t, limit=self.swiglu_limit)
#         mlp2_weight = self.mlp2_weight[expert_indices]
#         mlp2_bias = self.mlp2_bias[expert_indices]
#         t = jnp.einsum("beck,bek->bec", mlp2_weight, t) + mlp2_bias
#         t = jnp.einsum("bec,be->bc", t, expert_weights)
#         return x + t, {
#             "router_logits": g,
#             "expert_indices": expert_indices,
#             "expert_weights": expert_weights,
#         }


class MLPBlock(nn.Module):
    config: ModelConfig
    def setup(self):
        H = self.config.hidden_size
        I = self.config.intermediate_size
        self.norm = RMSNorm(H)
        self.w1 = nn.Dense(2*I, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
        self.w2 = nn.Dense(H,    dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    def __call__(self, x):
        t = self.norm(x)
        t = self.w1(t)
        t = swiglu(t, limit=self.config.swiglu_limit)
        t = self.w2(t)
        size = x.shape[0]
        return x + t, {
            "router_logits": jnp.zeros((size, 2)),
            "expert_indices": jnp.zeros((size, 2)),
            "expert_weights": jnp.zeros((size, 2)),
        }


class TransformerBlock(nn.Module):
    config: ModelConfig
    layer_idx: int = 0

    def setup(self):
        self.attn = AttentionBlock(self.config, self.layer_idx)
        self.mlp = MLPBlock(self.config)

    def __call__(self, x, padding_mask=None):
        x = self.attn(x, padding_mask=padding_mask)
        x, aux = self.mlp(x)
        return x, aux


REMAT_POLICY = getattr(cpp, "checkpoint_dots_with_no_batch_dims", cpp.nothing_saveable)

# 1) Apply remat to the block *class*
RematTransformerBlock = nn.remat(TransformerBlock, policy=REMAT_POLICY)

# from functools import partial
# chk = partial(jax.checkpoint, policy=cpp.checkpoint_dots)


class Transformer(nn.Module):
    config: ModelConfig

    def setup(self):
        self.embedding = nn.Embed(
            num_embeddings=self.config.vocab_size,
            features=self.config.hidden_size,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
        )
        self.scanned_block = nn.scan(
            RematTransformerBlock,
            variable_axes={'params': 0},  # Each layer has distinct params
            split_rngs={'params': True},  # Different RNGs for each layer's params
            in_axes=(nn.broadcast,),  # Broadcast padding_mask to all layers
            out_axes=0,  # Stack moe_outputs over layer axis
            length=self.config.num_hidden_layers
        )(self.config)
        self.norm = RMSNorm(self.config.hidden_size)
        self.unembedding = nn.Dense(
            self.config.vocab_size,
            use_bias=False,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
        )

    def __call__(self, x, padding_mask=None, return_moe_outputs: bool = True):
        x = self.embedding(x)
        x, moe_outputs = self.scanned_block(x, padding_mask)
        x = self.norm(x)
        x = self.unembedding(x)
        return (x, moe_outputs) if return_moe_outputs else x


class IndelTransformer(nn.Module):
    config: ModelConfig
    num_indel_input_tokens: int
    num_indel_output_tokens: int
    num_inpaint_input_tokens: int
    num_inpaint_output_tokens: int

    def setup(self):
        self.indel_embedding = nn.Embed(
            num_embeddings=self.num_indel_input_tokens,
            features=self.config.hidden_size,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
        )
        self.inpaint_embedding = nn.Embed(
            num_embeddings=self.num_inpaint_input_tokens,
            features=self.config.hidden_size,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
        )
        self.scanned_block = nn.scan(
            RematTransformerBlock,
            variable_axes={'params': 0},  # Each layer has distinct params
            split_rngs={'params': True},  # Different RNGs for each layer's params
            in_axes=(nn.broadcast,),  # Broadcast padding_mask to all layers
            out_axes=0,  # Stack moe_outputs over layer axis
            length=self.config.num_hidden_layers
        )(self.config)
        self.norm = RMSNorm(self.config.hidden_size)
        self.indel_unembedding = nn.Dense(
            self.num_indel_output_tokens,
            use_bias=False,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
        )
        self.inpaint_unembedding = nn.Dense(
            self.num_inpaint_output_tokens,
            use_bias=False,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
        )

    def __call__(self, x, mode, padding_mask=None, return_moe_outputs: bool = True):
        x = self.indel_embedding(x) * mode + self.inpaint_embedding(x) * (1 - mode)
        x, moe_outputs = self.scanned_block(x, padding_mask)
        x = self.norm(x)
        x = {"indel": self.indel_unembedding(x), "inpaint": self.inpaint_unembedding(x)}
        return (x, moe_outputs) if return_moe_outputs else x

model = IndelTransformer()
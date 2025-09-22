import json
import os
from time import time

import jax
import jax.numpy as jnp
import optax
from flax.training import checkpoints, train_state
from tqdm import tqdm

LABEL_SMOOTHING = None

def moe_aux_loss(
    router_logits: jnp.ndarray,
    expert_indices: jnp.ndarray,
    expert_weights: jnp.ndarray,
    padding_mask: jnp.ndarray,
) -> jnp.ndarray:
    num_tokens, num_experts = router_logits.shape
    experts_per_token = expert_indices.shape[-1]
    probs = jax.nn.softmax(router_logits, axis=-1)
    P = jnp.mean(probs, axis=0, where=padding_mask[:, None])
    one_hot_indices = jax.nn.one_hot(expert_indices, num_experts)
    dispatch_weights = expert_weights[:, :, None] * one_hot_indices
    f = jnp.mean(dispatch_weights.sum(axis=1), axis=0, where=padding_mask[:, None])
    load_loss = num_experts * jnp.sum(f * P)
    log_sum_exp = jax.nn.logsumexp(router_logits, axis=-1)
    z_loss = jnp.mean(log_sum_exp ** 2, where=padding_mask)
    entropy = -jnp.sum(probs * jnp.log(probs + 1e-6), axis=-1)
    ent_reg = -jnp.mean(entropy, where=padding_mask)
    return {"load_loss": load_loss, "z_loss": z_loss, "ent_reg": ent_reg}


def label_smoothing_cross_entropy(logits, batch):
    # ----- Label smoothing -----
    V = logits.shape[-1]
    # one-hot over vocab
    one_hot = jax.nn.one_hot(batch['labels'], V, dtype=logits.dtype)
    # y_smooth = (1-ε) * one_hot + ε/V
    smooth_targets = (1.0 - LABEL_SMOOTHING) * one_hot + LABEL_SMOOTHING / jnp.asarray(V, logits.dtype)

    # Cross-entropy with smoothed labels
    token_losses = optax.softmax_cross_entropy(logits=logits, labels=smooth_targets)
    # Masked mean over real tokens
    main_loss = jnp.mean(token_losses, where=batch['padding_mask'])
    # --------------------------------
    return main_loss


@jax.jit
def train_step(state, batch, LABEL_SMOOTHING):
    def single_loss_fn(params, batch):
        logits, moe_outputs = state.apply_fn(
            {'params': params},
            batch['input'],
            padding_mask=batch['padding_mask'],
            mutable=False
        )

        main_loss = label_smoothing_cross_entropy(logits, batch)

        # # Main loss (cross-entropy)
        # main_loss = jnp.mean(
        #     optax.softmax_cross_entropy_with_integer_labels(
        #         logits=logits, labels=batch['labels']
        #     ),
        #     where=batch['padding_mask'],
        # )
        # # Sum aux losses across layers
        # moe_losses = jax.vmap(moe_aux_loss, in_axes=(0, 0, 0, None))(
        #     moe_outputs['router_logits'],
        #     moe_outputs['expert_indices'],
        #     moe_outputs['expert_weights'],
        #     batch['padding_mask']
        # )
        # scaled_moe_losses = {f"scaled_{k}": v * moe_coeffs[k] for k, v in moe_losses.items()}
        # aux_loss = sum(scaled_moe_losses.values()).mean()

        # # Average aux loss over layers (optional; could sum instead)
        # return main_loss + aux_loss, {
        #     "main_loss": main_loss, "total_loss": main_loss + aux_loss,
        #     "moe_losses": moe_losses, "scaled_moe_losses": scaled_moe_losses
        # }
        return main_loss, {}
    def loss_fn(params):
        loss, aux = jax.vmap(single_loss_fn, in_axes=(None, 0))(params, batch)
        return loss.mean(), jax.tree.map(lambda x: x.mean(axis=0), aux)
    (loss, aux), grad = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grad)
    return state, loss, aux


def create_train_state(rng, config, model, *dummy_inputs):
    params = model.init(rng, *dummy_inputs)['params']
    state = train_state.TrainState.create(
        apply_fn=model.apply, params=params, tx=optax.adam(config.learning_rate)
    )
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    ckpt_dir = os.path.abspath(config.checkpoint_dir)
    state = checkpoints.restore_checkpoint(ckpt_dir=ckpt_dir, target=state)
    if state is None:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
    print("✅ Model loaded successfully.")
    return state


def label_smoothing_cross_entropy(logits, y, padding_mask):
    # ----- Label smoothing -----
    V = logits.shape[-1]
    # one-hot over vocab
    one_hot = jax.nn.one_hot(y, V, dtype=logits.dtype)
    # y_smooth = (1-ε) * one_hot + ε/V
    smooth_targets = (1.0 - LABEL_SMOOTHING) * one_hot + LABEL_SMOOTHING / jnp.asarray(V, logits.dtype)

    # Cross-entropy with smoothed labels
    token_losses = optax.softmax_cross_entropy(logits=logits, labels=smooth_targets)
    # Masked mean over real tokens
    main_loss = jnp.mean(token_losses, where=padding_mask)
    # --------------------------------
    return main_loss


@jax.jit
def indel_train_step(state, batch, indel_loss_coeff, inpaint_loss_coeff):
    def single_loss_fn(params, feat):
        logits, moe_outputs = state.apply_fn(
            {'params': params},
            feat.x,
            feat.indel,
            padding_mask=feat.computation_mask,
            mutable=False,
        )

        if LABEL_SMOOTHING is not None:
          indel_loss = label_smoothing_cross_entropy(logits["indel"], feat.y, feat.loss_mask) * feat.indel
          inpaint_loss = label_smoothing_cross_entropy(logits["inpaint"], feat.y, feat.loss_mask) * (1 - feat.indel)
        else:
          indel_loss = jnp.mean(
              optax.softmax_cross_entropy_with_integer_labels(logits["indel"], feat.y),
              where=feat.loss_mask
          ) * feat.indel
          inpaint_loss = jnp.mean(
              optax.softmax_cross_entropy_with_integer_labels(logits["inpaint"], feat.y),
              where=feat.loss_mask
          ) * (1 - feat.indel)

        loss = indel_loss * indel_loss_coeff + inpaint_loss * inpaint_loss_coeff
        return loss, {}
    def loss_fn(params):
        loss, aux = jax.vmap(single_loss_fn, in_axes=(None, 0))(params, batch)
        return loss.mean(), jax.tree.map(lambda x: x.mean(axis=0), aux)
    (loss, aux), grad = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grad)
    return state, loss, aux
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from .data_augmentation import apply_pad_crop
from .tokeniser import SpecialTokens, TokenOperations

token_dtype = np.array(SpecialTokens.INSERT_EXCESS).dtype


from functools import partial
from typing import Callable

token_dtype = np.array(SpecialTokens.INSERT_EXCESS).dtype


def sample_logits(
    key,
    last_logits,
    top_k: int,
    bias_ids: jnp.ndarray | None = None,
    bias_vals: jnp.ndarray | None = None,
    block_ids: jnp.ndarray | None = None,
    top_p: float = 0.0,
    pad_id: int | None = None,
    temp: float = 1.0,
):
    def apply_top_k(logits_rowwise, k):
        vals, idx = jax.lax.top_k(logits_rowwise, k)  # [B,k]
        kept = jnp.full_like(logits_rowwise, -jnp.inf)
        rows = jnp.arange(logits_rowwise.shape[0])[:, None]
        kept = kept.at[rows, idx].set(vals)
        return kept

    def apply_top_p(tempered_logits, p: float):
        # tempered_logits: [B,V], already divided by temperature
        sort_idx = jnp.argsort(tempered_logits, axis=-1)[:, ::-1]  # [B,V]
        sorted_logits = jnp.take_along_axis(
            tempered_logits, sort_idx, axis=-1
        )  # [B,V]
        sorted_probs = jax.nn.softmax(sorted_logits, axis=-1)  # [B,V]
        cumprobs = jnp.cumsum(sorted_probs, axis=-1)  # [B,V]
        keep_sorted = cumprobs <= p
        keep_sorted = keep_sorted.at[:, 0].set(True)  # always keep top-1
        rows = jnp.arange(tempered_logits.shape[0])[:, None]
        keep = jnp.zeros_like(keep_sorted, dtype=jnp.bool_)
        keep = keep.at[rows, sort_idx].set(keep_sorted)
        return jnp.where(keep, tempered_logits, -jnp.inf)

    B, V = last_logits.shape
    temp_safe = jnp.where(temp == 0.0, 1.0, temp)
    # ---- filtering order: top-k -> temperature -> bias/block -> top-p ----
    logits_for_sample = last_logits
    if (top_k > 0) and (top_k < V):
        logits_for_sample = apply_top_k(logits_for_sample, top_k)

    # single temperature application
    logits_for_sample = logits_for_sample / temp_safe

    # logit bias (after temperature for consistent effect across T)
    if (bias_ids is not None) and (bias_vals is not None):
        # Build a dense bias row using scatter-add
        rows = jnp.arange(B)[:, None]
        bias_mat = jnp.zeros_like(logits_for_sample)
        bias_mat = bias_mat.at[rows, bias_ids[None, :]].add(bias_vals[None, :])
        logits_for_sample = logits_for_sample + bias_mat

    # blocklist (e.g., \t, <pad>, etc.)
    if block_ids is not None:
        logits_for_sample = logits_for_sample.at[:, block_ids].set(-jnp.inf)

    # always block pad_id if given
    if pad_id is not None:
        logits_for_sample = logits_for_sample.at[:, pad_id].set(-jnp.inf)

    # nucleus filtering (only if 0 < top_p < 1)
    use_top_p = (top_p > 0.0) & (top_p < 1.0)
    logits_for_sample = jax.lax.cond(
        use_top_p,
        lambda l: apply_top_p(l, top_p),
        lambda l: l,
        logits_for_sample,
    )

    # safety: if a row ended up all -inf, fall back to unfiltered logits
    finite_mask = jnp.isfinite(logits_for_sample)
    has_any = jnp.any(finite_mask, axis=-1, keepdims=True)  # [B,1]
    fallback = last_logits / temp_safe
    logits_for_sample = jnp.where(has_any, logits_for_sample, fallback)

    # sample
    keys = jax.random.split(key, B)

    greedy = jnp.argmax(logits_for_sample, axis=-1)
    sampled = jax.vmap(jax.random.categorical)(keys, logits_for_sample)
    pred = jnp.where(temp == 0.0, greedy, sampled)
    return pred


@partial(jax.jit, static_argnums=(3, 4))
def indel_forward(params, x, computation_mask, indel, apply_fn):
    logits, _ = apply_fn(
        {'params': params},
        x,
        indel,
        padding_mask=computation_mask,
        mutable=False,
    )
    return logits["indel" if indel else "inpaint"]


def topk_sampling(logits, k, temperature=1.0):
    """
    Perform top-k sampling on logits.

    Args:
        logits: NumPy array of shape (batch, num_tokens) containing raw logits
        k: Number of top logits to keep
        temperature: Temperature for softmax scaling (default: 1.0)

    Returns:
        sampled_indices: NumPy array of shape (batch,) with sampled token indices
    """
    batch_size, num_tokens = logits.shape

    # Handle temperature
    temperature = np.clip(temperature, 1e-10, np.inf)  # Avoid division by zero
    scaled_logits = logits / temperature

    # Top-k filtering
    if k > 0 and k < num_tokens:
        # Get indices of top-k logits for each batch
        topk_indices = np.argpartition(-scaled_logits, k, axis=-1)[:, :k]
        # Create mask for top-k
        mask = np.full_like(scaled_logits, -np.inf)
        batch_indices = np.arange(batch_size)[:, None]
        mask[batch_indices, topk_indices] = scaled_logits[batch_indices, topk_indices]
        scaled_logits = mask

    # Handle greedy case (temperature = 0)
    if temperature == 0.0:
        return np.argmax(logits, axis=-1)

    # Compute softmax probabilities
    exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    # Sample from probabilities
    sampled_indices = np.array([
        np.random.choice(num_tokens, p=probs[i]) for i in range(batch_size)
    ])

    return sampled_indices


def model_rollout(
    forward: Callable[tuple[jnp.ndarray, jnp.ndarray, bool], jnp.ndarray],
    tokeniser,
    pad_size: int,
    max_iterations: int,
    indel_logit_selection: callable,
    inpaint_logit_selection: callable,
    data_tokens: np.ndarray = np.array([], dtype=token_dtype),
    fixed_context: np.ndarray = np.array([], dtype=token_dtype),
    first_iter_empty_end_slots: int | None = None,
    *,
    key,
):
    """Could modify fixed context to be an arbitrary insertion, not just on the left."""
    def pad(tokens):
        cat_tokens = np.concatenate(
            [
                np.array([SpecialTokens.BOS]),
                tokens,
                np.array([SpecialTokens.EOS]),
            ]
        )
        if len(cat_tokens) >= pad_size:
            print("WARNING! Having to crop the data to fit into the model.")
            crop_slice = slice(-pad_size, None)
        else:
            crop_slice = slice(None)
        return apply_pad_crop(
            cat_tokens,
            fill=SpecialTokens.PAD,
            pad_amount=max(0, pad_size - len(cat_tokens)),
            crop_slice=crop_slice,
        )

    def unpad(tokens, mask, check=False):
        tokens = tokens[mask]
        if check:
            if tokens[0] != SpecialTokens.BOS:
                print(f"Start token invalid: {tokens[0]}")
            if tokens[-1] != SpecialTokens.EOS:
                print(f"End token invalid: {tokens[-1]}")
        # return tokens[1 + len(fixed_context):-1]
        return tokens[1:-1]
        # return tokens[mask]

    history = [data_tokens]
    for iteration in range(max_iterations):
        key, k1, k2 = jr.split(key, 3)
        if first_iter_empty_end_slots and iteration == 0:
            inpaint_input_tokens = np.concatenate(
                [
                    fixed_context,
                    data_tokens,
                    np.array([SpecialTokens.EMPTY] * first_iter_empty_end_slots)
                ],
                axis=0
            )
        else:
            # Pad and tokenise for indel
            indel_input_ix = np.array(
                tokeniser.indel_input.indices(
                    pad(np.concatenate([fixed_context, data_tokens], axis=0))
                )
            )
            computation_mask = indel_input_ix != tokeniser.indel_input.token2index[
                SpecialTokens.PAD
            ]
            logits = forward(indel_input_ix, computation_mask, indel=True)
            indel_out_ix = np.array(indel_logit_selection(k1, logits))
            indel_output_tokens = np.array(tokeniser.indel_output.tokens(indel_out_ix))
            # Unpad
            indel_output_tokens = unpad(indel_output_tokens, computation_mask)
            # print("".join(np.concatenate([fixed_context, data_tokens], axis=0)))
            # print("".join(indel_output_tokens).replace("<noop>", "."))

            if len(fixed_context):
                fixed = indel_output_tokens[:len(fixed_context) - 1]
                invalid = fixed != SpecialTokens.NOOP
                if invalid.any():
                    print(f"Invalid tokens in fixed context: {fixed[invalid]}")
                indel_output_tokens[:len(fixed_context) - 1] = SpecialTokens.NOOP

            # Apply indel action
            inpaint_input_tokens = TokenOperations.indel_action(
                data_tokens=np.concatenate([fixed_context, data_tokens], axis=0),
                indel_tokens=indel_output_tokens,
                max_insertions=tokeniser.MAX_INSERTIONS
            )

            # Check if there are no insertions and deletions
            no_empty = not (inpaint_input_tokens == SpecialTokens.EMPTY).any()
            any_insert = (inpaint_input_tokens == SpecialTokens.INSERT_EXCESS).any()
            if no_empty and not any_insert:
                break

        # Repad
        inpaint_input_tokens = pad(inpaint_input_tokens)

        inpaint_input_ix = np.array(tokeniser.inpaint_input.indices(inpaint_input_tokens))
        computation_mask = inpaint_input_ix != tokeniser.inpaint_input.token2index[
            SpecialTokens.PAD
        ]
        logits = forward(inpaint_input_ix, computation_mask, indel=False)
        inpaint_output_ix = np.array(inpaint_logit_selection(k2, logits))
        valid_slots = inpaint_input_ix == tokeniser.inpaint_input.token2index[
            SpecialTokens.EMPTY
        ]
        # ibreakpoint()
        data_tokens = np.array(
            tokeniser.inpaint_output.tokens(inpaint_output_ix), dtype=token_dtype
        )
        data_tokens[~valid_slots] = inpaint_input_tokens[~valid_slots]
        data_tokens = unpad(data_tokens, computation_mask)
        data_tokens = data_tokens[len(fixed_context):]
        # ibreakpoint()
        history.append(data_tokens)

    return history


def indel_inference(
    forward: Callable[tuple[jnp.ndarray, jnp.ndarray, bool], jnp.ndarray],
    tokeniser,
    max_seq_len: int = 2048,
    max_iterations: int = 4,
    temperature_indel: float = 0.7,
    top_k_indel: int = 20,
    temperature_inpaint: float = 0.7,
    top_k_inpaint: int = 20,
    top_p_indel: float = 0.9,
    top_p_inpaint: float = 0.9,
    prompt: str | None = None,
    safe_data: list[str] | None = None,
    first_iter_empty_end_slots: int | None = None,
    *,
    key,
):
    if prompt is None:
        while True:
            i = np.random.randint(len(safe_data))
            text = safe_data[i].split("§")[0] + "§"
            if len(text) < (max_seq_len // 2):
                break
        sp = safe_data[i].split('§')
        targ = sp[1] if len(sp) else ''
    else:
        text = prompt
        targ = " "


    bias_ids_indel = None
    bias_vals_indel = None
    block_ids_indel = None

    # build blocklist + bias
    tab_id   = tokeniser.inpaint_output.token2index.get("\t")
    cr_id    = tokeniser.inpaint_output.token2index.get("\r")
    nl_id    = tokeniser.inpaint_output.token2index.get("\n")
    space_id = tokeniser.inpaint_output.token2index.get(" ")

    block = []
    if tab_id is not None:
        block.append(tab_id)
    if cr_id is not None:
        block.append(cr_id)

    bias_inpaint = {}
    if nl_id is not None:
        bias_inpaint[nl_id] = 0.5   # gentle push to newline
    if space_id is not None:
        bias_inpaint[space_id] = -0.2

    bias_ids_inpaint = jnp.asarray(list(bias_inpaint.keys()), dtype=jnp.int32)
    bias_vals_inpaint = jnp.asarray(list(bias_inpaint.values()), dtype=jnp.float32)

    prompt = list(text)
    indel_logit_selection = partial(
        sample_logits,
        top_k=top_k_indel,
        bias_ids=bias_ids_indel,
        bias_vals=bias_vals_indel,
        block_ids=block_ids_indel,
        top_p=top_p_indel,
        pad_id=None,
        temp=temperature_indel,
    )
    inpaint_logit_selection = partial(
        sample_logits,
        top_k=top_k_inpaint,
        bias_ids=bias_ids_inpaint,
        bias_vals=bias_vals_inpaint,
        block_ids=block,
        top_p=top_p_inpaint,
        pad_id=None,
        temp=temperature_inpaint,
    )
    traj = model_rollout(
        forward=forward,
        tokeniser=tokeniser,
        pad_size=max_seq_len,
        max_iterations=max_iterations,
        indel_logit_selection=jax.jit(indel_logit_selection),
        inpaint_logit_selection=jax.jit(inpaint_logit_selection),
        fixed_context=np.array(prompt, dtype=token_dtype),
        first_iter_empty_end_slots=first_iter_empty_end_slots,
        key=key,
    )
    print(f"Prompt:{text}\n\nGeneration:")
    for i, string in enumerate(traj):
        print(f"\nStep {i}:\n{''.join(string)}")
    print(f"\n\nTarget: {targ}")

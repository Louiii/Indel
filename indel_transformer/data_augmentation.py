from collections import namedtuple
from typing import Generator

import numpy as np

from .tokeniser import (
    CODE_DELIM,
    IndelTrainingExample,
    InpaintTrainingExample,
    SpecialTokens,
    Tokeniser,
    TokenOperations,
)

Features = namedtuple("Features", ["x", "y", "mask", "mode"])

InsertConfig = namedtuple(
    "InsertConfig",
    [
        "reinsert_self_slice_weight",
        "buffer_insert_weight",
        "uniform_token_weight",
        "marginal_token_weight",
        "max_insertions_data",
        "deletion_start_halflife",
        "deletion_continue_halflife",
        "noinsertion_halflife",
        "insertion_continue_halflife",
    ]
)


def prepare_training_example(clean_sequence, corruption_insertions, corruption_deletion_mask, tokeniser):
    corrupted_sequence, clean_insertions, clean_deletion_mask = TokenOperations.apply_deletion_then_insertion(
        clean_sequence, corruption_insertions, corruption_deletion_mask
    )

    corrupt_to_clean_indel_tokens = TokenOperations.get_indel_string(
        insertions=clean_insertions,
        deletion_mask=clean_deletion_mask,
        max_insertions=tokeniser.MAX_INSERTIONS,
    )

    # Apply the indel string
    inpaint_input = TokenOperations.indel_action(
        corrupted_sequence, corrupt_to_clean_indel_tokens, tokeniser.MAX_INSERTIONS
    )

    # The overflow effect of having a finite max insertions means we must trim the clean
    # insertions and loose our invertibility.
    clean_insertions = [
        (
            i,
            np.concatenate([insert[:tokeniser.MAX_INSERTIONS], [SpecialTokens.INSERT_EXCESS]])
            if len(insert) > tokeniser.MAX_INSERTIONS else
            insert
        )
        for i, insert in clean_insertions
    ]

    # Put it in reverse Terry!
    recovered_sequence, corrupt_insertions, corrupt_deletion_mask = TokenOperations.apply_deletion_then_insertion(
        corrupted_sequence, clean_insertions, clean_deletion_mask
    )

    return corrupted_sequence, corrupt_to_clean_indel_tokens, inpaint_input, recovered_sequence


def check_inpaint(xs, ys):
    return all([
        x == y for x, y in zip(xs, ys) if x != y and x not in [
            SpecialTokens.EMPTY, SpecialTokens.PAD, SpecialTokens.BOS, SpecialTokens.EOS
        ]
    ])


def prepare_training_examples(clean_sequence, corruption_insertions, corruption_deletion_mask, tokeniser):
    """Prepare a list of indel inpaint examples to invert the insertions and deletions.

    Return a trajectory to make it invertible.

    The first item in the sequence should invert as much as possible. The only ones it
    can't do are long deletions, because in reverse this corresponds to an insertion
    which is longer than the max insert token the model has.
    """
    corrupted_sequence, clean_insertions, clean_deletion_mask = TokenOperations.apply_deletion_then_insertion(
        clean_sequence, corruption_insertions, corruption_deletion_mask
    )
    start_index = (
        sum(len(insert) for _, insert in clean_insertions)
        + len(corrupted_sequence)
        + len(clean_sequence)
    )
    corrupted_mask, clean_mask_insertions, _ = TokenOperations.apply_deletion_then_insertion(
        np.zeros(len(clean_sequence), dtype=np.int32),
        [(i, np.zeros(len(insert), dtype=np.int32)) for i, insert in corruption_insertions],
        corruption_deletion_mask,
    )

    def shift_indices(clean_insertions):
        ci = []
        shift = 0
        for i, insert in clean_insertions:
            shift += min(len(insert), tokeniser.MAX_INSERTIONS + 1)
            if len(insert) > tokeniser.MAX_INSERTIONS:
                ix = i + shift
                ci.append((ix, insert[tokeniser.MAX_INSERTIONS:]))
        return ci

    trajectory = []
    excess_mask_history = []
    while True:

        corrupt_to_clean_indel_tokens = TokenOperations.get_indel_string(
            insertions=clean_insertions,
            deletion_mask=clean_deletion_mask,
            max_insertions=tokeniser.MAX_INSERTIONS,
        )

        # Apply the indel string
        inpaint_input = TokenOperations.indel_action(
            corrupted_sequence, corrupt_to_clean_indel_tokens, tokeniser.MAX_INSERTIONS
        )

        # The overflow effect of having a finite max insertions means we must trim the clean
        # insertions and loose our invertibility.
        _clean_insertions = [
            (
                i,
                np.concatenate([insert[:tokeniser.MAX_INSERTIONS], [SpecialTokens.INSERT_EXCESS]])
                if len(insert) > tokeniser.MAX_INSERTIONS else
                insert
            )
            for i, insert in clean_insertions
        ]
        _clean_mask_insertions = [
            (
                i,
                np.concatenate([insert[:tokeniser.MAX_INSERTIONS], [start_index - (len(trajectory)//2)]])
                if len(insert) > tokeniser.MAX_INSERTIONS else
                insert
            )
            for i, insert in clean_mask_insertions
        ]

        # Put it in reverse Terry!
        recovered_sequence, corrupt_insertions, corrupt_deletion_mask = TokenOperations.apply_deletion_then_insertion(
            corrupted_sequence, _clean_insertions, clean_deletion_mask
        )
        recovered_mask, _, _ = TokenOperations.apply_deletion_then_insertion(
            corrupted_mask, _clean_mask_insertions, clean_deletion_mask
        )

        trajectory.append(
            IndelTrainingExample(x=corrupted_sequence.copy(), y=np.array(corrupt_to_clean_indel_tokens))
        )
        trajectory.append(
            InpaintTrainingExample(x=inpaint_input.copy(), y=recovered_sequence.copy())
        )
        # print(f"{corrupted_sequence[0]}; {corrupt_to_clean_indel_tokens[0]} {len(corrupted_sequence)==len(corrupt_to_clean_indel_tokens)}")
        # print(f"{inpaint_input[0]}; {recovered_sequence[0]} {len(inpaint_input)==len(recovered_sequence)}")
        if len(recovered_sequence) != len(inpaint_input):
            check = check_inpaint(inpaint_input, recovered_sequence)
            if not check:
                print("FAILED INPAINT CHECK")
        
        excess_mask_history.append(recovered_mask)

        # Now, we essentially need to find the insertions that didn't make it into the
        # previous indel example.
        if len(clean_insertions):
            # corrupted_sequence and recovered_sequence need to be recomputed...
            # We have managed to correct the corrupted sequence to a (partially) recovered
            # sequence.
            clean_insertions = shift_indices(clean_insertions)
            clean_mask_insertions = shift_indices(clean_mask_insertions)
            corrupted_sequence = recovered_sequence
            corrupted_mask = recovered_mask
            clean_deletion_mask = np.zeros(len(corrupted_sequence), dtype=bool)
        else:
            break

    for ex in trajectory:
        x = ex.x
        if x[0] != SpecialTokens.BOS:
            print("PRE: x does not start with a BOS!")
        if x[-1] != SpecialTokens.EOS:
            print("PRE: x does not end with a EOS!")

    for i, ex in enumerate(trajectory):
        cls = IndelTrainingExample if isinstance(ex, IndelTrainingExample) else InpaintTrainingExample
        if i > 2:  # Can't have masking on first three cases.
            j = (i - 1) // 2
            mask = excess_mask_history[j]
            mask = mask > start_index - j
            trajectory[i] = cls(ex.x[~mask], ex.y[~mask])
    return trajectory


def sample_indels(sequence: str, alphabet, independent_token_probs, data_buffer, config):
    """The sequence must not have pads / bos / eos; it must be a string."""
    insertion_length_probabilities, deletion_start_p, deletion_continue_p, insertion_start_p = get_probs(
        max_insertions=config.max_insertions_data,
        deletion_start_halflife=config.deletion_start_halflife,
        deletion_continue_halflife=config.deletion_continue_halflife,
        noinsertion_halflife=config.noinsertion_halflife,
        insertion_continue_halflife=config.insertion_continue_halflife,
    )
    # Deletions must only be generated for non-special data tokens.
    deletions = generate_deletion_mask(
        len(sequence),
        deletion_continue_p=deletion_continue_p,
        deletion_start_p=deletion_start_p,
    )
    # Insertions can be done for any non-special data tokens- but also the BOS token.
    length = len(sequence) - deletions.sum()
    insertions = generate_insertions(
        alphabet,
        length=length,  # The length here is the raw sequence, the BOS is counted within
        insertion_start_p=insertion_start_p,
        current_sequence=sequence,
        data_buffer=data_buffer,
        insertion_length_probabilities=insertion_length_probabilities,
        independent_token_probs=independent_token_probs,
        insertion_config=config,
    )
    return insertions, deletions


def apply_pad_crop(data, fill, pad_amount, crop_slice):
    return np.concatenate([data[crop_slice], [fill] * pad_amount])


def pad_crop_slice(current_length, pad_size, stick_to_start_prob: float):
    if current_length <= pad_size:
        pad_amount = pad_size - current_length
        crop_slice = slice(None)
    else:
        pad_amount = 0
        if np.random.rand() < stick_to_start_prob:
            crop_slice = slice(0, pad_size)
        else:
            start = np.random.randint(current_length - pad_size)
            crop_slice = slice(start, start+pad_size)
    return crop_slice, pad_amount


def data_pipeline(
    clean_sequence: str, tokens, tokeniser, independent_token_probs, data_buffer, indel_config,
    null_inpaint, pad_size: int, stick_to_start_prob: float, code_infill_prob: float,
    skip_indel_all_noop_prob: float,
) -> Generator[IndelTrainingExample | InpaintTrainingExample, None, None]:
    code_infill_example = np.random.rand() < code_infill_prob
    clean = np.concatenate(
        [
            np.array([SpecialTokens.BOS]),
            np.array(list(clean_sequence)),
            np.array([SpecialTokens.EOS]),
        ]
    )
    if code_infill_example:
        ixs, = np.where(clean == CODE_DELIM)
        if len(ixs) != 1:
            code_infill_example = False

    if code_infill_example:
        corruption_insertions = []
        i = ixs[0]
        corruption_deletion_mask = np.arange(len(clean)) > i
        corruption_deletion_mask[-1] = False
    else:
        # The insertions are in the index space including a BOS token.
        corruption_insertions, corruption_deletion_mask = sample_indels(
            sequence=clean_sequence,
            alphabet=tokens,
            independent_token_probs=independent_token_probs,
            data_buffer=data_buffer,
            config=indel_config,
        )
        corruption_insertions = [(i + 1, ins) for i, ins in corruption_insertions]
        corruption_deletion_mask = np.concatenate(
            [np.array([False]), corruption_deletion_mask, np.array([False])]
        )

    for example in prepare_training_examples(
        clean_sequence=clean,
        corruption_insertions=corruption_insertions,
        corruption_deletion_mask=corruption_deletion_mask,
        tokeniser=tokeniser,
    ):
        indel = isinstance(example, IndelTrainingExample)
        cls = IndelTrainingExample if indel else InpaintTrainingExample

        x = example.x
        y = example.y

        if indel:
            yfill = SpecialTokens.NOOP
        else:
            # We never predict the <bos>/<eos> tokens for an inpaint example, they
            # are masked in the loss, so we don't need an output token for it.
            y[0] = null_inpaint
            y[-1] = null_inpaint
            yfill = null_inpaint

        if pad_size is not None:
            # Note: the crops can be different between indel-inpaint pairs.
            crop_slice, pad_amount = pad_crop_slice(
                len(x), pad_size, stick_to_start_prob=stick_to_start_prob
            )
            x = apply_pad_crop(
                x, fill=SpecialTokens.PAD, pad_amount=pad_amount, crop_slice=crop_slice
            )
            y = apply_pad_crop(
                y, fill=yfill, pad_amount=pad_amount, crop_slice=crop_slice
            )

        example = cls(x=x, y=y)

        if indel:
            # If there are no actual meaningful indel operations skip them with some probability
            all_noop = (example.y == SpecialTokens.NOOP).all()
            if all_noop:
                skip = np.random.rand() < skip_indel_all_noop_prob
            else:
                skip = False
        else:
            # Skip an inpaint example if there is nothing to inpaint.
            skip = not (example.x == SpecialTokens.EMPTY).any()

        if skip:
            continue

        train_feat = tokeniser(example)

        yield train_feat


def dataloader(
    clean_sequences,
    tokeniser,
    indel_config,
    data_buffer,
    pad_size: int | None = None,
    stick_to_start_prob: float = 0.3,
    code_infill_prob: float = 0.2,
    skip_indel_all_noop_prob: float = 0.8,
) -> Generator[IndelTrainingExample | InpaintTrainingExample, None, None]:
    tokens = tokeniser.STANDARD_TOKENS
    independent_token_probs = np.ones(len(tokens)) / len(tokens)
    null_inpaint = tokeniser.INPAINT_OUTPUT_TOKENS[0]  # It doesn't matter - this in never trained on.
    for clean_sequence in clean_sequences:
        for train_feat in data_pipeline(
            clean_sequence=clean_sequence,
            tokens=tokens,
            tokeniser=tokeniser,
            independent_token_probs=independent_token_probs,
            data_buffer=data_buffer,
            indel_config=indel_config,
            null_inpaint=null_inpaint,
            pad_size=pad_size,
            stick_to_start_prob=stick_to_start_prob,
            code_infill_prob=code_infill_prob,
            skip_indel_all_noop_prob=skip_indel_all_noop_prob,
        ):
            yield train_feat


def test_data_pipeline(clean_sequences, tokeniser, indel_config, data_buffer, pad_size=None, stick_to_start_prob=0.3):
    tokens = tokeniser.STANDARD_TOKENS
    independent_token_probs = np.ones(len(tokens)) / len(tokens)
    null_inpaint = tokeniser.INPAINT_OUTPUT_TOKENS[0]  # It doesn't matter - this in never trained on.
    num_successful = 0
    for clean_sequence in clean_sequences:
        training_features = list(
            data_pipeline(
                clean_sequence, tokens, independent_token_probs, data_buffer, indel_config,
                null_inpaint, pad_size, stick_to_start_prob, code_infill_prob=0.2
            )
        )
        # unpad
        assert all(len(ex.x) == pad_size for ex in training_features)
        assert all(len(ex.y) == pad_size for ex in training_features)
        assert all(len(ex.computation_mask) == pad_size for ex in training_features)
        assert all(len(ex.loss_mask) == pad_size for ex in training_features)
        xs = [ex.x[ex.computation_mask] for ex in training_features]
        ys = [ex.y[ex.computation_mask] for ex in training_features]
        indel = [ex.indel for ex in training_features]
        xs = [
            tokeniser.indel_input.tokens(x) if ind else tokeniser.inpaint_input.tokens(x)
            for x, ind in zip(xs, indel)
        ]
        ys = [
            tokeniser.indel_output.tokens(y) if ind else tokeniser.inpaint_output.tokens(y)
            for y, ind in zip(ys, indel)
        ]
        only_del = False
        if indel[-1]:
            mini = "".join(ys[-1]).replace(SpecialTokens.NOOP, "").replace(SpecialTokens.DEL, "")
            only_del = len(mini) == 0
            if not only_del:
                # If there is an insertion, then the inpaint example must have the
                # deletion cropped out.
                print("Must have an inpaint example last or indel with only dels.")
        for i in range(len(ys)):
            y = np.array(ys[i])
            x = np.array(xs[i])
            if x[0] != SpecialTokens.BOS:
                if training_features[i].computation_mask.sum() != pad_size:
                    print("x does not start with a BOS!")
                continue
            if x[-1] != SpecialTokens.EOS:
                if training_features[i].computation_mask.sum() != pad_size:
                    print("x does not end with a EOS!")
                continue
            if indel[i]:
                # Check (curr_indel_x, curr_indel_y) --> (curr_inpaint_x,)
                out = TokenOperations.indel_action(x, y, max_insertions=indel_config.max_insertions_data)
                if only_del and i+1 == len(xs):
                    continue
                next_input = np.array(xs[i+1])
                o = out[out!=SpecialTokens.INSERT_EXCESS]
                n = next_input[next_input!=SpecialTokens.INSERT_EXCESS]
                if len(o) != len(n):
                    # It is possible for there to be extra insertions that make the next
                    # item in the sequence bigger and thus the first must be padded.
                    # This is actually not correct- it's only the case where the next
                    # input was cropped to the start, it can be cropped arbitrarily.
                    o = o[:len(n)]
                recovered_next_input = (o == n).all()
                next_inpaint = not indel[i+1]
                if not next_inpaint:
                    print("Inpaint should follow indel example.")
                if not recovered_next_input:
                    print("The indel string does not recover the inpaint example.")
                    print("".join(next_input))
                    print("".join(out))
            else:
                # Check (curr_inpaint_x,) matches (curr_indel_y,)
                y = y.astype(x.dtype)  # Numpy casts it to single char array type.
                y[0] = SpecialTokens.BOS
                y[-1] = SpecialTokens.EOS
                valid = (x == y)[x != SpecialTokens.EMPTY].all()
                ex = training_features[i]
                mask = (ex.loss_mask[ex.computation_mask] == (x == SpecialTokens.EMPTY)).all()
                if not valid:
                    print("INVALID INPAINT EXAMPLE")
                    print("".join(x))
                    print("".join(y))
                if not mask:
                    print("Invalid inpaint mask")
                if i+1 < len(xs):
                    next_indel_example = np.array(xs[i+1])
                    if not (next_indel_example == y).all():
                        print("Invalid next indel example.")
        num_successful += 1
        if num_successful % 100 == 0:
            print(f"{num_successful} SUCCESSES")


def generate_deletion_mask(length, deletion_continue_p, deletion_start_p):
    """TODO: Improve the implementation to make it more efficient- e.g. I think this
    should be poisson."""
    mask = []
    inside = False
    for rand in np.random.rand(length):
        inside = rand < (deletion_continue_p if inside else deletion_start_p)
        mask.append(inside)
    return np.array(mask)


def uniform_random_token(tokens, size=1):
    return np.random.choice(tokens, size=size)


def random_token_data_dist(tokens, independent_token_probs, size=1):
    return np.random.choice(tokens, p=independent_token_probs, size=size)


def generate_insert(
    tokens,
    current_sequence,
    data_buffer,
    insertion_length_probabilities,
    independent_token_probs,
    insertion_config,
):
    length = np.random.choice(len(insertion_length_probabilities), p=insertion_length_probabilities)
    prob = np.random.rand()
    if prob < insertion_config.reinsert_self_slice_weight:
        i = np.random.randint(len(current_sequence))
        insert_raw = current_sequence[i:i+length]
    elif prob < insertion_config.buffer_insert_weight:
        sequence = data_buffer[np.random.choice(len(data_buffer))]
        length = min(length, len(sequence))
        diff = len(sequence) - length
        if diff > 0:
            i = np.random.randint(diff)
            insert_raw = sequence[i:i+length]
        else:
            insert_raw = sequence
    elif prob < insertion_config.uniform_token_weight:
        insert_raw = uniform_random_token(tokens, length)
    else:
        insert_raw = random_token_data_dist(tokens, independent_token_probs, length)

    return insert_raw


def generate_insertions(
    tokens,
    length,
    insertion_start_p,
    current_sequence,
    data_buffer,
    insertion_length_probabilities,
    independent_token_probs,
    insertion_config,
):
    # The +1 is for the start token, we do not need the end token as you cannot insert
    # after the end.
    insertions = []
    for i, rand in enumerate(np.random.rand(length + 1)):
        if rand < insertion_start_p:
            insert = generate_insert(
                tokens,
                current_sequence,
                data_buffer,
                insertion_length_probabilities,
                independent_token_probs,
                insertion_config=insertion_config,
            )
            insertions.append((i, insert))
    return insertions


def get_probs(
    max_insertions: int,
    deletion_start_halflife: int = 50,
    deletion_continue_halflife: int = 5,
    noinsertion_halflife: int = 50,
    insertion_continue_halflife: int = 5
):
    deletion_start_p = 1.0 - 0.5**(1/deletion_start_halflife)
    deletion_continue_p = 0.5**(1/deletion_continue_halflife)

    insertion_start_p = 1.0 - 0.5**(1/noinsertion_halflife)
    insertion_continue_p = 0.5**(1/insertion_continue_halflife)

    insertion_probs = [1 - insertion_continue_p]
    for _ in range(2*max_insertions-1):
        insertion_probs.append(insertion_continue_p * insertion_probs[-1])
    insertion_length_probabilities = np.array(insertion_probs)
    insertion_length_probabilities /= insertion_length_probabilities.sum()
    return insertion_length_probabilities, deletion_start_p, deletion_continue_p, insertion_start_p


if __name__ == "__main__":
    import json

    import jax
    config = InsertConfig(
        reinsert_self_slice_weight=0.06,
        buffer_insert_weight=0.9,
        uniform_token_weight=0.02,
        marginal_token_weight=0.02,
        max_insertions_data=10,
        deletion_start_halflife=20,
        deletion_continue_halflife=4,
        noinsertion_halflife=20,
        insertion_continue_halflife=5,
    )
    standard_tokens = list(dict(np.load('tokens.npz'))["standard_tokens"])
    tokeniser = Tokeniser(
        standard_tokens=standard_tokens,
        max_insertions=config.max_insertions_data,
    )
    with open("cleaned_data.json") as f:
        data = json.load(f)

    flat_data = data["ds1_train"] + data["ds2_train"] + data["ds3_train"] + data["wikitext"]

    # faster debugging
    flat_data = flat_data[:100]

    from tqdm import tqdm
    std_tokens = set(standard_tokens)
    safe_data = []
    for item in tqdm(flat_data):
        valid = True
        for char in item:
            if char not in std_tokens:
                valid = False
        if valid:
            safe_data.append(item)

    def safe_dataloader(num_iterations: int):
        for _ in range(num_iterations):
            yield safe_data[np.random.randint(len(safe_data))]


    def indel_batch_dataloader(iterator, batch_size: int):
        batch = []
        for batch_data in iterator:
            batch.append(batch_data)
            if len(batch) == batch_size:
                lens = np.array([[len(batch[i][j]) for i in range(len(batch))] for j in range(4)])
                if not (lens[:, 1:] == lens[:, :1]).all():
                    print(lens)
                yield jax.tree_util.tree_map(lambda *x: np.stack(list(x)), *batch)
                batch = []
            elif len(batch) > batch_size:
                print(f"Batch is too long now! {len(batch)}")


    loader = dataloader(
        safe_dataloader(num_iterations=1000000),
        tokeniser,
        config,
        data_buffer=safe_data,
        pad_size=1000,
        stick_to_start_prob=0.2,
    )

    def clean(out):
        for _from, _to in [
            ("<empty>", "_"),
            ("<del>", "-"),
            ("<null>", "0"),
            ("<start>", ">"),
            ("<end>", "<"),
            ("<noop>", "."),
            ("<pad>", " "),
        ]:
            out = out.replace(_from, _to)
        for i in range(1, tokeniser.MAX_INSERTIONS):
            rep = f"({i})" if len(str(i)) > 1 else str(i)
            out = out.replace(f"<insert-{i}>", rep)
        return out

    def pr(ex):
        ind = ex.indel
        if ind:
            print(clean("".join([tokeniser.indel_input.index2token[x] for x in ex.x])))
            print("-"*80)
            print(clean("".join([tokeniser.indel_output.index2token[x] for x in ex.y])))
        else:
            print(clean("".join([tokeniser.inpaint_input.index2token[x] for x in ex.x])))
            print("-"*80)
            print(clean("".join([tokeniser.inpaint_output.index2token[x] for x in ex.y])))


    collected_batches = []
    for batch in indel_batch_dataloader(loader, batch_size=16):
        break

    for i in range(16):
        ex = jax.tree_util.tree_map(lambda x: x[i], batch)
        print(f"Index: {i}; Indel: {ex.indel}; Comp: {ex.computation_mask.sum(axis=-1)}; Loss: {ex.loss_mask.sum(axis=-1)}")
        pr(ex)
        print("".join([str(c) for c in ex.computation_mask.astype(int)]))
        print("".join([str(c) for c in ex.loss_mask.astype(int)]))
        print("-"*80+"\n"*6)

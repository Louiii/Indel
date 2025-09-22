import numpy as np

from indel_transformer.data_augmentation import (
    InsertConfig,
    generate_deletion_mask,
    generate_insertions,
    get_probs,
    prepare_training_example,
    prepare_training_examples,
    prepare_training_features,
    sample_indels,
)
from indel_transformer.tokeniser import SpecialTokens, Tokeniser, TokenOperations

np.random.seed(0)


def invertibility_test(raw_string, corruption_insertions, corruption_deletion_mask):
    data = TokenOperations.prepare_string(raw_string, pad_size=None)

    big_num = corruption_deletion_mask.shape[0] + 1
    tokeniser = Tokeniser(list(set(list(raw_string))), max_insertions=big_num)

    (
        corrupted_sequence, corrupt_to_clean_indel_tokens, inpaint_input, inpaint_output
    ) = prepare_training_example(
        data, corruption_insertions, corruption_deletion_mask, tokeniser
    )
    assert corrupted_sequence[0] == SpecialTokens.BOS, "".join(corrupted_sequence)
    assert corrupted_sequence[-1] == SpecialTokens.EOS, "".join(corrupted_sequence)
    assert (data == inpaint_output).all().item()


def invertibility_tests(num_tests=100):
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
    insertion_length_probabilities, deletion_start_p, deletion_continue_p, insertion_start_p = get_probs(
        max_insertions=config.max_insertions_data,
        deletion_start_halflife=config.deletion_start_halflife,
        deletion_continue_halflife=config.deletion_continue_halflife,
        noinsertion_halflife=config.noinsertion_halflife,
        insertion_continue_halflife=config.insertion_continue_halflife,
    )
    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ")
    insertion_length_probabilities, _, _, _ = get_probs(max_insertions=10)
    independent_token_probs = np.ones(len(alphabet)) / len(alphabet)
    for _ in range(num_tests):
        raw_string = np.random.choice(alphabet, size=np.random.randint(5, 60), replace=True)
        corruption_deletion_mask = generate_deletion_mask(
            len(raw_string),
            deletion_continue_p=deletion_continue_p,
            deletion_start_p=deletion_start_p,
        )
        # We must fix the BOS/EOS to be false.
        corruption_deletion_mask = np.concatenate([
            np.zeros(1, dtype=bool), corruption_deletion_mask, np.zeros(1, dtype=bool)
        ])
        length = len(raw_string) - corruption_deletion_mask.sum()
        corruption_insertions = generate_insertions(
            alphabet,
            length=length,
            insertion_start_p=insertion_start_p,
            current_sequence=raw_string,
            data_buffer=[alphabet],
            insertion_length_probabilities=insertion_length_probabilities,
            independent_token_probs=independent_token_probs,
            insertion_config=config,
        )
        # Account for the BOS
        corruption_insertions = [(i+1, ins) for i, ins in corruption_insertions]

        invertibility_test(
            raw_string=raw_string,
            corruption_insertions=corruption_insertions,
            corruption_deletion_mask=corruption_deletion_mask,
        )
    print(f"Passed {num_tests} invertibility tests.")


def test_overflow(raw_string, corruption_insertions, corruption_deletion_mask):
    # Test the overflow
    tokeniser = Tokeniser(list(set(list(raw_string))), 2)

    data = TokenOperations.prepare_string(raw_string, pad_size=None)
    indel_feat, inpaint_feat = prepare_training_features(
        data, corruption_insertions, corruption_deletion_mask, tokeniser
    )
    print(indel_feat, end="\n\n\n")
    print(inpaint_feat)


def _inference_rollout(input_data, model, max_insertions, max_iterations=5, print_out=True):
    pr = print if print_out else lambda x:x
    pr(f"{input_data=}")
    inpaint_output = input_data
    for iteration in range(max_iterations):
        pr(f"{iteration=}")
        extra = "So we still have our <insert-excess> token... so we must predict again\n\tAgain, " if iteration else ""
        pr(f"\t{extra}let's say we have a good model which can predict the indels correctly")
        input_data = inpaint_output
        insertions, deletions = model(input_data, mode=0, i=iteration)
        # deletions = input_data == SpecialTokens.INSERT_EXCESS
        # insertions = [(len(part1) + max_insertions, missing_part[max_insertions:])]
        if iteration:
            pr("\t\tA key point is that the <insert-excess> is used for indel token prediction but must be removed afterwards")
            pr("\t\tDuring training this must be considered, this position should be masked.")

        indel_tokens = TokenOperations.get_indel_string(
            insertions=insertions,
            deletion_mask=deletions,
            max_insertions=max_insertions,
        )
        pr(f"\t{SpecialTokens.NOOP}='.' {SpecialTokens.INSERT_MORE}='+' {SpecialTokens.DEL}='-'\n\t"+"".join([
            tok.replace(SpecialTokens.NOOP, ".").replace(SpecialTokens.INSERT_MORE, "+").replace(SpecialTokens.DEL, "-")
            for tok in indel_tokens
        ]) + "\n\t" + "".join([token for token in input_data]))
        ins_more, = np.where(np.array(indel_tokens) == SpecialTokens.INSERT_MORE)
        if len(ins_more):
            pr(f"\t^ Look we got an <insert-more> token! At index {ins_more}")
        excess_locs, = np.where(input_data == SpecialTokens.INSERT_EXCESS)
        if len(excess_locs):
            pr(f"\tOur input data has an insert excess at {excess_locs}")
        pr("\tSo... we must expand it...")
        inpaint_input = TokenOperations.indel_action(input_data, indel_tokens, max_insertions)
        pr("\t"+"".join([token.replace(SpecialTokens.EMPTY, "_") for token in inpaint_input]))

        pr("\tNow lets pretend we have a good model which correctly predicts the empty tokens")
        inpaint_output = model(inpaint_input, mode=1, i=iteration)
        # inpaint_output = np.array(inpaint_input)
        # inpaint_output[inpaint_input == SpecialTokens.EMPTY] = list(missing_part[max_insertions:2*max_insertions])
        pr("\t"+"".join(inpaint_output))
        if SpecialTokens.INSERT_EXCESS not in inpaint_output:
            break
    return iteration + 1, inpaint_output


def _inf_rollout_test(max_insertions=10):
    # Inference case: we need to insert more tokens than max tokens.
    part1 = "ABCDEFGHIJ"
    missing_part = "KLMNOPQRSTUVWXYZabcdefghijklmn"
    part2 = "opqrstuvwxyz "
    input_data = part1 + part2
    target_data = part1 + missing_part + part2

    def model(x, mode, i):
        if mode == 0:
            dls = x == SpecialTokens.INSERT_EXCESS
            ins = [(len(part1) + i*max_insertions, missing_part[i*max_insertions:])]
            return (ins, dls)
        else:
            inpaint_output = np.array(x)
            inpaint_output[x == SpecialTokens.EMPTY] = list(
                missing_part[i * max_insertions:(i+1) * max_insertions]
            )
            return inpaint_output

    num_iter, out = _inference_rollout(
        np.array(list(input_data)), model, max_insertions, max_iterations=40, print_out=False
    )

    tests = True
    expected = int(np.ceil(len(missing_part) / max_insertions))
    if num_iter != expected:
        print(f"There are {len(missing_part)} slots to fill and a buffer size of {max_insertions}")
        print(f"This should take {expected} and it took {num_iter}")
        tests = False

    if target_data != "".join(out):
        print(f"FAILED reconstruction: {target_data} != {''.join(out)}")
        tests = False
    return tests


def inf_rollout_tests():
    all_tests = []
    for i in range(1, 40):
        all_tests.append(_inf_rollout_test(max_insertions=i))
    print(f"{100.0 * sum(all_tests) / len(all_tests):.2f}% inf rollout test success")


def test_multistep_indel_example(target_data, corruption_deletion_mask, max_insertions):
    tokeniser = Tokeniser(
        standard_tokens=list(set(list(target_data))),
        max_insertions=max_insertions,
    )

    corruption_trajectory = prepare_training_examples(
        clean_sequence=np.array(list(target_data)),
        corruption_insertions=[],
        corruption_deletion_mask=corruption_deletion_mask,
        tokeniser=tokeniser,
    )
    result = "".join(corruption_trajectory[-1].y)
    # result = result.replace("<insert-excess>", "")
    same = result == target_data
    assert same, f"{result=} != {target_data}"


def test_multistep_indel_examples(num_tests=100):
    part1 = "ABCDEFGHIJ"
    missing_part = "KLMNOPQRSTUVWXYZabcdefghijklmn"
    part2 = "opqrstuvwxyz "
    for max_insertions in range(3, 32):
        target_data = part1 + missing_part + part2
        corruption_deletion_mask=np.array(
            [0]*len(part1)+[1]*len(missing_part)+[0]*len(part2), dtype=bool
        )
        test_multistep_indel_example(target_data, corruption_deletion_mask, max_insertions)
    print("Passed single deletion example!")

    for max_insertions in range(3, 32):
        target_data = part1 + missing_part + part2 + part1 + missing_part + part2
        corruption_deletion_mask=np.array(
            [0]*len(part1)+[1]*len(missing_part)+[0]*len(part2)+
            [0]*len(part1)+[1]*len(missing_part)+[0]*len(part2),
            dtype=bool
        )
        test_multistep_indel_example(target_data, corruption_deletion_mask, max_insertions)
    print("Passed double deletion example!")

    # Generate a complex indel example with long deletions
    config = InsertConfig(
        reinsert_self_slice_weight=0.05,
        buffer_insert_weight=0,
        uniform_token_weight=0.95,
        marginal_token_weight=0,
        max_insertions_data=10,
        deletion_start_halflife=20,
        deletion_continue_halflife=4,
        noinsertion_halflife=20,
        insertion_continue_halflife=5,
    )
    clean_sequence = np.array(list((part1 + missing_part + part2) * 2))
    alphabet = list(set(list(clean_sequence)))
    independent_token_probs = np.ones(len(alphabet)) / len(alphabet)
    for _ in range(num_tests):
        insertions, deletions = sample_indels(
            clean_sequence,
            alphabet=alphabet,
            independent_token_probs=independent_token_probs,
            data_buffer=[],
            config=config,
        )
        corrupted_sequence, clean_insertions, clean_deletion_mask = TokenOperations.apply_deletion_then_insertion(
            clean_sequence, insertions, deletions
        )
        tokeniser = Tokeniser(standard_tokens=alphabet, max_insertions=10)
        corruption_trajectory = prepare_training_examples(
            clean_sequence=clean_sequence,
            corruption_insertions=insertions,
            corruption_deletion_mask=deletions,
            tokeniser=tokeniser,
        )
        result = "".join(corruption_trajectory[-1].y)
        clean = "".join(clean_sequence)
        assert clean==result, f"\n{clean}\n!=\n{result}\n{insertions}\n{''.join([str(int(d)) for d in deletions])}"
        # import difflib
        # assert clean==result, "".join(difflib.ndiff(clean, result))
        corr_targ = "".join(corrupted_sequence)
        corr = "".join(corruption_trajectory[0].x)
        assert corr_targ==corr, f"\n{corr_targ}\n!=\n{corr}"
    print(f"Successfully passed {num_tests} trajectory tests")


def run_tests():
    raw_string = "CLEAN DATA"
    corruption_insertions = [(1, "ALL "), (2, 'ORRUPT')]
    corruption_deletion_mask = np.array([0,0,1,0,1,1,1,0,1,1,1,0], dtype=bool)

    invertibility_test(
        raw_string=raw_string,
        corruption_insertions=corruption_insertions,
        corruption_deletion_mask=corruption_deletion_mask,
    )
    invertibility_tests(num_tests=1000)
    test_overflow(raw_string, corruption_insertions, corruption_deletion_mask)
    inf_rollout_tests()
    test_multistep_indel_examples()


run_tests()
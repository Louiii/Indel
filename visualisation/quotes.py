import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from indel_transformer.data_augmentation import (
    InsertConfig,
    generate_deletion_mask,
    generate_insertions,
    get_probs,
)
from indel_transformer.tokeniser import SpecialTokens, TokenOperations

np.random.seed(0)

# I just asked chatGPT-4o for the top ten quotes.
quotes = [
    "I think, therefore I am.",
    "Be the change that you wish to see in the world.",
    "Injustice anywhere is a threat to justice everywhere.",
    "To be, or not to be: that is the question.",
    "The only thing we have to fear is fear itself.",
    "That which does not kill us makes us stronger.",
    "Give me liberty, or give me death!",
    "Imagination is more important than knowledge.",
    "An eye for an eye makes the whole world blind.",
    "The unexamined life is not worth living."
]

more_quotes = [
    "Speak softly and carry a big stick.",
    "That's one small step for man, one giant leap for mankind.",
    "Float like a butterfly, sting like a bee.",
    "Ask not what your country can do for you — ask what you can do for your country.",
    "Power tends to corrupt, and absolute power corrupts absolutely.",
    "Those who cannot remember the past are condemned to repeat it.",
    "The pen is mightier than the sword.",
    "Keep your friends close, but your enemies closer.",
    "I have a dream.",
    "Not all those who wander are lost."
]


def corrupt_sequence(sequence, config):
    corruption_deletion_mask = generate_deletion_mask(
        len(sequence)-2, deletion_continue_p=deletion_continue_p, deletion_start_p=deletion_start_p
    )
    length = len(sequence)-2 - corruption_deletion_mask.sum()
    corruption_insertions = generate_insertions(
        alphabet,
        length=length,
        insertion_start_p=insertion_start_p,
        current_sequence=sequence[1:-1],
        data_buffer=more_quotes,
        insertion_length_probabilities=insertion_length_probabilities,
        independent_token_probs=independent_token_probs,
        insertion_config=config,
    )
    # changes = (corruption_deletion_mask, corruption_insertions)

    # We must fix the BOS/EOS to be true.
    corruption_deletion_mask = np.concat([
        np.zeros(1, dtype=bool), corruption_deletion_mask, np.zeros(1, dtype=bool)
    ])
    corruption_insertions = [(i+1, ins) for i, ins in corruption_insertions]
    
    sequence, rev_insertions, rev_deletions = TokenOperations.apply_deletion_then_insertion(
        sequence, corruption_insertions, corruption_deletion_mask
    )
    changes = ([(i-1, ins) for i, ins in rev_insertions], rev_deletions[1:-1])
    return sequence, changes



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
alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ")

extra = list(set(list("".join(more_quotes))) - set(alphabet))
alphabet += extra

insertion_length_probabilities, deletion_start_p, deletion_continue_p, insertion_start_p = get_probs(
    max_insertions=config.max_insertions_data,
    deletion_start_halflife=config.deletion_start_halflife,
    deletion_continue_halflife=config.deletion_continue_halflife,
    noinsertion_halflife=config.noinsertion_halflife,
    insertion_continue_halflife=config.insertion_continue_halflife,
)
independent_token_probs = np.ones(len(alphabet)) / len(alphabet)

# raw_string = "\t".join(quotes)

def run_corruption(raw_string, rounds):
    data = np.array(list(TokenOperations.prepare_string(raw_string, pad_size=None)))

    corruption_trajectory = ["".join(data[1:-1])]
    changes = []
    for _ in range(rounds):
        # print("".join(data))
        data, change = corrupt_sequence(data, config=config)
        assert SpecialTokens.BOS == data[0]
        assert SpecialTokens.EOS == data[-1]
        corruption_trajectory.append("".join(data[1:-1]))
        changes.append(change)
    return corruption_trajectory, changes


def animate_trajectories(trajectories, all_changes):
    """
    Visualizes string edit trajectories with deletions (red) and insertions (green).
    Animation cycles through:
        original → deletion highlight → after deletions → insertion highlight → full updated string
    """
    num_examples = len(trajectories)
    trajectory_length = len(trajectories[0])
    # Dynamically determine max length across all trajectory steps
    max_len = 80

    fig_width = 8
    fig_height = 4

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    plt.subplots_adjust(top=0.98, bottom=0.02, left=0.02, right=0.98, hspace=0, wspace=0)

    ax.set_xlim(0, max_len)
    ax.set_ylim(0, num_examples)
    ax.axis('off')

    # Set up text objects for every position in each row
    texts = []
    for i in reversed(range(num_examples)):
        row_texts = []
        for j in range(max_len):
            text = ax.text(j*1.4, i, '', family='monospace', fontsize=18, va='bottom', ha='left')
            row_texts.append(text)
        texts.append(row_texts)

    current_example = 0
    sub_frame = 0  # Now cycles through 4 per step

    def update(frame):
        nonlocal current_example, sub_frame
        if current_example < num_examples:
            k = sub_frame // 4  # Which transition step in trajectory
            phase = sub_frame % 4  # Which part of the 4-phase cycle

            row_texts = texts[current_example]
            if k < trajectory_length - 1:
                s1 = trajectories[current_example][k]
                s2 = trajectories[current_example][k + 1]
                deletions = all_changes[current_example][k][1]
                insertions = all_changes[current_example][k][0]

                # Apply deletion
                s1_after_deletion = ''.join([c for i, c in enumerate(s1) if not deletions[i]])

                # Phase 0: original (black)
                if phase == 0:
                    for j in range(max_len):
                        if j < len(s1):
                            row_texts[j].set_text(s1[j])
                            row_texts[j].set_color('black')
                        else:
                            row_texts[j].set_text('')

                # Phase 1: show deletions in red
                elif phase == 1:
                    for j in range(max_len):
                        if j < len(s1):
                            row_texts[j].set_text(s1[j])
                            row_texts[j].set_color('red' if deletions[j] else 'black')
                        else:
                            row_texts[j].set_text('')

                # Phase 2: show after deletions (black)
                elif phase == 2:
                    for j in range(max_len):
                        if j < len(s1_after_deletion):
                            row_texts[j].set_text(s1_after_deletion[j])
                            row_texts[j].set_color('black')
                        else:
                            row_texts[j].set_text('')

                # Phase 3: show insertions in green on s2
                elif phase == 3:
                    # Build insertion map
                    insert_map = [False] * len(s2)
                    for idx, ins_str in insertions:
                        for i in range(len(ins_str)):
                            if idx + i < len(s2):  # Just in case
                                insert_map[idx + i] = True
                    for j in range(max_len):
                        if j < len(s2):
                            row_texts[j].set_text(s2[j])
                            row_texts[j].set_color('green' if insert_map[j] else 'black')
                        else:
                            row_texts[j].set_text('')
            else:
                # Final step: show last string in black
                s = trajectories[current_example][-1]
                for j in range(max_len):
                    if j < len(s):
                        row_texts[j].set_text(s[j])
                        row_texts[j].set_color('black')
                    else:
                        row_texts[j].set_text('')

            # Advance frame
            sub_frame += 1
            if sub_frame >= 4 * (trajectory_length - 1) + 1:
                sub_frame = 0
                current_example += 1

        return [t for row in texts for t in row]

    total_frames = num_examples * (4 * (trajectory_length - 1) + 1)
    # total_frames = 40
    ani = FuncAnimation(fig, update, frames=total_frames, interval=400, blit=True)
    ani.save('corruption_trajectories.mp4', writer='ffmpeg', fps=8, dpi=100)


def generate_and_plot_trajectories():
    trajectories = []
    all_changes = []
    for quote in quotes:
        corruption_trajectory, changes = run_corruption(quote, rounds=8)
        for seq in corruption_trajectory[::-1]:
            print(seq)
        trajectories.append(corruption_trajectory[::-1])
        all_changes.append(changes[::-1])
        print("-"*80)

    animate_trajectories(trajectories, all_changes)


generate_and_plot_trajectories()
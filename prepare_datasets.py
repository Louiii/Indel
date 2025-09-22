import ast
import json
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

MAX_LENGTH = 2048
CODE_DELIM = "§"

ds1 = load_dataset("iamtarun/python_code_instructions_18k_alpaca")
ds2 = load_dataset("jtatman/python-code-dataset-500k")


# Replace with your actual Hugging Face token
secrets = {
    line.split("=")[0]: line.split("=")[1]
    for line in Path(".secrets").read_text().split("\n")
}

# Load the gated dataset
try:
    ds3 = load_dataset("nampdn-ai/tiny-codes", token=secrets["hf_token"])
    print("Dataset loaded successfully!")
    print(f"Total examples: {len(ds3['train'])}")
    print("First example:", ds3['train'][0])
except Exception as e:
    print(f"Error loading dataset: {e}")



# URL for MBPP dataset
url = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"

# Download and read the JSONL file
mbpp_data = []
try:
    with urllib.request.urlopen(url) as response:
        for line in response:
            # Decode each line (bytes to string) and parse as JSON
            example = json.loads(line.decode('utf-8'))
            mbpp_data.append(example)
except urllib.error.HTTPError as e:
    print(f"HTTP Error: {e}")
except json.JSONDecodeError as e:
    print(f"JSON Decode Error: {e}")

# Print first problem and total count
if mbpp_data:
    print("First problem:", mbpp_data[0])
    print(f"Total problems: {len(mbpp_data)}")

## Can setup training examples which are similar to MBPP
# I.e. 
#  {'text': 'Write a python function to left rotate the string.',
#   'code': 'def left_rotate(s,d):\r\n    tmp = s[d : ] + s[0 : d]\r\n    return tmp  ',
#   'task_id': 973,
#   'test_setup_code': '',
#   'test_list': ['assert left_rotate("python",2) == "thonpy"   ',
#    'assert left_rotate("bigdata",3 ) == "databig" ',
#    'assert left_rotate("hadoop",1 ) == "adooph" '],
#   'challenge_test_list': []},
# Then create a prompt / string:
# """Task: Write a python function to left rotate the string.
# ```python
# def left_rotate(s,d):
#     tmp = s[d : ] + s[0 : d]
#     return tmp  
# ```
# """
# Mark the python code as a deletion.


def standardise_ds1(example):
    instruction = example['instruction']
    extracted_code = example["output"]
    return {"instruction": instruction, "code": extracted_code}

def standardise_ds2(example):
    instruction = example['instruction']
    extracted_code = example["output"].split("```python\n")[-1].split("```")[0]
    return {"instruction": instruction, "code": extracted_code}

def standardise_ds3(example):
    if example["programming_language"] == "Python":
        instruction = example['prompt']
        extracted_code = example["response"].split("```python\n")[-1].split("```")[0]
    else:
        instruction = ""
        extracted_code = ""
    return {"instruction": instruction, "code": extracted_code}

def filter_data(ds, standardise_ds):
    filtered_ds = []
    for ex in ds:
        ex = standardise_ds(ex)
        if len(ex['instruction']) and len(ex['code']) and len(ex['instruction'] + ex['code']) < MAX_LENGTH:
            try:
                ast.parse(ex['code'])  # Ensure valid Python syntax
                filtered_ds.append(f"{ex['instruction']}{CODE_DELIM}{ex['code']}")
            except SyntaxError:
                continue
    return filtered_ds


wikitext = load_dataset("wikitext", "wikitext-103-raw-v1")['train']
nl_examples = []
for ex in wikitext:
    text = ex['text'].strip()
    if 100 < len(text) < MAX_LENGTH:
        nl_examples.append(text)  # Format as empty task + NL, or just NL
    if len(nl_examples) >= 10000:
        break


# Currently I am filtering the data by length until I implement titan
data = {}
data["ds1_train"] = filter_data(ds1["train"], standardise_ds1)
data["ds2_train"] = filter_data(ds2["train"], standardise_ds2)
data["ds3_train"] = filter_data(ds3["train"], standardise_ds3)
data["wikitext"] = nl_examples
data["mbpp_test"] = mbpp_data  # filter and prepare this one later.


with open("data.json", "w") as f:
    json.dump(data, f)

print("Saved datasets.")
for k, v in data.items():
    print(f"{k}: {len(v)}")






# flat_data = {k: v for k, v in data.items() if k != "mbpp_test"}
# flat_data["mbpp_test"] = ["".join([str(v) for v in ex.values()]) for ex in data["mbpp_test"]]

# dataset_level_token_frequencies = {}
# for k, exs in flat_data.items():
#     token_counts = defaultdict(int)
#     for ex in tqdm(exs):
#         for char in ex:
#             token_counts[char] += 1
#     dataset_level_token_frequencies[k] = dict(token_counts)


# # Refined filtering function
# def is_standard_token(c):
#     if not c or not c.isprintable():
#         return False
#     code = ord(c)
#     category = unicodedata.category(c)
#     # Allow only \t \n \r for controls
#     if category.startswith('C'):
#         return c in '\t\n\r'
#     # For symbols, allow only common Python ones
#     if category.startswith('S') and not c in '+-*/%=!@#$^&|~`< >§':
#         return False
#     # Exclude math letters, enclosed, flags, variation selectors, zero-width, box drawing, braille, runes
#     rejected_ranges = [
#         (0x1D00, 0x1DFF),  # Phonetic extensions
#         (0x2100, 0x214F),  # Letterlike symbols
#         (0x2460, 0x24FF),  # Enclosed alphanum
#         (0x1F100, 0x1F1FF),  # Enclosed alphanum supplement, flags
#         (0xFE00, 0xFE0F),  # Variation selectors
#         (0x2000, 0x206F),  # General punctuation (includes zero-width)
#         (0x2500, 0x257F),  # Box drawing
#         (0x2800, 0x28FF),  # Braille
#         (0x16A0, 0x16FF),  # Runes
#         (0x2190, 0x21FF),  # Arrows
#         (0x2200, 0x22FF),  # Math operators
#         (0x1D400, 0x1D7FF),  # Math alphanumeric
#     ]
#     if any(low <= code <= high for low, high in rejected_ranges):
#         return False
#     # Allow Latin basic and extended for accents
#     return 0x0020 <= code <= 0x017F or c == '§'

# # Collect all unique tokens
# all_tokens = set()
# for freqs in dataset_level_token_frequencies.values():
#     all_tokens.update(freqs.keys())

# # Classify
# standard_tokens = sorted([char for char in all_tokens if is_standard_token(char)], key=ord)
# rejected_tokens = sorted([char for char in all_tokens if char not in standard_tokens], key=ord)

# # Save
# with open("tokens.json", "w", encoding="utf-8") as f:
#     json.dump({
#         "standard_tokens": standard_tokens,
#         "rejected_tokens": rejected_tokens
#     }, f, ensure_ascii=False, indent=4)

# print(f"Saved tokens.json with {len(standard_tokens)} standard and
# {len(rejected_tokens)} rejected tokens.")

with open("data.json") as f:
    data = json.load(f)



bad_examples = {}
dataset_level_token_frequencies = {}
for k, exs in data.items():
    token_counts = defaultdict(int)
    cleaned = []
    bad = []
    for ex in exs:
        try:
            if isinstance(ex, dict):
                str_ex = "\n".join([f"{k}:{v}" for k, v in ex.items()])
            else:
                str_ex = ex
            # Decode to test validity of escape sequences
            normalized_ex = str_ex.encode('utf-8').decode('unicode_escape')
            cleaned.append(ex)
            for char in normalized_ex:
                token_counts[char] += 1
        except UnicodeDecodeError:
            bad.append(ex)
    data[k] = cleaned
    dataset_level_token_frequencies[k] = dict(token_counts)
    if bad:
        bad_examples[k] = bad

if bad_examples:
    # Optional: save or print number of bad examples
    for k, bad in bad_examples.items():
        print(f"{k}: removed {len(bad)} invalid examples due to UnicodeDecodeError.")

    # Optional: save bad examples for inspection
    with open("bad_examples.json", "w", encoding="utf-8") as f:
        json.dump(bad_examples, f, ensure_ascii=False, indent=4)


def is_standard_token(c):
    if not c:
        return False
    if c in '\t\n\r':
        return True  # Allow these control characters
    if not c.isprintable():
        return False
    code = ord(c)
    # Reject unpaired surrogates
    if 0xD800 <= code <= 0xDFFF:
        return False
    category = unicodedata.category(c)
    # Disallow other control characters
    if category.startswith('C'):
        return False
    # Allow only common Python symbols
    if category.startswith('S') and not c in '+-*/%=!@#$^&|~`< >§':
        return False
    # Reject based on range
    rejected_ranges = [
        (0x1D00, 0x1DFF), (0x2100, 0x214F), (0x2460, 0x24FF),
        (0x1F100, 0x1F1FF), (0xFE00, 0xFE0F), (0x2000, 0x206F),
        (0x2500, 0x257F), (0x2800, 0x28FF), (0x16A0, 0x16FF),
        (0x2190, 0x21FF), (0x2200, 0x22FF), (0x1D400, 0x1D7FF),
    ]
    if any(low <= code <= high for low, high in rejected_ranges):
        return False
    # Allow Latin basic and extended for accents
    return 0x0020 <= code <= 0x017F or c == '§'


# Collect all unique tokens
all_tokens = set()
for freqs in dataset_level_token_frequencies.values():
    all_tokens.update(freqs.keys())

# Classify with debug
standard_tokens = sorted([char for char in all_tokens if is_standard_token(char)], key=ord)
rejected_tokens = sorted([char for char in all_tokens if char not in standard_tokens], key=ord)

# Convert lists of characters to numpy arrays of strings
standard_tokens_arr = np.array(standard_tokens, dtype='<U32')  # or just str
rejected_tokens_arr = np.array(rejected_tokens, dtype='<U32')

# Save to compressed .npz file
np.savez_compressed(
    "tokens.npz",
    standard_tokens=standard_tokens_arr,
    rejected_tokens=rejected_tokens_arr
)
print(f"Saved tokens.npz with {len(standard_tokens)} standard and {len(rejected_tokens)} rejected tokens.")



# Load tokens
loaded = np.load("tokens.npz")
standard_tokens = loaded['standard_tokens'].tolist()
rejected_tokens = loaded['rejected_tokens'].tolist()


def plot_token_freqs(dataset_level_token_frequencies, standard_tokens, rejected_tokens):
    from collections import defaultdict

    import matplotlib.pyplot as plt
    import seaborn as sns

    def remove_surrogates(text):
        return ''.join(c if not (0xD800 <= ord(c) <= 0xDFFF) else " " for c in text)

    # Set Seaborn style for a clean, modern look
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 8,
        'ytick.labelsize': 10,
        'figure.dpi': 300,
    })

    # Compute overall frequencies for sorting (for standard tokens)
    overall_freq = defaultdict(int)
    for d in dataset_level_token_frequencies.values():
        for char, count in d.items():
            overall_freq[char] += count

    # Sort standard tokens by overall frequency (descending)
    standard_tokens_sorted = sorted(standard_tokens, key=lambda c: -overall_freq[c])

    # Plot
    n_datasets = len(dataset_level_token_frequencies)
    fig, axs = plt.subplots(n_datasets, 2, figsize=(20, 3 * n_datasets), sharey='col', gridspec_kw={'width_ratios': [1, 1]})
    datasets = list(dataset_level_token_frequencies.keys())
    colors = sns.color_palette("muted", n_colors=n_datasets)

    for i, k in enumerate(datasets):
        d = dataset_level_token_frequencies[k]
        
        # Standard tokens (left column)
        freqs_std = [d.get(token, 0) for token in standard_tokens_sorted]
        axs[i, 0].bar(range(len(freqs_std)), freqs_std, color=colors[i], width=0.8, align='center')
        axs[i, 0].set_yscale('log')
        axs[i, 0].set_ylim(bottom=1, top=max(max(freqs_std, default=1), 10**6))
        axs[i, 0].set_ylabel(f'{k}')  # Dataset name as y-axis label

        # Dataset-specific rejected tokens (right column)
        all_rejected = set(d.keys()) - set(standard_tokens)
        rejected_freqs = {char: d[char] for char in all_rejected}
        sorted_rejected = sorted(rejected_freqs.items(), key=lambda x: -x[1])[:100]  # Top 100 by dataset frequency
        rejected_tokens = [char for char, _ in sorted_rejected]
        freqs_rej = [count for _, count in sorted_rejected]
        axs[i, 1].bar(range(len(freqs_rej)), freqs_rej, color=colors[i], width=0.8, align='center')
        axs[i, 1].set_yscale('log')
        axs[i, 1].set_ylim(bottom=1, top=max(max(freqs_rej, default=1), 10**6))

        # Grouped x-tick labels (4 per line)
        def group_labels(labels, n=4):
            grouped = []
            midpoints = []
            for start in range(0, len(labels), n):
                group = [remove_surrogates(char) for char in labels[start:start + n]]
                grouped.append('\n'.join(f' {c}' if idx > 0 else c for idx, c in enumerate(group)))
                mid = start + (len(group) - 1) / 2  # Midpoint of group
                midpoints.append(mid)
            return grouped, midpoints

        # Standard tokens x-ticks
        n_ticks_std = len(standard_tokens_sorted)  # Use all for accuracy
        tick_labels_std = standard_tokens_sorted[:n_ticks_std]
        grouped_labels_std, group_positions_std = group_labels(tick_labels_std)
        if i == n_datasets - 1:  # Only show for bottom subplot
            axs[i, 0].set_xticks(group_positions_std)
            axs[i, 0].set_xticklabels(grouped_labels_std, rotation=0, ha='center', va='top', y=-0.05)  # Drop down height
        else:
            axs[i, 0].set_xticks([])  # Hide for upper subplots

        # Rejected tokens x-ticks
        n_ticks_rej = len(rejected_tokens)  # Use actual number of dataset-specific rejected tokens
        tick_labels_rej = rejected_tokens[:n_ticks_rej]
        grouped_labels_rej, group_positions_rej = group_labels(tick_labels_rej, n=1)
        # if i == n_datasets - 1:  # Only show for bottom subplot
        axs[i, 1].set_xticks(group_positions_rej)
        axs[i, 1].set_xticklabels(grouped_labels_rej, rotation=0, ha='center', va='top', y=-0.05)  # Drop down height
        # else:
            # axs[i, 1].set_xticks([])  # Hide for upper subplots

    # Column suptitles
    fig.text(0.25, 0.98, 'Standard Tokens', ha='center', va='top', fontsize=16)
    fig.text(0.75, 0.98, 'Top 100 Rejected Tokens', ha='center', va='top', fontsize=16)

    # Set overall x-label
    fig.text(0.5, 0.02, 'Tokens (Ordered by Overall Frequency for Standard, Dataset Frequency for Rejected)', ha='center')

    # Increase space between subplots
    plt.subplots_adjust(hspace=0.3)

    plt.savefig('token_frequencies.png')
    print("Saved plot to token_frequencies.png")
    plt.close()

plot_token_freqs(dataset_level_token_frequencies, standard_tokens, rejected_tokens)




# mbpp_data = data["mbpp_test"]


# import json
# import tokenize
# import warnings
# from collections import Counter, defaultdict
# from io import BytesIO

# from tqdm import tqdm

# Config
max_non_standard = 0

# # Load rejected characters
# with open("tokens.json", "r", encoding="utf-8") as f:
#     rejected_set = set(json.load(f)["rejected_tokens"])

import ast
import tokenize
import warnings
from collections import defaultdict
from io import BytesIO

from tqdm import tqdm

# # Define rejected_set and max_non_standard
# rejected_set = set(chr(i) for i in range(32) if i not in (9, 10, 13))  # Control characters except \t, \n, \r
# max_non_standard = 0  # Reject if any non-standard characters are found outside
# strings/comments

rejected_set = set(rejected_tokens)

# Normalize quotes and check for non-standard outside strings/comments
def has_non_standard_in_code_body(code, rejected_set):
    if not code:
        return False, []

    # Normalize smart quotes
    code = (code.replace('’', "'")
                .replace('‘', "'")
                .replace('”', '"')
                .replace('“', '"'))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            lines = code.splitlines(keepends=True)
            code_bytes = code.encode('utf-8')
            tokens = tokenize.tokenize(BytesIO(code_bytes).readline)

            spans = []
            for tok in tokens:
                if tok.type in (tokenize.STRING, tokenize.COMMENT):
                    start_line, start_col = tok.start
                    end_line, end_col = tok.end
                    start_idx = sum(len(lines[i]) for i in range(start_line - 1)) + start_col
                    end_idx = sum(len(lines[i]) for i in range(end_line - 1)) + end_col
                    spans.append((start_idx, end_idx))

            non_std = []
            for idx, char in enumerate(code):
                if char in '\t\n\r':
                    continue
                if char in rejected_set and not any(start <= idx < end for start, end in spans):
                    non_std.append(char)
                    if len(non_std) > max_non_standard:
                        return True, non_std
            # If no non-standard chars found, check syntax validity
            ast.parse(code)
            return False, non_std

    except (tokenize.TokenError, IndentationError, SyntaxError):
        non_std = [c for c in code if c in rejected_set and c not in '\t\n\r']
        if non_std:
            return True, non_std[:5]
        else:
            return True, ["Tokenization failed"]

# Filtering
filtered_data = {}
rejected_reasons = defaultdict(list)

for dataset_name, examples in tqdm(data.items(), desc="Filtering datasets"):
    filtered_examples = []
    orig_len = len(examples)

    if dataset_name == "mbpp_test":
        for ex in examples:
            # Fail-fast if we unexpectedly get a string instead of a dict
            if not isinstance(ex, dict):
                rejected_reasons[dataset_name].append("Expected dict but got string")
                continue

            code = ex.get('code', '')

            # Removed unicode_escape normalization as it can introduce issues like interpreting escapes incorrectly
            reject, chars = has_non_standard_in_code_body(code, rejected_set)
            if reject:
                reason = f"Non-standard: {''.join(chars)}..." if isinstance(chars, list) else chars
                rejected_reasons[dataset_name].append(reason)
            else:
                filtered_examples.append(ex)

    elif dataset_name == "wikitext":
        # Plain NL: reject if any non-standard
        for line in examples:
            if any(c in rejected_set for c in line):
                rejected_reasons[dataset_name].append("Any non-standard")
            else:
                filtered_examples.append(line)

    else:
        # Everything else: "TASK§CODE" form
        for ex in examples:
            if '§' not in ex:
                rejected_reasons[dataset_name].append("No delimiter")
                continue
            task, code = ex.split('§', 1)
            reject, chars = has_non_standard_in_code_body(code, rejected_set)
            if reject:
                reason = f"Non-standard: {''.join(chars)}..." if isinstance(chars, list) else chars
                rejected_reasons[dataset_name].append(reason)
            else:
                filtered_examples.append(ex)

    filtered_data[dataset_name] = filtered_examples
    print(f"{dataset_name}: Filtered from {orig_len} to {len(filtered_examples)}")

# Save
with open("filtered_data.json", "w", encoding="utf-8") as f:
    json.dump(filtered_data, f, ensure_ascii=False)
print("Saved filtered_data.json")

# Report rejections
for k, reasons in rejected_reasons.items():
    print(f"{k} rejected reasons: {Counter(reasons).most_common(5)}")


for k in data:
    print(f"{k}: (before={len(data[k])}, filtered={len(filtered_data[k])})")





# def evaluate_code(code, test_list):
#     try:
#         # Parse to ensure valid syntax
#         ast.parse(code)
#         # Create a safe execution environment
#         local_env = {}
#         exec(code, {}, local_env)  # Define the function
#         for test in test_list:
#             exec(test, {}, local_env)  # Run assert
#         return True  # All tests passed
#     except Exception:
#         return False  # Failed (syntax error, assertion failure, etc.)

# # Example: Test a generated solution
# for ex in mbpp_data[:10]:  # Test first 10 problems
#     prompt = ex['text']
#     tests = ex['test_list']
#     # Assume generate_code(model, prompt) returns code string
#     ar_code = generate_code(ar_model, prompt)
#     levt_code = generate_code(levt_model, prompt)
#     ar_passed = evaluate_code(ar_code, tests)
#     levt_passed = evaluate_code(levt_code, tests)
#     print(f"Prompt: {prompt}")
#     print(f"AR passed: {ar_passed}, LevT passed: {levt_passed}")


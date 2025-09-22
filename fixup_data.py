import json
import re
import unicodedata

import numpy as np

from indel_transformer.tokeniser import SpecialTokens, TokenIndexMap


class StandardTokeniser:
    def __init__(self, standard_tokens: list[str]):
        self.STANDARD_TOKENS = standard_tokens
        _input = [SpecialTokens.BOS, SpecialTokens.EOS]
        self.token_map = TokenIndexMap(self.STANDARD_TOKENS + _input)

    def __call__(self, x):
        return np.array(
            self.token_map.indices([SpecialTokens.BOS]) +
            self.token_map.indices(x) +
            self.token_map.indices([SpecialTokens.EOS])
        )

    def detokenise(self, x, strip_beos=True, return_string=True):
        tokens = np.array(self.token_map.tokens(x))
        if strip_beos:
            is_bos = tokens == SpecialTokens.BOS
            is_eos = tokens == SpecialTokens.EOS
            bos_ix, = np.where(is_bos)
            if (bos_ix > 0).any():
                raise ValueError(f"Invalid BOS: {''.join(tokens)}")
            tokens = tokens[(~is_bos) & (~is_eos)]
            if return_string:
                tokens = "".join(tokens)
        else:
            if return_string:
                raise ValueError("Cannot return string with BOS/EOS")
        return tokens


tokens = dict(np.load("tokens.npz"))['standard_tokens']
with open("filtered_data.json") as f:
    data = json.load(f)

print(f"{data.keys()=}")
print(f"{len(data['ds1_train'])=}")
print(f"{len(data['ds2_train'])=}")
print(f"{len(data['ds3_train'])=}")
print(f"{len(data['wikitext'])=}")
print(f"{len(data['mbpp_test'])=}")
print()
print(f"{data['ds1_train'][0]=}")
print(f"{data['ds2_train'][0]=}")
print(f"{data['ds3_train'][0]=}")
print(f"{data['wikitext'][0]=}")
print(f"{data['mbpp_test'][0]=}")

standard_tokeniser = StandardTokeniser(list(tokens))
toks = standard_tokeniser(data['ds1_train'][0])
print(f"{toks=}")
print(f"{standard_tokeniser.detokenise(toks)=}")
print(f"SAME: {standard_tokeniser.detokenise(toks) == data['ds1_train'][0]}")

flat_data = data['ds1_train'] + data['ds2_train'] + data['ds3_train'] + data['wikitext']

def data_transform(i, pad_size, stick_to_start_prob):
    tokens = standard_tokeniser(flat_data[i])
    # Pad / crop
    if len(tokens) <= pad_size:
        tokens = np.pad(tokens, (0, pad_size - len(tokens)))
        padding_mask = np.arange(pad_size) < len(tokens)
    else:
        if np.random.rand() < stick_to_start_prob:
            tokens = tokens[:pad_size]
        else:
            start = np.random.randint(len(tokens) - pad_size)
            tokens = tokens[start:start+pad_size]
        padding_mask = np.ones(pad_size, dtype=bool)
    return tokens, padding_mask, flat_data[i]

def dataloader_ar(pad_size: int, iterations: int | list[int], stick_to_start_prob: float = 0.2):
    if isinstance(iterations, int):
        for _ in range(iterations):
            yield data_transform(np.random.randint(len(flat_data)), pad_size, stick_to_start_prob)
    else:
        for i in iterations:
            yield data_transform(i, pad_size, stick_to_start_prob)
        

for toks, padding_mask, _ in dataloader_ar(pad_size=10000, iterations=10, stick_to_start_prob=0.2):
  print(standard_tokeniser.detokenise(toks).split("§")[-1])
  print('---')

ibreakpoint()

from tqdm import tqdm

failed_examples = []
for i in tqdm(range(len(flat_data)), total=len(flat_data)):
    toks = ""
    example = ""
    try:
        toks, padding_mask, raw = data_transform(i, pad_size=10000, stick_to_start_prob=0.2)
        example = standard_tokeniser.detokenise(toks)
    except Exception as e:
        failed_examples.append((i, e, raw))
        print((i, e))
    #     print(f"\n{e}")
    #     print(raw)
    #     failed_examples.append((e, raw))

all_key_errors = sum(KeyError == type(e) for _, e, _ in failed_examples) == len(failed_examples)
failing_keys = dict(zip(*np.unique([e.args[0] for _, e, _ in failed_examples], return_counts=True)))

after_delim = sum(e.args[0] in raw.split("§")[1] for _, e, raw in failed_examples if "§" in raw)

# so... as suspected these are not in the python code...


import re
import unicodedata

# Precompile regexes once (move to module scope)
CJK_REGEX = re.compile(
    "[" 
    "\u3040-\u30ff"       # Hiragana & Katakana
    "\u3400-\u4dbf"       # CJK Extension A
    "\u4e00-\u9fff"       # CJK Unified Ideographs
    "\uf900-\ufaff"       # CJK Compatibility Ideographs
    "\U00020000-\U0002ebef"  # CJK Ext B–D/E/F (broad)
    "\u1100-\u11ff"       # Hangul Jamo
    "\u3130-\u318f"       # Hangul Compatibility Jamo
    "\uac00-\ud7af"       # Hangul Syllables
    "]+"
)

EMOJI_REGEX = re.compile(
    "[" 
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002700-\U000027BF"  # dingbats
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\U00002600-\U000026FF"  # misc symbols
    "\U00002B00-\U00002BFF"  # arrows
    "\U0001F7E0-\U0001F7FF"  # geometric shapes extended (covers 🟢)
    "\U0001FA70-\U0001FAFF"  # symbols & pictographs ext-A
    "]+", flags=re.UNICODE
)

# Control chars (C0, C1) & zero-width/VS16
CONTROL_ZW_REGEX = re.compile(r"[\u0000-\u001F\u007F-\u009F\u200B\u200D\uFE0F]")


def _strip_combining(text: str) -> str:
    # NFKD splits base + combining; drop all combining marks (Mn)
    nkfd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nkfd if unicodedata.category(ch) != "Mn")

def custom_preprocess(string: str) -> str:
    # Short-circuit if CJK/Hangul present (as in your original intent)
    if CJK_REGEX.search(string):
        return None

    # Remove emojis, control chars, zero-width & VS16 first
    string = EMOJI_REGEX.sub("", string)
    string = CONTROL_ZW_REGEX.sub("", string)

    # One-to-one / short replacements (fast path)
    trans = str.maketrans({
        # quotes & punctuation
        '’': "'", '‘': "'", '”': '"', '“': '"', '„': '"',
        '—': '-', '–': '-', '―': '-', '‐': '-', '−': '-',  # dashes & minus
        '⁄': '/',  # fraction slash
        '÷': '/', '×': '*',
        '•': '*', '⋅': '*',  # or '.' if you prefer
        '█': '=', '│': '|', '─': '-', '├': '+', '┌': '+',
        '○': '*', '●': '*',
        '′': "'",  # prime -> apostrophe
        '°': '(deg)',  # keep your choice
        '±': '+/-',
        '≤': '<=', '≦': '<=', '⩽': '<=',
        '≥': '>=',
        # common Latin-ish tweaks
        'ı': 'i',  # dotless i
        'ß': 'ss',
        'ł': 'l',
        'ø': 'o',
        # a few Cyrillic lookalikes often seen in noisy text
        'А': 'A', 'В': 'B', 'С': 'C', 'О': 'O', 'П': 'P', 'И': 'N', 'Г': 'r', 'С': 'C',
        'Б': 'B', 'В': 'B', 'С': 'C', 'е': 'e', 'С': 'C', 'И': 'N', 'п': 'n',
        # keep your earlier ones
        'ñ': 'n', 'а': 'a',  # note: 'a' here is Cyrillic small a
        # IPA / Latin variants
        'ƿ': 'w', 'Þ': 'Th', 'ħ': 'h', 'œ': 'oe', 'Ł': 'L',
        'ə': 'e', 'ɛ': 'e', 'ʊ': 'u', 'ʃ': 'sh', 'ʿ': "'", 'ˈ': "'",
        'ʻ': "'",  # okina

        # Punctuation / symbols
        '‒': '-', '†': '*', '‹': '<', '⟨': '<', '⟩': '>',
        '※': '*', '¢': 'cent', '₤': 'Lira', '₣': 'FRF', '¤': 'currency',
        '┐': '+', '┤': '+', '┴': '+', '╗': '+', '╘': '+', '└': '+',
        '▁': '_', '▄': '_', '▏': '|', '▾': 'v', '◆': '*', '◈': '*',

        # CJK punctuation
        '、': ',', '。': '.',

        # Odds & ends
        '\uf00c': 'check',      # PUA check mark
        '\ufffc': '',           # OBJECT REPLACEMENT CHARACTER
        '�': '?',               # REPLACEMENT CHARACTER
        # Cyrillic to Latin lookalikes
        'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x',
        'Т': 'T', 'Н': 'H', 'И': 'N', 'К': 'K', 'М': 'M', 'В': 'B', 'Р': 'P',
        'Л': 'L', 'Д': 'D', 'Я': 'Ya', 'Ч': 'Ch', 'Ф': 'F', 'З': '3',
        # Hebrew/Arabic counts are tiny; I’d leave them unless you want placeholders:
        # map to '[HEB]' / '[AR]' or use unidecode if available.
    })

    string = string.translate(trans)

    # Multi-char / semantic replacements
    replacements = {
        # math operators / sets
        '∑': 'sum',
        '∈': 'in',
        '∂': 'partial',
        '∞': 'inf',
        '≡': 'equiv',
        '∪': 'union',
        '⊕': 'oplus',
        '⊗': 'otimes',
        '⊻': 'xor',
        '√': 'sqrt',
        '→': '->',
        # Greek letters (common)
        'α': 'alpha', 'β': 'beta', 'θ': 'theta', 'κ': 'kappa',
        'ν': 'nu', 'ε': 'epsilon', 'π': 'pi', 'Ω': 'Omega',
        'μ': 'mu',  # use 'u' if you prefer micro- style
        'δ': 'delta',
        # currency
        '€': 'EUR', '£': 'GBP', '₹': 'INR',
        # symbols often seen standalone
        '©': '(c)', '®': '(r)',
        # floor/ceil
        '⌊': 'floor', '⌈': 'ceil',
        # Math / logic / sets
        '∧': 'and', '⊂': 'subset', '⊆': 'subseteq',
        '∠': 'angle', '∀': 'forall', '∅': 'emptyset',
        '∘': 'compose', '≈': '~=', '⋯': '...',
        '←': '<-', '↑': '^', '↦': '|->',
        '⌉': 'ceil', '⌋': 'floor',

        # Greek letters (completing set)
        'γ': 'gamma', 'η': 'eta', 'φ': 'phi', 'ξ': 'xi', 'τ': 'tau', 'ψ': 'psi',
        'ω': 'omega', 'ρ': 'rho', 'σ': 'sigma', 'Σ': 'Sigma', 'Α': 'Alpha', 'Δ': 'Delta',

        # Media symbols
        '⏭': '>>', '⏯': 'play/pause',

        # Carriage return symbol
        '↵': '\\n',
    }
    for old, new in replacements.items():
        string = string.replace(old, new)

    # Strip combining marks (kills ́ ̄ ̈ ̆ ̌ ̧ ̇ ̀ ̃ ̊ ̦ ̱ and ̸ overlay)
    string = _strip_combining(string)

    # Final light cleanup: collapse repeated spaces
    string = re.sub(r"\s+", " ", string).strip()
    return string


# import ftfy

# def clean_text(text: str) -> str:
#     return ftfy.fix_text(text)

# Check the preprocessing function works...
rejected = []
round2 = []
for i, k, _ in failed_examples:
    string = custom_preprocess(flat_data[i])
    if string is None:
        rejected.append(flat_data[i])
    else:
        try:
            standard_tokeniser(string)
        except Exception as e:
            round2.append((i, e))
print(flat_data[i])
d = dict(zip(*np.unique([e.args[0] for _, e in round2], return_counts=True)))
ls = [(str(k), int(c)) for k, c in d.items()]
ls.sort(key=lambda x:x[1])
print(ls)
print(f"{len(round2)=}, {len(rejected)=}")


# Lets not process every string... only the failed ones, recover the index from this:
# flat_data = data['ds1_train'] + data['ds2_train'] + data['ds3_train'] +
# data['wikitext']
failed_indices = np.array([i for i, _, _ in failed_examples])
dataset_indices = np.cumsum([
    len(data['ds1_train']), len(data['ds2_train']), len(data['ds3_train']), len(data['wikitext'])
])
dataset_index = (failed_indices[:, None] > dataset_indices[None, :]).sum(-1)
start_index = np.concatenate([np.zeros(1, dtype=np.int32), dataset_indices[:-1]])
within_dataset_index = failed_indices - start_index[dataset_index]

indices = [
    list(within_dataset_index[dataset_index==j]) for j in range(len(dataset_indices))
]

filtered_desc = {}
for ix, k in tqdm(zip(indices, ['ds1_train', 'ds2_train', 'ds3_train', 'wikitext'])):
    _data = []
    next_index = ix.pop(0)
    for j, string in tqdm(enumerate(data[k]), total=len(data[k])):
        if j == next_index:
            if len(ix):
                next_index = ix.pop(0)
            else:
                next_index = -1
            processed = custom_preprocess(string)
            if processed is not None:
                _data.append(processed)
        else:
            _data.append(string)
    filtered_desc[k] = _data
filtered_desc["mbpp_test"] = data["mbpp_test"]

for k, v in data.items():
    print(f"{k} = {len(v)} {len(filtered_desc[k])}")

with open("cleaned_data.json", "w") as f:
    f.write(json.dumps(filtered_desc))




# Check again
final_flat_data = (
    filtered_desc['ds1_train'] + filtered_desc['ds2_train'] +
    filtered_desc['ds3_train'] + filtered_desc['wikitext']
)
def data_transform(i, pad_size, stick_to_start_prob):
    tokens = standard_tokeniser(final_flat_data[i])
    # Pad / crop
    if len(tokens) <= pad_size:
        tokens = np.pad(tokens, (0, pad_size - len(tokens)))
        padding_mask = np.arange(pad_size) < len(tokens)
    else:
        if np.random.rand() < stick_to_start_prob:
            tokens = tokens[:pad_size]
        else:
            start = np.random.randint(len(tokens) - pad_size)
            tokens = tokens[start:start+pad_size]
        padding_mask = np.ones(pad_size, dtype=bool)
    return tokens, padding_mask, flat_data[i]
final_failed_examples = []
for i in tqdm(range(len(final_flat_data)), total=len(final_flat_data)):
    toks = ""
    example = ""
    try:
        toks, padding_mask, raw = data_transform(i, pad_size=10000, stick_to_start_prob=0.2)
        example = standard_tokeniser.detokenise(toks)
    except Exception as e:
        final_failed_examples.append((i, e, raw))
        print((i, e))

"""

Inference indel mode:
  --> Input tokens: {standard-tokens} + {insert-more}
  --> Output tokens: {null, del, insert-1, ..., insert-n, insert-more}
Inference inpaint mode:
  --> Input tokens: {standard-tokens} + {empty, insert-more}
  --> Output tokens: {standard-tokens}  # This should only inpaint the empty slots
--> If a insert-more token remains, then another indel forward pass should be done.


Training time:
At training time it should be composed of:
(1) Standard case: no `insert-more` tokens.
(2) Overflow case: indel & inpaint mode input should have an `insert-more` token

"""
import json
import re
from collections import namedtuple
from pathlib import Path
from typing import Protocol, TypeVar

import numpy as np

T = TypeVar("T")


class TokenSpace(Protocol[T]):
    def get(self) -> T: ...


IndelInput = TokenSpace[T]
IndelOutput = TokenSpace[T]
InpaintInput = TokenSpace[T]
InpaintOutput = TokenSpace[T]
IndelInputIdxs = TokenSpace[T]
IndelOutputIdxs = TokenSpace[T]
InpaintInputIdxs = TokenSpace[T]
InpaintOutputIdxs = TokenSpace[T]

InsertionList = list[tuple[int, str]]
DeletionMask = np.ndarray[bool]
InsertionSizes = list[tuple[int, int]]

TrainFeat = namedtuple("TrainFeat", ["x", "y", "computation_mask", "loss_mask", "indel"])
IndelTrainingExample = namedtuple("IndelTrainingExample", ["x", "y"])
InpaintTrainingExample = namedtuple("InpaintTrainingExample", ["x", "y"])

CODE_DELIM = "§"

class SpecialTokens:
    INSERT_MORE: str = "<insert-more>"
    INSERT_EXCESS: str = "<insert-excess>"
    EMPTY: str = "<empty>"
    BOS: str = "<bos>"
    EOS: str = "<eos>"
    PAD: str = "<pad>"
    NOOP: str = "<noop>"
    DEL: str = "<del>"

    @staticmethod
    def insertion_tokens(max_insertions: int) -> list[int]:
        return [f"<insert-{i}>" for i in range(1, max_insertions + 1)]


class TokenIndexMap:
    def __init__(self, tokens: list[str]):
        if len(set(tokens)) != len(tokens):
            raise ValueError("The provided tokens contains duplicates.")

        self.token2index = {token: i for i, token in enumerate(tokens)}
        self.index2token = {i: token for i, token in enumerate(tokens)}

    def indices(self, tokens):
        return [self.token2index[char] for char in tokens]

    def tokens(self, indices):
        return [self.index2token[index] for index in indices]

class Tokeniser:
    def __init__(self, standard_tokens: list[str], max_insertions: int):
        # The canonical defining attributes of the tokeniser
        self.MAX_INSERTIONS = max_insertions
        self.STANDARD_TOKENS = standard_tokens

        _input = [SpecialTokens.PAD, SpecialTokens.BOS, SpecialTokens.EOS]
        # Indel tokens
        self.INDEL_INPUT_TOKENS = [
            SpecialTokens.INSERT_MORE, SpecialTokens.INSERT_EXCESS
        ] + _input + standard_tokens
        self.INDEL_OUTPUT_TOKENS = [
            SpecialTokens.NOOP, SpecialTokens.DEL
        ] + SpecialTokens.insertion_tokens(max_insertions) + [SpecialTokens.INSERT_MORE]

        # Inpaint tokens
        self.INPAINT_INPUT_TOKENS = [
            SpecialTokens.EMPTY, SpecialTokens.INSERT_EXCESS
        ] + _input + standard_tokens
        self.INPAINT_OUTPUT_TOKENS = standard_tokens + [SpecialTokens.INSERT_EXCESS]

        self._create_tokeniser_maps()

    def _create_tokeniser_maps(self) -> None:
        self.indel_input = TokenIndexMap(self.INDEL_INPUT_TOKENS)
        self.indel_output = TokenIndexMap(self.INDEL_OUTPUT_TOKENS)
        self.inpaint_input = TokenIndexMap(self.INPAINT_INPUT_TOKENS)
        self.inpaint_output = TokenIndexMap(self.INPAINT_OUTPUT_TOKENS)

    def save(self, filepath: str | Path) -> None:
        if not str(filepath).endswith(".json"):
            raise ValueError(f"{filepath=} does not end with `.json`")
        with open(filepath, "w") as f:
            json.write(
                f,
                {
                    "max_insertions": self.MAX_INSERTIONS,
                    "standard_tokens": self.STANDARD_TOKENS,
                }
            )

    @classmethod
    def load(cls, filepath: str | Path):
        with open(filepath) as f:
            loaded = json.load(f)
        return cls(loaded["standard_tokens"], loaded["max_insertions"])

    def print_tokens(self, tokens, sequence_type="data", concise=True):
        delimiter = "" if concise else " "
        out = delimiter.join([DETOKENSERS[sequence_type][token] for token in tokens])
        if concise:
            for _from, _to in [
                ("<empty>", "_"),
                ("<del>", "-"),
                ("<null>", "0"),
                ("<start>", ">"),
                ("<end>", "<"),
            ]:
                out = out.replace(_from, _to)
            for i in range(1, self.MAX_INSERTIONS):
                rep = f"({i})" if len(str(i)) > 1 else str(i)
                out = out.replace(f"<insert-{i}>", rep)
        print(out)

    def __call__(self, example: IndelTrainingExample | InpaintTrainingExample):
        indel = isinstance(example, IndelTrainingExample)
        if indel:
            x = np.array(self.indel_input.indices(example.x))
            y = np.array(self.indel_output.indices(example.y))
            # mask out the pad tokens
            computation_mask = x != self.indel_input.token2index[SpecialTokens.PAD]
            # mask out the pad tokens and start token
            loss_mask = (
                computation_mask &
                (x != self.indel_input.token2index[SpecialTokens.BOS])
            )
        else:
            x = np.array(self.inpaint_input.indices(example.x))
            y = np.array(self.inpaint_output.indices(example.y))
            # mask out the pad tokens
            computation_mask = x != self.inpaint_input.token2index[SpecialTokens.PAD]
            # only empty slots
            loss_mask = x == self.inpaint_input.token2index[SpecialTokens.EMPTY]
        return TrainFeat(
            x=x, y=y, computation_mask=computation_mask, loss_mask=loss_mask, indel=indel
        )

    def detokenise(self, ):
        return

class TokenOperations:
    @staticmethod
    def prepare_string(raw_string: str, pad_size: int | None = None) -> str:
        num_extra = (pad_size - 2 - len(raw_string)) if pad_size else 0
        extra = ([SpecialTokens.PAD] * num_extra) if num_extra > 0 else []
        prepared = [SpecialTokens.BOS] + list(raw_string) + [SpecialTokens.EOS] + extra
        return np.array(prepared[:pad_size] if pad_size else prepared)

    @staticmethod
    def get_indel_string(
        insertions: InsertionList | InsertionSizes,
        deletion_mask: DeletionMask,
        max_insertions: int,
    ) -> IndelOutput:
        """Get the serialised token sequence representation of the insertions and deletions.

        Args:
            insertions (InsertionList | InsertionSizes): A list of tuples of insertion
                start index and the actual string insertion or an integer of the insertion
                size. The indices of the insertions must be in the index space *post*
                deletion.
            deletion_mask (DeletionMask): A binary mask indicating which tokens are to
                be deleted.
            max_insertions (int): The maximum number of insertion tokens.
        
        Returns:
            (IndelOutput) A numpy array of strings which are the raw indel tokens.
        """
        output = [
            SpecialTokens.DEL if delete else SpecialTokens.NOOP
            for delete in deletion_mask
        ]
        postdel_index = np.flatnonzero(~deletion_mask)
        for i, insert in insertions:
            size = insert if type(insert) == int else len(insert)
            output[postdel_index[i-1]] = (
                f"<insert-{size}>"
                if size <= max_insertions else
                SpecialTokens.INSERT_MORE
            )
        return output

    @staticmethod
    def get_insertions_and_deletions(
        indel_tokens: IndelOutput
    ) -> tuple[InsertionList, DeletionMask]:
        """Get insertion list and deletion mask from indel string.

        Inverse of `get_indel_string`.

        Args:
            (IndelOutput) A numpy array of strings which are the raw indel tokens.
        
        Returns:
            insertions (InsertionList): A list of tuples of insertion start index and
                the actual string insertion or an integer of the insertion size. The
                indices of the insertions must be in the index space *post* deletion.
            deletion_mask (DeletionMask): A binary mask indicating which tokens are to
                be deleted.
        """
        insertions = []
        deletions = []
        total_del = 0
        for i, indel_token in enumerate(indel_tokens):
            _del = indel_token == SpecialTokens.DEL
            deletions.append(_del)
            total_del += _del
            match = re.search(r"<insert-(\d+)>", indel_token)
            if match:
                insertions.append((i - total_del, int(match.group(1))))
        return insertions, np.array(deletions)

    @staticmethod
    def indel_action(
        data_tokens: IndelInput, indel_tokens: IndelOutput, max_insertions: int
    ) -> InpaintInput:
        """Take some data tokens and insert and delete positions.

        Args:
            data_tokens (IndelInput): The raw data tokens.
            indel_tokens (IndelOutput): The tokens to insert and delete.
            max_insertions (int): The maximum number of insertions.

        Returns:
            (InpaintInput): An array of tokens in the inpaint input space.
        """
        output = []
        for data_token, indel_token in zip(data_tokens, indel_tokens):
            if indel_token == SpecialTokens.DEL:
                pass
            else:
                output.append(data_token)
                match = re.search(r"<insert-(\d+)>", indel_token)
                if match:
                    output += [SpecialTokens.EMPTY] * int(match.group(1))
                elif indel_token == SpecialTokens.INSERT_MORE:
                    output += [SpecialTokens.EMPTY] * max_insertions + [
                        SpecialTokens.INSERT_EXCESS
                    ]
        return np.array(output)

    def _true_runs(array):
        """
        Find contiguous stretches of True values in *array*.

        Parameters
        ----------
        array : array-like of bool
            1-D mask to analyse.

        Returns
        -------
        list[tuple[int, int]]
            return (post_starts, start, length) in the index space that remains
                            after all earlier True elements have been deleted.
        """
        # ---- standard vectorised run detection ---------------------------------
        starts = np.flatnonzero(array & np.r_[True,  ~array[:-1]])
        ends   = np.flatnonzero(array & np.r_[~array[1:], True])
        lengths = ends - starts + 1                     # run lengths

        # ---- adjust 'start' to the post-deletion index space -------------------
        # Number of deleted (True) elements that appear *before* each run start
        prior_deleted = np.cumsum(array)[starts] - 1    # subtract 1 for the start itself
        post_starts   = starts - prior_deleted

        return list(zip(post_starts, starts, lengths))

    def apply_deletion_then_insertion(
        sequence: np.ndarray, insertions: InsertionList, deletion_mask: DeletionMask
    ) -> tuple[np.ndarray, InsertionList, DeletionMask]:
        """Take some data tokens and insert and delete positions.

        Args:
            sequence (np.ndarray): The raw data tokens.
            insertions (InsertionList): The tokens to insert.
            deletion_mask (DeletionMask): The tokens to delete.

        Returns:
            Tuple:
              - (np.ndarray): An array of tokens after applying the insertions and deletions.
              - (InsertionList): The insertions needed to invert the output string back
                  to the input string.
              - (DeletionMask): The deletions needed to invert the output string back
                  to the input string.
        """
        reverse_insertion_sizes = TokenOperations._true_runs(deletion_mask)
        reverse_insertions = [(int(j), sequence[i:i+size]) for j, i, size in reverse_insertion_sizes]
        post_deletion_sequence = sequence[~deletion_mask]
        inserted_sequence = list(post_deletion_sequence)

        reverse_deletion_mask = [False] * len(inserted_sequence)
        for i, insert in reversed(insertions):
            for token in reversed(insert):
                inserted_sequence.insert(i, token)
                reverse_deletion_mask.insert(i, True)
        return np.array(inserted_sequence), reverse_insertions, np.array(reverse_deletion_mask, dtype=bool)

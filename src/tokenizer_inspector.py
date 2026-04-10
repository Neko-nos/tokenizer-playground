from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Protocol


class OffsetTokenizer(Protocol):
    """Tokenizer interface required by the inspector."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> dict[str, list[int] | list[tuple[int, int]]]:
        """Tokenize text with offset mapping."""

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        """Convert token ids into tokenizer-native token strings."""


@dataclass(frozen=True)
class TokenView:
    """Renderable token information for the Web UI.

    Args:
        index (int): Zero-based token index in the encoded text.
        token_id (int): Token id returned by the tokenizer.
        token (str): Tokenizer-native token string.
        text (str): Source text segment covered by the token offset.
        start (int): Inclusive character offset.
        end (int): Exclusive character offset.
        display (str): Text shown in the source-token visualization.
        uses_id_placeholder (bool): Whether the source view shows ``<ID: ...>``.
    """

    index: int
    token_id: int
    token: str
    text: str
    start: int
    end: int
    display: str
    uses_id_placeholder: bool


@dataclass(frozen=True)
class TokenizationResult:
    """Tokenization data consumed by the Web UI.

    Args:
        model_name (str): Hugging Face tokenizer repository id.
        text (str): Original input text.
        tokens (tuple[TokenView, ...]): Renderable token entries.
    """

    model_name: str
    text: str
    tokens: tuple[TokenView, ...]

    @property
    def byte_fallback_token_count(self) -> int:
        """Number of byte fallback tokens in the result.

        Returns:
            int: Count of tokens shown as ``<ID: ...>`` in the source view.
        """

        return sum(token.uses_id_placeholder for token in self.tokens)


def build_token_views(
    *,
    model_name: str,
    text: str,
    token_ids: list[int],
    tokens: list[str],
    offsets: list[tuple[int, int]],
) -> TokenizationResult:
    """Build renderable token views from tokenizer outputs.

    This inspector treats byte fallback as "multiple tokens share one source
    span". SentencePiece often exposes such cases as ``<0xNN>`` pieces, but
    non-SentencePiece tokenizers can surface the same byte-derived split
    through different printable token strings. Because of that, the inspector
    detects byte fallback from repeated source spans and renders those tokens
    as ``<ID: id>`` instead of relying on a tokenizer-specific regex. In modern
    byte-level vocabularies, the base 0-255 byte space is typically reserved,
    so a standalone ``<0xNN>`` token is not the common case that users need to
    reason about in this UI.

    Args:
        model_name (str): Hugging Face tokenizer repository id.
        text (str): Original input text.
        token_ids (list[int]): Token ids from the tokenizer.
        tokens (list[str]): Tokenizer-native token strings.
        offsets (list[tuple[int, int]]): Character offsets for each token.

    Returns:
        TokenizationResult: Renderable tokenization result.

    Raises:
        ValueError: Raised when tokenizer output lengths do not match.
    """

    if not (len(token_ids) == len(tokens) == len(offsets)):
        msg = "token_ids, tokens, and offsets must have the same length"
        raise ValueError(msg)

    repeated_source_offsets = Counter(
        offset for offset in offsets if _has_source_span(text, offset)
    )

    views = tuple(
        _build_token_view(
            index=index,
            token_id=token_id,
            token=token,
            text=text,
            offset=offset,
            repeated_source_offsets=repeated_source_offsets,
        )
        for index, (token_id, token, offset) in enumerate(
            zip(token_ids, tokens, offsets, strict=True)
        )
    )
    return TokenizationResult(model_name=model_name, text=text, tokens=views)


def inspect_text(
    *,
    tokenizer: OffsetTokenizer,
    model_name: str,
    text: str,
) -> TokenizationResult:
    """Inspect text with a Hugging Face tokenizer.

    Args:
        tokenizer (OffsetTokenizer): Tokenizer compatible with Hugging Face fast
            tokenizers and ``return_offsets_mapping=True``.
        model_name (str): Hugging Face tokenizer repository id.
        text (str): Original input text.

    Returns:
        TokenizationResult: Renderable tokenization result.
    """

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = list(encoded["input_ids"])
    offsets = [_normalize_offset(offset) for offset in encoded["offset_mapping"]]
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    return build_token_views(
        model_name=model_name,
        text=text,
        token_ids=token_ids,
        tokens=tokens,
        offsets=offsets,
    )


def _build_token_view(
    *,
    index: int,
    token_id: int,
    token: str,
    text: str,
    offset: tuple[int, int],
    repeated_source_offsets: Counter[tuple[int, int]],
) -> TokenView:
    """Build one renderable token view from tokenizer outputs.

    Args:
        index (int): Zero-based token index.
        token_id (int): Token id emitted by the tokenizer.
        token (str): Tokenizer-native token string.
        text (str): Original input text.
        offset (tuple[int, int]): Character span reported by the tokenizer.
        repeated_source_offsets (Counter[tuple[int, int]]): Counts of source
            spans reused by multiple tokens.

    Returns:
        TokenView: Renderable token metadata for the Web UI.
    """

    start, end = offset
    uses_id_placeholder = (
        _has_source_span(text, offset) and repeated_source_offsets[offset] > 1
    )

    if uses_id_placeholder:
        display = f"<ID: {token_id}>"
    elif _has_source_span(text, offset):
        display = text[start:end]
    else:
        display = token or f"<ID: {token_id}>"

    return TokenView(
        index=index,
        token_id=token_id,
        token=token,
        text=text[start:end] if _has_source_span(text, offset) else "",
        start=start,
        end=end,
        display=display,
        uses_id_placeholder=uses_id_placeholder,
    )


def _has_source_span(text: str, offset: tuple[int, int]) -> bool:
    """Return whether an offset points to a valid source-text span.

    Args:
        text (str): Original input text.
        offset (tuple[int, int]): Candidate character span.

    Returns:
        bool: ``True`` when the span is non-empty and within bounds.
    """

    start, end = offset
    return 0 <= start < end <= len(text)


def _normalize_offset(offset: tuple[int, int] | list[int]) -> tuple[int, int]:
    """Normalize one tokenizer offset to an integer tuple.

    Args:
        offset (tuple[int, int] | list[int]): Offset reported by the tokenizer.

    Returns:
        tuple[int, int]: Integer ``(start, end)`` character offsets.
    """

    start, end = offset
    return int(start), int(end)

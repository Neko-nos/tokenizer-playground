from __future__ import annotations

import pytest

from tokenizer_inspector import build_token_views, inspect_text


class FakeTokenizer:
    """Small tokenizer double for offset-mapping tests."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> dict[str, list[int] | list[tuple[int, int]]]:
        """Return fixed token ids and offsets.

        Args:
            text (str): Source text. It is accepted to match Hugging Face's call
                signature.
            add_special_tokens (bool): Whether special tokens are requested.
            return_offsets_mapping (bool): Whether offsets are requested.

        Returns:
            dict[str, list[int] | list[tuple[int, int]]]: Fake encoding output.
        """

        assert text == "aあ"
        assert not add_special_tokens
        assert return_offsets_mapping
        return {
            "input_ids": [10, 20, 21, 22],
            "offset_mapping": [(0, 1), (1, 2), (1, 2), (1, 2)],
        }

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        """Convert fake token ids to token strings.

        Args:
            ids (list[int]): Token ids.

        Returns:
            list[str]: Tokenizer-native token strings.
        """

        assert ids == [10, 20, 21, 22]
        return ["a", "<0xE3>", "<0x81>", "<0x82>"]


def test_build_token_views_replaces_repeated_byte_fallback_offsets() -> None:
    """Ensure repeated source spans collapse into placeholder displays."""

    result = build_token_views(
        model_name="example/tokenizer",
        text="aあ",
        token_ids=[10, 20, 21, 22],
        tokens=["a", "<0xE3>", "<0x81>", "<0x82>"],
        offsets=[(0, 1), (1, 2), (1, 2), (1, 2)],
    )

    assert [token.display for token in result.tokens] == [
        "a",
        "<ID: 20>",
        "<ID: 21>",
        "<ID: 22>",
    ]
    assert [token.uses_id_placeholder for token in result.tokens] == [
        False,
        True,
        True,
        True,
    ]
    assert result.byte_fallback_token_count == 3


def test_build_token_views_replaces_any_repeated_source_span() -> None:
    """Ensure non-SentencePiece byte splits also use placeholder displays."""

    # Byte-level tokenizers can expose mojibake-like token strings even when
    # multiple tokens point at the same source character.
    result = build_token_views(
        model_name="example/tokenizer",
        text="戦",
        token_ids=[7536, 99],
        tokens=["æĪ", "¦"],
        offsets=[(0, 1), (0, 1)],
    )

    assert [token.display for token in result.tokens] == [
        "<ID: 7536>",
        "<ID: 99>",
    ]
    assert [token.uses_id_placeholder for token in result.tokens] == [
        True,
        True,
    ]
    assert result.byte_fallback_token_count == 2


def test_build_token_views_keeps_single_source_span_visible() -> None:
    """Ensure a non-repeated source span stays visible as source text."""

    result = build_token_views(
        model_name="example/tokenizer",
        text="A",
        token_ids=[65],
        tokens=["<0x41>"],
        offsets=[(0, 1)],
    )

    assert result.tokens[0].display == "A"
    assert not result.tokens[0].uses_id_placeholder
    assert result.byte_fallback_token_count == 0


def test_build_token_views_validates_output_lengths() -> None:
    """Ensure mismatched tokenizer outputs fail fast."""

    with pytest.raises(ValueError, match="same length"):
        build_token_views(
            model_name="example/tokenizer",
            text="a",
            token_ids=[1],
            tokens=["a"],
            offsets=[],
        )


def test_inspect_text_uses_offset_tokenizer_contract() -> None:
    """Ensure ``inspect_text`` forwards tokenizer outputs into the renderer."""

    result = inspect_text(
        tokenizer=FakeTokenizer(),
        model_name="example/tokenizer",
        text="aあ",
    )

    assert result.model_name == "example/tokenizer"
    assert [token.token_id for token in result.tokens] == [10, 20, 21, 22]
    assert [token.display for token in result.tokens] == [
        "a",
        "<ID: 20>",
        "<ID: 21>",
        "<ID: 22>",
    ]

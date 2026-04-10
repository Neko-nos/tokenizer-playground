from __future__ import annotations

import re
from html import unescape

import main
from main import render_result_html, tokenize_text
from tokenizer_inspector import TokenizationResult, TokenView


def test_render_result_html_shows_newline_marker_and_line_break() -> None:
    """Ensure newline tokens remain visible while still breaking the line."""

    result = TokenizationResult(
        model_name="example/tokenizer",
        text="こんにちは。\n猫",
        tokens=(
            _token_view(index=0, token_id=10, token="こんにちは", display="こんにちは"),
            _token_view(index=1, token_id=11, token="。", display="。"),
            _token_view(index=2, token_id=12, token="\n", display="\n"),
            _token_view(index=3, token_id=13, token="猫", display="猫"),
        ),
    )

    html = render_result_html(result)
    token_flow = _token_flow_inner_html(html)

    assert token_flow.startswith("<span")
    assert token_flow.endswith("</span>")
    assert "\\n</span><br>" in token_flow
    rendered_text = unescape(re.sub(r"<[^>]+>", "", token_flow))
    assert rendered_text == "こんにちは。\\n猫"


def test_render_result_html_groups_placeholder_tokens_by_source_span() -> None:
    """Ensure placeholder tokens are grouped under their original character."""

    result = TokenizationResult(
        model_name="example/tokenizer",
        text="戦",
        tokens=(
            _token_view(
                index=0,
                token_id=7536,
                token="æĪ",
                display="<ID: 7536>",
                text="戦",
                start=0,
                end=1,
                uses_id_placeholder=True,
            ),
            _token_view(
                index=1,
                token_id=99,
                token="¦",
                display="<ID: 99>",
                text="戦",
                start=0,
                end=1,
                uses_id_placeholder=True,
            ),
        ),
    )

    html = render_result_html(result)
    token_flow = _token_flow_inner_html(html)

    assert 'class="token-group"' in token_flow
    assert 'class="token-group-source">戦</span>' in token_flow
    assert 'data-token-indexes="0,1"' in token_flow
    assert "&lt;ID: 7536&gt;" in token_flow
    assert "&lt;ID: 99&gt;" in token_flow


def test_tokenize_text_delegates_to_cached_tokenizer_pipeline(
    monkeypatch,
) -> None:
    """Ensure background tokenization uses the shared tokenizer pipeline."""

    sentinel_tokenizer = object()
    sentinel_result = TokenizationResult(
        model_name="example/tokenizer",
        text="hello",
        tokens=(),
    )

    def fake_load_tokenizer(model_name: str, hf_token: str) -> object:
        assert model_name == "example/tokenizer"
        assert hf_token == "secret"
        return sentinel_tokenizer

    def fake_inspect_text(
        *,
        tokenizer: object,
        model_name: str,
        text: str,
    ) -> TokenizationResult:
        assert tokenizer is sentinel_tokenizer
        assert model_name == "example/tokenizer"
        assert text == "hello"
        return sentinel_result

    monkeypatch.setattr(main, "load_tokenizer", fake_load_tokenizer)
    monkeypatch.setattr(main, "inspect_text", fake_inspect_text)

    result = tokenize_text("example/tokenizer", "secret", "hello")

    assert result is sentinel_result


def _token_view(
    *,
    index: int,
    token_id: int,
    token: str,
    display: str,
    text: str | None = None,
    start: int | None = None,
    end: int | None = None,
    uses_id_placeholder: bool = False,
) -> TokenView:
    """Build a small ``TokenView`` fixture for HTML rendering tests.

    Args:
        index (int): Token index.
        token_id (int): Token id.
        token (str): Tokenizer-native token string.
        display (str): Source-view display text.
        text (str | None): Optional source text override.
        start (int | None): Optional span start override.
        end (int | None): Optional span end override.
        uses_id_placeholder (bool): Whether the token should render as ``<ID: ...>``.

    Returns:
        TokenView: Test fixture token view.
    """

    return TokenView(
        index=index,
        token_id=token_id,
        token=token,
        text=display if text is None else text,
        start=index if start is None else start,
        end=index + 1 if end is None else end,
        display=display,
        uses_id_placeholder=uses_id_placeholder,
    )


def _token_flow_inner_html(html: str) -> str:
    """Extract the token-flow inner HTML from the rendered result.

    Args:
        html (str): Full HTML returned by ``render_result_html``.

    Returns:
        str: Inner HTML of the ``token-flow`` container.
    """

    match = re.search(r'<div class="token-flow"[^>]*>(.*?)</div>', html, re.DOTALL)
    assert match is not None
    return match.group(1)

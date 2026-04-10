from __future__ import annotations

from functools import lru_cache
from html import escape

from nicegui import run, ui
from transformers import AutoTokenizer

from tokenizer_inspector import TokenizationResult, TokenView, inspect_text

PRESET_MODELS = {
    "BERT Base Multilingual Cased": "google-bert/bert-base-multilingual-cased",
    "GPT-2": "openai-community/gpt2",
}

DEFAULT_TEXT = """こんにちは。"""


@lru_cache(maxsize=8)
def load_tokenizer(model_name: str, hf_token: str):
    """Load and cache a Hugging Face tokenizer.

    Args:
        model_name (str): Hugging Face tokenizer repository id.
        hf_token (str): Optional Hugging Face access token.

    Returns:
        Any: Fast tokenizer loaded by ``AutoTokenizer``.

    Raises:
        ValueError: Raised when the tokenizer cannot provide offset mappings.
    """

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=hf_token or None,
        use_fast=True,
    )
    if not getattr(tokenizer, "is_fast", False):
        msg = f"{model_name} does not provide a fast tokenizer with offsets."
        raise ValueError(msg)
    return tokenizer


def selected_model_name(preset_label: str | None, custom_model: str | None) -> str:
    """Resolve the tokenizer repository id from UI inputs.

    Args:
        preset_label (str | None): Selected preset label.
        custom_model (str | None): User-entered repository id.

    Returns:
        str: Hugging Face tokenizer repository id.
    """

    custom_model = (custom_model or "").strip()
    if custom_model:
        return custom_model
    return PRESET_MODELS[preset_label or next(iter(PRESET_MODELS))]


def render_result_html(result: TokenizationResult) -> str:
    """Render tokenization output as interactive HTML.

    Args:
        result (TokenizationResult): Tokenization result to render.

    Returns:
        str: HTML for the token flow and token id grid.
    """

    token_spans = _render_token_flow(result.tokens)
    id_spans = "".join(_render_id_span(token) for token in result.tokens)
    token_count = len(result.tokens)
    byte_count = result.byte_fallback_token_count
    escaped_model = escape(result.model_name)

    return (
        '<section class="result-panel">'
        '<div class="result-meta">'
        f"<span>{token_count} tokens</span>"
        f"<span>{byte_count} byte fallback tokens</span>"
        f"<span>model: {escaped_model}</span>"
        "</div>"
        f'<div class="token-flow" onmouseleave="window.clearTokenizerHighlight()">'
        f"{token_spans}</div>"
        f'<div class="id-grid" onmouseleave="window.clearTokenizerHighlight()">'
        f"{id_spans}</div>"
        "</section>"
    )


def tokenize_text(model_name: str, hf_token: str, text: str) -> TokenizationResult:
    """Tokenize text with a cached Hugging Face tokenizer.

    Args:
        model_name (str): Hugging Face tokenizer repository id.
        hf_token (str): Optional Hugging Face access token.
        text (str): Input text to inspect.

    Returns:
        TokenizationResult: Renderable tokenization result.
    """

    tokenizer = load_tokenizer(model_name, hf_token)
    return inspect_text(
        tokenizer=tokenizer,
        model_name=model_name,
        text=text,
    )


def _render_token_flow(tokens: tuple[TokenView, ...]) -> str:
    """Render the source-view token flow.

    Args:
        tokens (tuple[TokenView, ...]): Token views to render in order.

    Returns:
        str: HTML for the source-side token visualization.
    """

    parts: list[str] = []
    index = 0

    while index < len(tokens):
        token = tokens[index]
        if token.uses_id_placeholder:
            group = [token]
            index += 1
            while index < len(tokens):
                next_token = tokens[index]
                if not _is_same_placeholder_group(group[0], next_token):
                    break
                group.append(next_token)
                index += 1
            parts.append(_render_token_group(group))
            continue

        parts.append(_render_token_span(token))
        index += 1

    return "".join(parts)


def _render_token_span(token: TokenView) -> str:
    """Render a single token in the source view.

    Args:
        token (TokenView): Token to render.

    Returns:
        str: HTML for one rendered token.
    """

    class_name = _token_piece_class_name(token)
    if "\n" in token.display or "\r" in token.display:
        return _render_linebreak_token(token, class_name)

    display = _render_token_display(token.display)
    return _render_token_piece(token=token, class_name=class_name, display=display)


def _render_token_group(tokens: list[TokenView]) -> str:
    """Render a grouped placeholder block for one source span.

    Args:
        tokens (list[TokenView]): Consecutive tokens that share one source span.

    Returns:
        str: HTML for the grouped placeholder container.
    """

    first = tokens[0]
    source = _render_token_display(first.text)
    token_indexes = ",".join(str(token.index) for token in tokens)
    children = "".join(_render_token_span(token) for token in tokens)
    return (
        f'<span class="token-group" data-token-indexes="{token_indexes}" '
        f'onmouseover="window.highlightTokenizerGroup(&quot;{token_indexes}&quot;)">'
        f'<span class="token-group-source">{source}</span>'
        f'<span class="token-group-items">{children}</span>'
        "</span>"
    )


def _token_piece_class_name(token: TokenView) -> str:
    """Build CSS classes for one rendered token piece.

    Args:
        token (TokenView): Token whose visual classes should be derived.

    Returns:
        str: Space-separated class names for the token piece.
    """

    classes = ["token-piece"]
    if token.uses_id_placeholder:
        classes.append("is-byte-placeholder")
    if not token.display.strip():
        classes.append("is-space")
        if "\n" not in token.display and "\r" not in token.display:
            classes.append("is-inline-space")
    return " ".join(classes)


def _render_linebreak_token(token: TokenView, class_name: str) -> str:
    """Render a token that contains one or more line breaks.

    Args:
        token (TokenView): Token whose display text includes line breaks.
        class_name (str): Base CSS class string for rendered pieces.

    Returns:
        str: HTML that shows ``\\n`` markers and inserts real line breaks.
    """

    normalized = token.display.replace("\r\n", "\n").replace("\r", "\n")
    segments = normalized.split("\n")
    parts: list[str] = []

    for index, segment in enumerate(segments):
        if segment:
            parts.append(
                _render_token_piece(
                    token=token,
                    class_name=class_name,
                    display=_render_token_display(segment),
                )
            )
        if index < len(segments) - 1:
            parts.append(
                _render_token_piece(
                    token=token,
                    class_name=f"{class_name} is-linebreak-marker",
                    display="\\n",
                )
            )
            parts.append("<br>")

    return "".join(parts)


def _render_token_piece(*, token: TokenView, class_name: str, display: str) -> str:
    """Render one HTML span for a token fragment.

    Args:
        token (TokenView): Token providing hover metadata.
        class_name (str): CSS classes applied to the span.
        display (str): Escaped HTML content for the fragment.

    Returns:
        str: HTML for a single token fragment.
    """

    return (
        f'<span class="{class_name}" data-token-index="{token.index}" '
        f'onmouseover="window.highlightTokenizerToken({token.index})">{display}</span>'
    )


def _is_same_placeholder_group(left: TokenView, right: TokenView) -> bool:
    """Return whether two placeholder tokens belong to one grouped block.

    Args:
        left (TokenView): First token to compare.
        right (TokenView): Second token to compare.

    Returns:
        bool: ``True`` when both tokens map to the same source span.
    """

    return (
        right.uses_id_placeholder
        and left.start == right.start
        and left.end == right.end
        and left.text == right.text
    )


def _render_token_display(display: str) -> str:
    """Escape token text for HTML while preserving visible whitespace.

    Args:
        display (str): Raw token display string.

    Returns:
        str: Escaped HTML-safe display content.
    """

    if not display:
        return "&nbsp;"
    if display.strip():
        return escape(display)
    return (
        escape(display).replace(" ", "&nbsp;").replace("\t", "&nbsp;&nbsp;&nbsp;&nbsp;")
    )


def _render_id_span(token: TokenView) -> str:
    """Render one token id chip in the id grid.

    Args:
        token (TokenView): Token whose id should be rendered.

    Returns:
        str: HTML for one token id chip.
    """

    classes = ["token-id"]
    if token.uses_id_placeholder:
        classes.append("is-byte-placeholder")
    return (
        f'<span class="{" ".join(classes)}" data-token-index="{token.index}" '
        f'onmouseover="window.highlightTokenizerToken({token.index})">{token.token_id}</span>'
    )


ui.add_head_html(
    """
    <script>
        window.highlightTokenizerToken = function(index) {
            document
                .querySelectorAll('.token-piece.is-active, .token-id.is-active, .token-group.is-active')
                .forEach((node) => node.classList.remove('is-active'));
            document
                .querySelectorAll(`[data-token-index="${index}"]`)
                .forEach((node) => node.classList.add('is-active'));
            document
                .querySelectorAll(`[data-token-indexes]`)
                .forEach((node) => {
                    const indexes = (node.dataset.tokenIndexes || '').split(',');
                    if (indexes.includes(String(index))) {
                        node.classList.add('is-active');
                    }
                });
        };
        window.highlightTokenizerGroup = function(indexes) {
            document
                .querySelectorAll('.token-piece.is-active, .token-id.is-active, .token-group.is-active')
                .forEach((node) => node.classList.remove('is-active'));
            indexes
                .split(',')
                .filter(Boolean)
                .forEach((index) => {
                    document
                        .querySelectorAll(`[data-token-index="${index}"]`)
                        .forEach((node) => node.classList.add('is-active'));
                });
            document
                .querySelectorAll(`[data-token-indexes="${indexes}"]`)
                .forEach((node) => node.classList.add('is-active'));
        };
        window.clearTokenizerHighlight = function() {
            document
                .querySelectorAll('.token-piece.is-active, .token-id.is-active, .token-group.is-active')
                .forEach((node) => node.classList.remove('is-active'));
        };
    </script>
    <style>
        :root {
            --ink: #111827;
            --muted: #64748b;
            --line: #d8dee9;
            --panel: #ffffff;
            --wash: #f5f7fb;
            --accent: #2563eb;
            --accent-soft: #dbeafe;
            --accent-line: rgb(37 99 235 / 36%);
            --accent-ring: rgb(37 99 235 / 26%);
            --surface-shadow: 0 16px 40px rgb(15 23 42 / 8%);
            --byte: #b45309;
            --byte-soft: #fff7ed;
            --token-piece-bg: #f4f8fd;
            --token-piece-line: #c6d4e6;
            --token-piece-shadow: 0 1px 0 rgb(148 163 184 / 18%);
            --token-group-line: #b9c8dd;
            --token-group-shadow: 0 2px 8px rgb(148 163 184 / 14%);
            --token-group-source-bg: #fdfefe;
            --token-id-bg: #f8fbff;
            --token-id-shadow: 0 1px 0 rgb(148 163 184 / 14%);
            --token-group-source-ink: #0f172a;
            --token-id-ink: #334155;
            color-scheme: light;
        }

        body.body--dark {
            --ink: #e5eefb;
            --muted: #94a3b8;
            --line: #334155;
            --panel: #0f172a;
            --wash: #020617;
            --accent: #93c5fd;
            --accent-soft: rgb(96 165 250 / 28%);
            --accent-line: rgb(147 197 253 / 72%);
            --accent-ring: rgb(125 211 252 / 38%);
            --surface-shadow: 0 22px 50px rgb(2 6 23 / 42%);
            --byte: #fdba74;
            --byte-soft: rgb(180 83 9 / 14%);
            --token-piece-bg: #1d3154;
            --token-piece-line: #647ea6;
            --token-piece-shadow: 0 1px 0 rgb(226 232 240 / 8%);
            --token-group-line: #7792bc;
            --token-group-shadow: 0 10px 18px rgb(2 6 23 / 24%);
            --token-group-source-bg: #294066;
            --token-id-bg: #1a2d4d;
            --token-id-shadow: 0 1px 0 rgb(226 232 240 / 7%);
            --token-group-source-ink: #f8fafc;
            --token-id-ink: #dbe7f6;
            color-scheme: dark;
        }

        body.body--light,
        body.body--dark {
            background: var(--wash);
            color: var(--ink);
        }

        .q-page {
            min-height: 100vh;
        }

        .page-shell {
            width: min(1500px, calc(100vw - 32px));
            margin: 0 auto;
            padding: 28px 0 40px;
        }

        .workspace {
            display: grid;
            grid-template-columns: minmax(0, 1fr) 460px;
            gap: 28px;
            align-items: start;
        }

        .surface {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            box-shadow: var(--surface-shadow);
        }

        .composer {
            padding: 18px;
            position: sticky;
            top: 20px;
        }

        .composer-header {
            margin-bottom: 14px;
        }

        .composer-title {
            color: var(--muted);
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 12px;
            line-height: 1.4;
            margin-bottom: 0;
        }

        .composer .q-field,
        .composer .q-textarea {
            width: 100%;
        }

        .text-input textarea {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            min-height: 170px;
            line-height: 1.7;
        }

        .result-panel {
            min-height: 70vh;
            padding: 22px;
        }

        .result-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 8px 14px;
            color: var(--muted);
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 12px;
            margin-bottom: 22px;
        }

        .result-meta span::before {
            content: "•";
            margin-right: 8px;
            color: #94a3b8;
        }

        .token-flow {
            color: var(--ink);
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 25px;
            line-height: 2.35;
            letter-spacing: 0;
            overflow-wrap: anywhere;
            white-space: pre-wrap;
            word-break: break-word;
        }

        .token-piece {
            background: var(--token-piece-bg);
            border: 1px solid var(--token-piece-line);
            box-shadow: var(--token-piece-shadow);
            border-radius: 6px;
            cursor: default;
            display: inline-flex;
            align-items: center;
            margin: 2px 4px 2px 0;
            min-height: 1.5em;
            padding: 2px 6px;
            transition:
                background-color 90ms ease,
                border-color 90ms ease,
                color 90ms ease,
                box-shadow 90ms ease;
        }

        .token-piece.is-inline-space {
            display: inline-flex;
            min-width: 0.65em;
        }

        .token-piece.is-byte-placeholder {
            background: var(--byte-soft);
            border-color: color-mix(in srgb, var(--byte) 35%, var(--line));
            color: var(--byte);
            font-size: 0.62em;
            vertical-align: 0.16em;
        }

        .token-piece.is-linebreak-marker {
            border-style: dashed;
            color: var(--muted);
            font-size: 0.72em;
        }

        .token-group {
            align-items: stretch;
            background: var(--token-piece-bg);
            border: 1px solid var(--token-group-line);
            box-shadow: var(--token-group-shadow);
            border-radius: 8px;
            display: inline-flex;
            flex-direction: column;
            gap: 10px;
            margin: 4px 6px 4px 0;
            padding: 10px 12px;
            vertical-align: middle;
        }

        .token-group-source {
            align-self: center;
            background: var(--token-group-source-bg);
            border: 1px solid var(--token-group-line);
            border-radius: 999px;
            color: var(--token-group-source-ink);
            font-size: 0.7em;
            line-height: 1.2;
            padding: 4px 10px;
        }

        .token-group-items {
            display: inline-flex;
            flex-wrap: wrap;
            gap: 8px;
            white-space: normal;
        }

        .token-piece.is-active,
        .token-group.is-active,
        .token-id.is-active {
            background: var(--accent-soft);
            border-color: var(--accent-line);
            color: var(--accent);
            box-shadow: 0 0 0 2px var(--accent-ring);
        }

        .token-group.is-active .token-group-source {
            border-color: var(--accent);
            color: var(--accent);
        }

        .id-grid {
            border-top: 1px solid var(--line);
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 28px;
            padding-top: 22px;
        }

        .token-id {
            background: var(--token-id-bg);
            border: 1px solid var(--line);
            box-shadow: var(--token-id-shadow);
            border-radius: 6px;
            color: var(--token-id-ink);
            cursor: default;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 12px;
            line-height: 1;
            padding: 7px 9px;
            transition: background-color 90ms ease, color 90ms ease, box-shadow 90ms ease;
        }

        .token-id.is-byte-placeholder {
            border-color: color-mix(in srgb, var(--byte) 35%, var(--line));
            color: var(--byte);
        }

        .empty-state {
            color: var(--muted);
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 14px;
            line-height: 1.7;
            padding: 30px;
        }

        @media (max-width: 980px) {
            .workspace {
                grid-template-columns: 1fr;
            }

            .composer {
                position: static;
            }

            .result-panel {
                min-height: auto;
            }

            .token-flow {
                font-size: 19px;
            }
        }
    </style>
    """
)


def build_page() -> None:
    """Build the tokenizer inspector page."""

    dark_mode = ui.dark_mode(False)

    with ui.column().classes("page-shell"):
        with ui.grid(columns=2).classes("workspace"):
            result_area = ui.column().classes("surface")

            with ui.column().classes("surface composer"):
                with ui.row().classes(
                    "composer-header w-full items-center justify-between no-wrap"
                ):
                    ui.label("Hugging Face AutoTokenizer inspector").classes(
                        "composer-title"
                    )
                    ui.switch("Dark theme", value=False).props("dense").bind_value(
                        dark_mode,
                        "value",
                    )
                preset_select = ui.select(
                    list(PRESET_MODELS),
                    value=next(iter(PRESET_MODELS)),
                    label="Preset models",
                ).props("outlined dense")
                custom_model_input = ui.input(
                    "Custom model (optional, overrides preset)",
                    placeholder=next(iter(PRESET_MODELS.values())),
                ).props("outlined dense clearable")
                hf_token_input = ui.input(
                    "HF token (optional)",
                    password=True,
                    password_toggle_button=True,
                ).props("outlined dense clearable")
                text_input = (
                    ui.textarea(
                        "Text",
                        value=DEFAULT_TEXT,
                    )
                    .props("outlined autogrow")
                    .classes("text-input")
                )

                with ui.row().classes("w-full items-center justify-between"):
                    tokenize_button = ui.button("Tokenize")
                    ui.button("Clear cache", on_click=load_tokenizer.cache_clear).props(
                        "flat"
                    )

        def render_empty() -> None:
            with result_area:
                ui.html(
                    '<div class="empty-state">Enter text and choose a tokenizer, '
                    "then press Tokenize.</div>"
                )

        def render_result(result: TokenizationResult) -> None:
            result_area.clear()
            with result_area:
                ui.html(render_result_html(result), sanitize=False)

        async def tokenize() -> None:
            model_name = selected_model_name(
                preset_select.value,
                custom_model_input.value,
            )
            text = text_input.value or ""
            if not text:
                ui.notify("Text is empty.", type="warning")
                return
            tokenize_button.disable()
            try:
                result = await run.io_bound(
                    tokenize_text,
                    model_name,
                    hf_token_input.value or "",
                    text,
                )
            except (OSError, ValueError, TypeError) as error:
                ui.notify(str(error), type="negative", multi_line=True)
            else:
                render_result(result)
            finally:
                tokenize_button.enable()

        tokenize_button.on_click(tokenize)
        render_empty()


# NiceGUI can start the app in a multiprocessing child as "__mp_main__".
if __name__ in {"__main__", "__mp_main__"}:
    build_page()
    ui.run(title="Tokenizer Playground")

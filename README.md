# Tokenizer Playgroud

## Overview

Interactive playground for inspecting Hugging Face tokenization, offsets, and byte fallback behavior.

![](images/webui.png)

## Installation

```shell
uv sync
```

For development, install the extra dependencies as well:

```shell
uv sync --extra dev
```

## Usage

Start the NiceGUI app with:

```shell
uv run src/main.py
```

Then open the local URL shown in the terminal, choose a preset model or enter a custom Hugging Face tokenizer repository, and press `Tokenize`.

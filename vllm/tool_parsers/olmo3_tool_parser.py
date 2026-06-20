# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import regex as re
from transformers import PreTrainedTokenizerBase

from vllm.tool_parsers.abstract_tool_parser import Tool
from vllm.tool_parsers.base_pythonic_tool_parser import BasePythonicToolParser


class Olmo3PythonicToolParser(BasePythonicToolParser):
    """Tool call parser for Olmo 3 models that produce tool calls as
    newline-separated pythonic strings wrapped in ``<function_calls>``
    tags.

    Used when --enable-auto-tool-choice --tool-call-parser pythonic are
    all set.
    """

    _list_wrapped = False

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        tools: list[Tool] | None = None,
    ):
        super().__init__(tokenizer, tools)

    @staticmethod
    def _join_lines(text: str) -> str:
        """Convert newline-separated function calls into a list."""
        joined = ", ".join(line.strip() for line in text.splitlines() if line.strip())
        return f"[{joined}]"

    def _preprocess_output(self, model_output: str) -> tuple[str, str]:
        original = model_output
        match = re.search(
            r"<function_calls>(.*?)</function_calls>",
            model_output,
            re.DOTALL,
        )
        if match:
            model_output = match.group(1).strip()
        return self._join_lines(model_output), original

    def _is_streaming_start(self, current_text: str) -> bool:
        return current_text.startswith("<")

    def _preprocess_streaming_text(self, current_text: str) -> str:
        if current_text.startswith("<function_calls>"):
            current_text = current_text[len("<function_calls>") :]
        if current_text.endswith("</function_calls>"):
            current_text = current_text[: -len("</function_calls>")]
        return current_text

    def _wrap_valid_text(self, valid_text: str) -> str:
        return self._join_lines(valid_text)

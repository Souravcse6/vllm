# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import PreTrainedTokenizerBase

from vllm.tool_parsers.abstract_tool_parser import Tool
from vllm.tool_parsers.base_pythonic_tool_parser import BasePythonicToolParser


class Llama4PythonicToolParser(BasePythonicToolParser):
    """Toolcall parser for Llama4 that produce tool calls in a pythonic
    style.

    Use --enable-auto-tool-choice --tool-call-parser llama4_pythonic
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        tools: list[Tool] | None = None,
    ):
        super().__init__(tokenizer, tools)

    def _preprocess_output(self, model_output: str) -> tuple[str, str]:
        if model_output.startswith("<|python_start|>"):
            cleaned = model_output[len("<|python_start|>") :]
            cleaned = cleaned.replace("<|python_end|>", "")
            return cleaned, model_output
        return model_output, model_output

    def _is_streaming_start(self, current_text: str) -> bool:
        return current_text.startswith("[") or current_text.startswith(
            "<|python_start|>"
        )

    def _preprocess_streaming_text(self, current_text: str) -> str:
        if current_text.startswith("<|python_start|>"):
            current_text = current_text[len("<|python_start|>") :]
        if current_text.endswith("<|python_end|>"):
            current_text = current_text[: current_text.rfind("<|python_end|>")]
        return current_text

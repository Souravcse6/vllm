# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import PreTrainedTokenizerBase

from vllm.tool_parsers.abstract_tool_parser import Tool
from vllm.tool_parsers.base_pythonic_tool_parser import BasePythonicToolParser


class PythonicToolParser(BasePythonicToolParser):
    """Tool call parser for models that produce tool calls in a pythonic
    style, such as Llama 3.2 models.

    Used when --enable-auto-tool-choice --tool-call-parser pythonic are
    all set.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        tools: list[Tool] | None = None,
    ):
        super().__init__(tokenizer, tools)

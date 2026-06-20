# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import regex as re

from vllm.entrypoints.openai.engine.protocol import (
    FunctionCall,
    ToolCall,
)
from vllm.tool_parsers.base_deepseek_tool_parser import BaseDeepSeekToolParser


class DeepSeekV31ToolParser(BaseDeepSeekToolParser):
    structural_tag_model = "deepseek_v3_1"
    _error_prefix = "DeepSeek-V3.1"

    def _build_regexes(self) -> None:
        self.tool_call_regex = re.compile(
            r"<｜tool▁call▁begin｜>"
            r"(?P<function_name>.*?)"
            r"<｜tool▁sep｜>"
            r"(?P<function_arguments>.*?)"
            r"<｜tool▁call▁end｜>"
        )
        self.stream_tool_call_portion_regex = re.compile(
            r"(?P<function_name>.*)"
            r"<｜tool▁sep｜>"
            r"(?P<function_arguments>.*)"
        )
        self.stream_tool_call_name_regex = re.compile(
            r"(?P<function_name>.*)<｜tool▁sep｜>"
        )

    def _parse_tool_call_match(self, match: tuple) -> ToolCall:
        function_name, function_args = match
        return ToolCall(
            type="function",
            function=FunctionCall(name=function_name, arguments=function_args),
        )

    def _parse_stream_portion(self, groups: tuple) -> dict[str, str]:
        tool_name, tool_args = groups
        return {"name": tool_name, "arguments": tool_args}

    def _parse_stream_name(self, groups: tuple) -> str:
        (tool_name,) = groups
        return tool_name

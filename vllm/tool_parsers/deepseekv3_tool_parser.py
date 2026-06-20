# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import regex as re

from vllm.entrypoints.openai.engine.protocol import (
    FunctionCall,
    ToolCall,
)
from vllm.tool_parsers.base_deepseek_tool_parser import BaseDeepSeekToolParser


class DeepSeekV3ToolParser(BaseDeepSeekToolParser):
    structural_tag_model = "deepseek_r1"
    _error_prefix = "DeepSeek-V3"

    def _build_regexes(self) -> None:
        self.tool_call_regex = re.compile(
            r"<｜tool▁call▁begin｜>"
            r"(?P<type>.*)"
            r"<｜tool▁sep｜>"
            r"(?P<function_name>.*)\n```json\n"
            r"(?P<function_arguments>.*)\n```"
            r"<｜tool▁call▁end｜>"
        )
        self.stream_tool_call_portion_regex = re.compile(
            r"(?P<type>.*)"
            r"<｜tool▁sep｜>"
            r"(?P<function_name>.*)\n```json\n"
            r"(?P<function_arguments>.*[^\n`])"
        )
        self.stream_tool_call_name_regex = re.compile(
            r"(?P<type>.*)<｜tool▁sep｜>(?P<function_name>.*)\n"
        )

    def _parse_tool_call_match(self, match: tuple) -> ToolCall:
        tool_type, function_name, function_args = match
        return ToolCall(
            type=tool_type,
            function=FunctionCall(name=function_name, arguments=function_args),
        )

    def _parse_stream_portion(self, groups: tuple) -> dict[str, str]:
        _tool_type, tool_name, tool_args = groups
        return {"name": tool_name, "arguments": tool_args}

    def _parse_stream_name(self, groups: tuple) -> str:
        _tool_type, tool_name = groups
        return tool_name

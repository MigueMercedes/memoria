"""Anthropic LLM wrapper tuned for mem0 fact extraction on Claude Haiku 5.5.

Haiku 5.5 runs adaptive thinking by default at effort "medium". Fact
extraction is a simple task, so we request effort "low" to keep cost and
latency down. Everything else is mem0's stock AnthropicLLM.
"""

from __future__ import annotations

from mem0.llms.anthropic import AnthropicLLM

from memoria.config import LLM_EFFORT


class HaikuLLM(AnthropicLLM):
    def generate_response(self, messages, response_format=None, tools=None, tool_choice="auto", **kwargs):
        kwargs.setdefault("output_config", {"effort": LLM_EFFORT})
        return super().generate_response(
            messages, response_format=response_format, tools=tools, tool_choice=tool_choice, **kwargs
        )

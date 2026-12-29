"""Without a key and without a client, a call fails clearly and sends nothing."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.tools import BaseTool, ToolException

from langchain_clawifi import (
    ClawifiClientConfigError,
    ClawifiFetch,
    ClawifiKeylessError,
    ClawifiSearch,
)
from tests.unit_tests.conftest import Router

TOOLS = [
    pytest.param(ClawifiSearch, {"query": "mcp"}, id="search"),
    pytest.param(ClawifiFetch, {"url": "https://example.com"}, id="fetch"),
]


def sync_call(tool: BaseTool, args: dict[str, Any]) -> Any:
    return tool.invoke(args)


def async_call(tool: BaseTool, args: dict[str, Any]) -> Any:
    return asyncio.run(tool.ainvoke(args))


CALLERS = [pytest.param(sync_call, id="sync"), pytest.param(async_call, id="async")]


@pytest.mark.parametrize("call", CALLERS)
@pytest.mark.parametrize("tool_class, args", TOOLS)
@pytest.mark.parametrize("key", [None, "", " \t "])
def test_no_key_is_a_tool_exception(
    call, tool_class, args, key: str | None, router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    if key is not None:
        monkeypatch.setenv("CLAWIFI_API_KEY", key)
    tool = tool_class() if key is None else tool_class(api_key=key)
    with pytest.raises(ToolException) as info:
        call(tool, args)
    message = str(info.value)
    assert "CLAWIFI_API_KEY" in message
    assert "https://clawifi.dev/signup" in message
    assert "1,000 credits a month" in message and "no card" in message
    assert isinstance(info.value.__cause__, ClawifiKeylessError)
    assert router.rest == []


@pytest.mark.parametrize("call", CALLERS)
@pytest.mark.parametrize("tool_class, args", TOOLS)
def test_handle_tool_error_returns_the_message(call, tool_class, args, router: Router) -> None:  # noqa: ANN001
    out = call(tool_class(handle_tool_error=True), args)
    assert isinstance(out, str) and "CLAWIFI_API_KEY" in out
    assert router.rest == []


def test_keyless_error_keeps_its_old_attributes() -> None:
    error = ClawifiKeylessError("no key")
    assert isinstance(error, ClawifiClientConfigError)
    assert (error.status, error.code, error.retry_after) == (None, None, None)


@pytest.mark.parametrize("call", CALLERS)
@pytest.mark.parametrize("tool_class, args", TOOLS)
def test_a_key_with_a_space_is_a_tool_exception(call, tool_class, args, router: Router) -> None:  # noqa: ANN001
    with pytest.raises(ToolException) as info:
        call(tool_class(api_key="clawifi_live_SEC RET"), args)
    assert "whitespace" in str(info.value) and "SEC" not in str(info.value)
    out = call(tool_class(api_key="clawifi_live_SEC RET", handle_tool_error=True), args)
    assert isinstance(out, str) and "whitespace" in out
    assert router.rest == []

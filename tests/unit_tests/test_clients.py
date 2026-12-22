"""Which client a call uses, and how tools close and copy (no network)."""

from __future__ import annotations

import asyncio
import copy
import pickle

import pytest
from clawifi import AsyncClawifi, Clawifi
from langchain_core.tools import ToolException

from langchain_clawifi import ClawifiClientConfigError, ClawifiFetch, ClawifiSearch
from langchain_clawifi._auth import clean_key, resolve_key
from tests.unit_tests.conftest import Router

URL = {"url": "https://example.com"}

# Async clients must not stay bound to the first event loop --------------------------


def test_async_works_across_two_event_loops(router: Router) -> None:
    tool = ClawifiFetch(api_key="k")
    for _ in range(2):
        out = asyncio.run(tool.ainvoke(URL))
        assert out["title"] == "Example Domain"
    assert [r.url.path for r in router.rest] == ["/fetch", "/fetch"]
    assert all(r.headers["authorization"] == "Bearer k" for r in router.rest)


# One given client and no key: the other mode fails clearly ----------------------------


@pytest.mark.parametrize("key", [None, "  "])
def test_only_sync_client_then_async_call_fails_clearly(key: str | None, router: Router) -> None:
    tool = ClawifiSearch(api_key=key, client=Clawifi(api_key="s"))
    with pytest.raises(ToolException, match="Pass async_client too"):
        asyncio.run(tool.ainvoke({"query": "mcp"}))
    assert router.rest == []


def test_only_async_client_then_sync_call_fails_clearly(router: Router) -> None:
    tool = ClawifiFetch(async_client=AsyncClawifi(api_key="a"))
    with pytest.raises(ToolException, match="Pass client too") as info:
        tool.invoke(URL)
    assert isinstance(info.value.__cause__, ClawifiClientConfigError)
    assert router.rest == []


# A key builds every client that was not given ----------------------------------------


def test_api_key_builds_both_modes(router: Router) -> None:
    tool = ClawifiFetch(api_key="k")
    tool.invoke(URL)
    asyncio.run(tool.ainvoke(URL))
    assert [r.headers["authorization"] for r in router.rest] == ["Bearer k", "Bearer k"]


def test_both_clients_given_both_modes_work(router: Router) -> None:
    tool = ClawifiFetch(client=Clawifi(api_key="s"), async_client=AsyncClawifi(api_key="a"))
    tool.invoke(URL)
    asyncio.run(tool.ainvoke(URL))
    assert [r.headers["authorization"] for r in router.rest] == ["Bearer s", "Bearer a"]


def test_key_and_only_sync_client_async_call_uses_the_key(router: Router) -> None:
    given = Clawifi(api_key="sync", api_base="https://alt.example")
    assert asyncio.run(ClawifiSearch(api_key="k", client=given).ainvoke({"query": "mcp"}))
    assert router.rest[0].url.host == "alt.example"
    assert router.rest[0].headers["authorization"] == "Bearer k"


def test_env_key_and_only_async_client_sync_call_uses_the_key(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAWIFI_API_KEY", "env-key")
    given = AsyncClawifi(api_key="async", api_base="https://alt.example")
    ClawifiFetch(async_client=given).invoke(URL)
    assert router.rest[0].url.host == "alt.example"
    assert router.rest[0].headers["authorization"] == "Bearer env-key"


def test_tool_api_base_wins_over_the_given_client(router: Router) -> None:
    given = Clawifi(api_key="sync", api_base="https://alt.example")
    tool = ClawifiFetch(api_key="k", client=given, api_base="https://own.example")
    asyncio.run(tool.ainvoke(URL))
    assert router.rest[0].url.host == "own.example"


def test_key_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    assert clean_key(None) is None
    assert clean_key("   ") is None
    assert clean_key(" k ") == "k"
    monkeypatch.setenv("CLAWIFI_API_KEY", " \t ")
    assert resolve_key(None) is None


def test_padded_key_is_used_stripped(router: Router) -> None:
    ClawifiFetch(api_key="  k  ").invoke(URL)
    assert router.rest[0].headers["authorization"] == "Bearer k"


# Closing and copying -----------------------------------------------------------------


def test_close_then_invoke_works(router: Router) -> None:
    tool = ClawifiFetch(api_key="k")
    tool.invoke(URL)
    tool.close()
    assert tool.invoke(URL)["title"] == "Example Domain"
    tool.close()
    asyncio.run(tool.aclose())


COPIES = [
    pytest.param(copy.deepcopy, id="deepcopy"),
    pytest.param(lambda tool: tool.model_copy(deep=True), id="model_copy"),
    pytest.param(lambda tool: pickle.loads(pickle.dumps(tool)), id="pickle"),
]


@pytest.mark.parametrize("make_copy", COPIES)
def test_fresh_tools_copy(make_copy) -> None:  # noqa: ANN001
    for tool in (ClawifiSearch(), ClawifiFetch(api_key="k", max_chars=10)):
        clone = make_copy(tool)
        assert type(clone) is type(tool) and clone.name == tool.name
    assert make_copy(ClawifiFetch(api_key="k", max_chars=10)).max_chars == 10


@pytest.mark.parametrize("make_copy", COPIES)
def test_tools_copy_after_a_call_and_the_copy_works(make_copy, router: Router) -> None:  # noqa: ANN001
    tool = ClawifiFetch(api_key="k")
    tool.invoke(URL)  # builds the tool's own sync REST client
    clone = make_copy(tool)
    assert clone._sync is None  # left out of the copy, rebuilt on demand
    assert clone.invoke(URL)["title"] == "Example Domain"
    assert [r.headers["authorization"] for r in router.rest] == ["Bearer k", "Bearer k"]

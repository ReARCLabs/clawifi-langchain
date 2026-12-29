# langchain-clawifi

LangChain tools for [Clawifi](https://clawifi.dev): web search and page reading for agents.

- `ClawifiSearch` searches the web (`POST /search/free`) and returns title, URL and snippet for each result.
- `ClawifiFetch` reads a page or PDF (`POST /fetch`) and returns its main content as Markdown. Pass a `query` to get only the passages that answer it.

Both tools wrap the official [`clawifi`](https://pypi.org/project/clawifi/) Python SDK and support sync and async calls.

Source: <https://github.com/ReARCLabs/clawifi-langchain>

## Install

```bash
pip install -U langchain-clawifi
```

The agent example below also needs `pip install -U langchain langchain-anthropic` and an `ANTHROPIC_API_KEY`.

## Credentials

An API key is required. Set `CLAWIFI_API_KEY`, or pass `api_key=` to a tool. A free account has 1,000 credits a month and needs no card: [sign up](https://clawifi.dev/signup). See [Authentication](https://clawifi.dev/docs/authentication).

```bash
export CLAWIFI_API_KEY="..."
```

You can create a tool without a key, but calling it raises a `ToolException` that asks for one. No request is sent.

## Use the tools directly

```python
from langchain_clawifi import ClawifiFetch, ClawifiSearch

search = ClawifiSearch(max_results=5)
out = search.invoke({"query": "what is the Model Context Protocol"})
# {"results": [{"rank": 1, "title": "...", "url": "https://...", "snippet": "..."}, ...]}

fetch = ClawifiFetch(max_chars=8000)
page = fetch.invoke({"url": out["results"][0]["url"], "query": "who maintains it?"})
# {"url": "...", "title": "...", "content_status": "ok", "content": "..."}
```

## Use them in an agent

```python
from langchain.agents import create_agent
from langchain_clawifi import ClawifiFetch, ClawifiSearch

agent = create_agent(
    model="anthropic:claude-sonnet-5-5",
    # the model reads an error (a page that is gone, say) and goes on; without it the agent run ends there
    tools=[ClawifiSearch(handle_tool_error=True), ClawifiFetch(handle_tool_error=True)],
)
agent.invoke({"messages": [{"role": "user", "content": "Summarize the latest MCP spec changes."}]})
```

## Options

| Tool | Option | Default | Meaning |
| --- | --- | --- | --- |
| both | `api_key` | `CLAWIFI_API_KEY` | API key; required unless you pass a client |
| both | `api_base` | SDK default | Override the API URL |
| both | `client` / `async_client` | built on first call | Pass your own `clawifi.Clawifi` / `AsyncClawifi`; see Clients and sessions |
| `ClawifiSearch` | `max_results` | `5` | Results per call when the call does not set one |
| `ClawifiSearch` | `country`, `language` | none | Passed to the search |
| `ClawifiFetch` | `max_chars` | `20000` | Cut the returned Markdown to this length |
| `ClawifiFetch` | `render` | API default | `"never"`, `"auto"` or `"always"` |

Call arguments the model can set: `query`, `max_results`, `time_range` (`day`/`week`/`month`/`year`), `include_domains`, `exclude_domains` for search; `url`, `query` for fetch.

API errors and a missing key are raised as `ToolException`. Set `handle_tool_error=True` on a tool to return the error text to the model instead.

### Clients and sessions

- **API key:** A call needs a key or a client you pass. With neither, the call raises `ToolException` and sends no request. A key of only whitespace counts as no key, whether it is passed as an argument or set in `CLAWIFI_API_KEY`.
- **Sync and async:** With a key, a mode whose client you did not pass is built with that key. It uses the `api_base` of the client you did pass, unless you set `api_base` yourself. Without a key, pass both `client` and `async_client` if you call both modes; if you pass only one, calls in the other mode raise `ToolException`.
- **Closing:** `close()` closes the sync HTTP client, and the next call builds a new one. `aclose()` has nothing to close. A client you pass in is never closed.

## Costs

Each search or fetch call uses Clawifi credits; see [Pricing and credits](https://clawifi.dev/docs/pricing-and-credits).

## Development

```bash
pip install -e . pytest pytest-asyncio "langchain-tests>=1.1.9,<2"
pytest
```

The unit tests mock every HTTP call and never reach the network.

## License

MIT

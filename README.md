# Linked Agentic Retrieval

An ARIA-driven three-agent retrieval system that navigates websites, extracts
Schema.org-grounded RDF facts, and answers questions from an accumulated
knowledge graph.

## Architecture

```text
Instructor -> Controller -> browser observation -> Builder -> RDF graph
     ^                                                     |
     +------------- verification and graph search <--------+
```

Two browser runtimes are available:

- `agents.playwright`: the normal workflow owns a Playwright browser, extracts
  embedded structured data, and uses ARIA snapshots for navigation and graph
  construction.
- `agents.browsergym`: BrowserGym owns the browser and evaluation. Agents
  receive ARIA-style observations containing BrowserGym `bid` identifiers.

Shared graph storage, hyperedge indexing, tracing, models, and usage metrics
remain at the package root.

## Repository layout

```text
agents/
  playwright/       Native Playwright Instructor, Controller, and Builder
  browsergym/       BrowserGym-specific Instructor, Controller, and Builder
  factory.py        Public construction functions
  models.py         Shared structured messages and results
benchmark/
  web_retrieval/    Dataset runner and LLM answer judge
  browsergym/       ARIA wrapper and WebArena runner
store/              RDF graph and vector/hyperedge indexes
utils/              ARIA and structured-data extraction utilities
_archive/           Preserved legacy V0.1 implementation
main.py             Editable native-workflow example
```

## Installation

```bash
python -m venv .venv
python -m pip install -e .
playwright install chromium
```

Ollama is the default provider, but the factories accept LangChain chat-model
and embedding objects or model strings supported by LangChain.

## Native Playwright workflow

Edit the URL, question, and model configuration in `main.py`, then run:

```bash
python main.py
```

The resulting content graph is written under `output/`.

## Benchmarks

Run the live WebWalkerQA-derived retrieval benchmark with:

```bash
python -m benchmark.web_retrieval.run_benchmark
```

The dataset contains historical answers from live websites, so website drift
can make individual tasks stale. Review benchmark results accordingly.

The BrowserGym WebArena runner is:

```bash
python -m benchmark.browsergym.run_benchmark
```

## Public factories

```python
from agents import create_browsergym_tri_agent, create_tri_agent
```

- `create_tri_agent(...)` builds the normal Playwright workflow.
- `create_browsergym_tri_agent(...)` builds the ARIA-only BrowserGym workflow.

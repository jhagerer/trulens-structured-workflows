# LLM Wiki — Schema & Operating Instructions

This file defines how Claude Code maintains the knowledge wiki for this repository. It is the authoritative configuration for all wiki operations. Read it at the start of every session.

## Repository layout

```
raw/            # Immutable source documents — never modify these
  assets/       # Downloaded images and binary attachments
wiki/           # LLM-maintained markdown knowledge base
  index.md      # Content catalog — updated on every ingest
  log.md        # Append-only chronological record
  concepts/     # One page per concept or technology
  entities/     # One page per class, function, module, or component
  sources/      # One summary page per ingested source document
  analyses/     # Syntheses, comparisons, and query answers worth keeping
CLAUDE.md       # This file — the schema
```

## Wiki page conventions

### Frontmatter (YAML)

Every wiki page must open with YAML frontmatter:

```yaml
---
title: "Page Title"
category: concept | entity | source | analysis
tags: [tag1, tag2]
sources: [source-slug-1, source-slug-2]   # omit if not applicable
updated: YYYY-MM-DD
---
```

### Body format

- Use `## Heading` sections, not `#` (the title is in frontmatter).
- Link to other wiki pages with standard markdown links: `[ExperimentDefinition](../entities/experiment-definition.md)`.
- End every page with a `## See also` section listing related pages.

### File naming

- Lowercase, hyphen-separated, no spaces: `experiment-definition.md`, `trulens-core.md`.
- Source summary pages are named after the source slug (e.g. `trulens-docs-2025.md`).

## Operations

### Ingest

When the user drops a new file into `raw/` and asks to process it:

1. Read the source document in full.
2. Discuss key takeaways with the user if they want to stay involved.
3. Write a summary page in `wiki/sources/<slug>.md`.
4. Update or create pages in `wiki/concepts/` and `wiki/entities/` as needed — a single source typically touches 5–15 pages.
5. Update `wiki/index.md` with all new or updated pages.
6. Append an entry to `wiki/log.md`:
   ```
   ## [YYYY-MM-DD] ingest | <Source Title>
   Processed `raw/<filename>`. Created/updated: <list of wiki pages touched>.
   ```

### Query

When the user asks a question:

1. Read `wiki/index.md` to identify relevant pages.
2. Read the relevant pages.
3. Synthesize an answer with citations to wiki pages and/or sources.
4. If the answer is substantial and reusable, offer to file it as a new page in `wiki/analyses/`.
5. If a new analysis page is created, update `wiki/index.md` and append to `wiki/log.md`.

### Lint

When the user asks for a health check:

1. Scan all wiki pages for: broken links, orphan pages (no inbound links), stale claims flagged with newer contradicting evidence, important concepts mentioned but lacking a page.
2. Report findings grouped by severity.
3. Suggest new questions to investigate and sources to seek out.
4. After fixes, update `wiki/log.md`:
   ```
   ## [YYYY-MM-DD] lint
   Issues found: <N>. Fixed: <list>. Deferred: <list>.
   ```

## Index format (`wiki/index.md`)

The index is organized by category. Each entry: `- [Page Title](path/to/page.md) — one-line summary`.

## Log format (`wiki/log.md`)

Append-only. Each entry starts with `## [YYYY-MM-DD] <type> | <title>` where type is `ingest`, `query`, `lint`, or `note`. Never edit past entries.

## Domain context

This wiki covers the **trulens-structured-workflows** project:

- **Core purpose**: structured LLM prompt engineering and evaluation using TruLens, Pydantic, and Snowflake Cortex.
- **Key abstractions**: `ExperimentDefinition`, `ExperimentRun`, feedback metrics, dataset versioning.
- **Backend options**: Snowflake standard tables (default), SQLite, Snowflake Event Tables.
- **LLM providers**: Snowflake Cortex (prompt engineering), any OpenTelemetry-compatible framework (workflow dev).

Likely wiki categories to grow over time:
- **concepts/**: trulens, pydantic-evals, structured-outputs, opentelemetry, snowflake-cortex, prompt-engineering, evaluation-metrics
- **entities/**: ExperimentDefinition, ExperimentRun, TruConnector, feedback-functions, dataset-curator
- **sources/**: TruLens docs, Pydantic docs, relevant papers, internal design notes
- **analyses/**: comparisons, architecture decisions, synthesis notes

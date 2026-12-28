# Interview guide · follow one question through the code

**Thirty-second summary.** I built a three-agent agricultural assistant.
Research retrieves approved literature. Analysis drafts compact cited statements. Review checks each statement against the actual
sources. Python decides what can be displayed and limits recovery to one more
search. A missing source, a service outage and a malformed review have different
outcomes.

## Repository map

```text
.
├── app.py                         Streamlit entry point
├── orchestrator.py                Request and release logic
├── config.py                      Settings and local paths
├── agents/
│   ├── research_agent.py
│   ├── analysis_agent.py
│   └── review_agent.py
├── llm/gemini.py
├── rag/
│   ├── __main__.py
│   ├── document_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   └── retriever.py
├── schemas/evidence.py
├── ui/header.html
├── tests/
│   ├── conftest.py
│   ├── test_app.py
│   ├── test_rag.py
│   └── test_workflow.py
├── docs/LEARNING_NOTES.md
├── docs/DOCKER.md
├── .streamlit/config.toml
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── compose.yaml
├── pytest.ini
├── requirements.txt
├── requirements.lock
└── README.md
```

The source PDFs and local index are created during setup. Private archives,
credentials and virtual environments stay outside the submitted file set.

## 1. Essential for interview preparation

Start with the README. Trace a question through these files in order.

| File | What to explain |
|---|---|
| app.py | Consent, question handling, results and citations. |
| orchestrator.py | How run_research coordinates agents, validates IDs, retries and releases supported statements. |
| agents/research_agent.py | Query reformulation and deduplication of retrieved evidence. |
| rag/retriever.py | Persistent Chroma collection, cosine similarity, top five results and the default 0.62 cutoff. |
| agents/analysis_agent.py | The structured draft and its document references. |
| agents/review_agent.py | Per-statement support checks and rejection of incomplete reviews. |
| llm/gemini.py | Shared LangChain client, structured output, strict JSON parsing and sanitized errors. |

## 2. Useful to understand

| File | What to explain |
|---|---|
| config.py and .env.example | Model selection, environment variables and retrieval settings. |
| schemas/evidence.py | How document, page and chunk IDs preserve provenance. |
| rag/document_loader.py | Approved PDF paths and page extraction. |
| rag/chunking.py | Page-local splitting, overlap, offsets and stable identifiers. |
| rag/embeddings.py | Normalized BGE vectors and the local model cache. |
| rag/__main__.py | Ingestion and offline search commands. |
| tests/test_workflow.py | Examples of abstention, invalid citations, failed reviews and alternate retrieval. |
| tests/test_app.py and tests/test_rag.py | Consent, stale answers, ingestion and database persistence. |
| requirements.txt and .gitignore | Direct dependencies and the boundary between public source and private data. |

## 3. Optional implementation details

- **ui/header.html and .streamlit/config.toml** control presentation and server defaults.
- **tests/conftest.py and pytest.ini** provide fixtures and limit test discovery.
- **requirements.lock** pins installation versions.
- **Dockerfile, compose.yaml and .dockerignore** define the container, volumes,
  local port mapping and build context.

## Questions to rehearse

1. **Why three agents with one model?** Each call has a smaller task and typed
   contract. The reviewer sees source text independently of the analysis prompt.
   Shared weights still allow correlated mistakes.
2. **Why verify citations twice?** Python knows whether a reference exists.
   Review estimates whether the passage supports the statement. A valid ID
   cannot establish meaning.
3. **Why allow partial answers?** A well-supported definition can be useful
   even when a field-specific measurement is unavailable. A partially supported
   sentence itself is removed.
4. **Why just one retry?** Reformulation can improve retrieval. More attempts
   cost latency and quota, and identical evidence offers little benefit.
5. **What happens during an outage?** The UI reports the failure, clears any
   stale result and withholds the draft. Genuine insufficiency requires a
   successful search or review path.
6. **What did you test?** Real local embeddings and persistence, actual
   structured parsing with simulated model responses and UI
   state. The prior multi-architecture trial measured the archived application.
7. **What would you avoid promising?** A reviewer can miss false claims.
   Neither deterministic checks nor simulated tests establish agronomic accuracy.

## Short exercises

- Trace D1 from an answer to its file name, physical page and chunk ID.
- Explain the difference between one supported item in a mixed draft and a
  malformed review that omits one item.
- Predict the number of calls if the fallback search returns only existing chunks.

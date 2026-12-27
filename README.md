# Agricultural Research Assistant

A three-agent Streamlit application for answering agricultural questions from
scientific literature. It retrieves passages from local PDFs, drafts cited
statements and shows only the statements that pass scientific review.

## Architecture

```text
Streamlit → Research → Analysis → Citation checks → Scientific Review → Report
               ↕
          BGE + Chroma
```

| Stage | Responsibility |
| --- | --- |
| Research | Search the original question and prepare one alternative query. |
| Analysis | Draft up to five individual findings or recommendations with document IDs. |
| Verification | Python checks that the IDs exist. The Review agent compares each statement with the original passages. |
| Release | Show supported statements with page references and limitations. If none qualify, try one alternative search when available, then abstain. |

A failed or incomplete review blocks release. The interface distinguishes
technical failures from insufficient evidence. Users can inspect excerpts
and download a JSON report.

**Stack** · Python 3.12, Streamlit, LangChain, Gemini 3.5 Flash-Lite, Pydantic,
pypdf, BGE-small-en-v1.5 and ChromaDB. Embeddings and vector search run locally.

## Quick start

Run these commands in PowerShell from the repository root. The first setup
downloads Python packages and the pinned BGE model.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.lock
if (!(Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force knowledge_base | Out-Null
& $python -m rag.embeddings
& $python -m pytest -q
```

Set `GOOGLE_API_KEY` in your local `.env`. Use a project with verified free
access and billing disabled. The app cannot verify your billing status.
Keep credentials private. Submitting a question sends it, optional crop
context and retrieved passages to Gemini with your consent.

Place a text-based PDF you have permission to process and share with Gemini
in `knowledge_base/`. Replace `soil.pdf` with its filename.

```powershell
& $python -m rag ingest soil.pdf
& $python -m rag search "How is soil bulk density calculated?"
& $python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

Open [Streamlit](http://127.0.0.1:8501). Choose a question covered by your PDF
and inspect the cited page. The local search command works without a Gemini key.
Documents and the persistent index are excluded from Git.

## Tests

The setup runs the suite after caching BGE and before adding documents.
Tests use simulated Gemini responses and real local retrieval.
One integration test assumes the original private USDA collection whenever
an index exists. With a custom index, run
`& $python -m pytest -q -k "not local_development_index"`.

## Scope and limitations

- English, text-based PDFs are supported. Scanned pages require external OCR.
- Only indexed literature is available. The app cannot measure field conditions
  or retrieve live weather.
- All agents share one model and can repeat the same mistake. Review reduces
  risk but cannot guarantee agronomic accuracy. Verify decisions with an expert.

## Research history

The original study recorded 64 evaluations across four architectures on 16
development questions. That version had different prompts, retrieval and
retry policies, and an optional weather tool. **Those results do not measure
the current literature-only application.** The experimental implementation,
private results and snapshots are archived separately.

See the [repository map and interview guide](docs/LEARNING_NOTES.md).

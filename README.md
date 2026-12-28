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

## Run on Windows with Python (recommended)

Use Python 3.12 and PowerShell from the repository root. Streamlit runs
locally and ChromaDB runs inside Python. No Docker engine, database server
or extra network configuration is required.

### Existing installation

If you already have the virtual environment, model cache, key and local
index, start here. Keep the existing `knowledge_base` and `storage` folders.

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Open [Streamlit](http://127.0.0.1:8501). The repository's Streamlit
configuration binds to loopback. Stop the server with Ctrl+C. If activation
is blocked, run `.\.venv\Scripts\python.exe -m streamlit run app.py` directly.

### First setup

Install 64-bit Python 3.12 with the Windows Python launcher. Create the
environment once and install the pinned dependencies. The direct dependency
ranges are in `requirements.txt`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pip check
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set only `GOOGLE_API_KEY` in the local `.env` and save it. Leave the model
and retrieval defaults in place. PowerShell environment variables take
precedence over the file. Keep the key out of command history, Git and
screenshots. Use a verified free project with billing disabled. The app
cannot verify billing status. With your consent, questions, optional crop
context and retrieved passages go to Gemini.

### Initialize a new knowledge base

Skip this step for an existing installation. Download the pinned BGE
model once and create the input folder.

```powershell
python -m rag.embeddings
New-Item -ItemType Directory -Force knowledge_base | Out-Null
```

Place a text-based PDF you have permission to process and share with Gemini
in `knowledge_base/`. Replace `soil.pdf` with its filename.

```powershell
python -m rag ingest soil.pdf
python -m rag search "How is soil bulk density calculated?"
python -m streamlit run app.py
```

Ingestion creates the persistent embedded index at `storage/chroma_db`.
Repeat ingestion for each new PDF with Streamlit stopped, then restart
the app. Local retrieval uses the cached model without a Gemini key.
The documents and index are excluded from Git. A fresh clone does not
include the original private demo collection.

## Tests

After caching BGE, run `python -m pytest -q` in the activated environment.
Tests use simulated Gemini responses and real local retrieval. One test
expects the private USDA demo collection if an index exists. With your
own documents, run `python -m pytest -q -k "not local_development_index"`.

## Optional deployment

The [Docker guide](docs/DOCKER.md) describes the isolated container setup.
It uses separate volumes and does not replace the Windows index.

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

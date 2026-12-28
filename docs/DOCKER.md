# Optional Docker deployment

Use [native Python on Windows](../README.md) for local development.
Docker provides a repeatable Linux environment with a non-root user,
CPU PyTorch, persistent volumes and a Streamlit health check.
Compose runs one application service. Chroma is embedded in the app.

## First container setup

Use Docker Desktop in Linux container mode with a Compose version that
supports `env_file.format: raw`. From the repository root,
configure the local `.env` as described in the README. Use plain,
unquoted values. Compose passes the file to the container at runtime.
Keep it private. The image build excludes it.

Place an approved text PDF in `knowledge_base` and substitute its filename
for `soil.pdf`. The image creates directories, but the initial model
download and ingestion are explicit steps.

```powershell
docker compose build app
docker compose run --rm app python -m rag.embeddings
docker compose run --rm app python -m rag ingest soil.pdf
docker compose up -d --wait
Invoke-RestMethod http://127.0.0.1:8504/_stcore/health
```

Open [the container application](http://127.0.0.1:8504). Compose maps
localhost port 8504 to port 8501 inside the container.

## Persistence

- The host's `knowledge_base` is mounted read-only at `/app/knowledge_base`.
- The `models` volume holds the container's BGE cache at `/home/agri/models`.
- The `index` volume holds `/app/storage/chroma_db`. The native Windows
  index and model cache are separate. No data is migrated automatically.

Stop with `docker compose down` and restart with `docker compose up -d --wait`.
Do not use `down -v` if you want to keep the volumes.

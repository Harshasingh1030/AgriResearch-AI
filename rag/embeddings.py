"""Local CPU inference using cached model weights."""
from functools import cached_property

from langchain_core.embeddings import Embeddings

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


class BgeEmbeddings(Embeddings):
    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(MODEL, revision=REVISION, device="cpu", local_files_only=True)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json", "*.txt", "model.safetensors"])



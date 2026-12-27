"""Run with python -m rag from the project directory."""
import argparse
import json
from pathlib import Path

from config import load_settings
from rag.retriever import open_index

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Local PDF evidence search")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("pdf", help="Approved path relative to knowledge_base")
    ingest.add_argument("--publication-year", type=int)
    ingest.add_argument("--source-url")
    ingest.add_argument("--document-type", default="pdf")
    commands.add_parser("search").add_argument("question")
    args = parser.parse_args()
    settings = load_settings()
    index = open_index(ROOT / "storage/chroma_db", settings)
    if args.command == "ingest":
        count = index.ingest(ROOT / "knowledge_base", args.pdf,
                             publication_year=args.publication_year,
                             source_url=args.source_url, document_type=args.document_type)
        print(f"New chunks: {count}")
        return
    records = index.search(args.question)
    if records:
        print(json.dumps([r.model_dump(mode="json") for r in records], indent=2))
    else:
        print("Insufficient evidence.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None

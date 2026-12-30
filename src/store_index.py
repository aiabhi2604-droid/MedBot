import hashlib
import logging
import os
from collections.abc import Iterable
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from src.helper import load_pdf_file, text_split


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
DEFAULT_INDEX_NAME = "medicalbot"


def _load_environment() -> None:
    load_dotenv(PROJECT_ROOT / ".env")


def _required_environment_variable(name: str) -> str:
    _load_environment()
    value = os.getenv(name)
    if not value or not value.strip():
        raise RuntimeError(
            f"{name} is required. Set it in the environment or project .env file."
        )
    return value.strip()


def get_index_name() -> str:
    _load_environment()
    configured_name = os.getenv("PINECONE_INDEX_NAME", DEFAULT_INDEX_NAME).strip()
    return configured_name or DEFAULT_INDEX_NAME


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def _get_pinecone_client() -> Pinecone:
    return Pinecone(api_key=_required_environment_variable("PINECONE_API_KEY"))


def _ensure_index(client: Pinecone, index_name: str) -> None:
    if not client.has_index(index_name):
        client.create_index(
            name=index_name,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=os.getenv("PINECONE_CLOUD", "aws"),
                region=os.getenv("PINECONE_REGION", "us-east-1"),
            ),
            timeout=120,
        )

    index = client.describe_index(index_name)
    if index.dimension != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Pinecone index {index_name!r} has dimension {index.dimension}; "
            f"the configured embedding model requires {EMBEDDING_DIMENSION}."
        )


def load_vector_store(index_name: str | None = None) -> PineconeVectorStore:
    client = _get_pinecone_client()
    resolved_index_name = index_name or get_index_name()
    if not client.has_index(resolved_index_name):
        raise RuntimeError(
            f"Pinecone index {resolved_index_name!r} does not exist. "
            "Create and populate it with `python -m src.store_index`."
        )

    _ensure_index(client, resolved_index_name)
    return PineconeVectorStore.from_existing_index(
        index_name=resolved_index_name,
        embedding=get_embeddings(),
    )


def _document_id(document: Document) -> str:
    source = str(document.metadata.get("source", ""))
    page = str(document.metadata.get("page", ""))
    content = f"{source}\0{page}\0{document.page_content}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def index_documents(
    documents: Iterable[Document] | None = None,
    index_name: str | None = None,
) -> int:
    if documents is None:
        documents = text_split(load_pdf_file())
    chunks = list(documents)
    if not chunks:
        raise ValueError("No document chunks were provided for indexing.")

    resolved_index_name = index_name or get_index_name()
    client = _get_pinecone_client()
    _ensure_index(client, resolved_index_name)

    PineconeVectorStore.from_documents(
        documents=chunks,
        index_name=resolved_index_name,
        embedding=get_embeddings(),
        ids=[_document_id(document) for document in chunks],
    )
    logger.info(
        "Indexed %d chunks into Pinecone index %s",
        len(chunks),
        resolved_index_name,
    )
    return len(chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    index_documents()
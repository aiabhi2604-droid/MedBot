from collections.abc import Iterable
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_pdf_file(data: str | Path | None = None) -> list[Document]:
    data_dir = Path(data) if data is not None else PROJECT_ROOT / "Data"
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    if not data_dir.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {data_dir}")
    if not any(data_dir.glob("*.pdf")):
        raise FileNotFoundError(f"No PDF files found in: {data_dir}")

    loader = DirectoryLoader(
        str(data_dir),
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    documents = loader.load()
    if not documents:
        raise ValueError(f"No documents could be extracted from: {data_dir}")
    return documents


def text_split(
    extracted_data: Iterable[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 20,
) -> list[Document]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between zero and chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(list(extracted_data))
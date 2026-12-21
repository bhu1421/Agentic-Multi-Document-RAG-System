"""
Format-aware document chunking with standardised metadata.
"""

import uuid
from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from backend import config

_LANGUAGE_MAP = {
    "py": Language.PYTHON,
    "js": Language.JS,
    "ts": Language.TS,
    "go": Language.GO,
    "java": Language.JAVA,
    "cpp": Language.CPP,
    "c": Language.C,
    "cs": Language.CSHARP,
    "rb": Language.RUBY,
    "rs": Language.RUST,
    "php": Language.PHP,
}


def chunk_documents(documents):
    """Split documents and attach consistent metadata including reading order.

    Every chunk from the same source document shares ``parent_id`` and receives
    a monotonic integer ``chunk_index`` so hierarchical expansion restores exact
    reading order (unlike random UUIDs).
    """
    base_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
    )

    standardized_chunks = []

    for doc in documents:
        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")

        if source.startswith("http"):
            file_type = "web"
        else:
            file_type = source.split(".")[-1].lower() if "." in source else "unknown"

        parent_id = str(uuid.uuid4())

        if file_type == "md":
            md_docs = md_splitter.split_text(doc.page_content)
            chunks = base_splitter.split_documents(md_docs)
            for chunk in chunks:
                chunk.metadata.update(doc.metadata)
        elif file_type == "csv":
            chunks = [doc]  # CSVLoader already emits one Document per row
        elif file_type in _LANGUAGE_MAP:
            code_splitter = RecursiveCharacterTextSplitter.from_language(
                language=_LANGUAGE_MAP[file_type],
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP,
            )
            chunks = code_splitter.split_documents([doc])
        else:
            # Handles PDF, TXT, web (WebBaseLoader returns plain text), and unknown types
            chunks = base_splitter.split_documents([doc])

        for chunk_index, chunk in enumerate(chunks):
            section = (
                chunk.metadata.get("Header 1")
                or chunk.metadata.get("Header 2")
                or chunk.metadata.get("Header 3")
            )
            chunk.metadata = {
                "chunk_id": str(uuid.uuid4()),
                "chunk_index": chunk_index,
                "parent_id": parent_id,
                "source": source,
                "page": page,
                "section": section,
                "file_type": file_type,
                "origin": doc.metadata.get("origin", "local"),
                "user_id": doc.metadata.get("user_id", "public"),
            }
            standardized_chunks.append(chunk)

    return standardized_chunks

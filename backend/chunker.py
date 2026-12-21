"""
Format-aware document chunking with page numbers and deterministic IDs.
"""

import uuid
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from backend import config


def chunk_documents(documents):
    """Split documents and attach metadata including deterministic ``chunk_id``.

    ``chunk_id`` uses the format ``"{parent_id}:{chunk_index}"`` so nearby
    chunks can be fetched from Pinecone directly by ID in O(1).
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
        file_type = source.split(".")[-1].lower() if "." in source else "unknown"
        parent_id = str(uuid.uuid4())

        if file_type == "md":
            md_docs = md_splitter.split_text(doc.page_content)
            chunks = base_splitter.split_documents(md_docs)
            for chunk in chunks:
                chunk.metadata.update(doc.metadata)
        elif file_type == "csv":
            chunks = [doc]
        else:
            chunks = base_splitter.split_documents([doc])

        for chunk_index, chunk in enumerate(chunks):
            section = (
                chunk.metadata.get("Header 1")
                or chunk.metadata.get("Header 2")
                or chunk.metadata.get("Header 3")
            )
            chunk.metadata = {
                "chunk_id": f"{parent_id}:{chunk_index}",
                "chunk_index": chunk_index,
                "parent_id": parent_id,
                "source": source,
                "page": page,
                "section": section,
                "file_type": file_type,
            }
            standardized_chunks.append(chunk)

    return standardized_chunks

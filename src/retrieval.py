from __future__ import annotations

import os
from typing import List, Optional
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter


def _load_documents(data_dir: str) -> List[Document]:
    """Load .txt, .md, .pdf from `data_dir` into LangChain Documents."""
    docs: List[Document] = []

    if not os.path.isdir(data_dir):
        return docs

    # Text and Markdown
    for ext in ("*.txt", "*.md"):
        try:
            loader = DirectoryLoader(data_dir, glob=ext, loader_cls=TextLoader, silent_errors=True)
            docs.extend(loader.load())
        except Exception:
            pass

    # PDFs
    try:
        pdf_loader = DirectoryLoader(data_dir, glob="*.pdf", loader_cls=PyPDFLoader, silent_errors=True)
        docs.extend(pdf_loader.load())
    except Exception:
        pass

    # Assign simple IDs if not present
    for i, d in enumerate(docs):
        if "id" not in d.metadata:
            d.metadata["id"] = d.metadata.get("source", f"doc-{i}")
    
    return docs


def build_or_load_vectorstore(
    data_dir: str,
    index_dir: str,
    embed_model: Optional[str] = None
) -> FAISS:
    """Build a FAISS vectorstore from 'data_dir', or load if it exists at 'index_dir' """
    os.makedirs(index_dir, exist_ok=True)
    embeddings = OpenAIEmbeddings(model=embed_model or "text-embedding-3-small")

    if os.path.exists(os.path.join(index_dir, "index.faiss")):
        return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)

    raw_docs = _load_documents(data_dir)
    if not raw_docs:
        raw_docs = [Document(page_content="(No documents found.)", metadata={"id": "no-docs"})]

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    splits = splitter.split_documents(raw_docs)
    vs = FAISS.from_documents(splits, embeddings)
    vs.save_local(index_dir)
    return vs


def get_retriever(data_dir: str, index_dir: str, k: int = 4, embed_model: Optional[str] = None):
    """Return a retriever built from data_dir, persisted at index_dir."""
    vs = build_or_load_vectorstore(data_dir=data_dir, index_dir=index_dir, embed_model=embed_model)
    return vs.as_retriever(search_kwargs={"k": k})

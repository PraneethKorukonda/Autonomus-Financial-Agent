"""
ingest.py
Loads a PDF from data/, splits it into chunks, embeds those chunks with
OpenAI embeddings, and writes them into a local (on-disk) Qdrant collection
that graph.py can later search.

Run:
    python ingest.py
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

DATA_DIR = "data"
PDF_PATH = os.path.join(DATA_DIR, "sample_10k.pdf")
QDRANT_PATH = "local_qdrant"
COLLECTION_NAME = "financial_docs"


def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(
            f"Could not find {PDF_PATH}. Put your PDF there first "
            f"(see Step 4 in the README)."
        )

    print(f"Loading {PDF_PATH} ...")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    print(f"Loaded {len(docs)} pages.")

    print("Splitting into chunks ...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    print("Embedding and writing to local Qdrant ...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    QdrantVectorStore.from_documents(
        chunks,
        embedding=embeddings,
        path=QDRANT_PATH,
        collection_name=COLLECTION_NAME,
    )

    print("Ingestion complete! Vector DB saved to:", QDRANT_PATH)


if __name__ == "__main__":
    main()

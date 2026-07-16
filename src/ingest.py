"""
Ingestion : lit les documents de data/clean/, les découpe en chunks,
calcule les embeddings et les indexe dans ChromaDB.
"""
import os
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CLEAN_DATA_DIR = os.getenv("CLEAN_DATA_DIR", "./data/clean")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")

def load_documents():
    docs = []
    for path in glob.glob(os.path.join(CLEAN_DATA_DIR, "**/*"), recursive=True):
        if path.endswith(".md") or path.endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")
            for d in loader.load():
                d.metadata["source_file"] = os.path.basename(path)
                docs.append(d)
        elif path.endswith(".pdf"):
            loader = PyPDFLoader(path)
            for d in loader.load():
                d.metadata["source_file"] = os.path.basename(path)
                docs.append(d)
    return docs

def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". "],
        keep_separator=True,
    )
    return splitter.split_documents(docs)

def main():
    print(f"📂 Lecture des documents dans : {CLEAN_DATA_DIR}")
    docs = load_documents()
    print(f"   -> {len(docs)} document(s) chargé(s)")

    print("✂️  Découpage en chunks (RecursiveCharacterTextSplitter)...")
    chunks = chunk_documents(docs)
    print(f"   -> {len(chunks)} chunks générés")

    # Vérification de la présence de la Section VI
    found = any("Section VI" in c.page_content or "VI." in c.page_content for c in chunks)
    print("✅ Section VI trouvée !" if found else "❌ Section VI introuvable (vérifiez le fichier).")

    print("🧮 Calcul des embeddings (sentence-transformers, local)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print(f"💾 Indexation dans ChromaDB ({CHROMA_DIR})...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name="reglements_ifoad",
    )
    print("✅ Ingestion terminée.")
    print("   Exemple de métadonnées d'un chunk :", chunks[0].metadata if chunks else "aucun chunk")

if __name__ == "__main__":
    main()
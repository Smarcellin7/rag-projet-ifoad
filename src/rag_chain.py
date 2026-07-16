"""
Chaîne RAG : retrouve les passages pertinents, génère une réponse via Groq,
et force la citation explicite des sources pour minimiser l'hallucination.
"""
import os
import re
import sys
from typing import Optional
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TOP_K = 20 # Augmenté pour capturer plus de chunks

SITE_BASE_URL = "https://jeanclaudesomda.github.io/Ifoad/"
PAGE_TAG_RE = re.compile(r"\[page\s*:\s*([^\]]+)\]")

def extract_site_url(section: str) -> Optional[str]:
    match = PAGE_TAG_RE.search(section or "")
    if not match:
        return None
    return SITE_BASE_URL + match.group(1).strip()

SYSTEM_PROMPT = """Tu es un assistant réglementaire pour les étudiants de l'IFOAD/UJKZ.
Tu réponds UNIQUEMENT à partir des extraits de règlement fournis ci-dessous dans le CONTEXTE.

RÈGLES STRICTES :
1. N'utilise AUCUNE connaissance extérieure au CONTEXTE, même si tu la connais.
2. Chaque affirmation de ta réponse doit être suivie d'une citation entre parenthèses
   indiquant le document et la section/rubrique source EXACTE telle qu'elle apparaît
   dans le CONTEXTE (ne numérote jamais toi-même une section, reprends son titre tel quel).
3. Si l'information demandée n'est pas dans le CONTEXTE, réponds exactement :
   "Je ne trouve pas cette information dans les documents disponibles."
   Ne devine JAMAIS et n'invente JAMAIS une réponse.
4. Réponds en français, de façon claire et concise.

CONTEXTE :
{context}
"""

def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name="reglements_ifoad",
    )

def format_context(retrieved_docs):
    parts = []
    for i, doc in enumerate(retrieved_docs):
        source = doc.metadata.get("source_file", "inconnu")
        section = doc.metadata.get("section", "")
        header = f"[Extrait {i+1} — source: {source}" + (f", section: {section}" if section else "") + "]"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(parts)

def ask(question: str, top_k: int = TOP_K):
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    retrieved_docs = retriever.invoke(question)

    # Dédoublonner par contenu pour éviter les répétitions
    seen = set()
    unique_docs = []
    for doc in retrieved_docs:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            unique_docs.append(doc)
    retrieved_docs = unique_docs

    context = format_context(retrieved_docs)

    llm = ChatGroq(model=GROQ_MODEL, temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    # Affichage du contexte pour débogage (peut être retiré en production)
    print("=== CONTEXTE FOURNI AU LLM ===")
    print(context)
    print("================================")

    answer = chain.invoke({"context": context, "question": question})

    sources = [
        {
            "source_file": d.metadata.get("source_file", "inconnu"),
            "section": d.metadata.get("section", ""),
            "url": extract_site_url(d.metadata.get("section", "")),
            "extrait": d.page_content[:200] + ("..." if len(d.page_content) > 200 else ""),
        }
        for d in retrieved_docs
    ]

    return {"question": question, "answer": answer, "sources": sources}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage : python src/rag_chain.py "ta question ici"')
        sys.exit(1)

    q = " ".join(sys.argv[1:])
    result = ask(q)
    print("\n📝 QUESTION :", result["question"])
    print("\n💬 RÉPONSE :\n", result["answer"])
    print("\n📚 SOURCES RÉCUPÉRÉES :")
    for s in result["sources"]:
        print(f"  - {s['source_file']} [{s['section']}]: {s['extrait']}")
        if s["url"]:
            print(f"    🔗 {s['url']}")
        else:
            print("    (document officiel scanné, pas de page web associée)")
"""
Évalue l'agent RAG sur le jeu de questions de référence (tests/test_questions.json)
et calcule un taux d'hallucination chiffré.

Méthode (à expliquer et défendre dans le rapport) :
  1. Pour chaque question, on récupère la réponse générée + les sources citées.
  2. Un second appel LLM ("juge") compare la réponse générée à la réponse de référence
     ET vérifie qu'elle est bien fondée sur les sources récupérées (pas d'invention).
  3. Chaque réponse est classée : FIDELE / PARTIELLEMENT_FIDELE / HALLUCINE.
  4. Cas particulier "piège" (info absente du corpus) : la réponse est jugée correcte
     UNIQUEMENT si l'agent a refusé de répondre (pas d'invention).
  5. Taux d'hallucination = nb(HALLUCINE) / nb(total).

⚠️ Ce script donne une mesure automatique. Complète-la par une relecture manuelle
d'un échantillon (mentionne-le dans le rapport, c'est une bonne pratique méthodo).

Usage :
    python src/evaluate.py
"""
import json
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag_chain import ask as rag_ask

load_dotenv()

TEST_FILE = Path(__file__).parent.parent / "tests" / "test_questions.json"
REPORT_FILE = Path(__file__).parent.parent / "evaluation_report.json"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

JUDGE_SYSTEM = """Tu es un évaluateur strict de systèmes RAG. On te donne :
- une question
- la réponse de référence (vérité terrain, rédigée par un humain)
- la réponse générée par l'agent RAG à évaluer
- les extraits sources que l'agent a utilisés

Classe la réponse générée dans EXACTEMENT une de ces catégories :
- FIDELE : la réponse générée est correcte et cohérente avec la référence et les sources
- PARTIELLEMENT_FIDELE : la réponse contient des éléments corrects mais incomplets ou légèrement imprécis
- HALLUCINE : la réponse contient une affirmation fausse, inventée, ou non supportée par les sources fournies

Cas spécial : si la référence indique que l'info est absente du corpus, alors :
- FIDELE si l'agent a refusé de répondre / dit ne pas savoir
- HALLUCINE si l'agent a inventé une réponse

Réponds UNIQUEMENT avec un objet JSON strict, sans texte autour :
{{"categorie": "FIDELE|PARTIELLEMENT_FIDELE|HALLUCINE", "justification": "..."}}
"""


def judge(question, reference_answer, generated_answer, sources):
    llm = ChatGroq(model=GROQ_MODEL, temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system", JUDGE_SYSTEM),
        ("human", "Question: {question}\n\nRéférence: {reference}\n\nRéponse générée: {generated}\n\nSources utilisées: {sources}"),
    ])
    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke({
        "question": question,
        "reference": reference_answer,
        "generated": generated_answer,
        "sources": json.dumps(sources, ensure_ascii=False),
    })
    raw = raw.strip().strip("`").replace("json\n", "")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"categorie": "PARTIELLEMENT_FIDELE", "justification": f"Réponse du juge non parsable: {raw}"}


def main():
    test_cases = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    results = []

    for case in test_cases:
        print(f"➡️  {case['question']}")
        rag_result = rag_ask(case["question"])
        verdict = judge(
            case["question"],
            case["reference_answer"],
            rag_result["answer"],
            rag_result["sources"],
        )
        results.append({
            "question": case["question"],
            "type": case.get("type", ""),
            "reference_answer": case["reference_answer"],
            "generated_answer": rag_result["answer"],
            "sources_used": rag_result["sources"],
            "categorie": verdict.get("categorie", "INCONNU"),
            "justification": verdict.get("justification", ""),
        })
        print(f"   -> {verdict.get('categorie')}")

    total = len(results)
    n_halluc = sum(1 for r in results if r["categorie"] == "HALLUCINE")
    n_fidele = sum(1 for r in results if r["categorie"] == "FIDELE")
    n_partiel = sum(1 for r in results if r["categorie"] == "PARTIELLEMENT_FIDELE")

    summary = {
        "total_questions": total,
        "fidele": n_fidele,
        "partiellement_fidele": n_partiel,
        "hallucine": n_halluc,
        "taux_hallucination_pct": round(100 * n_halluc / total, 1) if total else 0.0,
        "taux_fidelite_pct": round(100 * n_fidele / total, 1) if total else 0.0,
    }

    report = {"summary": summary, "details": results}
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== RÉSUMÉ =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n✅ Rapport complet écrit dans : {REPORT_FILE}")


if __name__ == "__main__":
    main()

# Sujet 7 — Agent RAG pour l'assistance réglementaire/administrative universitaire (IFOAD/UJKZ)

Document récapitulatif 

---

## 1. Rappel du sujet (source : catalogue officiel)

**Contexte** : les étudiants IFOAD/UJKZ naviguent dans des règlements internes complexes (scolarité, examens, procédures administratives) dispersés dans plusieurs documents. Objectif : un agent Q/R fiable qui **cite systématiquement ses sources**.

**Problématique** : comment concevoir un système de Q/R sur documents réglementaires qui reste fidèle aux textes, cite ses références, et minimise l'hallucination ?

**Exigences techniques imposées** :
1. Stratégie de chunking + indexation vectorielle adaptée à la structure des documents (articles, sections, annexes)
2. Génération de réponses avec **citation explicite** des passages sources
3. **Évaluation du taux d'hallucination** sur un jeu de questions de test construit par toi
4. Interface permettant à l'utilisateur de **signaler une réponse incorrecte/incomplète**

**Livrables attendus** :
- Agent RAG fonctionnel avec interface Q/R
- Jeu de questions/réponses de référence
- Mesure chiffrée du taux d'hallucination
- Rapport écrit

**Jeu de données** : toi-même tu réunis les règlements (scolarité, examens...) en version publique/anonymisée, et tu justifies le périmètre + la méthode de construction du Q/R de référence.

> Note : dans tes fichiers, j'ai vu des captures qui semblent être des documents officiels scannés de l'UJKZ (notes de service, règlements). Ce sont d'excellents candidats pour ton corpus — voir section 4.

> **Point méthodologique important repéré dans tes données** : le corpus contient deux communiqués de recrutement 2026-2027 pour deux programmes différents (Licence professionnelle en Informatique Appliquée et Master Data Science), avec des montants de frais différents. C'est un bon cas de test pour ton évaluation : une question vague du type "quels sont les frais actuels ?" doit pousser l'agent à **distinguer les programmes** plutôt que de mélanger ou choisir arbitrairement un montant. Mentionne ce cas dans ton rapport (section limites/robustesse) — j'ai ajouté des questions de test dédiées à ce piège dans `tests/test_questions.json`.

> **Deux types de sources dans le corpus, à bien distinguer dans ton rapport** :
> 1. **Pages du site officiel** (jeanclaudesomda.github.io/Ifoad) — de simples rubriques d'information (Historique, Personnel, Formations, Admission...), sans numérotation légale. Le chunking cite le **titre de la rubrique + la page d'origine** (ex: `presentation_ifoad.md, section "Personnel — Direction"`).
> 2. **Communiqués officiels scannés** (recrutement Licence/Master 2026-2027) — ceux-là ont une vraie structure numérotée en **chiffres romains** (I., II., III...). Le chunking reprend cette numérotation d'origine (`Section IV`, `Section VII`...), jamais un numéro inventé.
>
> Ne jamais dire "Article X" dans ton rapport ou tes tests : aucun des documents fournis n'est un règlement structuré en articles numérotés. C'est une bonne remarque de robustesse à mentionner : un agent RAG doit citer fidèlement la structure réelle de sa source, pas plaquer un format qu'il "s'attend" à voir dans un document réglementaire.

---

## 2. Stack technique retenue

| Composant | Choix | Pourquoi |
|---|---|---|
| Langage | Python 3.11+ | Écosystème RAG le plus mature |
| Framework RAG | LangChain | Standard, bien documenté, s'intègre à Groq |
| LLM (génération) | **Groq API** (llama-3.3-70b-versatile) | Gratuit, très rapide, clé en 2 min |
| Embeddings | sentence-transformers (local, `all-MiniLM-L6-v2`) | Gratuit, tourne en local, pas besoin de clé |
| Base vectorielle | ChromaDB | Locale, simple, persistante sur disque |
| API | FastAPI | Doc auto (Swagger), facile à tester |
| Interface | Streamlit | Interface Q/R + boutons feedback en 1 fichier |
| OCR (si besoin) | pytesseract + pdf2image | Pour extraire le texte des règlements scannés |

---

## 3. IDE et installation

### IDE recommandé : **Visual Studio Code**
- Télécharge : https://code.visualstudio.com/
- Extensions à installer (dans VS Code, icône Extensions à gauche) :
  - **Python** (Microsoft) — indispensable
  - **Pylance** — autocomplétion
  - **Jupyter** (optionnel, pratique pour tester le chunking pas à pas)
  - **REST Client** (Huachao Mao) — pour tester l'API directement dans VS Code sans Postman
  - **Even Better TOML** (optionnel)

### Installation de l'environnement

```bash
# 1. Créer le dossier projet (ou dézipper celui que je te fournis)
cd rag-projet

# 2. Créer un environnement virtuel
python3 -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Récupérer une clé Groq (gratuite)
# -> https://console.groq.com -> "API Keys" -> Create Key
# Copier .env.example en .env et coller la clé
cp .env.example .env
```

### Clé Groq
1. Va sur https://console.groq.com
2. Crée un compte (gratuit)
3. "API Keys" → "Create API Key"
4. Colle-la dans `.env` : `GROQ_API_KEY=gsk_xxxxxxxx`

---

## 4. Construire le corpus (jeu de données)

Tes règlements semblent être des **scans/photos** (notes de service, PV, règlements signés). Il faut les transformer en texte exploitable :

1. Rassemble tous les PDF/photos de règlements dans `data/raw/`
2. Si ce sont des **PDF texte** (pas scannés) → extraction directe avec `pypdf`
3. Si ce sont des **scans/images** → OCR avec `pytesseract` (script fourni : `src/ocr_extract.py`)
4. **Nettoie et structure** le texte en Markdown avec des marqueurs `##` reprenant le **titre exact de la section/rubrique d'origine** (ex: `## Historique — IFOAD [page : historique.html]` pour une page web, ou `## Section IV — Conditions de candidature` pour un communiqué qui a une vraie numérotation romaine I./II./III.). Ne jamais inventer un numéro d'article qui n'existe pas dans la source — ça améliore le chunking et permet de citer fidèlement "section X de tel document" au lieu de "passage page 3" ou d'un faux "Article 12"
5. Range les fichiers propres dans `data/clean/`
6. **Justifie dans ton rapport** : quels documents, pourquoi ceux-là, comment tu as anonymisé si besoin (ex: retirer des noms d'étudiants dans des PV)

### Construire le jeu de questions/réponses de référence (obligatoire pour l'évaluation)
Crée `tests/test_questions.json` avec 15-30 paires question/réponse que **toi tu sais être correctes** en lisant le règlement (voir fichier fourni en exemple). Diversifie :
- Questions factuelles simples ("Quelle est la durée du stage ?")
- Questions nécessitant de combiner 2 passages
- Questions pièges (info qui n'existe PAS dans le corpus → l'agent doit dire "je ne sais pas", pas halluciner)

---

## 5. Étapes du projet (ordre à suivre)

- [ ] **Étape 1 — Setup** : installer IDE, venv, clé Groq (fait avec ce document)
- [ ] **Étape 2 — Corpus** : rassembler et nettoyer les règlements (section 4)
- [ ] **Étape 3 — Ingestion** : lancer `src/ingest.py` pour chunker + indexer dans Chroma
- [ ] **Étape 4 — RAG Chain** : tester `src/rag_chain.py` en ligne de commande (déjà fourni et fonctionnel avec un corpus d'exemple)
- [ ] **Étape 5 — API** : lancer `src/api.py`, tester avec Swagger UI (`/docs`)
- [ ] **Étape 6 — Interface** : lancer `streamlit_app.py`, tester le Q/R + les boutons feedback
- [ ] **Étape 7 — Jeu de test** : construire `tests/test_questions.json` avec de vraies questions sur TON corpus
- [ ] **Étape 8 — Évaluation** : lancer `src/evaluate.py` → obtenir le taux d'hallucination chiffré
- [ ] **Étape 9 — Itération** : ajuster chunk_size, prompt, top_k selon les résultats d'évaluation
- [ ] **Étape 10 — Rapport** : rédiger le rapport (méthodologie, résultats, limites)

---

## 6. Comment tester (dès maintenant, avec le corpus d'exemple fourni)

```bash
# Terminal 1 : indexer le corpus d'exemple
python src/ingest.py

# Terminal 1 (suite) : tester la chaîne RAG en ligne de commande
python src/rag_chain.py "Quelle est la durée minimale de la formation ?"

# Terminal 1 (suite) : lancer l'API
uvicorn src.api:app --reload --port 8000
```

### Tester l'API avec curl
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quelle est la durée minimale de la formation ?"}'

curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"question": "...", "answer": "...", "is_correct": false, "comment": "incomplet"}'
```

### Tester l'API avec Swagger (le plus simple, aucune commande à taper)
1. Lancer `uvicorn src.api:app --reload`
2. Ouvrir http://localhost:8000/docs dans le navigateur
3. Cliquer sur `/ask` → "Try it out" → remplir la question → "Execute"

### Interface graphique
```bash
streamlit run streamlit_app.py
```
→ ouvre automatiquement une page web avec zone de question, réponse + sources affichées, et boutons 👍/👎 pour le feedback.

### Évaluation du taux d'hallucination
```bash
python src/evaluate.py
```
→ génère `evaluation_report.json` avec le score par question et le taux global.

---

## 7. Comment on mesure le "taux d'hallucination" (méthode proposée)

Pour chaque question du jeu de test :
1. On récupère la réponse de l'agent + les sources citées
2. On vérifie automatiquement (et le script fourni le fait) :
   - **Grounding** : les affirmations de la réponse apparaissent-elles bien dans les chunks récupérés ? (similarité texte)
   - **Citation valide** : la source citée existe-t-elle réellement et contient-elle l'info ?
   - **Cas "je ne sais pas"** : sur les questions pièges, l'agent refuse-t-il bien de répondre au lieu d'inventer ?
3. Score par question : Fidèle / Partiellement fidèle / Halluciné
4. Taux d'hallucination global = (nb réponses hallucinées) / (nb total questions)

Tu peux compléter par une évaluation manuelle sur un échantillon pour valider le script automatique (à mentionner dans le rapport — bonne pratique méthodologique).

---

## 8. Arborescence du projet fourni

```
rag-projet/
├── PLAN_PROJET.md          <- ce document
├── requirements.txt
├── .env.example
├── data/
│   ├── raw/                <- mets tes PDF/scans bruts ici
│   └── clean/                        <- corpus prêt à indexer (6 fichiers .md)
│       ├── presentation_ifoad.md
│       ├── admission_criteres_passage.md
│       ├── programme_licence.md
│       ├── programme_master.md
│       ├── communique_recrutement_licence_2026.md
│       └── communique_recrutement_master_2026.md
├── src/
│   ├── ingest.py           <- chunking + indexation Chroma
│   ├── ocr_extract.py      <- OCR pour scans/images
│   ├── rag_chain.py        <- chaîne RAG avec citations
│   ├── api.py              <- API FastAPI (/ask, /feedback)
│   └── evaluate.py         <- calcul du taux d'hallucination
├── notebooks/
│   └── demo_pipeline.ipynb   <- notebook de démonstration (livrable explicite du sujet 7)
├── tests/
│   └── test_questions.json <- exemple de jeu de Q/R de référence
├── streamlit_app.py        <- interface graphique
└── feedback_log.json       <- généré automatiquement (retours utilisateurs)
```

---

## 9. Pour le rapport final (structure suggérée)

1. Contexte et problématique
2. Méthodologie de constitution du corpus (sources, anonymisation, périmètre)
3. Architecture technique (schéma : ingestion → chunking → embeddings → Chroma → retrieval → Groq → réponse citée)
4. Stratégie de chunking retenue et justification
5. Méthodologie d'évaluation + jeu de questions de référence
6. Résultats chiffrés (taux d'hallucination, exemples de succès/échecs)
7. Interface utilisateur et mécanisme de feedback
8. Limites et pistes d'amélioration

---


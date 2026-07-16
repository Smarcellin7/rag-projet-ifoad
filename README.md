# Agent RAG — Assistance réglementaire IFOAD/UJKZ (Sujet 7)

👉 **Commence par lire `PLAN_PROJET.md`** : il contient tout (stack, installation, étapes, tests, structure du rapport).

## Démarrage ultra-rapide

```bash
python3 -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # puis colle ta clé Groq dedans (console.groq.com)

python src/ingest.py                              # indexe le corpus d'exemple
python src/rag_chain.py "Combien de fois peut-on redoubler ?"   # test rapide
uvicorn src.api:app --reload                       # API -> http://localhost:8000/docs
streamlit run streamlit_app.py                     # interface graphique
```

Le corpus d'exemple (`data/clean/reglement_exemple.md`) permet de tout tester
immédiatement. Remplace-le ensuite par tes vrais règlements (voir section 4 du plan).

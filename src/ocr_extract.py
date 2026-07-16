"""
Extrait le texte de documents scannés (images ou PDF scannés) via OCR.

Usage :
    python src/ocr_extract.py data/raw/mon_reglement_scanne.pdf
    python src/ocr_extract.py data/raw/photo_reglement.jpg

Prérequis système (en plus de `pip install -r requirements.txt`) :
    - Tesseract OCR doit être installé sur la machine :
        Windows : https://github.com/UB-Mannheim/tesseract/wiki
        macOS   : brew install tesseract tesseract-lang
        Linux   : sudo apt install tesseract-ocr tesseract-ocr-fra poppler-utils

Le résultat est écrit en .md dans data/clean/ pour relecture et nettoyage manuel
(ajoute les "## Article X — ..." toi-même après l'OCR, l'OCR seul ne structure pas).
"""
import sys
import os
from pathlib import Path

import pytesseract
from PIL import Image

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "clean"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def ocr_image(path: str) -> str:
    img = Image.open(path)
    return pytesseract.image_to_string(img, lang="fra")


def ocr_pdf(path: str) -> str:
    from pdf2image import convert_from_path
    pages = convert_from_path(path, dpi=300)
    text = []
    for i, page in enumerate(pages):
        text.append(f"\n\n--- Page {i + 1} ---\n\n")
        text.append(pytesseract.image_to_string(page, lang="fra"))
    return "".join(text)


def main():
    if len(sys.argv) < 2:
        print("Usage : python src/ocr_extract.py <chemin_fichier>")
        sys.exit(1)

    input_path = sys.argv[1]
    ext = os.path.splitext(input_path)[1].lower()

    if ext == ".pdf":
        text = ocr_pdf(input_path)
    elif ext in (".png", ".jpg", ".jpeg"):
        text = ocr_image(input_path)
    else:
        print(f"Format non supporté : {ext}")
        sys.exit(1)

    out_name = Path(input_path).stem + "_ocr.md"
    out_path = OUTPUT_DIR / out_name
    out_path.write_text(
        f"# {Path(input_path).stem} (OCR brut — à relire et structurer avec des ## Article)\n\n"
        + text,
        encoding="utf-8",
    )
    print(f"✅ Texte OCR écrit dans : {out_path}")
    print("⚠️  Relis le fichier et ajoute des titres '## Article X — ...' pour un meilleur chunking.")


if __name__ == "__main__":
    main()

"""
Gera docs/data/musicas.json: metadados + enriquecimento do LLM + tokens (para
TF-IDF/BM25 no navegador) + embeddings multilíngues normalizados.

Requisitos: pip install sentence-transformers
Modelo: intfloat/multilingual-e5-small (mesmos pesos usados no navegador via
transformers.js: Xenova/multilingual-e5-small).
"""
import json
import os
import re


from sentence_transformers import SentenceTransformer

ENTRADA = "dataset_musicas_preprocessado.json"
LLM = "enriquecimento_llm.json"
SAIDA = "docs/data/musicas.json"
MODELO = "intfloat/multilingual-e5-small"


PT = {"que", "não", "você", "com", "uma", "para", "eu", "meu", "mais", "como"}
EN = {"the", "you", "and", "love", "your", "that", "with", "this", "baby"}


def detectar_idioma(m):
    # heurística simples; o LLM, quando houver, tem prioridade
    w = re.findall(r"[a-zà-ÿ']+", m["letra"].lower())
    pt, en = sum(x in PT for x in w), sum(x in EN for x in w)
    return "pt" if pt > 2 * en else "en" if en > 2 * pt else "misto"


def texto_para_embedding(m):
    # significado (quando existe) + letra; o E5 trunca em 512 tokens
    sig = " ".join(m.get("significados") or [])[:800]
    return f"passage: {m['titulo']}. {sig} {m['letra'][:2000]}"


def main():
    dados = json.load(open(ENTRADA, encoding="utf-8"))
    llm = {}
    if os.path.exists(LLM):
        llm = json.load(open(LLM, encoding="utf-8"))["itens"]

    modelo = SentenceTransformer(MODELO, device="cpu")
    embs = modelo.encode([texto_para_embedding(m) for m in dados],
                         normalize_embeddings=True, show_progress_bar=True)

    saida = []
    for i, (m, e) in enumerate(zip(dados, embs)):
        url = m["metadados"]["url_letra"]
        extra = llm.get(url, {})
        saida.append({
            "id": i,
            "titulo": m["titulo"],
            "artista": m["artista"],
            "genero": m["metadados"]["genero_ranking"],
            "url": url,
            "trecho": m["letra"][:400],
            "significado": " ".join(m.get("significados") or [])[:700],
            "tokens": m["preprocessamento"]["tokens_lematizados"],
            "idioma": extra.get("idioma") or detectar_idioma(m),
            "sentimento": extra.get("sentimento"),
            "temas": extra.get("temas", []),
            "resumo": extra.get("resumo"),
            "emb": [round(float(x), 4) for x in e],
        })

    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    json.dump({"modelo_emb": MODELO, "musicas": saida},
              open(SAIDA, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(saida)} músicas -> {SAIDA}")


if __name__ == "__main__":
    main()

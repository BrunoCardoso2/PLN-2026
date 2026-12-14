"""
Avaliação offline da recuperação: BM25, embeddings e híbrido (RRF).
Mesma lógica do site (docs/app.js), com julgamento de relevância feito por pessoa.

Uso:
  python avaliar.py gerar      # cria avaliacao/julgamento.csv e avaliacao/rankings.json
  (abra julgamento.csv no Excel/Planilhas e preencha a coluna "relevante" com 1 ou 0)
  python avaliar.py calcular   # gera avaliacao/resultados.md (P@5 e MRR@5)

Requisitos: pip install sentence-transformers numpy
"""
import csv
import json
import math
import random
import re
import sys
from collections import Counter

import numpy as np

K = 5  # tamanho do ranking avaliado (P@5, MRR@5)
DIR = "avaliacao"
INDICE = "docs/data/musicas.json"
CONSULTAS = f"{DIR}/consultas.txt"
CSV_JULG = f"{DIR}/julgamento.csv"
RANKINGS = f"{DIR}/rankings.json"
SAIDA = f"{DIR}/resultados.md"
METODOS = [("bm25", "BM25"), ("emb", "Embeddings"), ("hib", "Híbrido (RRF)")]

STOP = set("de a o que e do da em um uma para com não os as se na no por mais the and to of in is it you i me my ao como mas ser sua seu meu minha quando sobre música letra fala".split())


def norm(t):
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


def tok(s):
    return [norm(w) for w in re.sub(r"[^a-zà-ÿ\s]", " ", s.lower()).split() if len(w) > 1 and w not in STOP]


def carregar_indice():
    musicas = json.load(open(INDICE, encoding="utf-8"))["musicas"]
    emb = np.array([m["emb"] for m in musicas], dtype=np.float32)
    tfs = [Counter(norm(t) for t in m["tokens"]) for m in musicas]
    lens = [len(m["tokens"]) for m in musicas]
    df = Counter()
    for tf in tfs:
        df.update(tf.keys())
    n = len(musicas)
    idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    return musicas, emb, tfs, lens, idf, sum(lens) / n


def ranking_bm25(q, idx):
    musicas, _, tfs, lens, idf, avgdl = idx
    s = np.zeros(len(musicas))
    for t in tok(q):
        for i, tf in enumerate(tfs):
            f = tf.get(t)
            if f:
                s[i] += idf[t] * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * lens[i] / avgdl))
    return [int(i) for i in np.argsort(-s, kind="stable") if s[i] > 0]


def ranking_emb(qv, idx):
    return [int(i) for i in np.argsort(-(idx[1] @ qv), kind="stable")]


def rrf(*listas):
    r = {}
    for lista in listas:
        for pos, i in enumerate(lista, start=1):
            r[i] = r.get(i, 0) + 1 / (60 + pos)
    return sorted(r, key=lambda i: -r[i])


_modelo = None


def codificar(q):
    """Vetor normalizado da consulta (mesmo modelo e prefixo usados no índice)."""
    global _modelo
    if _modelo is None:
        from sentence_transformers import SentenceTransformer
        _modelo = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
    return _modelo.encode("query: " + q, normalize_embeddings=True)


def ler_consultas():
    linhas = [l.strip() for l in open(CONSULTAS, encoding="utf-8")]
    return [l for l in linhas if l and not l.startswith("#")]


def gerar():
    idx = carregar_indice()
    musicas = idx[0]
    rankings, pool = {}, []
    for q in ler_consultas():
        b = ranking_bm25(q, idx)
        e = ranking_emb(codificar(q), idx)
        r = {"bm25": b[:K], "emb": e[:K], "hib": rrf(b, e)[:K]}
        rankings[q] = r
        ids = sorted({i for l in r.values() for i in l})
        random.Random(42).shuffle(ids)  # ordem embaralhada: não revela o método
        for i in ids:
            m = musicas[i]
            texto = (m.get("resumo") or m.get("significado") or m["trecho"])[:220]
            pool.append([q, i, m["titulo"], m["artista"], m["genero"], texto, ""])
    json.dump(rankings, open(RANKINGS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(CSV_JULG, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig e ";" abrem bem no Excel pt-BR
        w = csv.writer(f, delimiter=";")
        w.writerow(["consulta", "id", "titulo", "artista", "genero", "resumo", "relevante"])
        w.writerows(pool)
    print(f"{len(rankings)} consultas, {len(pool)} músicas para julgar -> {CSV_JULG}")
    print('Preencha a coluna "relevante" com 1 (a letra trata do que a consulta pede) ou 0.')


def calcular():
    rankings = json.load(open(RANKINGS, encoding="utf-8"))
    rel, vazias = {}, 0
    with open(CSV_JULG, encoding="utf-8-sig", newline="") as f:
        for linha in csv.DictReader(f, delimiter=";"):
            v = linha["relevante"].strip().lower()
            if v == "":
                vazias += 1
            rel.setdefault(linha["consulta"], set())
            if v in ("1", "s", "sim"):
                rel[linha["consulta"]].add(int(linha["id"]))
    if vazias:
        print(f"ATENÇÃO: {vazias} linhas sem julgamento (contadas como 0).")
    usadas = [q for q in rankings if rel.get(q)]
    soma = {m: [0.0, 0.0] for m, _ in METODOS}
    linhas = []
    for q in usadas:
        cel = []
        for m, _ in METODOS:
            lista = rankings[q][m]
            p = sum(i in rel[q] for i in lista) / K
            rr = next((1 / (k + 1) for k, i in enumerate(lista) if i in rel[q]), 0.0)
            soma[m][0] += p
            soma[m][1] += rr
            cel.append(f"{p:.2f}")
        linhas.append(f"| {q} | {len(rel[q])} | " + " | ".join(cel) + " |")
    n = len(usadas)
    if n == 0:
        sys.exit("Nenhuma consulta com música relevante: preencha a coluna 'relevante'.")
    md = [f"# Resultados da avaliação ({n} consultas com ao menos 1 música relevante; {len(rankings) - n} sem relevantes foram excluídas)\n",
          f"Pool: top-{K} de cada método, julgado manualmente. Músicas fora do pool contam como não relevantes.\n",
          f"| Método | P@{K} | MRR@{K} |", "|---|---|---|"]
    for m, nome in METODOS:
        md.append(f"| {nome} | {soma[m][0] / n:.3f} | {soma[m][1] / n:.3f} |")
    md += ["", f"## Por consulta (P@{K})", "", "| Consulta | Relevantes no pool | BM25 | Embeddings | Híbrido |", "|---|---|---|---|---|"] + linhas
    open(SAIDA, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[:8]))
    print(f"\nTabela completa em {SAIDA}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("gerar", "calcular"):
        sys.exit(__doc__)
    {"gerar": gerar, "calcular": calcular}[sys.argv[1]]()

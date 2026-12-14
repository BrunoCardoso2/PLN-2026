"""
Enriquecimento offline do corpus com um LLM local (Ollama ou LM Studio).

Para cada música gera, com saída estruturada (JSON Schema):
idioma, sentimento, temas e um resumo curto do significado.
Roda uma única vez; o resultado vira um JSON estático usado pelo site.

Uso:
  python enriquecer_llm.py --modelo qwen2.5:7b-instruct
  python enriquecer_llm.py --url http://localhost:1234/v1 --modelo <nome no LM Studio>

Retoma de onde parou (grava um .jsonl a cada música).
"""
import argparse
import json
import os
import time

import requests

TEMAS = [
    "amor", "saudade", "fim de relacionamento", "festa e diversão",
    "fé e espiritualidade", "superação", "vida na periferia",
    "sedução e sexo", "crítica social e política", "amizade",
    "nostalgia", "dinheiro e ostentação", "outro",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "idioma": {"type": "string", "enum": ["pt", "en", "misto"]},
        "sentimento": {"type": "string", "enum": ["positivo", "negativo", "neutro", "misto"]},
        "temas": {"type": "array", "items": {"type": "string", "enum": TEMAS},
                  "minItems": 1, "maxItems": 3},
        "resumo": {"type": "string"},
    },
    "required": ["idioma", "sentimento", "temas", "resumo"],
}

SYSTEM = (
    "Você analisa letras de música (em português ou inglês). "
    "Responda somente com JSON no formato pedido. "
    "Em 'temas', escolha apenas temas claramente presentes na letra, sem repetir; "
    "se nenhum se aplicar bem, use 'outro'. "
    "'sentimento' é o tom emocional predominante da letra. "
    "O resumo deve ter uma frase em português sobre o significado da letra. "
    "Baseie-se apenas no texto fornecido."
)


def montar_prompt(m, max_letra=1500, max_sig=600):
    partes = [f"Título: {m['titulo']}", f"Artista: {m['artista']}",
              f"Letra:\n{m['letra'][:max_letra]}"]
    if m.get("significados"):
        partes.append("Interpretação do site:\n" + " ".join(m["significados"])[:max_sig])
    return "\n\n".join(partes)


def chamar(url, modelo, prompt, temperatura, seed):
    corpo = {
        "model": modelo,
        "temperature": temperatura,
        "seed": seed,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "analise_musica", "schema": SCHEMA}},
    }
    r = requests.post(f"{url}/chat/completions", json=corpo, timeout=300)
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default="dataset_musicas_preprocessado.json")
    ap.add_argument("--saida", default="enriquecimento_llm")
    ap.add_argument("--url", default="http://localhost:11434/v1")  # Ollama
    ap.add_argument("--modelo", default="qwen2.5:7b")
    ap.add_argument("--temperatura", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limite", type=int, default=None, help="testar com N músicas")
    a = ap.parse_args()

    dados = json.load(open(a.entrada, encoding="utf-8"))[: a.limite]
    jsonl = a.saida + ".jsonl"
    feitos = set()
    if os.path.exists(jsonl):
        feitos = {json.loads(l)["url_letra"] for l in open(jsonl, encoding="utf-8")}

    with open(jsonl, "a", encoding="utf-8") as f:
        for i, m in enumerate(dados, 1):
            chave = m["metadados"]["url_letra"]
            if chave in feitos:
                continue
            try:
                res = chamar(a.url, a.modelo, montar_prompt(m), a.temperatura, a.seed)
            except Exception as e:  # registra a falha e segue
                print(f"[{i}/{len(dados)}] ERRO {m['titulo']}: {e}")
                continue
            res["temas"] = list(dict.fromkeys(res["temas"]))  # remove repetidos
            res["url_letra"] = chave
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(dados)}] {m['titulo']} -> {res['temas']} / {res['sentimento']}")
            time.sleep(0.05)

    # consolida + registra modelo e configuração (exigido pelo enunciado)
    linhas = [json.loads(l) for l in open(jsonl, encoding="utf-8")]
    json.dump({"modelo": a.modelo, "acesso": "local", "url": a.url,
               "temperatura": a.temperatura, "seed": a.seed,
               "itens": {l["url_letra"]: l for l in linhas}},
              open(a.saida + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(linhas)} músicas salvas em {a.saida}.json")


if __name__ == "__main__":
    main()

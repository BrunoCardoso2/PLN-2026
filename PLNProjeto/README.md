# Recomendador de músicas pelo significado da letra

Trabalho de Processamento de Linguagem Natural — Ciência da Computação, FURB, 2026/2.
**Etapa Final (Unidade 4) — Mostra Virtual de PLN, Modalidade B (aplicação web).**
Autor: Bruno Cardoso

- **Página (GitHub Pages):** https://brunocardoso2.github.io/PLN-2026/PLNProjeto/docs/

## 1. Visão geral

Chatbot que recomenda músicas de um corpus de 467 letras do letras.mus.br a partir de uma descrição livre do que o usuário quer ouvir ("saudade de um amor que acabou", "algo animado para treinar") e que mantém o contexto da conversa: refinar o pedido ("menos vulgar"), pedir mais opções, achar músicas parecidas com uma sugerida ("parecida com a segunda") e perguntar por que uma música foi sugerida.

A página tem uma única tela (o chat), com instruções de uso. Esta documentação detalha dados, métodos, avaliação e limitações.

## 2. Problema e objetivos

Letras de música são textos curtos, de vocabulário afetivo e figurado. O objetivo do projeto (proposta da Unidade 1) é **recomendar músicas pelo significado da letra**, e não por metadados como artista ou gênero. Ao longo do semestre: coleta e pré-processamento (Unidade 1), representações e tarefas (BoW, TF-IDF, Word2Vec, BERT; Unidades 2 e 3) e, nesta etapa, uma aplicação que integra recuperação semântica e LLMs.

## 3. Dados

- **Fonte:** letras.mus.br (rankings "mais acessadas" por gênero), via scraping com `requests` e BeautifulSoup. Cada música traz letra, metadados e, quando existe, o texto de significado do site.
- **Corpus:** 467 músicas, 10 gêneros (Sertanejo, Pop, Rock, MPB, Funk, Rap, Pagode, Forró, Gospel, Reggae; 46–47 por gênero), 279 artistas, letras em português, inglês e mistas.
- **Pré-processamento (Unidade 1):** minúsculas, remoção de pontuação e números, tokenização (NLTK), stopwords PT+EN+coloquiais, stemming (RSLP) e lematização (spaCy `pt_core_news_sm`). Resultado em `dataset_musicas_preprocessado.json`. Os notebooks de coleta e pré-processamento (`obtenção_de_dados_PLN.ipynb`, `preprocessamento.ipynb`) pertencem à Unidade 1 e não estão neste repositório.
- **Enriquecimento com LLM (esta etapa):** `enriquecer_llm.py` gera, para cada música, idioma, sentimento, 1 a 3 temas (lista fixa) e um resumo de uma frase, com saída estruturada (JSON Schema). Resultado em `enriquecimento_llm.json`.

## 4. Metodologia

```
letra + significado ──► build_index.py ──► docs/data/musicas.json
                         (embeddings E5, lemas, campos do LLM)

mensagem ──► [LLM: intenção, consulta reescrita, restrição, filtros]   (ou regras, sem LLM)
         ──► busca híbrida: BM25 (lemas) + embeddings ──► fusão RRF
         ──► [LLM: escolhe até 3 entre as 10 melhores e redige a resposta]
         ──► cards com resumo, temas e justificativa
```

- **BM25** (k1 = 1,5; b = 0,75) sobre os lemas do corpus; a consulta é normalizada (minúsculas, stopwords, "s" final removido), sem lematização.
- **Embeddings:** `intfloat/multilingual-e5-small` (384 dimensões). Documentos: título + significado + letra (até 512 tokens), prefixo `passage:`, pré-calculados com `build_index.py`. Consulta: prefixo `query:`, codificada no navegador com transformers.js (`Xenova/multilingual-e5-small`, versão quantizada). Similaridade: cosseno (vetores normalizados).
- **Fusão:** Reciprocal Rank Fusion, `Σ 1/(60 + posição)`.
- **LLM (opcional no chat):** (1) interpreta a mensagem; (2) escolhe, entre as 10 candidatas da busca, até 3 e escreve a resposta; (3) explica uma sugestão a partir do resumo e do significado. Todas as chamadas usam saída estruturada. O modelo só vê as candidatas recuperadas (RAG) e é instruído a usar apenas esse texto.
- **Modos do chatbot:** Ollama local, API externa compatível com OpenAI (ex.: Gemini) ou busca sem LLM (interpretação por regras).

## 5. Técnicas avançadas de PLN (quadro do item 1 do enunciado)

| Tecnologia ou abordagem | Utilizada? | Aplicação ou justificativa |
|---|---|---|
| LLMs e modelos de linguagem | Sim | Embeddings multilíngues E5 para recuperação semântica; Qwen2.5 7B (local) ou LLM por API para interpretar, escolher e responder. |
| Prompt engineering e saídas estruturadas | Sim | Prompts com definição de intenções e JSON Schema para intenção, consulta reescrita, restrições, escolhas e metadados. |
| RAG e recuperação de informações | Sim | Busca híbrida (BM25 + embeddings + RRF); o LLM responde só com as candidatas recuperadas. |
| Agentes e integração com ferramentas | Não | O fluxo é fixo; o LLM não escolhe ferramentas. |
| Modelos locais ou quantizados | Sim | Qwen2.5 7B via Ollama (quantizado) e E5 quantizado no navegador. |
| Processamento multimodal | Não | Apenas texto. |
| Outras técnicas avançadas | Sim | Fusão de rankings (RRF) e reescrita de consulta com contexto de diálogo. |

## 6. Configuração dos LLMs e uso de IA generativa

- **Enriquecimento offline:** `qwen2.5:7b`, local via Ollama, temperatura 0, seed 42.
- **Chatbot, modo local:** `qwen2.5:7b` (constante `CFG` em `docs/app.js`), API nativa do Ollama (`/api/chat`), temperatura 0, `num_ctx` 4096, saída estruturada via `format`.
- **Chatbot, modo API externa:** endpoint compatível com OpenAI (`/chat/completions`), temperatura 0, `response_format` com JSON Schema (e o schema também no prompt). Padrão: Gemini (`https://generativelanguage.googleapis.com/v1beta/openai`, modelo `gemini-3.6-flash`; valores em `CFG`, em `docs/app.js`).
- **Uso de IA generativa:** o Claude (Anthropic) foi usado na criação do projeto.

## 7. Como executar

```
pip install sentence-transformers requests numpy
ollama pull qwen2.5:7b
python enriquecer_llm.py --modelo qwen2.5:7b   # opcional: o resultado já está em enriquecimento_llm.json
python build_index.py                           # gera docs/data/musicas.json
cd docs && python -m http.server                # abrir http://localhost:8000
```

- **Ollama local:** deixe o Ollama aberto. Se a página não estiver em `localhost`, defina `OLLAMA_ORIGINS` com o endereço da página e reinicie o Ollama.
- **API externa:** escolha o modo "API (Gemini)" e cole sua chave (para outro provedor compatível com OpenAI, altere `CFG.api` em `docs/app.js`). A chave fica só na memória da página (não é gravada nem vai para o repositório). Há custos e limites do provedor. A chamada parte do navegador, e o provedor precisa permitir CORS.
- **Sem LLM:** nenhuma configuração; vale para visitantes do link público.
- A primeira mensagem baixa o modelo de embeddings (internet necessária).

## 8. Avaliação

**Procedimento.** `avaliar.py` compara BM25, embeddings e híbrido em 18 consultas (`avaliacao/consultas.txt`):
1. `python avaliar.py gerar` junta o top-5 de cada método (em ordem embaralhada, sem indicar o método) em `avaliacao/julgamento.csv`.
2. Julgar a coluna `relevante` (1 = a letra trata do tema, sentimento ou situação pedidos; 0 = não; em dúvida, 0). **O julgamento foi feito por um LLM (Claude, Anthropic)**, com base em título, significado do site, resumo e trecho de 400 caracteres de cada música (não a letra inteira), e não por pessoa. Os 25 casos menos claros estão listados em `avaliacao/conferir.md` para conferência do autor.
3. `python avaliar.py calcular` gera `avaliacao/resultados.md` com P@5 e MRR@5. Músicas fora do pool contam como não relevantes; consultas sem nenhuma relevante são excluídas.

Observação: o script usa o E5 sem quantização, e o site usa a versão quantizada, que pode divergir levemente.

**Resultados** (17 consultas com ao menos 1 música relevante; "amizade e lealdade" tem só 1 relevante e "liberdade e viver sem se preocupar com nada" não tem nenhuma, então foi excluída; 183 músicas julgadas, 66 relevantes):

| Método | P@5 | MRR@5 |
|---|---|---|
| BM25 | 0,353 | 0,504 |
| Embeddings | 0,435 | 0,716 |
| Híbrido (RRF) | 0,435 | 0,685 |

Como o julgamento tem casos duvidosos, refiz as métricas trocando todos eles para relevante, para não relevante e invertendo-os (P@5 / MRR@5):

| Cenário | Consultas | BM25 P@5 / MRR | Embeddings P@5 / MRR | Híbrido P@5 / MRR |
|---|---|---|---|---|
| principal | 17 | 0.353 / 0.504 | 0.435 / 0.716 | 0.435 / 0.685 |
| dúvidas todas relevantes | 18 | 0.389 / 0.615 | 0.511 / 0.750 | 0.467 / 0.731 |
| dúvidas todas não relevantes | 17 | 0.294 / 0.443 | 0.365 / 0.652 | 0.376 / 0.680 |
| dúvidas invertidas | 18 | 0.333 / 0.557 | 0.444 / 0.704 | 0.411 / 0.726 |

Leituras que os números sustentam: o BM25 fica atrás em todos os cenários; embeddings e híbrido empatam em P@5 no cenário principal, e a ordem entre eles muda conforme os casos duvidosos (embeddings à frente em 3 dos 4 cenários em P@5). Com 17 consultas não há evidência de que a fusão melhore os embeddings. Por consulta, o BM25 vai melhor quando a consulta usa palavras que aparecem nas letras ("esperança de dias melhores": 1,00 contra 0,20 dos embeddings) e os embeddings vão melhor quando a consulta descreve a ideia com outras palavras ("vida na periferia e luta por respeito": 0,60 contra 0,20). Tabela por consulta em `avaliacao/resultados.md`.

**Ressalvas do método:** julgamento por LLM sobre texto parcial; pool formado só pelo top-5 dos três métodos (músicas relevantes fora dele não contam, o que tende a favorecer métodos parecidos entre si); poucas consultas, sem teste de significância; a lista de consultas foi escrita pelo próprio autor.

**Qualidade do enriquecimento com LLM.** Não houve auditoria sistemática. No exemplo da próxima seção, os temas do cartão 2 (fim de relacionamento, saudade, vida na periferia) contradizem o próprio resumo ("momentos simples e despreocupados"), e o tema "crítica social e política" do cartão 1 não aparece no resumo dele. Por isso temas, sentimento e resumo são apenas exibidos e não entram no ranking.

**Qualidade do chatbot.** Exemplo de conversa (modo Ollama local, `qwen2.5:7b`):

![Exemplo de conversa com o chatbot](avaliacao/exemplo_chat.png)

O pedido "recomende músicas felizes" foi interpretado como "músicas felizes"; o chat respondeu com uma frase de apresentação e cartões com gênero, idioma, sentimento, temas, resumo e justificativa. A justificativa do cartão 1 repete o resumo. Não foi feita avaliação quantitativa do chatbot, nem da conversa com contexto (refinar, "mais", "parecida com…").

### Avaliação crítica (perguntas do enunciado)

1. **Objetivos alcançados:** parcialmente. O objetivo era recomendar músicas pelo significado da letra, por descrição livre e por conversa. Foi construído um chatbot com três modos (seção 4) que recupera músicas por significado (P@5 de 0,435 nos embeddings, isto é, em média pouco mais de 2 das 5 primeiras são relevantes pelo julgamento adotado) e as apresenta com justificativa. A qualidade da recuperação é irregular: uma das 18 consultas ficou sem nenhuma música relevante no pool. A conversa com contexto foi implementada, mas não avaliada quantitativamente.
2. **Técnicas mais adequadas:** os embeddings multilíngues tiveram os melhores resultados (P@5 0,435; MRR@5 0,716), à frente do BM25 (0,353; 0,504) em todos os cenários de sensibilidade. A fusão híbrida empatou com os embeddings em P@5 e ficou um pouco atrás no MRR no cenário principal; com 17 consultas não há evidência de que melhore os embeddings. O BM25 vai melhor quando a consulta usa palavras que aparecem nas letras.
3. **Ganho com técnicas avançadas e LLMs:** (a) os embeddings, um modelo de linguagem, tiveram ganho mensurável sobre o BM25, sobretudo quando a consulta descreve a ideia com outras palavras. (b) O LLM generativo foi projetado para entender pedidos em linguagem natural, reescrever a consulta sem negações e tratar restrições (ex.: "menos vulgar") e redigir justificativas, o que a busca sozinha não faz; esse ganho não foi medido (não se comparou o ranking com e sem reranking por LLM). (c) Os metadados gerados pelo LLM têm erros visíveis (seção 8), por isso só são exibidos.
4. **Limitações técnicas e metodológicas:** ver seção 9. Além delas, a avaliação depende de julgamento por LLM sobre texto parcial (seção 8), e os temas gerados pelo LLM apresentaram inconsistências.
5. **Como a qualidade foi verificada:** seção 8 (métricas, auditoria e diálogos de teste)
6. **Aprimoramentos futuros:** auditar manualmente os metadados do LLM e testar um modelo maior; ampliar o corpus e o número de consultas, com julgamento humano de relevância; medir o ganho do reranking por LLM contra a ordem da busca; ajustar o peso entre BM25 e embeddings na fusão; incluir o resumo do LLM no texto do embedding; lematizar a consulta no BM25.

## 9. Limitações, restrições e dependências

- Corpus pequeno (467 músicas) e restrito às mais acessadas; letras em português e inglês misturadas.
- Embeddings truncam letras acima de 512 tokens; a busca não entende negações ("menos vulgar") sem o LLM reescrevendo o pedido.
- Idioma, sentimento, temas e resumo vêm de um LLM de 7B e podem conter erros; eles aparecem na tela, mas não entram no ranking.
- O chatbot com LLM pode errar a intenção, a reescrita da consulta ou as justificativas (a interpretação é exibida em "Interpretei como").
- Dependências externas: internet (modelo de embeddings, via CDN e Hugging Face); Ollama local ou chave de API própria para os modos com LLM. Sem chaves no código.
- As letras são conteúdo protegido por direitos autorais; a página exibe apenas trechos curtos e resumos, para fins acadêmicos.

## 10. Estrutura do repositório

| Arquivo | Função |
|---|---|
| `dataset_musicas_preprocessado.json` | Corpus pré-processado (Unidades 1 a 3) |
| `enriquecer_llm.py` | Enriquecimento offline com LLM local |
| `enriquecimento_llm.json` | Saída do enriquecimento (entrada do `build_index.py`) |
| `build_index.py` | Gera o índice do site (`docs/data/musicas.json`) |
| `avaliar.py`, `avaliacao/` | Avaliação offline (consultas, julgamento e resultados) |
| `docs/index.html`, `style.css`, `app.js` | Página (chat) publicada no GitHub Pages |

## 11. Referências

letras.mus.br · intfloat/multilingual-e5-small (Wang et al., 2022) · transformers.js · Ollama · Qwen2.5 · Gemini API (compatibilidade OpenAI) · spaCy · NLTK · Reciprocal Rank Fusion (Cormack et al., 2009) · BM25 (Robertson e Zaragoza, 2009).

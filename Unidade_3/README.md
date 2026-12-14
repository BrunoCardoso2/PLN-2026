# PLN 2026/2 — Trabalho da Unidade 3

**Universidade Regional de Blumenau — Ciência da Computação — Processamento de Linguagem Natural**
**Equipe:** Bruno Cardoso · **Tema (Unidade 1):** recomendação de músicas com base no significado das letras

Avaliação de representações textuais (BoW, TF-IDF, Word2Vec, BERT) combinadas com clusterização, busca, classificação, sentimento, NER e relações, no corpus de letras de música do Trabalho 1.

## Estrutura da pasta

```text
Unidade_3/
├── README.md
├── PLN_Trabalho_Unidade_3_Notebook_Integrado.ipynb   # código completo, com as saídas
├── codigo/verificacao_idioma_clusters.py             # verificação complementar da Q2
├── imagens/                                          # figuras 1 a 9 deste README
└── resultados_trabalho_unidade3/                     # CSVs gerados pelo notebook + saída do script
```

**Como reproduzir:** coloque o `dataset_musicas_preprocessado.json` (Trabalho 1) ao lado do notebook <!-- PREENCHER: link para a pasta do Trabalho 1 --> e execute as células em ordem (instala `gensim transformers torch spacy seaborn pysentimiento` e baixa `pt_core_news_sm` e o BERT). Os CSVs são gravados em `resultados_trabalho_unidade3/`. A verificação da Q2: `python codigo/verificacao_idioma_clusters.py`, a partir de `Unidade_3/`.

## Dados, configuração e amostragens

- **Corpus:** 467 músicas, 10 gêneros (46–47 cada), do letras.mus.br. O gênero vem do ranking do site, não do conteúdo da letra ([`corpus_preparado.csv`](resultados_trabalho_unidade3/corpus_preparado.csv)).
- **Representações:** BoW e TF-IDF (uni+bigramas, 30.000 atributos, sem remover stopwords); Word2Vec treinado no corpus (skip-gram, 100 dim., média por letra); BERT `neuralmind/bert-base-portuguese-cased` sem ajuste fino (média dos tokens, máx. 256 tokens).
- **Amostragens (declaradas):** sentimento usou as 467 músicas (letras cortadas em 1.500 caracteres; 210 atingiram o limite). NER e relações usaram só as **200 primeiras** músicas; como o corpus está ordenado por gênero, cobrem apenas 5 gêneros.
- **Reprodutibilidade:** BoW, TF-IDF e BERT deram resultados idênticos em duas execuções. O Word2Vec (`workers=4`) variou (ex.: acurácia 0,372 → 0,415; silhouette em k=5 0,334 → 0,136). Os números abaixo são da execução mais recente.

![Músicas por gênero](imagens/fig01_distribuicao_generos.png)

## 1) Atividades realizadas

| Tarefa                             | BoW | TF-IDF | Word2Vec | BERT |
| ---------------------------------- | :-: | :----: | :------: | :--: |
| Clusterização + PCA e visualização |  ✔  |   ✔    |    ✔     |  ✔   |
| Busca e recomendação               |  ✔  |   ✔    |    ✔     |  ✔   |
| Classificação                      |  ✔  |   ✔    |    ✔     |  ✔   |

| Tarefa                               | Situação                                |
| ------------------------------------ | --------------------------------------- |
| Análise de sentimento                | (x) Foi realizada ( ) Não foi realizada |
| Reconhecimento de Entidades Nomeadas | (x) Foi realizado ( ) Não foi realizado |
| Extração de Relações                 | (x) Foi realizada ( ) Não foi realizada |

A projeção 2D usou **TruncatedSVD** (variante do PCA para matrizes esparsas, sem centralização), não o `PCA` do scikit-learn. <!-- REVISAR: se o enunciado exigir PCA, trocar ou manter esta explicação -->

## 2) Clusterização

K-Means (`n_init=10`, `random_state=42`) com k = 2, 3, 4, 5, 8 e 10. O melhor silhouette foi **k=2 nas quatro representações** (figuras abaixo). Tabelas completas: [`metricas_clusterizacao.csv`](resultados_trabalho_unidade3/metricas_clusterizacao.csv).

<table>
  <tr>
    <td align="center"><img src="imagens/fig02_clusters_bow_k2.png" width="380"><br><sub>Fig. 2 — BoW, k=2</sub></td>
    <td align="center"><img src="imagens/fig03_clusters_tfidf_k2.png" width="380"><br><sub>Fig. 3 — TF-IDF, k=2</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="imagens/fig04_clusters_word2vec_k2.png" width="380"><br><sub>Fig. 4 — Word2Vec, k=2</sub></td>
    <td align="center"><img src="imagens/fig05_clusters_bert_k2.png" width="380"><br><sub>Fig. 5 — BERT, k=2</sub></td>
  </tr>
</table>

| Representação | Silhouette k=2 | Davies-Bouldin k=2 | Calinski-Harabasz k=2 | Silhouette k=3 / 4 / 5 / 8 / 10 |
|---|---:|---:|---:|---|
| BoW | 0,18 | 2,07 | 69 | -0,03 / -0,10 / -0,09 / -0,12 / -0,19 |
| TF-IDF | 0,05 | 2,96 | 44 | 0,03 / 0,01 / 0,03 / 0,00 / 0,00 |
| Word2Vec | 0,81 | 0,59 | 932 | 0,50 / 0,37 / 0,14 / 0,12 / 0,16 |
| BERT | 0,69 | 0,79 | 519 | 0,45 / 0,39 / 0,23 / 0,15 / 0,12 |

**Métricas.** O silhouette combina coesão intracluster e separação intercluster (maior é melhor). O Davies-Bouldin é a razão entre dispersão interna e distância entre centróides (menor é melhor). O Calinski-Harabasz é a razão entre dispersão inter e intracluster (maior é melhor). Word2Vec e BERT têm valores muito melhores que BoW e TF-IDF. No BoW, o silhouette é negativo a partir de k=3 (clusters sobrepostos), e no TF-IDF fica perto de zero. Em geral, as métricas pioram com k maior. Davies-Bouldin e Calinski-Harabasz não são comparáveis entre representações: BoW e TF-IDF foram avaliados após redução a 100 componentes por SVD, Word2Vec em 100 dimensões e BERT em 768. No Word2Vec, só o resultado de k=2 é estável entre execuções.

**Leitura qualitativa: a divisão em k=2 é por idioma.** Os termos mais frequentes dos clusters de BoW e TF-IDF são “you, the, and, me…” de um lado e “que, eu, de, nao, voce…” do outro. Essas partições foram reproduzidas (tamanhos 141/326 e 318/149, iguais aos do notebook) e cruzadas com o idioma estimado por uma heurística simples de palavras funcionais, **sem rótulo verificado manualmente** ([script](codigo/verificacao_idioma_clusters.py), [saída](resultados_trabalho_unidade3/verificacao_idioma_clusters.txt)):

| Representação | Cluster | Músicas | Em inglês | Em português |
|---|---:|---:|---:|---:|
| BoW | 0 | 141 | 141 | 0 |
| BoW | 1 | 326 | 14 | 312 |
| TF-IDF | 0 | 318 | 6 | 312 |
| TF-IDF | 1 | 149 | 149 | 0 |

Pela heurística, o corpus tem 312 letras em português e 155 em inglês (Pop e Rock quase todos em inglês; Rap e Reggae, 32 de 47 cada). <!-- REVISAR: conferir por amostragem manual, principalmente Rap e Reggae --> Para Word2Vec e BERT, os clusters (316/151) e seus primeiros exemplos coincidem com o padrão do BoW, mas **essa verificação não foi feita**. <!-- ATUALIZAR: cruzar labels_cluster["Word2Vec"] e labels_cluster["BERT"] com o idioma no notebook e reescrever este parágrafo --> Com k=10, a pureza por gênero foi 0,27 no BoW e no TF-IDF (não calculada para Word2Vec/BERT; ARI/NMI também não).

**Conclusão.** Pelas métricas, Word2Vec e depois BERT geraram os clusters mais coesos, com k=2. Mas, nos casos verificados, esses clusters separam o idioma, e não tema ou gênero, e nenhum k recuperou os 10 gêneros. Logo, k=2 é o melhor numericamente, mas não expressa as características originais dos dados. Hipótese não testada para os valores altos do Word2Vec: ele foi treinado em 467 letras de dois idiomas com vocabulários quase disjuntos. Para agrupar por tema seria preciso tratar o idioma (por exemplo, usar só as letras em português).

## 3) Busca e recomendação

Similaridade de cosseno entre a consulta (vetorizada com a mesma representação) e as 467 letras. Abaixo, o top-5 de cada consulta (os 3 primeiros formam o top-3), com o gênero entre parênteses. Similaridades e trechos completos estão na seção 6 do [notebook](PLN_Trabalho_Unidade_3_Notebook_Integrado.ipynb).

**Consulta 1: “saudade de um amor que acabou”**

| # | BoW | TF-IDF | Word2Vec | BERT |
|---|---|---|---|---|
| 1 | Flor E O Beija-Flor (Sertanejo) | Seja Para Mim (Reggae) | Flor E O Beija-Flor (Sertanejo) | Tu Mandas No Meu Coração (Pagode) |
| 2 | COMO É QUE FALA DE AMOR? (Sertanejo) | Flor E O Beija-Flor (Sertanejo) | COMO É QUE FALA DE AMOR? (Sertanejo) | La Mour (Agamenon) (Forró) |
| 3 | Seja Para Mim (Reggae) | La Mour (Agamenon) (Forró) | Que Se Chama Amor (Pagode) | Girassol (Rap) |
| 4 | La Mour (Agamenon) (Forró) | Defeito Meu (Pagode) | Defeito Meu (Pagode) | Displicente (Forró) |
| 5 | É Tarde Demais (Pagode) | É Tarde Demais (Pagode) | É Tarde Demais (Pagode) | Fim de Noite (Pagode) |

**Consulta 2: “dançar na festa com os amigos”**

| # | BoW | TF-IDF | Word2Vec | BERT |
|---|---|---|---|---|
| 1 | Ainda Bem (MPB) | Voando Pro Pará (Forró) | Voando Pro Pará (Forró) | Era Uma Vez (Poesia Acústica #6) (Rap) |
| 2 | Gnarly (Pop) | LET’S GO 4 (Funk) | Te Esperando (Sertanejo) | Laço na Fivela (Funk) |
| 3 | Os Guerreiros Se Preparam - 212 (Gospel) | Não Sei Dançar (MPB) | Laço na Fivela (Funk) | Set Boca de 09 / Mostra Esses Peito… (Funk) |
| 4 | LET’S GO 4 (Funk) | Vida Loka, Pt. 1 (Rap) | Os Guerreiros Se Preparam - 212 (Gospel) | Cuida do Pet (Funk) |
| 5 | Ta Pedindo Toma (Funk) | Laço na Fivela (Funk) | Vida Loka, Pt. 1 (Rap) | GRWM (Funk) |

**Consulta 3: “fé em Deus e esperança”**

| # | BoW | TF-IDF | Word2Vec | BERT |
|---|---|---|---|---|
| 1 | A Alma Abatida - 193 (Gospel) | A Alma Abatida - 193 (Gospel) | A Alma Abatida - 193 (Gospel) | Toda Bíblia É Comunicação (Gospel) |
| 2 | Toda Bíblia É Comunicação (Gospel) | Selado Na Luz (Reggae) | Toda Bíblia É Comunicação (Gospel) | Ó Desce Fogo Santo - 5 (Gospel) |
| 3 | Clareou (Pagode) | Toda Bíblia É Comunicação (Gospel) | Selado Na Luz (Reggae) | Porque Ele Vive - 545 (Gospel) |
| 4 | Bondade de Deus (Gospel) | Clareou (Pagode) | Conversão - 15 (Gospel) | Campeões da luz - 305 (Gospel) |
| 5 | Ó Desce Fogo Santo - 5 (Gospel) | Vida Loka, Pt. 1 (Rap) | Agindo Diferente (Gospel) | Firme nas Promessas - 107 (Gospel) |

**Análise crítica**

- **Consulta 3 (vocabulário religioso) foi a melhor:** pelo rótulo de gênero, BERT 5/5 Gospel, BoW e Word2Vec 4/5, TF-IDF 2/5. O rótulo vem do ranking do site e não mede relevância: “Selado Na Luz” está como Reggae, mas o trecho é religioso.
- **Consulta 1:** BoW e TF-IDF compartilham 4 dos 5 resultados; o BERT coincide com os demais em só um título (La Mour). Os trechos de “Girassol” e “Displicente” (BERT) citam “saudade” literalmente. <!-- REVISAR: ler as letras e anotar relevante / parcial / irrelevante para cada top-3 e top-5 -->
- **Consulta 2 (abstrata) foi heterogênea:** o 1º do BoW é “Ainda Bem” (MPB) e o 3º é um hino Gospel, sem relação aparente com festa (hipótese: as palavras comuns da consulta pesam). TF-IDF e Word2Vec acertam “Voando Pro Pará” em 1º; o BERT traz 4 Funk, mas o 1º tem um trecho sem sinal de festa.
- **Limites da avaliação:** só 3 consultas, sem gabarito (precisão@k e nDCG não calculados), e o top-5 do Word2Vec muda entre execuções.

**Utilizável em contexto real?** Só parcialmente: como protótipo funciona para consultas com vocabulário temático explícito, melhor com BERT, e é instável para consultas abstratas. Faltam corpus maior, tratamento de idioma, estrofes em vez de letras inteiras (o BERT trunca em 256 tokens) e limpeza de stopwords na consulta. **Melhorias propostas (não executadas):** combinar os rankings lexical e semântico (rank fusion), usar embeddings multilíngues de sentenças, filtrar por idioma/gênero e medir precisão@k com consultas anotadas.

## 4) Classificação

Foi possível treinar um classificador de **gênero** (10 classes) para cada representação: Regressão Logística (`class_weight="balanced"`, `max_iter=1500`), divisão estratificada 80/20 (373 treino / 94 teste), igual para as quatro. O acaso daria ~10%. Detalhes: [`metricas_classificacao.csv`](resultados_trabalho_unidade3/metricas_classificacao.csv).

| Representação | Acurácia | Precisão macro | Revocação macro | F1 macro |
|---|---:|---:|---:|---:|
| BERT | 0,479 | 0,470 | 0,481 | 0,468 |
| BoW | 0,457 | 0,497 | 0,458 | 0,441 |
| Word2Vec | 0,415 | 0,353 | 0,421 | 0,375 |
| TF-IDF | 0,362 | 0,423 | 0,370 | 0,337 |

<table>
  <tr>
    <td align="center"><img src="imagens/fig06_confusao_bow.png" width="300"><br><sub>Fig. 6 — BoW</sub></td>
    <td align="center"><img src="imagens/fig07_confusao_tfidf.png" width="300"><br><sub>Fig. 7 — TF-IDF</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="imagens/fig08_confusao_word2vec.png" width="300"><br><sub>Fig. 8 — Word2Vec</sub></td>
    <td align="center"><img src="imagens/fig09_confusao_bert.png" width="300"><br><sub>Fig. 9 — BERT</sub></td>
  </tr>
</table>

- **Qual representação favorece mais:** o BERT teve a maior acurácia e F1, seguido do BoW; a diferença entre os dois é de cerca de 2 músicas em 94, então não dá para afirmar superioridade. Word2Vec e TF-IDF ficaram abaixo, e a diferença entre eles é do tamanho da variação do Word2Vec entre execuções.
- **Por gênero:** Gospel é o mais fácil em todas as representações (F1 de 0,82 a 0,95), por causa do vocabulário religioso. Funk vai bem (até 0,76 no BERT). Sertanejo, MPB e Reggae são os mais difíceis (F1 de 0,00 a 0,46).
- **Dados novos:** o BERT classificou três frases curtas escritas no notebook: a de fé/Deus foi para Rap, a de saudade para Forró e a de festa para Forró. A frase religiosa errou mesmo sendo Gospel a classe mais fácil, o que indica que o modelo generaliza mal para textos curtos (só 3 exemplos).
- **Modelos usados:** o BERT (modelo de linguagem pré-treinado) foi usado só como extrator de características, sem ajuste fino. O classificador é sempre linear (Regressão Logística); não foram testadas árvores nem ensembles.
- **Limitações:** divisão única sem validação cruzada, teste com 94 músicas, vetorizadores ajustados no corpus inteiro antes da divisão (vazamento leve), gênero vindo do ranking do site e letras em inglês processadas por um BERT em português.

## 5) Sentimento, entidades nomeadas e relações

As três técnicas são aplicáveis e rodaram, mas com qualidade limitada. Nenhuma saída foi auditada manualmente. <!-- REVISAR: auditar 20 a 30 linhas de cada tarefa e reportar a taxa de acerto -->

**Sentimento** (`pysentimiento`, português, sem ajuste ao domínio; 467 músicas): [`analise_sentimentos.csv`](resultados_trabalho_unidade3/analise_sentimentos.csv).

| NEG | NEU | POS |
|---:|---:|---:|
| 8 (1,7%) | 417 (89,3%) | 42 (9,0%) |

O resultado é dominado por “neutro”. Os positivos se concentram no Gospel (14 de 47), e os negativos aparecem só em Forró (3), Pagode (3) e Rap (2); Pop e Rock saíram quase todos neutros. “Evidências” saiu neutra (0,72) apesar de falar de amor e medo de se entregar. Cruzando com o idioma estimado (seção 2), 153 das 155 letras em inglês saíram neutras (2 positivas, 0 negativas), contra 264 neutras, 40 positivas e 8 negativas entre as 312 em português. Isso é compatível com um modelo para português que não responde a letras em inglês, mas não foi testado com um modelo para inglês. O cruzamento foi feito fora do notebook:

```python
sent = pd.read_csv("resultados_trabalho_unidade3/analise_sentimentos.csv")
corpus = pd.read_csv("resultados_trabalho_unidade3/corpus_preparado.csv")   # mesma ordem das 467 músicas
sent["idioma"] = corpus["letra"].fillna("").map(idioma)   # idioma(): codigo/verificacao_idioma_clusters.py
print(pd.crosstab(sent["idioma"], sent["sentimento"]))
```

**NER** (spaCy `pt_core_news_sm`; 200 músicas; [`entidades_nomeadas.csv`](resultados_trabalho_unidade3/entidades_nomeadas.csv)): 6.149 ocorrências (MISC 60%, PER 23%, LOC 11%, ORG 6%; refrões repetem ocorrências). A maioria dos itens mais frequentes são falsos positivos: interjeições, pronomes e palavras comuns, em português ou inglês.

| Categoria | Mais frequentes (ocorrências) |
|---|---|
| PER | Pra (37), Baby (29), Tô (25), Pai (23), Hootie (22) |
| LOC | Vou (26), go (18), uh (15), Quero (14), Lua (12) |
| ORG | Cause (24), Ah (15), ParaFAL (12), yeah (11), BYD (10) |
| MISC | yeah (70), Yeah (51), I (50), Me (40), We (33) |

Pode haver nomes reais (“Gabriela”, “BYD”), mas isso não foi verificado.

**Relações** (regras sujeito–verbo–objeto sobre a análise de dependência do spaCy, verso a verso, nas mesmas 200 músicas; [`relacoes_extraidas.csv`](resultados_trabalho_unidade3/relacoes_extraidas.csv)): 2.498 linhas de 192 músicas; 993 são duplicatas exatas (versos repetidos nos refrões), restando 1.505 distintas. Funcionam bem em letras em português com estrutura de frase; em inglês geram verbos inválidos.

| Sujeito | Relação | Objeto | Avaliação (por leitura) |
|---|---|---|---|
| eu | querer | te | Correta |
| você | cair | na minha cantada | Correta |
| que | ter | saudade | Erro (sujeito é pronome relativo) |
| so that | shitr | helps | Erro (inglês analisado como português) |

**Resumo:** sentimento quase todo neutro (89%) e sem sinal nas letras em inglês; mais de 6 mil entidades, em sua maioria ruído; 1.505 relações distintas, parte aproveitável em português. Para uso real seria preciso tratar o idioma, usar todo o corpus em NER/relações e validar manualmente.

## 6) Relação com o projeto da Unidade 1

O projeto propôs recomendar músicas pelo significado da letra (classificação por tema/sentimento, extração de informações, busca por descrição e chatbot).

| Tarefa da Unidade 1 | O que os resultados mostram |
|---|---|
| Busca por descrição | É o mais próximo de funcionar: com BERT, a consulta “fé em Deus e esperança” trouxe 5 de 5 Gospel; consultas abstratas são instáveis (seção 3). |
| Classificação por tema/sentimento | Só foi treinada por gênero (acurácia máxima 0,48), pois não há rótulos de tema. Gênero não é tema, então não atende ao objetivo sem rotular um subconjunto. |
| Extração de informações e sentimento | NER e relações têm muito ruído, e o sentimento deu “neutro” para 89% das letras. Ainda não ajudam. |
| Chatbot e “significado” | Não testados; o texto usado foi só a letra, e os significados citados na Unidade 1 não entraram. |

As dificuldades previstas (linguagem informal e irônica) se confirmaram, e surgiu o **idioma** como problema novo: o corpus mistura português e inglês, o que domina a clusterização e prejudica NER, relações e sentimento. **Conclusão:** as técnicas ajudam, principalmente BERT na busca, mas ainda não bastam. Próximos passos sugeridos (não executados): tratar o idioma, rotular um subconjunto por tema/sentimento, combinar busca lexical e semântica e avaliar com consultas anotadas. <!-- REVISAR: ajustar ao que o grupo pretende fazer -->

## Uso de IA generativa

Texto redigido com auxílio do Claude (Anthropic), modelo Claude Sonnet 5.5:

1. Use como base os notebooks das aulas para reunir em um único codigo com as funcionalidades necessarias
2. Gere um resumo dos resultados
3. Com base no rascunho e resultados, gere um readme respondendo as perguntas

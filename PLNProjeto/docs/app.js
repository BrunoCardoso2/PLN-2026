import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.3.3";

const $ = (s) => document.querySelector(s);
const esc = (s) =>
  String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ===== Dados e recuperação: BM25 + embeddings + fusão RRF =====
let M = [],
  E,
  D = 0,
  N = 0,
  avgdl = 0,
  extractor = null;
const idf = new Map();
const STOP = new Set(
  "de a o que e do da em um uma para com não os as se na no por mais the and to of in is it you i me my ao como mas ser sua seu meu minha quando sobre música letra fala".split(
    " ",
  ),
);
const norm = (t) => (t.length > 3 && t.endsWith("s") ? t.slice(0, -1) : t);
const tok = (s) =>
  s
    .toLowerCase()
    .replace(/[^a-zà-ÿ\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length > 1 && !STOP.has(w))
    .map(norm);

async function carregar() {
  const j = await (await fetch("data/musicas.json")).json();
  M = j.musicas;
  N = M.length;
  D = M[0].emb.length;
  E = new Float32Array(N * D);
  let total = 0;
  M.forEach((m, i) => {
    E.set(m.emb, i * D);
    m.tf = new Map();
    m.tokens.map(norm).forEach((t) => m.tf.set(t, (m.tf.get(t) || 0) + 1));
    m.len = m.tokens.length;
    total += m.len;
    m.tf.forEach((_, t) => idf.set(t, (idf.get(t) || 0) + 1));
  });
  avgdl = total / N;
  idf.forEach((df, t) => idf.set(t, Math.log(1 + (N - df + 0.5) / (df + 0.5))));
}

const order = (s) => [...s.keys()].sort((a, b) => s[b] - s[a]);
function bm25(q) {
  const s = new Float32Array(N);
  const qt = tok(q);
  M.forEach((m, i) => {
    for (const t of qt) {
      const f = m.tf.get(t);
      if (f) s[i] += (idf.get(t) * f * 2.5) / (f + 1.5 * (0.25 + (0.75 * m.len) / avgdl));
    }
  });
  return order(s).filter((i) => s[i] > 0);
}
function embRank(qv) {
  const s = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let d = 0;
    for (let k = 0; k < D; k++) d += E[i * D + k] * qv[k];
    s[i] = d;
  }
  return order(s);
}
function rrf(...listas) {
  const r = new Map();
  listas.forEach((l) => l.forEach((id, k) => r.set(id, (r.get(id) || 0) + 1 / (60 + k + 1))));
  return [...r.keys()].sort((a, b) => r.get(b) - r.get(a));
}
async function embQuery(q) {
  if (!extractor) extractor = await pipeline("feature-extraction", "Xenova/multilingual-e5-small");
  return (await extractor("query: " + q, { pooling: "mean", normalize: true })).data;
}
// Busca híbrida; se os embeddings não carregarem, usa só BM25
async function buscar(q) {
  const b = bm25(q);
  try {
    return rrf(b, embRank(await embQuery(q)));
  } catch {
    return b;
  }
}

// ===== Chatbot com contexto =====
const OLLAMA = "http://localhost:11434/api/chat";
const AJUDA =
  "Posso recomendar músicas do corpus. Descreva o que quer ouvir (sentimento, tema, situação) e depois refine, peça “mais”, “parecida com a segunda” ou “por que a primeira?”.";
const novoEstado = () => ({
  q: "",
  rot: "",
  rest: "",
  g: null,
  i: null,
  lista: [],
  vistos: new Set(),
  mostrados: [],
  hist: [],
});
let S = novoEstado();
const add = (cls, html) => {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.innerHTML = html;
  $("#msgs").append(d);
  $("#msgs").scrollTop = $("#msgs").scrollHeight;
  return d;
};
const boas = () => add("b", esc(AJUDA));
boas();

// --- Modos: Ollama local, API externa (compatível com OpenAI) ou busca sem LLM
// Modelos e endereço da API ficam aqui no código; a tela só pede o que o modo exige.
const CFG = {
  ollama: { modelo: "qwen2.5:7b" },
  api: { url: "https://generativelanguage.googleapis.com/v1beta/openai", modelo: "gemini-3.6-flash" },
};
const NOTAS = {
  ollama: "Usa o Ollama deste computador.",
  api: "Cole sua chave de API (Gemini). Ela fica só na memória desta página.",
  semllm: "Interpretação por regras simples, sem LLM.",
};
let modoAtual = "semllm";
const modo = () => modoAtual;
function definirModo(m) {
  modoAtual = m;
  document.querySelectorAll(".modo").forEach((b) => {
    b.classList.toggle("on", b.dataset.modo === m);
    b.setAttribute("aria-checked", String(b.dataset.modo === m));
  });
  $("#c-api").hidden = m !== "api";
  $("#modo-nota").textContent = NOTAS[m];
}
document.querySelectorAll(".modo").forEach((b) => (b.onclick = () => definirModo(b.dataset.modo)));
definirModo(["localhost", "127.0.0.1"].includes(location.hostname) ? "ollama" : "semllm");

// Chamada ao LLM com saída estruturada (JSON Schema), conforme o modo
async function llmJson(sys, user, schema, hist = []) {
  const msgs = [{ role: "system", content: sys }, ...hist, { role: "user", content: user }];
  return modo() === "ollama" ? chamarOllama(msgs, schema) : chamarApi(msgs, schema);
}
async function chamarOllama(msgs, schema) {
  const corpo = {
    model: CFG.ollama.modelo,
    stream: false,
    think: false,
    format: schema,
    options: { temperature: 0, num_ctx: 4096 },
    messages: msgs,
  };
  let r = await fetch(OLLAMA, { method: "POST", body: JSON.stringify(corpo) });
  if (r.status === 400) {
    delete corpo.think; // modelo sem suporte a "think"
    r = await fetch(OLLAMA, { method: "POST", body: JSON.stringify(corpo) });
  }
  if (!r.ok) throw new Error("Ollama " + r.status);
  return JSON.parse((await r.json()).message.content);
}
async function chamarApi(msgs, schema) {
  const base = CFG.api.url.replace(/\/+$/, "");
  const chave = $("#api-chave").value.trim();
  if (!chave) throw new Error("informe a chave de API");
  // o schema também vai no prompt: alguns provedores ignoram o response_format
  const sys = {
    ...msgs[0],
    content:
      msgs[0].content +
      "\nResponda SOMENTE com um objeto JSON válido que siga este JSON Schema: " +
      JSON.stringify(schema),
  };
  const corpo = {
    model: CFG.api.modelo,
    temperature: 0,
    messages: [sys, ...msgs.slice(1)],
    response_format: { type: "json_schema", json_schema: { name: "resposta", schema } },
  };
  const post = (b) =>
    fetch(base + "/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + chave },
      body: JSON.stringify(b),
    });
  let r = await post(corpo);
  if (r.status === 400) {
    delete corpo.response_format; // provedor sem json_schema
    r = await post(corpo);
  }
  if (!r.ok) throw new Error("API " + r.status);
  const txt = (await r.json()).choices[0].message.content;
  return JSON.parse(txt.slice(txt.indexOf("{"), txt.lastIndexOf("}") + 1));
}

// --- Utilidades do diálogo
function filtros(t) {
  const l = t.toLowerCase();
  const g = [...new Set(M.map((m) => m.genero))].find((x) => l.includes(x.toLowerCase())) || null;
  return { g, i: /ingl[êe]s/.test(l) ? "en" : /portugu[êe]s/.test(l) ? "pt" : null };
}
// número da música citada ("a segunda", "2", "a última")
function refDe(t) {
  const l = t.toLowerCase();
  if (/[uú]ltim/.test(l)) return S.mostrados.length;
  if (/primeir|\b1\b/.test(l)) return 1;
  if (/segund|\b2\b/.test(l)) return 2;
  if (/terceir|\b3\b/.test(l)) return 3;
  return 0;
}
function parecidas(id) {
  const s = [];
  for (let i = 0; i < N; i++) {
    if (i === id) continue;
    let d = 0;
    for (let k = 0; k < D; k++) d += E[i * D + k] * E[id * D + k];
    s.push([i, d]);
  }
  return s.sort((a, b) => b[1] - a[1]).map((x) => x[0]);
}

// 1) Compreensão da mensagem com LLM: intenção, consulta reescrita, restrição, filtros, referência
async function entender(msg) {
  const gens = [...new Set(M.map((m) => m.genero))];
  const sch = {
    type: "object",
    required: ["intencao", "consulta", "genero", "idioma", "referencia", "restricao"],
    properties: {
      intencao: { type: "string", enum: ["recomendar", "refinar", "mais", "similar", "explicar", "conversa"] },
      consulta: { type: "string" },
      genero: { type: "string", enum: [...gens, "nenhum"] },
      idioma: { type: "string", enum: ["pt", "en", "qualquer"] },
      referencia: { type: "integer" },
      restricao: { type: "string" },
    },
  };
  const sys = `Você interpreta mensagens de um chatbot de recomendação de músicas. Classifique a intenção:
- recomendar: pedido novo, sem relação com a consulta atual.
- refinar: ajusta o pedido anterior (ex.: "mais animada", "mas em inglês"). Em "consulta", escreva um pedido completo combinando a consulta atual com o ajuste.
- mais: quer outras opções para o mesmo pedido.
- similar: quer músicas parecidas com uma das mostradas (número em "referencia").
- explicar: pergunta por que uma música foi sugerida ou o que ela significa (número em "referencia").
- conversa: saudação ou assunto fora de música.
"consulta" é uma descrição curta, em português, do que o usuário quer ouvir (vazia para mais, similar, explicar e conversa). "referencia" é o número da música mostrada (0 se nenhuma). "restricao" guarda restrições ou negações do usuário, em palavras dele (ex.: "menos vulgar", "sem funk"; vazia se não houver). Em "consulta" escreva só o que ele QUER, em termos positivos e sem negações (ex.: "menos vulgar" vira "letra suave e romântica"). Use "nenhum" e "qualquer" quando a mensagem não pedir gênero ou idioma.`;
  const ctx = `Consulta atual: ${S.q || "(nenhuma)"}\nMúsicas mostradas:\n${S.mostrados.map((id, k) => `${k + 1}. ${M[id].titulo} — ${M[id].artista}`).join("\n") || "(nenhuma)"}\nNova mensagem: ${msg}`;
  const r = await llmJson(sys, ctx, sch, S.hist.slice(-6));
  return {
    intencao: r.intencao,
    consulta: r.consulta,
    g: r.genero === "nenhum" ? null : r.genero,
    i: r.idioma === "qualquer" ? null : r.idioma,
    ref: r.referencia || refDe(msg),
    rest: r.restricao || "",
  };
}
// 1b) Compreensão sem LLM: regras simples
function entenderRegras(msg) {
  const l = msg.toLowerCase().trim(),
    { g, i } = filtros(msg),
    ref = refDe(msg);
  const u = (intencao, consulta = "") => ({ intencao, consulta, g, i, ref, rest: "" });
  if (/^(oi|olá|ola|bom dia|boa tarde|boa noite|ajuda)\W*$/.test(l)) return u("conversa");
  if (/^(mais|mais uma|outras?|continua|próximas?)\W*$/.test(l) && S.lista.length) return u("mais");
  if (/parecid|similar/.test(l) && ref) return u("similar");
  if (/por ?qu[eê]|o que (significa|quer dizer)|explica/.test(l) && ref) return u("explicar");
  const curta = l.split(/\s+/).length <= 4 && S.q;
  if (S.q && (curta || /^(mais|algo mais|menos|mas|só|apenas)\b/.test(l))) return u("refinar", S.q + " " + msg);
  return u("recomendar", msg);
}

// 2) Reranking das candidatas + frase de resposta (RAG)
async function reranquear(q, cands, rest = "") {
  const sch = {
    type: "object",
    required: ["resposta", "escolhidas", "justificativas"],
    properties: {
      resposta: { type: "string" },
      escolhidas: { type: "array", items: { type: "integer" }, minItems: 1, maxItems: 3 },
      justificativas: { type: "array", items: { type: "string" } },
    },
  };
  const ctx = cands
    .map((m, k) => `[${k + 1}] ${m.titulo} — ${m.artista} (${m.genero}). ${sobreMusica(m).slice(0, 300)}`)
    .join("\n");
  const sys =
    "Você é um assistente que recomenda músicas. Recebe um pedido e candidatas numeradas. Escolha de 1 a 3, da melhor para a pior, respeitando as restrições do usuário (não escolha candidatas que as violem, avaliando pelo texto fornecido), usando SOMENTE os números da lista. 'resposta': uma ou duas frases amigáveis em português, em primeira pessoa, apresentando as escolhas ao usuário (ex.: “Para um clima de festa, separei estas opções que combinam com o seu pedido:”); nunca liste números. 'justificativas': uma frase curta por música escolhida, na mesma ordem, baseada apenas no texto fornecido.";
  const abertura = S.hist.length ? "" : "(Primeira mensagem da conversa: cumprimente o usuário.)\n";
  const o = await llmJson(
    sys,
    `${abertura}Pedido: ${q}${rest ? `\nRestrições do usuário: ${rest}` : ""}\n\nCandidatas:\n${ctx}`,
    sch,
    S.hist.slice(-4),
  );
  const vis = new Set(),
    itens = [];
  o.escolhidas.forEach((n, k) => {
    if (n >= 1 && n <= cands.length && !vis.has(n)) {
      vis.add(n);
      itens.push({ m: cands[n - 1], j: o.justificativas[k] || "" });
    }
  });
  // descarta respostas sem texto de verdade (ex.: só números)
  return { texto: /[A-Za-zÀ-ÿ]{4,}/.test(o.resposta) && o.resposta.length >= 20 ? o.resposta : "", itens };
}
const respSch = { type: "object", required: ["resposta"], properties: { resposta: { type: "string" } } };
async function explicar(id, pergunta) {
  const m = M[id];
  const user = `Música: ${m.titulo} — ${m.artista} (${m.genero})\nTemas: ${(m.temas || []).join(", ")}\nResumo: ${m.resumo || ""}\nSignificado: ${m.significado || ""}\nTrecho: ${m.trecho}\nPedido que levou à sugestão: ${S.q}\nPergunta: ${pergunta}`;
  const sys =
    "Responda em português, em até 3 frases, usando SOMENTE as informações fornecidas sobre a música. Se não houver informação suficiente, diga isso.";
  return (await llmJson(sys, user, respSch, S.hist.slice(-4))).resposta;
}
async function conversa(msg) {
  const sys =
    "Você é um chatbot de recomendação de músicas de um corpus de letras. Responda em até 2 frases e convide o usuário a descrever o que quer ouvir.";
  return (await llmJson(sys, msg, respSch, S.hist.slice(-4))).resposta;
}
const sobreMusica = (m) => m.resumo || m.significado || m.trecho;

const ccard = (m, n, j) =>
  `<div class="card"><div class="t"><span class="n">${n}</span><b>${esc(m.titulo)}</b></div><div class="mut">${esc(m.artista)}</div><div class="chips"><span class="chip g">${esc(m.genero)}</span>${m.idioma ? `<span class="chip">${esc(m.idioma)}</span>` : ""}${m.sentimento ? `<span class="chip">${esc(m.sentimento)}</span>` : ""}${(m.temas || []).map((t) => `<span class="chip">${esc(t)}</span>`).join("")}</div><p class="mut sn">${esc(sobreMusica(m).slice(0, 240))}</p>${j ? `<p class="why"><b>Por quê:</b> ${esc(j)}</p>` : ""}</div>`;

// Frase de abertura em tom de conversa (modo sem LLM e reserva quando o LLM não escreve uma frase válida)
function intro(u) {
  if (u.intencao === "mais") return "Claro! Aqui estão mais algumas opções:";
  if (u.intencao === "similar") return `Aqui estão músicas ${S.rot}:`;
  if (u.intencao === "refinar")
    return `Certo, ajustei o pedido${S.rest ? ` (${S.rest})` : ""}. Aqui estão novas sugestões para “${S.q}”:`;
  if (!S.hist.length) return `Olá! Aqui está a sua lista de músicas para “${S.q}”:`;
  return `Aqui estão as minhas sugestões para “${S.q}”:`;
}

async function enviar() {
  const msg = $("#cin").value.trim();
  if (!msg) return;
  if (!M.length) {
    add(
      "b",
      "Os dados (data/musicas.json) não foram carregados. Rode a página por um servidor (ex.: python -m http.server) ou confira o arquivo.",
    );
    return;
  }
  $("#cin").value = "";
  add("u", esc(msg));
  const w = add(
    "b",
    '<span class="dots"><i></i><i></i><i></i></span> <span class="mut">Pensando… (a primeira busca baixa o modelo)</span>',
  );
  const usa = modo() !== "semllm";
  let aviso = "",
    u;
  try {
    if (usa) {
      try {
        u = await entender(msg);
      } catch (e) {
        w.textContent = `Não consegui usar o LLM (${e.message}). Confira as configurações do modo escolhido ou mude para “Busca sem LLM”.`;
        return;
      }
    } else u = entenderRegras(msg);
    const ref = u.ref >= 1 && u.ref <= S.mostrados.length ? S.mostrados[u.ref - 1] : null;
    let texto = "",
      itens = [],
      buscou = false;

    if (u.intencao === "conversa") {
      texto = AJUDA;
      if (usa)
        try {
          texto = await conversa(msg);
        } catch {
          aviso = "LLM indisponível.";
        }
    } else if (u.intencao === "explicar") {
      if (ref === null)
        texto = "Não sei a qual música você se refere. Use o número (1, 2 ou 3) de uma das últimas sugestões.";
      else {
        texto = `Sobre “${M[ref].titulo}”: ${sobreMusica(M[ref]).slice(0, 400)}`;
        if (usa)
          try {
            texto = await explicar(ref, msg);
          } catch {
            aviso = "LLM indisponível; mostrei o resumo.";
          }
      }
    } else if (u.intencao === "mais" && !S.lista.length) {
      texto = "Ainda não fiz nenhuma busca. Descreva o que quer ouvir.";
    } else if (u.intencao === "similar" && ref === null) {
      texto = "Diga de qual música das últimas sugestões (1, 2 ou 3) você quer parecidas.";
    } else {
      buscou = true;
      if (u.intencao === "similar") {
        S.rot = `parecidas com “${M[ref].titulo}”`;
        S.lista = parecidas(ref);
        S.vistos = new Set([ref]);
      } else if (u.intencao !== "mais") {
        const q = (u.consulta || "").trim() || S.q;
        S.g = u.intencao === "refinar" ? u.g || S.g : u.g;
        S.i = u.intencao === "refinar" ? u.i || S.i : u.i;
        S.q = q;
        S.rot = "";
        S.rest = u.rest || (u.intencao === "refinar" ? S.rest : "");
        if (u.intencao !== "refinar") S.vistos = new Set();
        S.lista = await buscar(q);
      }
      const cands = S.lista.filter(
        (x) => !S.vistos.has(x) && (!S.g || M[x].genero === S.g) && (!S.i || M[x].idioma === S.i),
      );
      if (!cands.length) texto = "Não encontrei (mais) músicas no corpus com esses critérios.";
      else {
        itens = cands.slice(0, 3).map((x) => ({ m: M[x], j: "" }));
        texto = intro(u);
        if (usa) {
          try {
            const r = await reranquear(
              S.rot || S.q,
              cands.slice(0, u.intencao === "refinar" ? 15 : 10).map((x) => M[x]),
              S.rest,
            );
            if (r.itens.length) {
              itens = r.itens;
              texto = r.texto || texto;
            }
          } catch {
            aviso = "LLM indisponível; usei a ordem da busca.";
          }
        }
      }
    }
    if (itens.length) {
      S.mostrados = itens.map((o) => o.m.id);
      itens.forEach((o) => S.vistos.add(o.m.id));
    }
    const interp =
      buscou && (S.rot || S.q)
        ? `<p class="mut">Interpretei como: <i>${esc(S.rot || S.q)}</i>${S.g ? ` · gênero: ${esc(S.g)}` : ""}${S.i ? ` · idioma: ${esc(S.i)}` : ""}${S.rest ? ` · restrição: ${esc(S.rest)}` : ""}</p>`
        : "";
    w.innerHTML = `<p>${esc(texto)}</p>${interp}${itens.map((o, k) => ccard(o.m, k + 1, o.j)).join("")}${itens.length ? "<p>Quer que eu refine o pedido, mostre mais opções ou explique alguma escolha?</p>" : ""}${aviso ? `<p class="mut"><i>${esc(aviso)}</i></p>` : ""}`;
    S.hist.push(
      { role: "user", content: msg },
      {
        role: "assistant",
        content:
          texto + (itens.length ? " Mostradas: " + itens.map((o, k) => `${k + 1}. ${o.m.titulo}`).join("; ") : ""),
      },
    );
  } catch (e) {
    w.textContent = "Algo deu errado: " + e.message;
  }
}
$("#cenv").onclick = enviar;
$("#cin").onkeydown = (e) => {
  if (e.key === "Enter") enviar();
};
$("#cnova").onclick = () => {
  S = novoEstado();
  $("#msgs").innerHTML = "";
  boas();
};
document.querySelectorAll(".ex").forEach(
  (b) =>
    (b.onclick = () => {
      $("#cin").value = b.dataset.q;
      enviar();
    }),
);

carregar().catch(() =>
  add(
    "b",
    "Não foi possível carregar data/musicas.json. Abra a página por um servidor (ex.: python -m http.server na pasta docs) e confira se o arquivo existe.",
  ),
);

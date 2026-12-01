// Função serverless (Vercel) usada pelo botão "Tentar com IA" na versão PWA.
// Recebe { text } com o conteúdo da fatura e devolve
// { banco, lancamentos: [{ data, descricao, parcela, valor }] }.
// A chave fica só no servidor: defina ANTHROPIC_API_KEY nas variáveis de ambiente do projeto.
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();

const INSTRUCOES = `Você extrai lançamentos de faturas de cartão de crédito brasileiras.
Responda SOMENTE com JSON no formato:
{"banco": string|null, "lancamentos": [{"data": "AAAA-MM-DD", "descricao": string, "parcela": "NN/NN"|null, "valor": number}]}
Regras:
- valor positivo para compras e negativo para estornos/créditos;
- ignore pagamentos da fatura, totais, limites, saldos e a seção de parcelas futuras;
- se a data não tiver ano, use o ano corrente (ou o anterior para meses posteriores ao mês atual);
- mantenha a descrição como aparece, sem a parcela.`;

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ erro: "Use POST." });
  const text = String(req.body?.text || "").slice(0, 60000);
  if (!text.trim()) return res.status(400).json({ erro: "Texto vazio." });

  try {
    const response = await client.beta.messages.create({
      model: "claude-opus-5-5",
      max_tokens: 16000,
      output_config: { effort: "low" },
      betas: ["server-side-fallback-2026-07-01"],
      fallbacks: "default",
      system: INSTRUCOES,
      messages: [{ role: "user", content: `Ano corrente: ${new Date().getFullYear()}.\nTexto da fatura:\n"""\n${text}\n"""` }],
    });
    if (response.stop_reason === "refusal") return res.status(422).json({ erro: "A IA recusou este conteúdo." });
    const raw = response.content.filter(b => b.type === "text").map(b => b.text).join("");
    const json = raw.slice(raw.indexOf("{"), raw.lastIndexOf("}") + 1);
    return res.status(200).json(JSON.parse(json));
  } catch (err) {
    if (err instanceof Anthropic.RateLimitError) return res.status(429).json({ erro: "Limite de uso atingido, tente em instantes." });
    if (err instanceof Anthropic.APIError) return res.status(502).json({ erro: `Erro da API (${err.status}).` });
    if (err instanceof SyntaxError) return res.status(502).json({ erro: "Resposta da IA fora do formato esperado." });
    return res.status(500).json({ erro: "Falha inesperada." });
  }
}

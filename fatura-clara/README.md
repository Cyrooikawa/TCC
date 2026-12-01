# Fatura Clara

App web mobile-first (PWA) para importar faturas de cartão de crédito de vários bancos, categorizar gastos automaticamente, consultar o histórico e exportar para Excel.

> Projeto paralelo ao TCC, guardado nesta pasta para não misturar com os experimentos.

## Estrutura

```
fatura-clara/
├── src/app.html            # app inteiro (React + SheetJS + pdf.js via CDN) — também é o Artifact publicado
├── scripts/build.py        # gera public/index.html (PWA) a partir de src/app.html
├── public/
│   ├── index.html          # gerado pelo build (não edite à mão)
│   ├── manifest.webmanifest
│   ├── sw.js               # service worker: funciona offline
│   └── icons/
├── api/parse-fatura.js     # função serverless opcional: leitura com IA (Claude)
├── package.json
└── vercel.json
```

## O que o protótipo já faz

| Recurso | Como funciona |
|---|---|
| PDF | pdf.js extrai o texto, reagrupa por linha (inclusive layouts em duas colunas) e pede a senha se o PDF for protegido |
| CSV / XLSX | detecta delimitador (`,` `;` tab), acha o cabeçalho e reconhece Nubank, Inter, C6 e XP; se não reconhecer, abre o mapeador de colunas (Data, Descrição, Valor, Parcela) |
| Texto colado | regex para `DD/MM`, `DD/MM/AAAA`, `12 OUT`, valores `1.234,56`, `-12,90`, `12,90-`, parcelas `02/10`, `Parcela 2 de 10` |
| Limpeza | ignora pagamentos, totais, limites e a seção “próximas faturas”; estornos ficam negativos |
| IA opcional | botão “Tentar com IA” para layouts desconhecidos (Claude no Artifact; `/api/parse-fatura` na PWA) |
| Categorias | palavras-chave (a mais específica vence) + aprendizado por estabelecimento + categorias próprias |
| Histórico | por mês da fatura e cartão; busca por texto ou valor; filtros por categoria/cartão/mês |
| Painel | total do mês, variação, parcelas a vencer, gastos por categoria, por cartão, evolução de 6 meses |
| Exportação | `.xlsx` (abas Lançamentos + Resumo, formato R$, filtro e total) e `.csv` com `;` para Excel em português |
| Dados | `localStorage`, backup/restauração em JSON |

Para testar parsers no console do navegador: `window.FaturaParser.parseSource({ text, fileName, categories: FaturaParser.DEFAULT_CATS, learned: {} })`.

## Arquitetura recomendada (custo zero ou quase)

| Camada | Escolha | Por quê |
|---|---|---|
| Front-end | React (hoje via CDN; depois Vite + React + Tailwind) | o protótipo já é React; Vite gera PWA com `vite-plugin-pwa` |
| Hospedagem | Vercel (ou Netlify / Cloudflare Pages) | plano gratuito, HTTPS automático (obrigatório para PWA), funções serverless |
| Banco + login | Supabase (Postgres + Auth + Row Level Security) | plano gratuito generoso, SQL de verdade para relatórios, RLS isola os dados de cada usuário |
| IA (opcional) | Função serverless chamando a API do Claude | a chave nunca vai para o navegador; só roda quando o usuário pede |

Firebase (Firestore + Auth) também serve; Supabase ganha aqui porque faturas são dados tabulares e relatórios mensais saem com SQL simples.

## Passo 1 — Publicar como PWA

1. **Rodar localmente**
   ```bash
   cd fatura-clara
   python3 scripts/build.py
   npx serve public        # abra http://localhost:3000
   ```
2. **Subir para a Vercel**
   - Crie conta em vercel.com e importe o repositório do GitHub.
   - Em *Root Directory* escolha `fatura-clara`. O `vercel.json` já define o build e a pasta `public`.
   - Cada `git push` publica uma nova versão com HTTPS.
3. **Instalar no celular**
   - Android (Chrome): abra o endereço → menu ⋮ → *Instalar app*.
   - iPhone (Safari): botão Compartilhar → *Adicionar à Tela de Início*.
   - O `sw.js` guarda o app e as bibliotecas; depois da primeira visita ele abre offline.
4. **Ativar a leitura com IA (opcional)**
   - `npm install` dentro de `fatura-clara` (instala `@anthropic-ai/sdk`; fixe a versão que o npm gravar).
   - Na Vercel: *Settings → Environment Variables* → `ANTHROPIC_API_KEY`.
   - O app já chama `/api/parse-fatura` (endereço editável em Ajustes).

## Passo 2 — Sincronizar entre dispositivos com Supabase

1. Crie um projeto em supabase.com (plano Free) e copie *Project URL* e *anon key* (Settings → API). A anon key pode ficar no front-end porque a segurança vem do RLS.
2. No *SQL Editor*, crie as tabelas:

```sql
create table cards (
  id text primary key,
  user_id uuid not null default auth.uid() references auth.users on delete cascade,
  name text not null, bank text, color text
);
create table categories (
  id text not null,
  user_id uuid not null default auth.uid() references auth.users on delete cascade,
  name text not null, color text, keywords text[] default '{}',
  primary key (user_id, id)
);
create table invoices (
  id text primary key,
  user_id uuid not null default auth.uid() references auth.users on delete cascade,
  card_id text references cards on delete cascade,
  month char(7) not null,           -- '2026-12'
  source text, imported_at timestamptz default now()
);
create table transactions (
  id text primary key,
  user_id uuid not null default auth.uid() references auth.users on delete cascade,
  invoice_id text references invoices on delete cascade,
  date date not null, descr text not null, installment text,
  amount numeric(12,2) not null, category text, cat_source text
);
create table learned_rules (
  user_id uuid not null default auth.uid() references auth.users on delete cascade,
  merchant_key text not null, category text not null,
  primary key (user_id, merchant_key)
);

-- Cada usuário só enxerga e altera as próprias linhas
do $$ declare t text; begin
  foreach t in array array['cards','categories','invoices','transactions','learned_rules'] loop
    execute format('alter table %I enable row level security', t);
    execute format('create policy "dono" on %I for all using (user_id = auth.uid()) with check (user_id = auth.uid())', t);
  end loop;
end $$;
```

3. Ative login por e-mail (*Authentication → Providers → Email*, link mágico é o mais simples no celular).
4. No app, troque o objeto `store` (em `src/app.html`, seção 8) por um que fale com o Supabase:

```js
import { createClient } from '@supabase/supabase-js';
const supabase = createClient(SUPABASE_URL, SUPABASE_ANON_KEY);

// login
await supabase.auth.signInWithOtp({ email });

// salvar uma fatura importada
await supabase.from('invoices').insert({ id: inv.id, card_id: inv.cardId, month: inv.month, source: inv.source });
await supabase.from('transactions').insert(inv.transactions.map(t => ({
  id: t.id, invoice_id: inv.id, date: t.date, descr: t.desc, installment: t.installment,
  amount: t.amount, category: t.category, cat_source: t.catSource,
})));

// carregar tudo ao abrir
const { data: txs } = await supabase.from('transactions').select('*, invoices(month, card_id)');
```

5. Estratégia recomendada: **offline-first**. Continue gravando no `localStorage` (ou IndexedDB) para o app abrir instantâneo, e sincronize em segundo plano quando houver internet e o usuário estiver logado. Como todos os IDs já são gerados no cliente, `upsert` resolve conflitos simples.

## Próximas melhorias sugeridas

- Migrar para Vite + `vite-plugin-pwa` (tira o Babel do navegador e deixa o app mais rápido).
- Testes automatizados dos parsers com faturas reais anonimizadas (uma pasta `fixtures/` por banco).
- Perfis de regex por banco para os layouts de PDF que o leitor genérico errar.
- Metas de gasto por categoria e alerta quando passar de X% no mês.

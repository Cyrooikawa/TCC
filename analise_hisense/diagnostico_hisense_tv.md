# Diagnóstico: reclamações de TVs Hisense no Reclame Aqui x vendas

*Data da análise: 25/11/2026*

## 1. Limitação dos dados

- O Reclame Aqui bloqueia acesso automatizado (HTTP 403). A lista `?pagina=1` não pôde ser lida e classificada reclamação por reclamação.
- Os números abaixo vêm de capturas públicas das páginas da Hisense no Reclame Aqui, de datas diferentes, e de imprensa e associações do setor.
- **Não existe dado público de market share da Hisense em TVs no Brasil** (GfK/NielsenIQ e Circana são pagos). Por isso o cálculo é feito por cenários.

## 2. Reputação no Reclame Aqui (últimos 6 meses, capturas de 2026)

| Indicador | Valor observado |
|---|---|
| Reputação | "Ruim" / "Não recomendada" |
| Nota do consumidor | 4,7 a 5,4 de 10 (em 2024 era 8,2) |
| Reclamações respondidas | 72% a 78% |
| Índice de solução | 52% a 62% |
| Voltariam a fazer negócio | 31% a 39% |
| Tempo médio de resposta | 14 a 19 dias |
| Total de reclamações (empresa) | 1.512 a 1.652 |
| Reclamações no filtro "Televisor" | ~749 (≈ 45% a 50% do total) |

O perfil separado "Hisense International do Brasil" aparece com 0% de respostas.

**Problemas recorrentes em TV:** manchas, tela apagada ou queimada; garantia negada para tela ("dano físico"); defeito de placa e HDMI; assistência técnica sem peça ou sem agendamento; ressarcimento atrasado; controle remoto sem suporte.

## 3. Reclamações x vendas (cenários)

Premissas:
- Mercado brasileiro de TVs: cerca de 13,5 milhões de unidades/ano. A Eletros projetava 14,1 milhões para 2026 e depois revisou para queda de 3% a 5%.
- Share da Hisense (incluindo Toshiba): 1% a 3%. É uma estimativa; a meta da empresa é chegar ao top 3, o que mostra que hoje ela está bem abaixo disso.
- Reclamações de TV por ano: 750 (se as 749 se referem a 12 meses) ou 1.500 (se se referem a 6 meses).

| Share | TVs vendidas/ano | Reclamações/ano | **% de reclamação no RA** |
|---|---|---|---|
| 1% | 135 mil | 750 – 1.500 | **0,56% – 1,11%** |
| 2% | 270 mil | 750 – 1.500 | **0,28% – 0,56%** |
| 3% | 405 mil | 750 – 1.500 | **0,19% – 0,37%** |

**Cenário central (2% de share, ~1.000 reclamações/ano): cerca de 0,4% das TVs vendidas geram reclamação no Reclame Aqui.**

Apenas uma parte dos clientes insatisfeitos registra queixa no Reclame Aqui. Os outros usam SAC, Procon, loja ou simplesmente não reclamam. Supondo, como hipótese e não como dado medido, que de 10 a 25 insatisfeitos existam para cada reclamação registrada, a insatisfação real ficaria entre 3% e 10% no cenário central. Isso é compatível com taxas típicas de defeito e retorno em eletrônicos de baixo e médio custo.

Script reproduzível: `cenarios_reclamacoes_tv.py`.

## 4. Diagnóstico

1. **O volume de reclamações não é o problema.** Abaixo de 1% das vendas em qualquer cenário, é um nível compatível com uma marca de entrada em expansão.
2. **O problema é o pós-venda.** A nota caiu de 8,2 para cerca de 5, só 31% a 39% voltariam a comprar, cerca de 40% dos casos não são resolvidos e a resposta leva mais de 2 semanas. A causa aparente é uma rede de assistência técnica e de peças que não acompanhou o ritmo de vendas, somada a uma política rígida de garantia de tela.
3. **Concentração em TV.** Cerca de metade das queixas é de TV, a categoria principal da marca no Brasil. O dano à reputação atinge exatamente o produto-carro-chefe.
4. **Risco crescente.** A Hisense assumiu a operação de TVs Toshiba no Brasil (nov/2026). Com isso a base instalada e a demanda de assistência aumentam. Se a estrutura de atendimento não for ampliada antes, os indicadores tendem a piorar.

## 5. Viabilidade da marca

| Dimensão | Avaliação |
|---|---|
| Produto e preço | **Forte.** É a 2ª maior marca do mundo em remessas (~13% global, Counterpoint 3T26) e líder em telas de 100" ou mais. Tem bom custo-benefício. |
| Mercado | **Favorável.** O e-commerce de TVs cresceu 28,9% no 1S26 (R$ 9,2 bi) e telas acima de 70" cresceram 172%. O mercado total, porém, está estável ou em queda. |
| Distribuição | **Em construção.** Foco atual no e-commerce, com varejo físico previsto entre o fim de 2026 e 2027. |
| Reputação e pós-venda | **Fraca. Este é o principal risco.** |

**Conclusão: a marca é viável comercialmente, com viabilidade condicionada.** A meta de top 3 no Brasil não parece realista sem corrigir o pós-venda. Uma reputação "Não recomendada" pesa diretamente na conversão do e-commerce, que hoje é o canal principal da Hisense.

Ações que mudariam o quadro:
- ampliar a rede autorizada e o estoque de peças (tela e placa);
- reduzir o tempo de resposta para menos de 5 dias;
- revisar os critérios de negativa de garantia de tela;
- unificar os perfis no Reclame Aqui e buscar o selo RA1000.

## 6. Para tornar a análise exata

1. Salvar as páginas do Reclame Aqui pelo navegador (Ctrl+S) com o filtro **Produto = Televisor** e o período desejado. Com esses arquivos é possível contar e classificar as reclamações reais.
2. Substituir o share estimado por dado da GfK/NielsenIQ, ou pelo faturamento ou volume divulgado pela Hisense Brasil.

## Fontes

- Reclame Aqui – Hisense: https://www.reclameaqui.com.br/empresa/hisense/ ; filtro TV: https://www.reclameaqui.com.br/empresa/hisense/lista-reclamacoes/?produto=0000000000000010
- Reclame Aqui – Hisense International do Brasil: https://www.reclameaqui.com.br/empresa/hisense-international-do-brasil/
- TechTudo (2024), "Marca Hisense é boa?": https://www.techtudo.com.br/guia/2024/09/marca-hisense-e-boa-conheca-catalogo-de-produtos-e-veja-se-vale-a-pena-lb.ghtml
- Telesíntese – Hisense assume TVs Toshiba: https://telesintese.com.br/hisense-assume-operacao-comercial-das-tvs-toshiba-no-brasil/
- Brazil Economy – metas da Hisense no Brasil: https://brazileconomy.com.br/empresas/2025/06/hisense-avanca-no-brasil-para-jogar-copa-do-mundo-de-tv-linha-branca-e-ar-condicionado/
- InfoMoney – vendas de TVs 2026: https://www.infomoney.com.br/?p=3382774 ; https://www.infomoney.com.br/?p=3374954
- brapi – revisão Eletros 2026: https://brapi.dev/news/setor-de-tvs-revisa-previsao-e-passa-a-projetar-queda-de-ate-6ee92ee4
- Counterpoint – Global TV market share: https://counterpointresearch.com/en/insights/global-tv-market-share
- TudoCelular – Hisense líder em telas grandes: https://www.tudocelular.com/mercado/noticias/n267893/hisense-domina-vendas-tvs-laser-em-2026.html

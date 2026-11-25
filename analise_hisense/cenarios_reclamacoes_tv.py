"""Taxa estimada de reclamações de TVs Hisense no Reclame Aqui em relação às vendas.

Todos os parâmetros são estimativas: o Reclame Aqui bloqueia acesso automatizado
e não há dado público de market share da Hisense no Brasil. Ajuste os valores
quando tiver os números exatos.
"""
import itertools

MERCADO_TV_BR_ANO = 13_500_000           # unidades/ano (Eletros: ~14,1 mi projetado, revisado p/ -3% a -5%)
SHARE_HISENSE = [0.01, 0.02, 0.03]       # participação estimada da Hisense (incl. Toshiba) em unidades
RECL_TV_ANO = [750, 1_500]               # reclamações de TV/ano no RA (749 no filtro de TV; 6 ou 12 meses)
SUBNOTIFICACAO = [10, 25]                # insatisfeitos para cada 1 que reclama no RA

print(f"{'share':>6} {'vendas/ano':>11} {'recl/ano':>9} {'taxa RA':>8} {'insatisf. est.':>16}")
for s, r in itertools.product(SHARE_HISENSE, RECL_TV_ANO):
    vendas = MERCADO_TV_BR_ANO * s
    taxa = r / vendas
    lo, hi = taxa * SUBNOTIFICACAO[0], taxa * SUBNOTIFICACAO[1]
    print(f"{s:>6.0%} {vendas:>11,.0f} {r:>9,} {taxa:>8.2%} {lo:>7.1%} a {hi:>5.1%}")

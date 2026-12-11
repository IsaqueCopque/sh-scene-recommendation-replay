"""
executar_analises — testes estatísticos e estabilidade temporal sobre o replay.

Lê resultados/replay.csv (gerado por executar_replay.py) e grava -> resultados/:
    wilcoxon_hr5_todos.csv, wilcoxon_hr5_alcancaveis.csv, wilcoxon_mrr.csv,
    figuras/cd_hr5.png, diagrama de diferença crítica (HR@5),
    figuras/deriva_hh113.png, deriva_hh115.png, deriva_modelos_hh113.png

Uso:
    python executar_analises.py
"""
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

import matplotlib
matplotlib.use('Agg')
import pandas as pd

from estatistica import (carregar_registros, agregar, tabela_resumo, wilcoxon_pares,
                         friedman_nemenyi, diagrama_dc, METRICAS)
from estabilidade import relatorio, figura, figura_modelos

SAIDA = os.path.join(AQUI, 'resultados')
FIGS = os.path.join(SAIDA, 'figuras')


def main():
    os.makedirs(FIGS, exist_ok=True)
    reg = carregar_registros(os.path.join(SAIDA, 'replay.csv'))
    print(reg.groupby(['casa', 'modelo']).size().to_string())
    print('\ndias úteis (>=3 pontos):', agregar(reg).shape)

    for restr in (False, True):
        print('\n' + '=' * 72)
        print('ALCANÇÁVEIS' if restr else 'TODOS OS PONTOS')
        print('=' * 72)
        print(tabela_resumo(reg, 'hit5', restringir=restr).round(4).to_string(index=False))

    w_todos = wilcoxon_pares(reg, 'hit5', referencia='cc_xgboost', restringir=False)
    w_alc = wilcoxon_pares(reg, 'hit5', referencia='cc_xgboost', restringir=True)
    w_mrr = wilcoxon_pares(reg, 'rr', referencia='cc_xgboost', restringir=False)
    w_todos.to_csv(os.path.join(SAIDA, 'wilcoxon_hr5_todos.csv'), index=False)
    w_alc.to_csv(os.path.join(SAIDA, 'wilcoxon_hr5_alcancaveis.csv'), index=False)
    w_mrr.to_csv(os.path.join(SAIDA, 'wilcoxon_mrr.csv'), index=False)

    ranks, cd, _ = friedman_nemenyi(reg, 'hit5', restringir=False)
    diagrama_dc(ranks, cd, 'HR@5 — rank médio e diferença crítica (α=0,05)',
                os.path.join(FIGS, 'cd_hr5.png'))

    linhas = []
    for met in METRICAS:
        r, _, _ = friedman_nemenyi(reg, met, restringir=False, nome=f'[{met}]')
        linhas.append(r.rename(met))
    print('\n=== rank medo por metrica ===')
    print(pd.concat(linhas, axis=1).round(2).to_string())

    relatorio(reg, casas=('HH113', 'HH115'), modelo='cc_xgboost')
    figura(reg, 'HH113', 'cc_xgboost', arquivo=os.path.join(FIGS, 'deriva_hh113.png'))
    figura(reg, 'HH115', 'cc_xgboost', arquivo=os.path.join(FIGS, 'deriva_hh115.png'))
    figura_modelos(reg, 'HH113',
                   modelos=('cc_xgboost', 'lstm', 'context_popular', 'most_popular'),
                   arquivo=os.path.join(FIGS, 'deriva_modelos_hh113.png'))


if __name__ == '__main__':
    main()

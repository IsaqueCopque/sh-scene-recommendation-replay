"""
executar_replay — replay principal: os 8 modelos nas casas HH113 e HH115.

Grava resultados/replay.csv, com um registro por ponto de decisão e por modelo.
É a base das tabelas de resultados, dos testes estatísticos e da análise temporal.

Uso (ver README.md):
    python executar_replay.py            # usa os hiperparâmetros congelados
    python executar_replay.py --buscar   # refaz a busca de hiperparâmetros no warm-up
"""
import argparse
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

import pandas as pd

from cenas import carregar, extrair_cenas, WARMUP
from replay import construir_contexto, replay, Aleatorio, MaisPopular
from modelos import (ContextPopular, UltimaCena, Markov1, CCXGBoost, FPGrowth,
                     LSTMJanela, construir_janelas, GRADE_XGB, GRADE_FP,
                     GRADE_LSTM, buscar_hiperparametros, melhor_config)

SAIDA = os.path.join(AQUI, 'resultados')

HP      = dict(max_depth=7, n_estimators=300, learning_rate=0.05)   # CC-XGBoost
HP_FP   = dict(min_sup=0.05)                                        # FP-Growth
HP_LSTM = dict(unidades=512, dropout=0.1)                           # LSTM


def buscar(casas, janelas):
    """Refaz a busca de hiperparâmetros dentro do warm-up (partição 70/30)."""
    t_xgb = [buscar_hiperparametros(d, m, WARMUP[c], nome=c) for c, d, m in casas]
    hp = melhor_config(t_xgb)
    hp = {k: (int(v) if k != 'learning_rate' else float(v)) for k, v in hp.items()}

    t_fp = [buscar_hiperparametros(d, m, WARMUP[c], grade=GRADE_FP, classe=FPGrowth,
                                   nome=f'{c}/FP') for c, d, m in casas]
    hp_fp = {'min_sup': float(melhor_config(t_fp)['min_sup'])}

    t_lstm = [buscar_hiperparametros(
                  d, m, WARMUP[c], grade=GRADE_LSTM,
                  fabrica=lambda h, c=c, m=m: LSTMJanela(janelas[c], m.t0.values,
                                                         epocas=8, verbose=0, **h),
                  nome=f'{c}/LSTM') for c, d, m in casas]
    b = melhor_config(t_lstm)
    hp_lstm = {'unidades': int(b['unidades']), 'dropout': float(b['dropout'])}
    print('config congelada:', hp, hp_fp, hp_lstm)
    return hp, hp_fp, hp_lstm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--buscar', action='store_true',
                    help='refaz a busca de hiperp')
    args = ap.parse_args()

    dados = {}
    for casa in ('HH113', 'HH115'):
        df = carregar(int(casa[2:]))
        _, _, multi = extrair_cenas(df)
        dados[casa] = (df, multi, construir_contexto(df, multi))

    janelas = {c: construir_janelas(d, m, k=20)[0] for c, (d, m, _) in dados.items()}

    hp, hp_fp, hp_lstm = HP, HP_FP, HP_LSTM
    if args.buscar:
        hp, hp_fp, hp_lstm = buscar([(c, d, m) for c, (d, m, _) in dados.items()],
                                    janelas)

    res = []
    for casa, (df, multi, ctx) in dados.items():
        bateria = [(Aleatorio(0), 1), (MaisPopular(), 1), (ContextPopular(), 1),
                   (UltimaCena(), 1), (Markov1(), 1), (FPGrowth(**hp_fp), 1),
                   (CCXGBoost(**hp), 1),
                   (LSTMJanela(janelas[casa], multi.t0.values, epocas=8, **hp_lstm), 7)]
        for mod, retreino in bateria:
            t = time.time()
            r = replay(df, multi, WARMUP[casa], mod, ctx=ctx, nome=casa,
                       retreino_dias=retreino)
            r['segundos'] = time.time() - t
            r['retreino_dias'] = retreino
            res.append(r)

    reg = pd.concat(res, ignore_index=True)
    os.makedirs(SAIDA, exist_ok=True)
    reg.to_csv(os.path.join(SAIDA, 'replay.csv'), index=False)
    print('\nregistros:', len(reg))

    tab = (reg.groupby(['casa', 'modelo'])
              .agg(n=('hit5', 'size'), HR1=('hit1', 'mean'), HR3=('hit3', 'mean'),
                   HR5=('hit5', 'mean'), MRR=('rr', 'mean'), NDCG5=('ndcg5', 'mean'),
                   teto=('alcancavel', 'mean'), seg=('segundos', 'first'))
              .reset_index())
    tab['HR5_norm'] = tab.HR5 / tab.teto
    print(tab.round(3).to_string(index=False))


if __name__ == '__main__':
    main()

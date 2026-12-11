"""
executar_ablacao — ablação do contexto e análises de sensibilidade.

Grava, em resultados/:
    ablacao_nivel1.csv   contexto, função de agregação do score, janela de treino, filtro
    ablacao_nivel2.csv   ε, retreino, τ, suporte mínimo, ordem da cadeia, min_sup
    sensibilidade_delta.csv   sensibilidade ao limiar δ das rajadas
    sensibilidade_lstm.csv    capacidade do LSTM (64 a 512 unidades)

Uso (ver README.md):
    python executar_ablacao.py
"""
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

import pandas as pd

import ablacao as A
from cenas import carregar, extrair_cenas, WARMUP
from replay import construir_contexto, replay
from modelos import LSTMJanela, construir_janelas

SAIDA = os.path.join(AQUI, 'resultados')
HP = dict(max_depth=7, n_estimators=300, learning_rate=0.05)   # CC-XGBoost congelado
DROPOUT = 0.1
CAPACIDADES = (64, 128, 256, 512)


def main():
    os.makedirs(SAIDA, exist_ok=True)

    dados = {}
    for casa in ('HH113', 'HH115'):
        df = carregar(int(casa[2:]))
        _, _, multi = extrair_cenas(df)
        dados[casa] = (df, multi, construir_contexto(df, multi))
    casas = [(c, d, m, x) for c, (d, m, x) in dados.items()]
    print('retreino das ablações:', A.RETREINO_ABL, 'dias')

    tab1 = A.executar(A.nivel1(casas, HP),
                      checkpoint=os.path.join(SAIDA, 'ablacao_nivel1.csv'))
    for grupo, ref in [('contexto', 'completo'), ('score', 'media'),
                       ('janela', '90d'), ('filtro', 'com_filtro')]:
        A.comparar(tab1, grupo, ref)

    tab2 = A.executar(A.nivel2(casas, HP),
                      checkpoint=os.path.join(SAIDA, 'ablacao_nivel2.csv'))
    for grupo, ref in [('eps', '1min'), ('retreino', '7d'), ('tau', '0.1'),
                       ('sup_min', '5'), ('ordem', 'alfabetica'),
                       ('min_sup', '0.05')]:
        A.comparar(tab2, grupo, ref)

    d = [A.sensibilidade_delta(c, dados[c][0], HP, deltas=(60, 120, 300))
         for c in dados]
    pd.concat(d).to_csv(os.path.join(SAIDA, 'sensibilidade_delta.csv'), index=False)

    linhas = []
    for u in CAPACIDADES:
        for casa, (df, multi, ctx) in dados.items():
            J = construir_janelas(df, multi, k=20)[0]
            t = time.time()
            r = replay(df, multi, WARMUP[casa],
                       LSTMJanela(J, multi.t0.values, unidades=u, dropout=DROPOUT,
                                  epocas=8),
                       ctx=ctx, nome=casa, retreino_dias=7, verbose=False)
            linhas.append(dict(casa=casa, unidades=u, dropout=DROPOUT,
                               HR1=r.hit1.mean(), HR3=r.hit3.mean(),
                               HR5=r.hit5.mean(), MRR=r.rr.mean(),
                               NDCG5=r.ndcg5.mean(), teto=r.alcancavel.mean(),
                               segundos=time.time() - t))
    sweep = pd.DataFrame(linhas)
    sweep['HR5_norm'] = sweep.HR5 / sweep.teto
    sweep.to_csv(os.path.join(SAIDA, 'sensibilidade_lstm.csv'), index=False)
    print(sweep.round(3).to_string(index=False))


if __name__ == '__main__':
    main()

"""
varreduras — sensibilidade ao limiar τ do catálogo e à janela do LSTM.

  tau     TAU ∈ {0.1, 0.2, 0.3, 0.4} para os 8 modelos
  janela  look-back do LSTM ∈ {10, 20, 40, 60} min, TAU = 0.1

São análises de sensibilidade. Os hiperparâmetros são os congelados no protocolo (modelos.py)
e o retreino é semanal em todos os braços (mesma convenção de ablacao.py).

Não altera cenas.py, replay.py nem modelos.py. A única adaptação, feita em tempo de
execução, é fazer os modelos de contagem casarem o histórico ao catálogo com o TAU do
braço: no código original esse corte é a constante 0.1, o que prejudicaria só as
baselines quando o replay julga acertos com outro TAU. Em TAU = 0.1 nada muda.

Uso:
    python varreduras.py --casa HH113
    python varreduras.py --casa HH115
    python varreduras.py --resumo
"""
import argparse
import glob
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

import numpy as np
import pandas as pd

DADOS = os.environ.get('CASAS_DIR',
                       os.path.join('dados', 'CASAS_HH_Single_Resident'))
SAIDA = os.environ.get('VARREDURAS_DIR',
                       os.path.join(AQUI, 'resultados', 'varreduras'))
REGS = os.path.join(SAIDA, 'registros')

TAUS = (0.1, 0.2, 0.3, 0.4)
JANELAS = (10, 20, 40, 60)
RETREINO = 7
HP_XGB = dict(max_depth=7, n_estimators=300, learning_rate=0.05)
HP_FP = dict(min_sup=0.05)
HP_LSTM = dict(unidades=512, dropout=0.1, epocas=8)
CONTAGEM = ('random', 'most_popular', 'context_popular', 'last_scene',
            'markov1', 'fp_growth')


def carregar(numero):
    """Mesma leitura de cenas.carregar, com o diretório configurável."""
    caminho = os.path.join(DADOS, f'hh{numero}', f'hh{numero}', f'hh{numero}.ann.txt')
    df = pd.read_csv(caminho, sep='\t', names=["timestamp", "sensor", "loc1", "loc2",
                                                "value", "sensor_type", "activity"])
    df['timestamp'] = pd.to_datetime(df.timestamp, format='mixed', errors='coerce')
    return df


def plano():
    """(modelo, tau, k)"""
    arms = [(m, t, 20) for m in CONTAGEM for t in TAUS]
    arms += [('cc_xgboost', t, 20) for t in TAUS]
    arms += [('lstm', t, 20) for t in TAUS]
    arms += [('lstm', 0.1, k) for k in JANELAS if k != 20]
    return arms


def caminho_reg(casa, modelo, tau, k):
    return os.path.join(REGS, f'{casa}__{modelo}__tau{tau}__k{k}.csv')


def rodar(casa):
    import replay as H
    import modelos as M
    from cenas import extrair_cenas, WARMUP

    os.makedirs(REGS, exist_ok=True)
    df = carregar(int(casa[2:]))
    _, _, multi = extrair_cenas(df)
    ctx = H.construir_contexto(df, multi)
    print(f'{casa}: {len(multi)} episódios multi', flush=True)
    janelas = {}

    for modelo, tau, k in plano():
        destino = caminho_reg(casa, modelo, tau, k)
        if os.path.exists(destino):
            continue
        H._PorCena._mapear.__defaults__ = (tau,)
        M.TAU = tau                                   

        if modelo == 'lstm':
            if k not in janelas:
                janelas[k] = M.construir_janelas(df, multi, k=k)[0]
            mod = M.LSTMJanela(janelas[k], multi.t0.values, **HP_LSTM)
        else:
            mod = {'random': lambda: H.Aleatorio(0),
                   'most_popular': H.MaisPopular,
                   'context_popular': M.ContextPopular,
                   'last_scene': M.UltimaCena,
                   'markov1': M.Markov1,
                   'fp_growth': lambda: M.FPGrowth(**HP_FP),
                   'cc_xgboost': lambda: M.CCXGBoost(**HP_XGB)}[modelo]()

        t = time.time()
        r = H.replay(df, multi, WARMUP[casa], mod, ctx=ctx, tau=tau,
                     retreino_dias=RETREINO, nome=casa, verbose=False)
        seg = time.time() - t
        r['tau'], r['k_janela'], r['segundos'] = tau, k, seg
        r.to_csv(destino + '.tmp', index=False)
        os.replace(destino + '.tmp', destino)
        print(f'{casa} {modelo:16s} tau={tau} k={k:2d}  HR@5={r.hit5.mean():.3f}  '
              f'teto={r.alcancavel.mean():.3f}  ({seg:.0f}s)', flush=True)
    print(f'{casa}: concluído', flush=True)


def resumir():
    linhas = []
    for f in sorted(glob.glob(os.path.join(REGS, '*.csv'))):
        r = pd.read_csv(f)
        teto = r.alcancavel.mean()
        linhas.append(dict(casa=r.casa.iloc[0], modelo=r.modelo.iloc[0],
                           tau=r.tau.iloc[0], k_janela=r.k_janela.iloc[0], n=len(r),
                           HR1=r.hit1.mean(), HR3=r.hit3.mean(), HR5=r.hit5.mean(),
                           MRR=r.rr.mean(), NDCG5=r.ndcg5.mean(), teto=teto,
                           norm=r.hit5.mean() / teto))
    t = pd.DataFrame(linhas)

    tau = t[t.k_janela == 20].sort_values(['casa', 'tau', 'HR5'],
                                          ascending=[True, True, False])
    tau.to_csv(os.path.join(SAIDA, 'varredura_tau.csv'), index=False)
    jan = t[(t.modelo == 'lstm') & (t.tau == 0.1)].sort_values(['casa', 'k_janela'])
    jan.to_csv(os.path.join(SAIDA, 'varredura_janela_lstm.csv'), index=False)

    for col in ('HR5', 'MRR', 'norm'):
        print(f'\n===== varredura de TAU — {col} =====')
        print(tau.pivot_table(index=['casa', 'modelo'], columns='tau', values=col)
                 .round(3).to_string())
    print('\n===== janela do LSTM =====')
    print(jan[['casa', 'k_janela', 'HR1', 'HR5', 'MRR', 'NDCG5', 'norm']]
          .round(3).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--casa', choices=['HH113', 'HH115'])
    ap.add_argument('--resumo', action='store_true')
    a = ap.parse_args()
    if a.casa:
        rodar(a.casa)
    if a.resumo:
        resumir()

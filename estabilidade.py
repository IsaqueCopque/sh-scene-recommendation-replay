"""
estabilidade — estabilidade temporal do desempenho ao longo do replay.

Fevereiro de 2012 é marcado porque é onde o mínimo mensal do teto cai (0,624) e
onde `L008` salta de ~10 para ~60 eventos/mês — duas evidências independentes do
mesmo evento de deriva.
"""

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
import matplotlib.pyplot as plt

DESTAQUE = '2012-02'          # mês do mínimo do teto no HH113
MIN_PONTOS_MES = 30          


# ====================================================== séries mensais
def serie_mensal(reg, casa, modelo='cc_xgboost', min_pontos=MIN_PONTOS_MES):
    r = reg[(reg.casa == casa) & (reg.modelo == modelo)].copy()
    r['mes'] = r.t0.dt.to_period('M')

    g = r.groupby('mes').agg(
        n=('hit5', 'size'),
        HR1=('hit1', 'mean'), HR5=('hit5', 'mean'), MRR=('rr', 'mean'),
        teto=('alcancavel', 'mean'),
        catalogo=('n_catalogo', 'mean'),
        candidatos=('n_candidatos', 'mean'),
    ).reset_index()

    g['norm'] = g.HR5 / g.teto
    g['aleatorio'] = 5.0 / g.candidatos  
    return g[g.n >= min_pontos].reset_index(drop=True)


def tendencia(serie, coluna='norm'):
    """Spearman entre o índice do mês e a métrica.
    """
    x = np.arange(len(serie))
    rho, p = stats.spearmanr(x, serie[coluna])
    return float(rho), float(p)


def tabela(reg, casa, modelo='cc_xgboost', destaque=DESTAQUE):
    s = serie_mensal(reg, casa, modelo)
    print(f'\n===== {casa} — {modelo}, série mensal =====')
    t = s.copy()
    t['mes'] = t.mes.astype(str)
    t['*'] = np.where(t.mes == destaque, '<<', '')
    print(t[['mes', 'n', 'HR5', 'teto', 'norm', 'MRR',
             'catalogo', 'aleatorio', '*']].round(3).to_string(index=False))

    for col, rotulo in [('HR5', 'HR@5 bruto'), ('norm', 'HR@5 / teto'),
                        ('teto', 'teto')]:
        rho, p = tendencia(s, col)
        marca = '' if p >= 0.05 else ('  <- tendência' if p < 0.05 else '')
        print(f'  Spearman {rotulo:12s}: rho = {rho:+.3f}   p = {p:.4f}{marca}')

    pior = s.loc[s.norm.idxmin()]
    melhor = s.loc[s.norm.idxmax()]
    print(f'  amplitude da razão: {s.norm.min():.3f} ({pior.mes}) a '
          f'{s.norm.max():.3f} ({melhor.mes})')
    return s


# ====================================================== figura
def figura(reg, casa, modelo='cc_xgboost', destaque=DESTAQUE, arquivo=None):
    """Dois painéis: as duas curvas no mesmo eixo, e a razão abaixo.
    """
    s = serie_mensal(reg, casa, modelo)
    x = np.arange(len(s))
    rot = [str(m) for m in s.mes]
    i_dest = [i for i, m in enumerate(rot) if m == destaque]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                 gridspec_kw={'height_ratios': [2, 1]})

    a1.fill_between(x, s.HR5, s.teto, alpha=.12, color='#555', lw=0)
    a1.plot(x, s.teto, '--', color='#444', lw=1.6, label='teto efetivo')
    a1.plot(x, s.HR5, '-o', color='#1f6feb', lw=2, ms=4, label=f'HR@5 — {modelo}')
    a1.plot(x, s.aleatorio, ':', color='#999', lw=1.2, label='aleatório (5/|C|)')
    a1.set_ylim(0, 1); a1.set_ylabel('HR@5')
    a1.legend(frameon=False, loc='upper left', fontsize=9)
    a1.set_title(f'{casa} — desempenho e teto ao longo do replay', loc='left')

    a2.plot(x, s.norm, '-o', color='#b8860b', lw=2, ms=4)
    a2.axhline(s.norm.mean(), color='#999', ls=':', lw=1)
    a2.set_ylim(0, 1); a2.set_ylabel('HR@5 / teto')
    a2.set_xticks(x); a2.set_xticklabels(rot, rotation=45, ha='right', fontsize=8)

    for i in i_dest:
        for ax in (a1, a2):
            ax.axvline(i, color='#c33', lw=1, alpha=.6)
        a1.annotate('deriva identificada\n(L008, mínimo do teto)',
                    xy=(i, s.teto.iloc[i]), xytext=(i + .4, .22),
                    fontsize=8, color='#c33',
                    arrowprops=dict(arrowstyle='->', color='#c33', lw=.9))

    for ax in (a1, a2):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.25, lw=.6)

    fig.tight_layout()
    if arquivo:
        fig.savefig(arquivo, dpi=160, bbox_inches='tight')
        print(f'figura salva: {arquivo}')
    return fig


def figura_modelos(reg, casa, modelos=('cc_xgboost', 'lstm', 'context_popular'),
                   arquivo=None):
    """Razão normalizada de vários modelos, para ver se a deriva é do SISTEMA ou
    de um modelo."""
    fig, ax = plt.subplots(figsize=(10, 4))
    cores = ['#1f6feb', '#d1495b', '#2a9d8f', '#b8860b', '#777']
    for c, m in zip(cores, modelos):
        s = serie_mensal(reg, casa, m)
        ax.plot(np.arange(len(s)), s.norm, '-o', lw=1.8, ms=3.5, color=c, label=m)
    rot = [str(m) for m in serie_mensal(reg, casa, modelos[0]).mes]
    ax.set_xticks(np.arange(len(rot)))
    ax.set_xticklabels(rot, rotation=45, ha='right', fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel('HR@5 / teto')
    ax.set_title(f'{casa} — razão normalizada por modelo', loc='left')
    ax.legend(frameon=False, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.25, lw=.6)
    fig.tight_layout()
    if arquivo:
        fig.savefig(arquivo, dpi=160, bbox_inches='tight')
        print(f'figura salva: {arquivo}')
    return fig


# ====================================================== relatório
def relatorio(reg, casas=('HH113', 'HH115'), modelo='cc_xgboost'):
    out = {}
    for casa in casas:
        out[casa] = tabela(reg, casa, modelo)
    return out

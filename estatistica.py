"""
estatistica — variabilidade e testes pareados sobre o registro do replay.

A unidade de análise são os pontos de decisão (2.024 no HH113 e 889 no HH115),
agregados por dia para formar amostras pareadas entre modelos.

  - UNIDADE PAREADA = o dia. Os pontos de decisão dentro de um mesmo dia não são
    independentes. Dias com poucos pontos são descartados por ruído.
  - WILCOXON PAREADO com correção de Holm
  - FRIEDMAN + NEMENYI para a comparação global entre modelos
  - Delta DE CLIFF como tamanho de efeito
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

METRICAS = ['hit1', 'hit3', 'hit5', 'rr', 'ap5', 'ndcg5']

# Nemenyi, alpha = 0.05 — q_alpha por número de modelos
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
       7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}


# ============================================================== preparação
def carregar_registros(caminho=os.path.join('resultados', 'replay.csv')):
    r = pd.read_csv(caminho)
    r['t0'] = pd.to_datetime(r.t0)
    return r


def agregar(reg, metrica='hit5', min_pontos=3, restringir=False):
    """Matriz dias × modelos com a média da métrica no dia.

    """
    r = reg[reg.alcancavel] if restringir else reg
    r = r.assign(dia=r.t0.dt.date)

    g = r.groupby(['casa', 'dia', 'modelo'])[metrica].agg(['mean', 'size'])
    n_dia = g['size'].groupby(level=['casa', 'dia']).min()
    dias_ok = n_dia[n_dia >= min_pontos].index

    piv = g['mean'].unstack('modelo')
    piv = piv.loc[piv.index.isin(dias_ok)].dropna()
    return piv


# ============================================================== descritivas
def bootstrap_ic(x, n_boot=10_000, alpha=0.05, rng=None):
    """IC percentílico da média, reamostrando as UNIDADES (dias)."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 100 * alpha / 2)), float(np.percentile(m, 100 * (1 - alpha / 2)))


def tabela_resumo(reg, metrica='hit5', min_pontos=3, restringir=False, n_boot=10_000):
    """
    `<metrica>`     — média por PONTO DE DECISÃO, sobre todos os pontos. É o número
                      reportado na tabela principal de resultados.
    `<metrica>_dia` — média das médias diárias, sobre os dias que sobrevivem ao
                      filtro `min_pontos`. É a estatística que os testes pareados usam.

    Elas divergem porque dias com mais pontos pesam mais na primeira e igual na
    segunda. 
    """
    piv = agregar(reg, metrica, min_pontos, restringir)
    r = reg[reg.alcancavel] if restringir else reg

    linhas = []
    for casa in piv.index.get_level_values('casa').unique():
        sub = piv.xs(casa, level='casa')
        teto = r[r.casa.eq(casa)].groupby('modelo').alcancavel.mean().iloc[0]
        for mod in sub.columns:
            pontos = r[(r.casa == casa) & (r.modelo == mod)][metrica]
            dias = sub[mod].values
            lo, hi = bootstrap_ic(dias, n_boot)
            linhas.append({'casa': casa, 'modelo': mod,
                           'n_pontos': len(pontos), 'n_dias': len(sub),
                           metrica: pontos.mean(),
                           metrica + '_dia': float(np.mean(dias)),
                           'ic_lo': lo, 'ic_hi': hi,
                           'teto': teto, 'norm': pontos.mean() / teto})
    t = pd.DataFrame(linhas).sort_values(['casa', metrica], ascending=[True, False])
    return t.reset_index(drop=True)


# ============================================================== efeito
def cliff_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    maior = (a[:, None] > b[None, :]).sum()
    menor = (a[:, None] < b[None, :]).sum()
    d = (maior - menor) / (len(a) * len(b))
    mag = ('desprezível' if abs(d) < .147 else 'pequeno' if abs(d) < .33
           else 'médio' if abs(d) < .474 else 'grande')
    return float(d), mag


# ============================================================== pareados
def holm(ps):
    ps = np.asarray(ps, float)
    ordem = np.argsort(ps)
    m = len(ps)
    aj = np.empty(m)
    corrente = 0.0
    for i, j in enumerate(ordem):
        corrente = max(corrente, (m - i) * ps[j])
        aj[j] = min(1.0, corrente)
    return aj


def wilcoxon_pares(reg, metrica='hit5', referencia=None, min_pontos=3,
                   restringir=False, nome=''):
    piv = agregar(reg, metrica, min_pontos, restringir)
    saida = []

    for casa in piv.index.get_level_values('casa').unique():
        sub = piv.xs(casa, level='casa')
        mods = list(sub.columns)
        pares = ([(referencia, m) for m in mods if m != referencia] if referencia
                 else [(a, b) for i, a in enumerate(mods) for b in mods[i + 1:]])

        linhas = []
        for a, b in pares:
            x, y = sub[a].values, sub[b].values
            dif = x - y
            if np.allclose(dif, 0):
                p, W = 1.0, np.nan
            else:
                W, p = stats.wilcoxon(x, y, zero_method='wilcox',
                                      alternative='two-sided')
            d, mag = cliff_delta(x, y)
            linhas.append({'casa': casa, 'A': a, 'B': b,
                           'media_A': x.mean(), 'media_B': y.mean(),
                           'dif': x.mean() - y.mean(), 'W': W, 'p': p,
                           'cliff': d, 'magnitude': mag})

        t = pd.DataFrame(linhas)
        t['p_holm'] = holm(t.p.values)
        t['sig'] = np.where(t.p_holm < .001, '***',
                   np.where(t.p_holm < .01, '**',
                   np.where(t.p_holm < .05, '*', 'ns')))
        saida.append(t)

    t = pd.concat(saida, ignore_index=True)
    alvo = 'alcançáveis' if restringir else 'todos os pontos'
    print(f'\n===== {nome} Wilcoxon pareado — {metrica}, {alvo}, '
          f'{len(piv)} dias =====')
    print(t.round(4).to_string(index=False))
    return t


# ============================================================== global
def friedman_nemenyi(reg, metrica='hit5', min_pontos=3, restringir=False, nome=''):
    piv = agregar(reg, metrica, min_pontos, restringir).dropna()
    mods = list(piv.columns)
    k, N = len(mods), len(piv)

    stat, p = stats.friedmanchisquare(*[piv[m].values for m in mods])

    # ranks por bloco: 1 = melhor
    ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
    q = Q05.get(k)
    cd = q * np.sqrt(k * (k + 1) / (6 * N)) if q else np.nan

    alvo = 'alcançáveis' if restringir else 'todos os pontos'
    print(f'\n===== {nome} Friedman — {metrica}, {alvo}, {k} modelos, {N} blocos =====')
    print(f'χ² = {stat:.2f}   p = {p:.3e}')
    print(f'diferença crítica de Nemenyi (α=0,05): {cd:.3f}')
    print('\nrank médio (menor = melhor):')
    print(ranks.round(3).to_string())

    print('\npares com diferença de rank acima da CD:')
    nomes = list(ranks.index)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            d = abs(ranks[a] - ranks[b])
            if d > cd:
                print(f'  {a:16s} vs {b:16s}  Δrank = {d:.3f}')
    return ranks, cd, (stat, p)


def diagrama_dc(ranks, cd, titulo='', arquivo=None):
    import matplotlib.pyplot as plt

    nomes = list(ranks.index)
    vals = ranks.values
    lo, hi = np.floor(vals.min()) - .5, np.ceil(vals.max()) + .5

    fig, ax = plt.subplots(figsize=(7, 1 + .35 * len(nomes)))
    ax.set_xlim(hi, lo); ax.set_ylim(-len(nomes) - 1, 1.5)
    ax.axis('off')

    ax.plot([lo, hi], [0, 0], 'k-', lw=1)
    for x in np.arange(np.ceil(lo), hi + .01, .5):
        ax.plot([x, x], [0, .12], 'k-', lw=1)
        if abs(x - round(x)) < 1e-9:
            ax.text(x, .2, f'{x:.0f}', ha='center', va='bottom', fontsize=8)

    for i, (nome, v) in enumerate(zip(nomes, vals)):
        y = -i - 1
        ax.plot([v, v], [0, y], 'k-', lw=.8)
        ax.plot([v, lo if i < len(nomes) / 2 else hi], [y, y], 'k-', lw=.8)
        ax.text(lo if i < len(nomes) / 2 else hi, y,
                f' {nome} ({v:.2f})',
                ha='right' if i < len(nomes) / 2 else 'left',
                va='center', fontsize=8)

    ax.plot([lo + .1, lo + .1 + cd], [.8, .8], 'k-', lw=2.5)
    ax.text(lo + .1 + cd / 2, .95, f'CD = {cd:.2f}', ha='center', fontsize=8)
    ax.set_title(titulo, fontsize=9)
    plt.tight_layout()
    if arquivo:
        plt.savefig(arquivo, dpi=200, bbox_inches='tight')
    return fig


# ============================================================== conveniência
def relatorio(reg, metrica='hit5', referencia='cc_xgboost', min_pontos=3):
    """Roda o conjunto completo, em todos os pontos e no subconjunto alcançável."""
    for restringir in (False, True):
        alvo = 'ALCANÇÁVEIS' if restringir else 'TODOS OS PONTOS'
        print(f'\n{"=" * 70}\n{alvo}\n{"=" * 70}')
        print(tabela_resumo(reg, metrica, min_pontos, restringir).round(4).to_string(index=False))
        wilcoxon_pares(reg, metrica, referencia, min_pontos, restringir)
        friedman_nemenyi(reg, metrica, min_pontos, restringir)

"""
ablacao — ablação e sensibilidade.
"""

import numpy as np
import pandas as pd

from cenas import TAU, SUP_MIN, WARMUP, extrair_cenas
from replay import (Recomendador, construir_contexto, replay,
                    EPSP, JANELA, MaisPopular)
from modelos import CCXGBoost, ContextPopular, FPGrowth

RETREINO_ABL = 7          # igual em TODOS os braços, inclusive a referência

JANELA_EXPANSIVA = 36_500


# ============================================================ visões do contexto
GRUPOS = {
    'temporal': lambda c: [x for x in c if x in
                           ('dow', 'hora', 'hora_sin', 'hora_cos', 'dow_sin', 'dow_cos')],
    'sensores': lambda c: [x for x in c if x.startswith('ctx_')],
    'estado':   lambda c: [x for x in c if x.startswith('act_')],
}

VISOES = {
    'completo':      ('temporal', 'sensores', 'estado'),
    'sem_estado':    ('temporal', 'sensores'),
    'sem_sensores':  ('temporal', 'estado'),
    'so_temporal':   ('temporal',),
}


class VisaoRestrita(Recomendador):
    """Esconde colunas do MODELO sem tirá-las do harness.
    """
    def __init__(self, base, cols):
        self.base, self.cols_vis = base, list(cols)
        self.nome = base.nome
        self.usa_verdade = base.usa_verdade

    def fit(self, X, Y_itens, t0s, canon):
        return self.base.fit(X[self.cols_vis], Y_itens, t0s, canon)

    def score(self, x, candidatos):
        return self.base.score(x, candidatos)

    def observar(self, t0, alvo):
        return self.base.observar(t0, alvo)


def cols_da_visao(ctx, visao):
    cols = list(ctx.columns)
    out = []
    for g in VISOES[visao]:
        out += GRUPOS[g](cols)
    return out


# ============================================================ variantes do modelo
class CCXGBoostScore(CCXGBoost):
    """Troca a agregação dos logs das probabilidades dos itens.

    `media`  — neutra ao tamanho da cena (a escolha adotada no replay principal)
    `soma`   — favorece cenas GRANDES: somar logs negativos penaliza cada item, mas
               a soma cresce em módulo com o tamanho, invertendo a preferência
    `minimo` — elo mais fraco: a cena vale o seu item menos provável
    """
    def __init__(self, modo='media', **hp):
        super().__init__(**hp)
        self.modo = modo

    def score(self, x, candidatos):
        p = self.prob_itens(x)
        f = {'media': np.mean, 'soma': np.sum, 'minimo': np.min}[self.modo]
        return np.array([f([np.log(max(p.get(i, EPSP), EPSP)) for i in c])
                         for c in candidatos])


class CCXGBoostOrdem(CCXGBoost):
    """Aleatoriza a ordem da cadeia de classificadores.
    A ordem alfabética é arbitrária
    """
    def __init__(self, seed=0, **hp):
        super().__init__(**hp)
        self.seed = seed

    def _ordenar(self, devs):
        rng = np.random.default_rng(self.seed)
        d = list(devs)
        rng.shuffle(d)
        return d


# ============================================================ execução de um braço
def braco(df, multi, casa, nome_braco, grupo, modelo, ctx,
          tau=TAU, sup_min=SUP_MIN, janela_dias=JANELA,
          filtro_ativas=True, retreino_dias=RETREINO_ABL, k=5):
    """Roda um replay e devolve uma linha de resumo."""
    r = replay(df, multi, WARMUP[casa], modelo, ctx=ctx, tau=tau, sup_min=sup_min,
               janela_dias=janela_dias, retreino_dias=retreino_dias,
               filtro_ativas=filtro_ativas, k=k, nome=casa, verbose=False)
    teto = r.alcancavel.mean()
    return dict(casa=casa, grupo=grupo, braco=nome_braco, modelo=modelo.nome,
                n=len(r), HR1=r.hit1.mean(), HR3=r.hit3.mean(), HR5=r.hit5.mean(),
                MRR=r.rr.mean(), NDCG5=r.ndcg5.mean(), teto=teto,
                norm=r.hit5.mean() / teto if teto else np.nan,
                filtrou=int(r.filtrou_alvo.sum()))


def executar(especificacoes, verbose=True, checkpoint=None, continuar=True):
    """Roda os braços, gravando a cada um.
    """
    import time, os
    feitos, linhas = set(), []
    if checkpoint and continuar and os.path.exists(checkpoint):
        ant = pd.read_csv(checkpoint)
        linhas = ant.to_dict('records')
        feitos = {(r['casa'], r['grupo'], r['braco']) for r in linhas
                  if not isinstance(r.get('erro'), str)}
        print(f'retomando de {checkpoint}: {len(feitos)} braços já concluídos\n')

    for i, e in enumerate(especificacoes, 1):
        chave = (e['casa'], e['grupo'], e['nome_braco'])
        if chave in feitos:
            if verbose:
                print(f'[{i:2d}/{len(especificacoes)}] {chave[0]} {chave[1]:14s} '
                      f'{chave[2]:22s} (pulado — já no checkpoint)')
            continue
        t = time.time()
        try:
            l = braco(**e)
            msg = (f'HR@5={l["HR5"]:.3f} teto={l["teto"]:.3f} norm={l["norm"]:.3f}')
        except Exception as exc:
            l = dict(casa=chave[0], grupo=chave[1], braco=chave[2],
                     modelo=getattr(e['modelo'], 'nome', '?'),
                     erro=f'{type(exc).__name__}: {exc}')
            msg = f'FALHOU — {l["erro"][:70]}'
        linhas.append(l)
        if checkpoint:
            pd.DataFrame(linhas).to_csv(checkpoint, index=False)
        if verbose:
            print(f'[{i:2d}/{len(especificacoes)}] {chave[0]} {chave[1]:14s} '
                  f'{chave[2]:22s} {msg}  ({time.time()-t:.0f}s)')

    t = pd.DataFrame(linhas)
    if 'erro' in t.columns and t.erro.notna().any():
        print(f'\n[ATENCÃO] {int(t.erro.notna().sum())} bracos falhou')
    return t


def comparar(tab, grupo, referencia):
    """Diferenças contra o braço de referência DENTRO do grupo, por casa."""
    g = tab[tab.grupo == grupo].copy()
    if 'erro' in g.columns:
        g = g[g.erro.isna()]
    if g.empty:
        print(f'\n===== {grupo}: nenhum braço concluido =====')
        return g
    for casa in g.casa.unique():
        ref = g[(g.casa == casa) & (g.braco == referencia)]
        if ref.empty:
            continue
        for col in ('HR5', 'MRR', 'norm'):
            g.loc[g.casa == casa, 'd_' + col] = (
                g.loc[g.casa == casa, col] - ref[col].iloc[0])
    print(f'\n===== {grupo} (referência: {referencia}) =====')
    print(g[['casa', 'braco', 'HR5', 'MRR', 'teto', 'norm',
             'd_HR5', 'd_MRR', 'd_norm']].round(3).to_string(index=False))
    return g


# ============================================================ nível 1 — ablações
def nivel1(casas, HP):
    """O que cada componente contribui. São as perguntas que o texto responde.
    """
    specs = []
    for casa, df, multi, ctx in casas:
        base = dict(df=df, multi=multi, casa=casa, ctx=ctx)

        # (a) contexto: o que cada bloco de features acrescenta
        for visao in VISOES:
            specs.append(dict(**base, grupo='contexto', nome_braco=visao,
                              modelo=VisaoRestrita(CCXGBoost(**HP),
                                                   cols_da_visao(ctx, visao))))

        # (b) função de score — a escolha travada é 'media'
        for modo in ('media', 'soma', 'minimo'):
            specs.append(dict(**base, grupo='score', nome_braco=modo,
                              modelo=CCXGBoostScore(modo=modo, **HP)))

        # (c) janela de treino: deslizante curta / deslizante travada / expansiva
        for rot, dias in [('30d', 30), ('90d', JANELA), ('expansiva', JANELA_EXPANSIVA)]:
            specs.append(dict(**base, grupo='janela', nome_braco=rot,
                              modelo=CCXGBoost(**HP), janela_dias=dias))

        # (d) filtro de cenas ativas. MUDA O TETO.
        for rot, on in [('com_filtro', True), ('sem_filtro', False)]:
            specs.append(dict(**base, grupo='filtro', nome_braco=rot,
                              modelo=CCXGBoost(**HP), filtro_ativas=on))
    return specs


# ============================================================ nível 2 — sensibilidade
def nivel2(casas, HP):
    """Invariância. Nada é re-escolhido a partir daqui."""
    specs = []
    for casa, df, multi, ctx in casas:
        base = dict(df=df, multi=multi, casa=casa)

        # (e) antecedência da leitura de contexto.
        for mins in (1, 2, 5):
            ctx_e = construir_contexto(df, multi, eps=pd.Timedelta(f'{mins}min'))
            specs.append(dict(**base, ctx=ctx_e, grupo='eps',
                              nome_braco=f'{mins}min', modelo=CCXGBoost(**HP)))

        # (f) frequência de retreino — custo contra desempenho
        for d in (1, 7, 30):
            specs.append(dict(**base, ctx=ctx, grupo='retreino',
                              nome_braco=f'{d}d', modelo=CCXGBoost(**HP),
                              retreino_dias=d))

        # (g) TAU — corte de fusão do catálogo. M
        for t in (0.1, 0.2, 0.3, 0.4):
            specs.append(dict(**base, ctx=ctx, grupo='tau', nome_braco=f'{t}',
                              modelo=CCXGBoost(**HP), tau=t))

        # (h) SUP_MIN — suporte mínimo para uma cena ser recomendável. MUDA O TETO.
        for s in (3, 5, 10):
            specs.append(dict(**base, ctx=ctx, grupo='sup_min', nome_braco=f'{s}',
                              modelo=CCXGBoost(**HP), sup_min=s))

        # (i) ordem da cadeia — alfabética contra três sementes aleatórias
        specs.append(dict(**base, ctx=ctx, grupo='ordem', nome_braco='alfabetica',
                          modelo=CCXGBoost(**HP)))
        for seed in (1, 2, 3):
            specs.append(dict(**base, ctx=ctx, grupo='ordem',
                              nome_braco=f'aleatoria_{seed}',
                              modelo=CCXGBoostOrdem(seed=seed, **HP)))

        # (j) min_sup do FP-Growth — a busca na grade foi degenerada, então a curva
        #     inteira é a resposta, não um valor escolhido
        for ms in (0.005, 0.01, 0.02, 0.05):
            specs.append(dict(**base, ctx=ctx, grupo='min_sup', nome_braco=f'{ms}',
                              modelo=FPGrowth(min_sup=ms)))
    return specs


# ============================================================ DELTA
def sensibilidade_delta(casa, df, HP, deltas=(60, 120, 300), modelos=None):
    """delta muda as RAJADAS, logo o gabarito, o catálogo, o teto e o número de pontos.
    """
    linhas = []
    for d in deltas:
        _, _, multi_d = extrair_cenas(df, delta=d)
        ctx_d = construir_contexto(df, multi_d)
        mods = modelos or [CCXGBoost(**HP), ContextPopular(), MaisPopular()]
        for m in mods:
            l = braco(df, multi_d, casa, f'delta={d}', 'delta', m, ctx_d)
            l['delta'] = d
            linhas.append(l)
            print(f'  {casa} δ={d:3d}s  {m.nome:16s} n={l["n"]:5d} '
                  f'HR@5={l["HR5"]:.3f} teto={l["teto"]:.3f} norm={l["norm"]:.3f}')
    t = pd.DataFrame(linhas)
    print(f'\n===== {casa} — ordenamento por delta =====')
    piv = t.pivot_table(index='modelo', columns='delta', values='norm')
    print(piv.round(3).to_string())
    print('\nordem em cada delta:')
    for d in piv.columns:
        print(f'  delta={d:3d}s: ' + ' > '.join(piv[d].sort_values(ascending=False).index))
    return t

"""
replay — executor do replay contrafactual prequential.

Percorre os pontos de decisão em ordem cronológica, pergunta ao modelo, registra
a resposta e só então entrega o episódio ao catálogo e ao treino. 

Decisões de projeto:
  - formulação: multi-rótulo + pontuação de cenas
  - score: média dos logs das probabilidades dos itens
  - contexto: dia, hora, sensores e estado corrente dos atuadores
  - retreino: janela deslizante de 90 dias, diário
  - filtro de cenas já ativas ligado

Tetos estruturais obtidos pelo oráculo:
  bruto   HH113 = 0,712  HH115 = 0,729   (catálogo sozinho)
  efetivo HH113 = 0,705  HH115 = 0,704   (com o filtro de cenas ativas)
"""

import numpy as np
import pandas as pd
from collections import Counter

from cenas import (TAU, SUP_MIN, MIN_N, TIPO_ATUADOR, WARMUP,
                   rotulos, atuadores_de, como_set, jaccard,
                   catalogo_inicial, _admitir)

EPS_CTX = pd.Timedelta('1min')   # antecedência da leitura de contexto
JANELA  = 90                     # dias — janela deslizante de treino
EPSP    = 1e-6                   # piso de probabilidade no log


# ============================================================ contexto
def construir_contexto(df, multi, eps=EPS_CTX, min_n=MIN_N):
    """Uma linha por episódio: dia, hora, sensores e estado corrente das luzes.

    Lê SEMPRE em t0 - eps. Nenhuma feature pode vir de t0 ou depois.
    """
    tq = (multi.t0 - eps).values.astype('datetime64[ns]').astype(np.int64)

    ctx = pd.DataFrame(index=multi.index)
    ctx['dow']  = multi.t0.dt.dayofweek.values
    ctx['hora'] = multi.t0.dt.hour.values
    # cíclica: 23h e 0h são vizinhos
    ctx['hora_sin'] = np.sin(2*np.pi*ctx.hora/24); ctx['hora_cos'] = np.cos(2*np.pi*ctx.hora/24)
    ctx['dow_sin']  = np.sin(2*np.pi*ctx.dow/7);   ctx['dow_cos']  = np.cos(2*np.pi*ctx.dow/7)

    MAP_BIN = {'ON': 1.0, 'OFF': 0.0, 'OPEN': 1.0, 'CLOSE': 0.0}
    atuadores = set(atuadores_de(df, min_n))

    for s, g in df.sort_values('timestamp').groupby('sensor'):
        vs  = g.value.astype(str).str.upper().str.strip()
        num = pd.to_numeric(vs, errors='coerce')
        v   = num.where(num.notna(), vs.map(MAP_BIN)).values.astype(float)
        if s in atuadores:
            v = (v >= 50).astype(float)          # 100/0 -> 1/0

        ts  = g.timestamp.values.astype('datetime64[ns]').astype(np.int64)
        j   = np.searchsorted(ts, tq, side='right') - 1
        val = np.where(j >= 0, v[np.clip(j, 0, len(v) - 1)], np.nan)
        ctx[('act_' if s in atuadores else 'ctx_') + s] = val

    return ctx


def estado_itens(x, atuadores, label):
    """Itens 'dispositivo=estado' vigentes agora — insumo do filtro de cenas ativas."""
    out = set()
    for s in atuadores:
        v = x.get('act_' + s, np.nan)
        if v == v:                                # not NaN
            out.add(f'{label[s]}=' + ('ON' if v >= 0.5 else 'OFF'))
    return frozenset(out)


# ==================================================== interface dos modelos
class Recomendador:
    """Interface mínima.

    fit(X, Y_itens, t0s, canon) — treina sobre os episódios da janela.
    `canon` é o catálogo vigente
    score(x, candidatos) — um valor por cena candidata
    observar(t0, alvo)   — gancho on-line, chamado APÓS o registro. Modelos que
        dependem do episódio imediatamente anterior (LastScene, Markov) usam isto,
        já que o retreino é diário e não por ponto.
    """
    nome = 'base'
    usa_verdade = False

    def fit(self, X, Y_itens, t0s, canon): pass
    def score(self, x, candidatos): raise NotImplementedError
    def observar(self, t0, alvo): pass


class MultiRotulo(Recomendador):
    """Prevê P(dispositivo=estado); pontua cada cena pela MÉDIA DOS LOGS.
    """
    def prob_itens(self, x): raise NotImplementedError

    def score(self, x, candidatos):
        p = self.prob_itens(x)
        return np.array([np.mean([np.log(max(p.get(i, EPSP), EPSP)) for i in c])
                         for c in candidatos])


class _PorCena(Recomendador):
    """Base dos modelos de contagem: mapeia instâncias -> índice no catálogo.
    """
    def _mapear(self, Y_itens, canon, tau=TAU):
        self.canon = list(canon)
        self._idx = {}
        for k, c in enumerate(self.canon):
            self._idx[c] = k
        alvo = []
        for y in Y_itens:
            d = [jaccard(y, c) for c in self.canon]
            j = int(np.argmin(d)) if d else -1
            alvo.append(j if d and d[j] <= tau else -1)
        return np.array(alvo)

    def _k(self, c):
        return self._idx.get(c, -1)


# ------------------------------------------- modelos triviais / validação
class Oraculo(Recomendador):
    """Trapaceia de propósito: prova que reproduz o teto efetivo."""
    nome = 'oraculo'
    usa_verdade = True
    def score(self, x, candidatos):
        alvo = x['_verdade']
        return np.array([1.0 if jaccard(alvo, c) <= TAU else 0.0 for c in candidatos])


class Aleatorio(Recomendador):
    nome = 'random'
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def score(self, x, candidatos): return self.rng.random(len(candidatos))


class MaisPopular(_PorCena):
    """Frequência da cena na janela, sem contexto nenhum."""
    nome = 'most_popular'
    def fit(self, X, Y_itens, t0s, canon):
        a = self._mapear(Y_itens, canon)
        self.cnt = Counter(a[a >= 0])
    def score(self, x, candidatos):
        return np.array([self.cnt.get(self._k(c), 0) for c in candidatos], dtype=float)


# ============================================================ harness
def metricas(rel, k=5):
    h = np.flatnonzero(rel[:k])
    if not len(h):
        return 0.0, 0.0, 0.0
    rr  = 1.0 / (h[0] + 1)
    ap  = float(np.mean([(i + 1) / (p + 1) for i, p in enumerate(h)]))
    dcg = sum(1 / np.log2(p + 2) for p in h)
    idl = sum(1 / np.log2(i + 2) for i in range(len(h)))
    return rr, ap, dcg / idl


def replay(df, multi, warmup_end, modelo, ctx=None, tau=TAU, sup_min=SUP_MIN,
           janela_dias=JANELA, retreino_dias=1, filtro_ativas=True,
           k=5, nome='', verbose=True):
    """Executa o replay prequential. Devolve um registro por ponto de decisão."""
    if ctx is None:
        ctx = construir_contexto(df, multi)

    label     = rotulos(df)
    atuadores = atuadores_de(df)

    multi = multi.sort_values('t0')
    ctx   = ctx.loc[multi.index]
    ctx_d = ctx.to_dict('index')

    canon, pendentes = catalogo_inicial(multi, warmup_end, tau, sup_min)

    warm = multi[multi.t0 <  warmup_end]
    aval = multi[multi.t0 >= warmup_end]

    hist_t = list(warm.t0)
    hist_s = [como_set(a) for a in warm.acoes]
    hist_i = list(warm.index)
    for t, s in zip(hist_t, hist_s):
        modelo.observar(t, s)                     

    ultimo_treino, reg = None, []

    for t0, acoes, idx in zip(aval.t0, aval.acoes, aval.index):
        alvo = como_set(acoes)
        x = dict(ctx_d[idx])
        x['_t0'] = t0                             
        if modelo.usa_verdade:
            x['_verdade'] = alvo                  # só o oráculo recebe

        # 1) retreino — apenas episódios ANTERIORES, dentro da janela deslizante
        if ultimo_treino is None or (t0 - ultimo_treino).days >= retreino_dias:
            corte = t0 - pd.Timedelta(days=janela_dias)
            sel = [n for n, tt in enumerate(hist_t) if tt >= corte]
            if sel:
                modelo.fit(ctx.loc[[hist_i[n] for n in sel]],
                           [hist_s[n] for n in sel],
                           [hist_t[n] for n in sel],
                           canon)
            ultimo_treino = t0

        # 2) candidatos: catálogo menos cenas já ativas
        ativo = estado_itens(x, atuadores, label)
        cand  = [c for c in canon if not (filtro_ativas and c <= ativo)]

        no_cat = any(jaccard(alvo, c) <= tau for c in canon)
        filtrou_alvo = no_cat and not any(jaccard(alvo, c) <= tau for c in cand)

        # 3) pontuar, ranquear, REGISTRAR
        if cand:
            sc  = np.asarray(modelo.score(x, cand), dtype=float)
            top = np.argsort(-sc, kind='stable')[:k]
            rel = np.array([jaccard(alvo, cand[j]) <= tau for j in top])
        else:
            rel = np.zeros(0, dtype=bool)

        rr, ap, ndcg = metricas(rel, k)
        rank = int(np.flatnonzero(rel)[0]) + 1 if rel.any() else np.inf

        reg.append(dict(casa=nome, modelo=modelo.nome, t0=t0, rank=rank,
                        hit1=bool(rel[:1].any()), hit3=bool(rel[:3].any()),
                        hit5=bool(rel[:5].any()), rr=rr, ap5=ap, ndcg5=ndcg,
                        n_catalogo=len(canon), n_candidatos=len(cand),
                        no_catalogo=no_cat, filtrou_alvo=filtrou_alvo,
                        alcancavel=bool(no_cat and not filtrou_alvo),
                        n_disp=len(acoes), dow=x['dow'], hora=x['hora']))

        # 4) SÓ DEPOIS: estado on-line, admissão no catálogo, histórico
        modelo.observar(t0, alvo)
        if not no_cat:
            _admitir(alvo, canon, pendentes, tau, sup_min)
        hist_t.append(t0); hist_s.append(alvo); hist_i.append(idx)

    r = pd.DataFrame(reg)
    if verbose:
        tb, te = r.no_catalogo.mean(), r.alcancavel.mean()
        print(f'{nome:6s} {modelo.nome:14s} HR@5={r.hit5.mean():.3f}  '
              f'MRR={r.rr.mean():.3f}  NDCG={r.ndcg5.mean():.3f}  '
              f'teto={tb:.3f}/{te:.3f}  HR@5/teto_ef={r.hit5.mean()/te:.3f}  '
              f'alvo filtrado={int(r.filtrou_alvo.sum())}')
    return r

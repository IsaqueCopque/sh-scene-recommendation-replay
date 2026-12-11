"""
modelos — modelos e baselines do replay.

Baselines:
    Aleatorio        piso absoluto                            (replay.py)
    MaisPopular      frequência da cena, sem contexto         (replay.py)
    ContextPopular   frequência condicionada a (dia, hora)
    UltimaCena       repetir o episódio anterior
    Markov1          transição de primeira ordem entre cenas

Modelos comparados:
    CCXGBoost        Classifier Chains sobre XGBoost, multi-rótulo (não sequencial)
    LSTMJanela       LSTM sobre janela de 20 leituras de 1 minuto (sequencial)
    FPGrowth         mineração de padrões frequentes condicionada ao contexto

Protocolo de hiperparâmetros:
    grade única para todas as casas, buscada exclusivamente dentro do warm-up,
    com partição cronológica interna 70/30, congelada antes do replay começar.
    Nada é ajustado olhando o período de avaliação.
"""

import numpy as np
import pandas as pd
from collections import Counter, defaultdict

from cenas import (TAU, SEC, MIN_N, jaccard, como_set, catalogo_inicial,
                   atuadores_de)
from replay import (Recomendador, MultiRotulo, _PorCena, EPSP,
                    construir_contexto, metricas)


# ====================================================== baselines de contagem
class ContextPopular(_PorCena):
    """Frequência da cena condicionada ao contexto temporal, com backoff.

    É a baseline que decide a alegação 'context-aware': ela isola exatamente o
    que o contexto acrescenta sobre popularidade pura. 
    Interpolação linear (Jelinek-Mercer)
    """
    nome = 'context_popular'

    def __init__(self, lam=(0.5, 0.3, 0.2)):
        self.lam = lam

    def fit(self, X, Y_itens, t0s, canon):
        a = self._mapear(Y_itens, canon)
        dow  = X['dow'].values.astype(int)
        hora = X['hora'].values.astype(int)

        self.c_dh, self.c_h, self.c_g = Counter(), Counter(), Counter()
        self.n_dh, self.n_h = Counter(), Counter()
        self.n_g = 0
        for k, d, h in zip(a, dow, hora):
            if k < 0:
                continue
            self.c_dh[(d, h, k)] += 1; self.n_dh[(d, h)] += 1
            self.c_h[(h, k)]     += 1; self.n_h[h]       += 1
            self.c_g[k]          += 1; self.n_g          += 1

    def score(self, x, candidatos):
        d, h = int(x['dow']), int(x['hora'])
        l1, l2, l3 = self.lam
        n_dh = self.n_dh.get((d, h), 0) or 1
        n_h  = self.n_h.get(h, 0) or 1
        n_g  = self.n_g or 1
        out = []
        for c in candidatos:
            k = self._k(c)
            out.append(l1 * self.c_dh.get((d, h, k), 0) / n_dh +
                       l2 * self.c_h.get((h, k), 0) / n_h +
                       l3 * self.c_g.get(k, 0) / n_g)
        return np.array(out)


class UltimaCena(_PorCena):
    """Repetir o episódio mais recente; empates resolvidos por recência."""
    nome = 'last_scene'

    def __init__(self, memoria=50):
        self.memoria = memoria
        self.recentes = []         

    def fit(self, X, Y_itens, t0s, canon):
        self._mapear([], canon)     

    def observar(self, t0, alvo):
        self.recentes.append(alvo)
        if len(self.recentes) > self.memoria:
            self.recentes.pop(0)

    def score(self, x, candidatos):
        out = []
        for c in candidatos:
            s = 0.0
            for i, r in enumerate(reversed(self.recentes)):
                if jaccard(r, c) <= TAU:
                    s = 1.0 / (i + 1)       
                    break
            out.append(s)
        return np.array(out)


class Markov1(_PorCena):
    """P(cena atual | cena anterior), com backoff para a marginal.
    Usa o gancho `observar` porque a cena anterior muda a cada ponto de decisão,
    não a cada retreino.
    """
    nome = 'markov1'

    def __init__(self, lam=0.7):
        self.lam = lam
        self.anterior = None

    def fit(self, X, Y_itens, t0s, canon):
        a = self._mapear(Y_itens, canon)
        self.trans = defaultdict(Counter)
        self.n_prev = Counter()
        self.marg, self.n_g = Counter(), 0
        for p, q in zip(a[:-1], a[1:]):
            if p >= 0 and q >= 0:
                self.trans[p][q] += 1
                self.n_prev[p]   += 1
        for q in a:
            if q >= 0:
                self.marg[q] += 1; self.n_g += 1

    def observar(self, t0, alvo):
        self.anterior = alvo

    def score(self, x, candidatos):
        p = self._k(self.anterior) if self.anterior is not None else -1
        np_ = self.n_prev.get(p, 0) or 1
        ng  = self.n_g or 1
        out = []
        for c in candidatos:
            k = self._k(c)
            out.append(self.lam * self.trans.get(p, {}).get(k, 0) / np_ +
                       (1 - self.lam) * self.marg.get(k, 0) / ng)
        return np.array(out)


# ====================================================== CC-XGBoost
class CCXGBoost(MultiRotulo):
    """Classifier Chains sobre XGBoost, multi-rótulo.

    A cadeia usa o rótulo VEDADEIRO dos dispositivos anteriores no treino e o
    rótulo PREDITO na inferência, como em Classifier Chains clássico. A odem é
    fixa (ordem alfabética do rótulo); a aleatorização da ordem é avaliada em ablacao.py.
    """
    nome = 'cc_xgboost'

    HP_PADRAO = dict(max_depth=5, n_estimators=200, learning_rate=0.1,
                     subsample=0.8, colsample_bytree=0.8,
                     tree_method='hist', n_jobs=4, verbosity=0)

    def __init__(self, **hp):
        self.hp = dict(self.HP_PADRAO); self.hp.update(hp)

    def _ordenar(self, devs):
        return devs

    def fit(self, X, Y_itens, t0s, canon=None):
        from xgboost import XGBClassifier

        self.cols = list(X.columns)
        Z = X.values.astype(float)

        devs = self._ordenar(sorted({i.rsplit('=', 1)[0] for y in Y_itens for i in y}))
        self.devs = devs

        Y = np.zeros((len(Y_itens), len(devs)), dtype=int)
        for r, y in enumerate(Y_itens):
            d = dict(i.rsplit('=', 1) for i in y)
            for j, dev in enumerate(devs):
                if dev in d:
                    Y[r, j] = 2 if d[dev] == 'ON' else 1

        self.modelos, self.const = [], []
        for j in range(len(devs)):
            yj = Y[:, j]
            cls = np.unique(yj)
            if len(cls) == 1:                     
                self.modelos.append(None); self.const.append(int(cls[0]))
            else:
                m = XGBClassifier(**self.hp)
                m.fit(Z, yj)
                self.modelos.append(m); self.const.append(None)
            Z = np.c_[Z, yj]                      
        return self

    def prob_itens(self, x):
        z = np.array([[float(x.get(c, np.nan)) for c in self.cols]])
        out = {}
        for j, dev in enumerate(self.devs):
            m, cst = self.modelos[j], self.const[j]
            p = np.zeros(3)
            if m is None:
                p[cst] = 1.0
                yhat = cst
            else:
                pr = m.predict_proba(z)[0]
                for i, cl in enumerate(m.classes_):
                    p[int(cl)] = pr[i]
                yhat = int(np.argmax(p))
            out[f'{dev}=OFF'] = max(p[1], EPSP)
            out[f'{dev}=ON']  = max(p[2], EPSP)
            z = np.c_[z, [[yhat]]]                 
        return out


# ============================================ busca de hiperparâmetros
GRADE_XGB  = [dict(max_depth=d, n_estimators=n, learning_rate=lr)
              for d in (3, 5, 7) for n in (100, 300) for lr in (0.05, 0.1)]


GRADE_FP   = [dict(min_sup=s) for s in (0.005, 0.01, 0.02, 0.05)]

GRADE_LSTM = [dict(unidades=u, dropout=d)
              for u in (32, 64, 128, 256, 512) for d in (0.1, 0.3)]


def buscar_hiperparametros(df, multi, warmup_end, grade=GRADE_XGB,
                           classe=CCXGBoost, fabrica=None,
                           frac_treino=0.7, k=5, nome=''):
    '''Grade avaliada SÓ no warm-up, com partição cronológica interna 70/30.

    O critério é HR@5 na partição de validação — a métrica da tarefa final, não
    uma proxy de classificação. O catálogo da validação vem apenas dos 70%
    iniciais, para não conhecer cenas do futuro nem dentro do warm-up.

    `fabrica(hp) -> modelo` pemite modelos que precisam de argumentos
    posicionais (o LSTM precisa das janelas). Sem ela, usa `classe(**hp)`.

    Nada aqui toca o período de replay.
    '''
    fabrica = fabrica or (lambda hp: classe(**hp))

    warm = multi[multi.t0 < warmup_end].sort_values('t0')
    corte = warm.t0.iloc[int(frac_treino * len(warm))]
    tr, va = warm[warm.t0 < corte], warm[warm.t0 >= corte]

    canon, _ = catalogo_inicial(warm, corte)
    ctx = construir_contexto(df, warm)

    Xtr = ctx.loc[tr.index]
    Ytr = [como_set(a) for a in tr.acoes]

    linhas = []
    for hp in grade:
        mod = fabrica(hp)
        mod.fit(Xtr, Ytr, list(tr.t0), canon)
        hits = []
        for idx, t0, acoes in zip(va.index, va.t0, va.acoes):
            alvo = como_set(acoes)
            x = ctx.loc[idx].to_dict()
            x['_t0'] = t0                     
            sc = mod.score(x, canon)
            top = np.argsort(-np.asarray(sc), kind='stable')[:k]
            hits.append(any(jaccard(alvo, canon[j]) <= TAU for j in top))
        linhas.append({**hp, 'hr5_val': float(np.mean(hits))})

    t = pd.DataFrame(linhas).sort_values('hr5_val', ascending=False)
    print(f'\n===== {nome} — busca no warm-up (treino {len(tr)} / val {len(va)}, '
          f'catálogo {len(canon)}) =====')
    print(t.round(4).to_string(index=False))

    if len(canon) < 10 or t.hr5_val.nunique() == 1:
        print('\nbusca degenerada: catálogo de tuning com '
              f'{len(canon)} cenas e {t.hr5_val.nunique()} valor != de HR@5.)')
    return t


def melhor_config(tabelas, chaves=None):
    t = pd.concat(tabelas)
    chaves = chaves or [c for c in t.columns if c != 'hr5_val']
    m = (t.groupby(chaves).hr5_val.mean()
           .sort_values(ascending=False).reset_index())
    print('\n--- média entre casas ---')
    print(m.round(4).to_string(index=False))
    return {c: m.iloc[0][c] for c in chaves}


# ======================================================================
# Sequencial — janela de tamanho fixo sobre a grade de 1 minuto
# ======================================================================

def construir_janelas(df, multi, k=20, passo_s=60, eps=None, min_n=MIN_N):
    '''Janela (n_episodios, k, n_features) da grade de 1 min antes de t0 - eps.
    '''
    from replay import EPS_CTX
    eps = EPS_CTX if eps is None else eps

    base = (multi.t0 - eps).values.astype('datetime64[ns]').astype(np.int64)
    offs = (np.arange(k)[::-1] * passo_s * SEC).astype(np.int64)
    tq   = (base[:, None] - offs[None, :]).ravel()          # (n*k,)

    MAP_BIN = {'ON': 1.0, 'OFF': 0.0, 'OPEN': 1.0, 'CLOSE': 0.0}
    atuadores = set(atuadores_de(df, min_n))

    cols, blocos = [], []
    for s, g in df.sort_values('timestamp').groupby('sensor'):
        vs  = g.value.astype(str).str.upper().str.strip()
        num = pd.to_numeric(vs, errors='coerce')
        v   = num.where(num.notna(), vs.map(MAP_BIN)).values.astype(np.float32)
        if s in atuadores:
            v = (v >= 50).astype(np.float32)

        ts = g.timestamp.values.astype('datetime64[ns]').astype(np.int64)
        j  = np.searchsorted(ts, tq, side='right') - 1
        val = np.where(j >= 0, v[np.clip(j, 0, len(v) - 1)], np.nan)
        blocos.append(val.reshape(len(base), k))
        cols.append(('act_' if s in atuadores else 'ctx_') + s)

    X = np.stack(blocos, axis=-1).astype(np.float32)        # (n, k, f)
    return X, cols


def _alvo_3classes(Y_itens, devs):
    '''Mesmo alvo do CC-XGBoost: 0 fora da cena, 1 na cena com OFF, 2 com ON.'''
    Y = np.zeros((len(Y_itens), len(devs), 3), dtype=np.float32)
    pos = {d: j for j, d in enumerate(devs)}
    for r, y in enumerate(Y_itens):
        d = dict(i.rsplit('=', 1) for i in y)
        for dev, j in pos.items():
            Y[r, j, 2 if d.get(dev) == 'ON' else 1 if dev in d else 0] = 1.0
    return Y


class LSTMJanela(MultiRotulo):
    '''LSTM sobre a janela de 20 min da grade de 1 minuto.

    Rede pequena de propóito: com janela deslizante de 90 dias o treino tem
    ~550 episódios no HH113. Qualquer coisa maior decora.

    `warm_start` reaproveita os pesos do retreino anterior — sem isso, 340
    retreinos diários reinicializando do zero são lentos e instáveis.
    '''
    nome = 'lstm'

    def __init__(self, janelas, t0s, unidades=64, dropout=0.2, epocas=8,
                 lote=32, lr=1e-3, warm_start=True, seed=42, verbose=0):
        self.jan = janelas
        self.pos = {pd.Timestamp(t).value: i for i, t in enumerate(t0s)}
        self.hp = dict(unidades=unidades, dropout=dropout, epocas=epocas,
                       lote=lote, lr=lr)
        self.warm_start, self.seed, self.verbose = warm_start, seed, verbose
        self.modelo = self.devs = self.mu = self.sd = None

    # ---- construção da rede -------------------------------------------
    def _construir(self, k, f, n_dev):
        import tensorflow as tf
        from tensorflow.keras import Sequential, layers
        tf.keras.utils.set_random_seed(self.seed)
        m = Sequential([
            layers.Input(shape=(k, f)),
            layers.LSTM(self.hp['unidades'], activation='tanh'),
            layers.Dropout(self.hp['dropout']),
            layers.Dense(n_dev * 3),
            layers.Reshape((n_dev, 3)),
            layers.Softmax(axis=-1),
        ])
        m.compile(optimizer=tf.keras.optimizers.Adam(self.hp['lr']),
                  loss='categorical_crossentropy')
        return m

    def _linhas(self, index_ou_t0s):
        idx = [self.pos[pd.Timestamp(t).value] for t in index_ou_t0s]
        return self.jan[idx]

    # ---- treino --------------------------------------------------------
    def fit(self, X, Y_itens, t0s, canon=None):
        Z = self._linhas(t0s)                                   # (n, k, f)

        # padronização ajustada somente na janela de treino
        self.mu = np.nanmean(Z, axis=(0, 1), keepdims=True)
        self.sd = np.nanstd(Z, axis=(0, 1), keepdims=True)
        self.sd[self.sd < 1e-6] = 1.0
        Zn = np.nan_to_num((Z - self.mu) / self.sd).astype(np.float32)

        devs = sorted({i.rsplit('=', 1)[0] for y in Y_itens for i in y})
        Y = _alvo_3classes(Y_itens, devs)

        # o vocabulário de dispositivos pode crescer entre retreinos
        if self.modelo is None or devs != self.devs or not self.warm_start:
            self.devs = devs
            self.modelo = self._construir(Zn.shape[1], Zn.shape[2], len(devs))

        self.modelo.fit(Zn, Y, epochs=self.hp['epocas'], batch_size=self.hp['lote'],
                        verbose=self.verbose, shuffle=True)
        return self

    # ---- inferência ----------------------------------------------------
    def prob_itens(self, x):
        Z = self._linhas([x['_t0']])
        Zn = np.nan_to_num((Z - self.mu) / self.sd).astype(np.float32)
        p = self.modelo.predict(Zn, verbose=0)[0]               # (n_dev, 3)
        out = {}
        for j, dev in enumerate(self.devs):
            out[f'{dev}=OFF'] = max(float(p[j, 1]), EPSP)
            out[f'{dev}=ON']  = max(float(p[j, 2]), EPSP)
        return out


# ======================================================================
# Mineração de padrões — FP-Growth
# ======================================================================
class FPGrowth(_PorCena):
    '''Mineração de padrões frequentes condicionada ao contexto.

    O algoritmo descrito no artigo filtra as interações por (dia, hora, sensores),
    aplica FP-Growth, ordena por suporte e tamanho do itemset, e devolve o
    primero. No replay o CONJUNTO DE CANDIDATOS JÁ É DADO  (é o catálogo),
    então a etapa de mineração se reduz a computar o suporte de cada candidato
    no recorte contextual.

    O desempate por tamanho do itemset reproduz a ordenação do Algoritmo 1.
    '''
    nome = 'fp_growth'

    def __init__(self, min_sup=0.02, peso_tamanho=1e-6):
        self.min_sup, self.peso_tamanho = min_sup, peso_tamanho

    def fit(self, X, Y_itens, t0s, canon):
        a = self._mapear(Y_itens, canon)
        dow  = X['dow'].values.astype(int)
        hora = X['hora'].values.astype(int)

        self.c_ctx, self.n_ctx = Counter(), Counter()
        self.c_g, self.n_g = Counter(), 0
        for k, d, h in zip(a, dow, hora):
            if k < 0:
                continue
            self.c_ctx[(d, h, k)] += 1; self.n_ctx[(d, h)] += 1
            self.c_g[k] += 1;           self.n_g += 1

    def score(self, x, candidatos):
        d, h = int(x['dow']), int(x['hora'])
        n_ctx = self.n_ctx.get((d, h), 0)
        n_g   = self.n_g or 1
        out = []
        for c in candidatos:
            k = self._k(c)
            sup = self.c_ctx.get((d, h, k), 0) / n_ctx if n_ctx else 0.0
            if sup < self.min_sup:                       # backoff para o global
                sup_g = self.c_g.get(k, 0) / n_g
                sup = sup_g if sup_g >= self.min_sup else 0.0
            out.append(sup + self.peso_tamanho * len(c))  # desempate por tamanho
        return np.array(out)

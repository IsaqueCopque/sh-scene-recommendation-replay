"""
cenas — leitura dos logs do CASAS, extração de cenas e catálogo candidato.

Reúne as funções que transformam o log bruto de uma casa em episódios de atuação
(rajadas de eventos de atuadores separadas por inatividade > DELTA), em cenas e no
catálogo de cenas canônicas (agrupamento por distância de Jaccard com corte TAU e
suporte mínimo SUP_MIN). Inclui também o teste de permutação que valida a
associação entre rajadas e atividades anotadas.

Uso pelos demais módulos:

    from cenas import *

Os dados do CASAS não são distribuídos aqui. Defina a variável de ambiente
CASAS_DIR com a pasta que contém hh113/, hh115/ etc. (ver README.md).
"""

import os
import numpy as np
import pandas as pd
from collections import Counter
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering

# ============================================================== parâmetros
DELTA        = 120          # s — limiar de inatividade que separa rajadas
MIN_DISP     = 2            # |D_S| mínimo para um episódio contar como cena
MIN_N        = 50           # transições mínimas para um atuador entrar no estudo
ROTULO_VAZIO = 'Other_Activity'

TAU, SUP_MIN = 0.1, 5       # catálogo: corte de Jaccard e suporte mínimo

# pasta com os dados do CASAS (hh113/hh113/hh113.ann.txt etc.)
DIR_DADOS = os.environ.get('CASAS_DIR', os.path.join('dados', 'CASAS_HH_Single_Resident'))

SEC          = 1_000_000_000
DIA          = 86_400 * SEC
GAP_INATIVO  = 3600 * SEC   # lacuna acima disso = coleta parada
N_PERM       = 10_000
K_DIAS       = 30
RNG          = np.random.default_rng(42)

TIPO_ATUADOR    = 'Control4-Light'      # ÚNICO tipo comandável da coleção
TIPOS_EVENTO    = ['Control4-Motion', 'Control4-MotionArea',
                   'Control4-Door', 'Control4-LightSensor']
TIPOS_PERIODICO = ['Control4-Temperature']

WARMUP = {'HH113': pd.Timestamp('2011-12-04'),   # fim da interrupção de coleta
          'HH115': pd.Timestamp('2011-11-01'),
          'HH117': pd.Timestamp('2011-10-01')}


# ============================================================== carregamento
def carregar(numero_dataset):
    caminho = os.path.join(DIR_DADOS, f'hh{numero_dataset}', f'hh{numero_dataset}',
                           f'hh{numero_dataset}.ann.txt')
    df = pd.read_csv(caminho, sep='\t',
                     names=["timestamp", "sensor", "loc1", "loc2", "value",
                            "sensor_type", "activity"])
    df['timestamp'] = pd.to_datetime(df.timestamp, format='mixed', errors='coerce')
    return df


# ====================================================== eventos e rótulos
def eventos_atuador(df, min_n=MIN_N):
    """Transições de atuador (luzes), ordenadas, com `gap` em segundos.

    Seleciona por sensor_type.
    Mantém só transições: repetir o mesmo estado não é ação do morador.
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df.timestamp, format='mixed', errors='coerce')

    n = df.groupby('sensor').timestamp.size()
    luzes = [s for s in df.loc[df.sensor_type.eq(TIPO_ATUADOR), 'sensor'].unique()
             if n[s] >= min_n]

    ev = df[df.sensor.isin(luzes)].sort_values('timestamp').copy()
    ev['estado'] = ev.value.astype(int).map({100: 'ON', 0: 'OFF'})
    ev = ev[ev.estado != ev.groupby('sensor').estado.shift()]
    ev['gap'] = ev.timestamp.diff().dt.total_seconds()
    return ev


def rotulos(df):
    dic = (df.groupby('sensor')
             .agg(loc1=('loc1', lambda s: s.mode().iat[0]),
                  loc2=('loc2', lambda s: s.mode().iat[0])).reset_index())

    def rot(r):
        p = [x for x in (r.loc1, r.loc2) if x != 'Ignore']
        if len(p) == 2 and p[1].startswith(p[0]):
            p = p[:1]                       
        return ('_'.join(p) + '_' + r.sensor) if p else r.sensor

    return dict(zip(dic.sensor, dic.apply(rot, axis=1)))


def atuadores_de(df, min_n=MIN_N):
    """IDs dos atuadores que entram no estudo."""
    n = df.groupby('sensor').timestamp.size()
    return sorted(s for s in df.loc[df.sensor_type.eq(TIPO_ATUADOR), 'sensor'].unique()
                  if n[s] >= min_n)


# ============================================================ triagem das rajadas
def perfil_e1(df, nome, deltas=(30, 60, 120, 300, 600)):
    ev = eventos_atuador(df)

    print(f'\n===== {nome} =====')
    print('atuadores          :', ev.sensor.nunique())
    print('span               :', ev.timestamp.min().date(), '->', ev.timestamp.max().date())
    print('transições         :', len(ev))

    cov = (ev.assign(data=ev.timestamp.dt.date, mes=ev.timestamp.dt.to_period('M'))
             .groupby('mes')['data'].nunique())
    print('meses com >=28 dias:', (cov >= 28).sum(), 'de', len(cov))
    print(cov.to_string())

    for d in deltas:
        b  = (ev.gap > d).cumsum()
        nd = ev.groupby(b).sensor.nunique()
        print(f'delta={d:4d}s  rajadas={len(nd):6d}  multi={(nd>=2).sum():5d} '
              f'({(nd>=2).mean():5.1%})  ações_multi={nd[nd>=2].sum():6d}')

    b = (ev.gap > DELTA).cumsum()
    g = ev.groupby(b)
    nd  = g.sensor.nunique()
    dur = (g.timestamp.max() - g.timestamp.min()).dt.total_seconds()
    m   = nd >= MIN_DISP
    chave = g.apply(lambda x: frozenset(x.groupby('sensor').estado.last().items()))

    print('\n|D_S| :', nd[m].value_counts().sort_index().to_dict())
    print('dur   :', dur[m].describe(percentiles=[.5, .9, .99]).round(1).to_dict())
    print('conjuntos distintos:', chave[m].nunique())
    print('ações single / multi:', (nd[~m]).sum(), '/', nd[m].sum())


# ==================================================== episódios e cenas
def extrair_cenas(df, delta=DELTA, min_disp=MIN_DISP, usar_rotulos=True):
    """
    Devolve (ev, cenas, multi). `multi` é o gabarito do replay.
    """
    ev  = eventos_atuador(df)
    lab = rotulos(df) if usar_rotulos else {s: s for s in ev.sensor.unique()}

    ev = ev.copy()
    ev['burst_id'] = (ev.gap > delta).cumsum()
    g = ev.groupby('burst_id')

    cenas = pd.DataFrame({
        't0':     g.timestamp.min(),
        't1':     g.timestamp.max(),
        'n_ev':   g.sensor.size(),
        'n_disp': g.sensor.nunique(),
    })
    cenas['acoes'] = g.apply(
        lambda x: {lab[s]: e for s, e in x.groupby('sensor').estado.last().items()})
    cenas['dur_s'] = (cenas.t1 - cenas.t0).dt.total_seconds()
    cenas['dia']   = cenas.t0.dt.day_name()
    cenas['hora']  = cenas.t0.dt.hour
    cenas['chave'] = cenas.acoes.apply(lambda d: frozenset(d.items()))

    multi = cenas[cenas.n_disp >= min_disp].copy()
    return ev, cenas, multi


def diag_delta(ev, deltas=(120, 300, 600), nome=''):
    """Durações por delta e contagem de fusão — justificativa de delta = 120 s."""
    rot, linhas = {}, []
    for d in deltas:
        b = (ev.gap > d).cumsum()
        g = ev.groupby(b)
        nd  = g.sensor.nunique()
        dur = (g.timestamp.max() - g.timestamp.min()).dt.total_seconds()
        m   = nd >= MIN_DISP
        rot[d] = b
        q = dur[m].quantile([.5, .75, .9, .95, .99])
        linhas.append({'δ': d, 'multi': int(m.sum()),
                       'p50': q[.5], 'p75': q[.75], 'p90': q[.9],
                       'p95': q[.95], 'p99': q[.99], 'max': dur[m].max(),
                       '>5min': int((dur[m] > 300).sum()),
                       '>10min': int((dur[m] > 600).sum())})

    print(f'\n===== {nome} — duração dos episódios multi (s) =====')
    print(pd.DataFrame(linhas).set_index('δ').round(1).to_string())

    base = deltas[0]
    for d in deltas[1:]:
        comp = (pd.DataFrame({'base': rot[base], 'alvo': rot[d]})
                  .groupby('alvo').base.nunique())
        print(f'delta={d}s absorve ≥2 episódios de delta={base}s: '
              f'{(comp >= 2).sum()} de {len(comp)} ({(comp >= 2).mean():.1%})  '
              f'| absorvidos: {comp.value_counts().sort_index().head(5).to_dict()}')


# ============================================== cobertura temporal
def cobertura_sensor(df, sensor, gap_h_min=24):
    t = df[df.sensor.eq(sensor)].sort_values('timestamp').copy()
    t['v'] = pd.to_numeric(t.value, errors='coerce')

    cov = (t.assign(mes=t.timestamp.dt.to_period('M'))
             .groupby('mes')
             .agg(dias=('timestamp', lambda s: s.dt.date.nunique()),
                  registros=('timestamp', 'size'),
                  v_media=('v', 'mean')))
    cov['dias_no_mes'] = cov.index.days_in_month
    print(cov.round(1).to_string())

    t['gap_h'] = t.timestamp.diff().dt.total_seconds() / 3600
    lac = t[t.gap_h > gap_h_min].copy()
    lac['inicio'] = t.timestamp.shift().loc[lac.index]
    print(f'\n--- lacunas > {gap_h_min}h ---')
    print(lac[['inicio', 'timestamp', 'gap_h']]
            .rename(columns={'timestamp': 'retomada'})
            .assign(gap_dias=lambda d: (d.gap_h / 24).round(1))
            .drop(columns='gap_h').to_string(index=False))

    g = t.gap_h[t.gap_h <= gap_h_min]
    print('\nintervalo entre leituras (h):',
          g.describe(percentiles=[.5, .9, .95, .99]).round(2).to_dict())
    return cov


def maior_lacuna_por_sensor(df, excluir_tipo=TIPO_ATUADOR, top=15):
    ctx = df[~df.sensor_type.eq(excluir_tipo)].sort_values('timestamp')
    ml = ctx.groupby('sensor').timestamp.apply(lambda s: s.diff().max())
    return ml.sort_values(ascending=False).head(top)


# ================================================ permutação
def construir_estrutura(df, rotulo_vazio=ROTULO_VAZIO, excluir_tipos=None):
    """Função-degrau de atividade + intervalos sem coleta.

    excluir_tipos=['Control4-Light'] produz o teste de robustez (sem circularidade).
    """
    d = df if not excluir_tipos else df[~df.sensor_type.isin(excluir_tipos)]
    d = d.sort_values('timestamp')

    ts  = d.timestamp.values.astype('datetime64[ns]').astype(np.int64)
    lab = pd.Series(d.activity.values).ffill().fillna('Unknown').values

    muda      = np.r_[True, lab[1:] != lab[:-1]]
    seg_ini   = ts[muda]
    seg_lab   = lab[muda]
    fronteira = seg_ini[1:]
    nomeado   = (seg_lab != rotulo_vazio) & (seg_lab != 'Unknown')

    gaps = np.diff(ts)
    i    = np.where(gaps > GAP_INATIVO)[0]
    inativos = np.c_[ts[i], ts[i + 1]] if len(i) else np.empty((0, 2), np.int64)

    return dict(seg_ini=seg_ini, seg_lab=seg_lab, nomeado=nomeado,
                fronteira=fronteira, inativos=inativos,
                t_min=ts[0], t_max=ts[-1])


def seg_de(est, t):
    return np.searchsorted(est['seg_ini'], t, side='right') - 1


def contida(est, a, b):
    return seg_de(est, a) == seg_de(est, b)


def dist_fronteira(est, t):
    f = est['fronteira']
    j = np.searchsorted(f, t)
    INF = np.iinfo(np.int64).max
    ant = np.where(j > 0,      t - f[np.clip(j - 1, 0, len(f) - 1)], INF)
    pos = np.where(j < len(f), f[np.clip(j, 0, len(f) - 1)] - t,     INF)
    return np.minimum(ant, pos) / SEC


def valido(est, a, b):
    ok = (a >= est['t_min']) & (b <= est['t_max'])
    inat = est['inativos']
    if len(inat):
        j = np.searchsorted(inat[:, 0], b, side='right') - 1
        toca = (j >= 0) & (inat[np.clip(j, 0, len(inat) - 1), 1] > a)
        ok &= ~toca
    return ok


def estatisticas(est, a, b):
    c   = contida(est, a, b)
    s0  = seg_de(est, a)
    nom = est['nomeado'][np.clip(s0, 0, len(est['nomeado']) - 1)]
    return {'contencao_bruta':   c.mean(),
            'contencao_nomeada': c[nom].mean() if nom.any() else np.nan,
            'n_nomeadas':        int(nom.sum()),
            'dist_mediana_s':    float(np.median(dist_fronteira(est, a)))}


def nulo_deslocamento(est, a, b, n_perm=N_PERM, k_dias=K_DIAS, rng=RNG):
    linhas = []
    for _ in range(n_perm):
        k = rng.integers(1, k_dias + 1, size=len(a)) * rng.choice([-1, 1], size=len(a))
        aa, bb = a + k * DIA, b + k * DIA
        ok = valido(est, aa, bb)
        for _ in range(20):
            if ok.all():
                break
            m  = ~ok
            k2 = rng.integers(1, k_dias + 1, size=m.sum()) * rng.choice([-1, 1], size=m.sum())
            aa[m], bb[m] = a[m] + k2 * DIA, b[m] + k2 * DIA
            ok = valido(est, aa, bb)
        linhas.append({**estatisticas(est, aa[ok], bb[ok]), 'n_validos': int(ok.sum())})
    return pd.DataFrame(linhas)


def p_empirico(obs, nulo):
    n = len(nulo)
    p_sup = (np.sum(nulo >= obs) + 1) / (n + 1)
    p_inf = (np.sum(nulo <= obs) + 1) / (n + 1)
    return min(1.0, 2 * min(p_sup, p_inf)), ('acima' if p_sup < p_inf else 'abaixo')


def teste_permutacao(df, multi, nome='', excluir_tipos=None, n_perm=N_PERM):
    est = construir_estrutura(df, excluir_tipos=excluir_tipos)
    a = multi.t0.values.astype('datetime64[ns]').astype(np.int64)
    b = multi.t1.values.astype('datetime64[ns]').astype(np.int64)

    ok = valido(est, a, b)
    a, b = a[ok], b[ok]

    obs  = estatisticas(est, a, b)
    nulo = nulo_deslocamento(est, a, b, n_perm=n_perm)

    print(f'\n===== {nome} =====')
    print(f'episódios: {len(a)}  ({(~ok).sum()} descartados por lacuna de coleta)')
    print(f'segmentos: {len(est["seg_ini"])} | transições: {len(est["fronteira"])} '
          f'| lacunas >1h: {len(est["inativos"])}')

    for met, rot in [('contencao_bruta',   'contenção (bruta)'),
                     ('contencao_nomeada', 'contenção (só rótulos nomeados)'),
                     ('dist_mediana_s',    'distância mediana à transição (s)')]:
        o  = obs[met]
        nd = nulo[met].dropna().values
        p, lado = p_empirico(o, nd)
        lo, hi = np.percentile(nd, [2.5, 97.5])
        print(f'{rot:36s} obs={o:9.3f}  nulo={nd.mean():9.3f} '
              f'[{lo:.3f}, {hi:.3f}]  {lado} do acaso  p={p:.5f}')
    return obs, nulo


# ==================================================== catálogo
def como_set(acoes):
    """dict {dispositivo: estado} -> frozenset {'dispositivo=estado'}"""
    return frozenset(f'{k}={v}' for k, v in acoes.items())


def jaccard(a, b):
    return 1 - len(a & b) / len(a | b) if (a | b) else 1.0


def voto_maioria(membros):
    """Conjunto canônico do cluster: itens presentes em >=50% dos membros."""
    c, n = Counter(), len(membros)
    for m in membros:
        c.update(m)
    return frozenset(i for i, k in c.items() if k / n >= 0.5)


def vetorizar(series_acoes, vocab=None):
    if vocab is None:
        vocab = sorted({f'{k}={v}' for d in series_acoes for k, v in d.items()})
    idx = {it: i for i, it in enumerate(vocab)}
    X = np.zeros((len(series_acoes), len(vocab)), dtype=bool)
    for r, d in enumerate(series_acoes):
        for k, v in d.items():
            X[r, idx[f'{k}={v}']] = True
    return X, vocab


def _agrupar(D, tau):
    """AgglomerativeClustering compatível com sklearn <1.2 (affinity=) e >=1.2."""
    try:
        return AgglomerativeClustering(n_clusters=None, distance_threshold=tau,
                                       metric='precomputed', linkage='average').fit(D)
    except TypeError:
        return AgglomerativeClustering(n_clusters=None, distance_threshold=tau,
                                       affinity='precomputed', linkage='average').fit(D)


def catalogo_inicial(multi, warmup_end, tau=TAU, sup_min=SUP_MIN):
    """Catálogo do warm-up + clusters que ainda NÃO atingiram suporte.

    Os pendentes carregam os membros do warm-up: um conjunto visto 4 vezes
    antes do replay não pode recomeçar a contagem do zero.
    """
    warm = multi[multi.t0 < warmup_end]
    sets = [como_set(d) for d in warm.acoes]

    Xw, vocab = vetorizar(warm.acoes.tolist())
    assert Xw.sum(1).min() >= 2, 'instância com menos de 2 itens no warm-up'
    D  = squareform(pdist(Xw, metric='jaccard'))
    cl = _agrupar(D, tau)

    canon, pendentes = [], []
    for c in np.unique(cl.labels_):
        membros = [s for s, l in zip(sets, cl.labels_) if l == c]
        if len(membros) >= sup_min:
            itens = voto_maioria(membros)
            if itens:
                canon.append(itens)
        else:
            pendentes.append(membros)
    return canon, pendentes


def catalogo_sweep(multi, warmup_end, taus=(0.1, 0.2, 0.3, 0.4),
                   sup_min=SUP_MIN, nome=''):
    warm = multi[multi.t0 <  warmup_end]
    aval = multi[multi.t0 >= warmup_end]
    Xw, vocab = vetorizar(warm.acoes.tolist())
    D = squareform(pdist(Xw, metric='jaccard'))

    linhas = []
    for tau in taus:
        cl = _agrupar(D, tau)
        canon, sup = [], 0
        for c in np.unique(cl.labels_):
            memb  = Xw[cl.labels_ == c]
            itens = {vocab[j] for j in np.where(memb.mean(0) >= 0.5)[0]}
            if itens and len(memb) >= sup_min:
                canon.append(frozenset(itens)); sup += len(memb)

        cob_aval = np.mean([any(jaccard(como_set(d), s) <= tau for s in canon)
                            for d in aval.acoes]) if canon else 0.0

        linhas.append({'TAU': tau, 'clusters': cl.n_clusters_, 'catalogo': len(canon),
                       'cob_warmup': sup / len(warm), 'cob_replay': cob_aval,
                       'baseline_HR@5': 5 / len(canon) if canon else np.nan})

    print(f'\n===== {nome} — catálogo (warm-up: {len(warm)}, replay: {len(aval)}) =====')
    print(pd.DataFrame(linhas).set_index('TAU').round(3).to_string())
    return pd.DataFrame(linhas)


def _admitir(alvo, canon, pendentes, tau, sup_min):
    """Admissão incremental. Chamar SEMPRE depois de contabilizar o acerto."""
    for p in pendentes:
        if jaccard(alvo, p[0]) <= tau:
            p.append(alvo)
            if len(p) >= sup_min:
                it = voto_maioria(p)
                if it:
                    canon.append(it)
                pendentes.remove(p)
            return
    pendentes.append([alvo])


def oraculo(multi, warmup_end, tau=TAU, sup_min=SUP_MIN, nome=''):
    """Teto do replay sob admissão incremental. Nenhum modelo pode superá-lo."""
    canon, pendentes = catalogo_inicial(multi, warmup_end, tau, sup_min)
    cat0 = len(canon)

    aval = multi[multi.t0 >= warmup_end].sort_values('t0')
    reg = []

    for t0, acoes in zip(aval.t0, aval.acoes):
        s = como_set(acoes)
        hit = any(jaccard(s, c) <= tau for c in canon)   
        if not hit:                                      
            _admitir(s, canon, pendentes, tau, sup_min)
        reg.append({'t0': t0, 'hit': hit, 'catalogo': len(canon)})

    reg = pd.DataFrame(reg)
    print(f'\n===== {nome} — oráculo do replay =====')
    print(f'pontos de decisão      : {len(reg)}')
    print(f'catálogo inicial/final : {cat0} -> {reg.catalogo.iloc[-1]}')
    print(f'TETO (HR@5 máximo)     : {reg.hit.mean():.3f}')

    mensal = (reg.assign(mes=reg.t0.dt.to_period('M'))
                 .groupby('mes')
                 .agg(n=('hit', 'size'), teto=('hit', 'mean'),
                      catalogo=('catalogo', 'last')))
    print(mensal.round(3).to_string())
    return reg


def catalogo_final(multi, warmup_end, tau=TAU, sup_min=SUP_MIN):
    """Catálogo ao fim do replay (uso descritivo: tabela cena x atividade)."""
    canon, pendentes = catalogo_inicial(multi, warmup_end, tau, sup_min)
    for acoes in multi[multi.t0 >= warmup_end].sort_values('t0').acoes:
        s = como_set(acoes)
        if not any(jaccard(s, c) <= tau for c in canon):
            _admitir(s, canon, pendentes, tau, sup_min)
    return canon


# ============================================ cena x atividade
def atividade_em(est, t_ns):
    i = np.clip(seg_de(est, t_ns), 0, len(est['seg_lab']) - 1)
    return est['seg_lab'][i]


def tabela_cena_atividade(df, multi, warmup_end, tau=TAU, top=15,
                          n_min=15, rotulo_vazio=ROTULO_VAZIO, nome=''):
    canon = catalogo_final(multi, warmup_end, tau)
    est   = construir_estrutura(df, excluir_tipos=[TIPO_ATUADOR])

    t0 = multi.t0.values.astype('datetime64[ns]').astype(np.int64)
    t1 = multi.t1.values.astype('datetime64[ns]').astype(np.int64)
    antes  = atividade_em(est, t0 - 1 * SEC)
    depois = atividade_em(est, t1 + 1 * SEC)

    def atribuir(acoes):
        s = como_set(acoes)
        d = [jaccard(s, c) for c in canon]
        j = int(np.argmin(d))
        return j if d[j] <= tau else -1

    inst = pd.DataFrame({'cena': [atribuir(a) for a in multi.acoes],
                         'antes': antes, 'depois': depois})
    base = inst.depois.value_counts(normalize=True)

    linhas = []
    for j, g in inst[inst.cena >= 0].groupby('cena'):
        par = g.groupby(['antes', 'depois']).size().sort_values(ascending=False)
        (a_top, d_top), n_par = par.index[0], par.iloc[0]
        vc = g.depois.value_counts(normalize=True)
        dom_act, dom_share = vc.index[0], vc.iloc[0]
        linhas.append({'cena': ' + '.join(sorted(canon[j])), 'n': len(g),
                       'transicao': f'{a_top} → {d_top}', 'share_par': n_par / len(g),
                       'destino': dom_act, 'pureza': dom_share,
                       'lift': dom_share / base.get(dom_act, np.nan),
                       'nomeada': dom_act != rotulo_vazio})

    t = pd.DataFrame(linhas).sort_values('n', ascending=False).reset_index(drop=True)

    print(f'\n===== {nome} — cenas do catálogo x atividade anotada =====')
    print(f'instâncias atribuídas: {(inst.cena >= 0).sum()} de {len(inst)} '
          f'({(inst.cena >= 0).mean():.1%}) | catálogo: {len(canon)}')
    print(f'cenas com destino nomeado: {t.nomeada.sum()} de {len(t)}')
    print(f'pureza mediana (top {top}): {t.head(top).pureza.median():.2f} | '
          f'lift mediano: {t.head(top).lift.median():.2f}\n')
    print(t.head(top).drop(columns='nomeada').round(2).to_string(index=False))

    tn = t[t.nomeada & t.n.ge(n_min)]
    print(f'\n--- destino nomeado e n >= {n_min} (tabela do artigo) ---')
    print(tn.drop(columns='nomeada').round(2).to_string(index=False))

    fam = (t[t.nomeada].groupby('destino')
             .agg(cenas=('n', 'size'), episodios=('n', 'sum'),
                  lift_min=('lift', 'min'), lift_max=('lift', 'max'))
             .sort_values('episodios', ascending=False))
    print('\n--- famílias de destino ---')
    print(fam.round(1).to_string())
    return t

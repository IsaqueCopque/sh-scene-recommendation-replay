"""
exportar_catalogo — exporta o catálogo de cenas e os pontos de decisão em CSV.

Durante o replay (replay.py) o catálogo e os pontos de decisão existem apenas em
memória. Este script refaz, sem nenhum modelo, exatamente a mesma evolução do
catálogo e grava:

    resultados/catalogo_HH113.csv, catalogo_HH115.csv
        uma linha por cena canônica que já esteve no catálogo:
        cena_id, itens, n_itens, origem ('warmup' ou 'replay'), admitida_em,
        suporte_admissao, execucoes_replay

    resultados/pontos_decisao_HH113.csv, pontos_decisao_HH115.csv
        uma linha por ponto de decisão do replay (a cena realmente executada):
        casa, t0, n_disp, acoes, cena_id, distancia_jaccard, no_catalogo,
        filtrou_alvo, alcancavel, n_catalogo, n_candidatos

Como reconstruir o catálogo vigente em um ponto de decisão t: uma cena está
disponível se origem == 'warmup' ou admitida_em < t. Uma cena admitida em t0 só
passa a valer a partir do ponto seguinte (o acerto é contabilizado antes da
admissão).

`cena_id` é a cena do catálogo mais próxima da cena executada (distância de
Jaccard), vazio quando nenhuma está a distância <= τ. `alcancavel` é o rótulo do
teto: a cena executada está no catálogo e não foi removida pelo filtro de cenas
já ativas.

Uso (a partir da pasta do repositório, com CASAS_DIR definido; ver README.md):
    python exportar_catalogo.py            # grava os CSVs e valida contra replay.csv
    python exportar_catalogo.py --sem-validar

A validação compara n_catalogo, n_candidatos, no_catalogo, filtrou_alvo e
alcancavel de cada ponto com resultados/replay.csv (modelo `random`).

Autoria: Isaque Santana Copque.
"""
import argparse
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from cenas import (TAU, SUP_MIN, WARMUP, carregar, extrair_cenas, rotulos,
                   atuadores_de, como_set, jaccard, vetorizar, voto_maioria,
                   catalogo_inicial, _agrupar, _admitir)
from replay import construir_contexto, estado_itens

SAIDA = os.path.join(AQUI, 'resultados')


def texto_itens(itens):
    """frozenset {'dispositivo=estado'} -> 'a=ON;b=OFF' (ordenado)."""
    return ';'.join(sorted(itens))


def catalogo_inicial_detalhado(multi, warmup_end, tau=TAU, sup_min=SUP_MIN):
    """Igual a cenas.catalogo_inicial, mas devolve também o suporte de cada cena."""
    warm = multi[multi.t0 < warmup_end]
    sets = [como_set(d) for d in warm.acoes]

    Xw, _ = vetorizar(warm.acoes.tolist())
    D = squareform(pdist(Xw, metric='jaccard'))
    cl = _agrupar(D, tau)

    canon, suportes, pendentes = [], [], []
    for c in np.unique(cl.labels_):
        membros = [s for s, l in zip(sets, cl.labels_) if l == c]
        if len(membros) >= sup_min:
            itens = voto_maioria(membros)
            if itens:
                canon.append(itens)
                suportes.append(len(membros))
        else:
            pendentes.append(membros)
    return canon, suportes, pendentes


def percorrer(multi, ctx, label, atuadores, warmup_end, casa,
              tau=TAU, sup_min=SUP_MIN):
    """Refaz a evolução do catálogo do replay. Devolve (catalogo, pontos)."""
    multi = multi.sort_values('t0')
    ctx_d = ctx.loc[multi.index].to_dict('index')

    canon, suportes, pendentes = catalogo_inicial_detalhado(multi, warmup_end,
                                                            tau, sup_min)
    # a versão detalhada tem de coincidir com a usada pelo replay
    canon_ref, _ = catalogo_inicial(multi, warmup_end, tau, sup_min)
    assert canon == canon_ref, 'catálogo inicial difere de cenas.catalogo_inicial'

    cenas = [dict(itens=c, origem='warmup', admitida_em='warmup', suporte=s)
             for c, s in zip(canon, suportes)]

    aval = multi[multi.t0 >= warmup_end]
    pontos = []

    for t0, acoes, idx in zip(aval.t0, aval.acoes, aval.index):
        alvo = como_set(acoes)
        x = ctx_d[idx]

        ativo = estado_itens(x, atuadores, label)
        cand = [c for c in canon if not (c <= ativo)]          # filtro de cenas ativas

        dist = [jaccard(alvo, c) for c in canon]
        j = int(np.argmin(dist)) if dist else -1
        no_cat = bool(dist) and min(dist) <= tau
        filtrou = no_cat and not any(jaccard(alvo, c) <= tau for c in cand)

        pontos.append(dict(casa=casa, t0=t0, n_disp=len(acoes),
                           acoes=texto_itens(alvo),
                           cena_id=f'{casa}-S{j + 1:03d}' if no_cat else '',
                           distancia_jaccard=round(dist[j], 4) if dist else np.nan,
                           no_catalogo=no_cat, filtrou_alvo=filtrou,
                           alcancavel=bool(no_cat and not filtrou),
                           n_catalogo=len(canon), n_candidatos=len(cand)))
        if no_cat:
            cenas[j].setdefault('execucoes', 0)
            cenas[j]['execucoes'] += 1

        # só depois: admissão incremental (mesma ordem do replay)
        if not no_cat:
            antes = len(canon)
            pend = next((p for p in pendentes if jaccard(alvo, p[0]) <= tau), None)
            n_pend = len(pend) if pend is not None else 0
            _admitir(alvo, canon, pendentes, tau, sup_min)
            if len(canon) > antes:
                cenas.append(dict(itens=canon[-1], origem='replay',
                                  admitida_em=t0, suporte=n_pend + 1))

    catalogo = pd.DataFrame([
        dict(cena_id=f'{casa}-S{n + 1:03d}', itens=texto_itens(c['itens']),
             n_itens=len(c['itens']), origem=c['origem'],
             admitida_em=c['admitida_em'], suporte_admissao=c['suporte'],
             execucoes_replay=c.get('execucoes', 0))
        for n, c in enumerate(cenas)])
    return catalogo, pd.DataFrame(pontos)


def validar(pontos, casa, caminho):
    """Compara com o replay.csv: mesmos pontos e mesmos rótulos."""
    reg = pd.read_csv(caminho, parse_dates=['t0'])
    ref = (reg[(reg.casa == casa) & (reg.modelo == 'random')]
           .sort_values('t0').reset_index(drop=True))
    p = pontos.sort_values('t0').reset_index(drop=True)
    assert len(ref) == len(p), f'{casa}: {len(p)} pontos vs {len(ref)} no replay.csv'
    assert (ref.t0.values == p.t0.values).all(), f'{casa}: instantes divergem'
    for col in ['n_catalogo', 'n_candidatos', 'no_catalogo', 'filtrou_alvo',
                'alcancavel']:
        dif = int((ref[col].values != p[col].values).sum())
        assert dif == 0, f'{casa}: coluna {col} difere em {dif} pontos'
    print(f'{casa}: validação OK — {len(p)} pontos idênticos ao replay.csv '
          f'(teto efetivo {p.alcancavel.mean():.3f})')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--sem-validar', action='store_true',
                    help='não compara com resultados/replay.csv')
    args = ap.parse_args()

    os.makedirs(SAIDA, exist_ok=True)
    for casa in ('HH113', 'HH115'):
        df = carregar(int(casa[2:]))
        _, _, multi = extrair_cenas(df)
        ctx = construir_contexto(df, multi)
        catalogo, pontos = percorrer(multi, ctx, rotulos(df), atuadores_de(df),
                                     WARMUP[casa], casa)

        caminho_replay = os.path.join(SAIDA, 'replay.csv')
        if not args.sem_validar and os.path.exists(caminho_replay):
            validar(pontos, casa, caminho_replay)

        catalogo.to_csv(os.path.join(SAIDA, f'catalogo_{casa}.csv'), index=False)
        pontos.to_csv(os.path.join(SAIDA, f'pontos_decisao_{casa}.csv'), index=False)
        print(f'{casa}: {len(catalogo)} cenas '
              f'({int((catalogo.origem == "warmup").sum())} do warm-up), '
              f'{len(pontos)} pontos de decisão')


if __name__ == '__main__':
    main()

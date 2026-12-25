#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MEGA-SENA LAB v2.4 — MONTE CARLO COVERAGE

Geração de carteiras por cobertura Monte Carlo:
- Simula concursos aleatórios de 6 dezenas entre 1 e 60.
- Mede quantos sorteios simulados têm pelo menos 4, 5 ou 6 acertos
  com algum jogo da carteira.
- Seleciona jogos pela cobertura marginal (ganho adicional da carteira).
- Mantém fixas, semifixas, excluídas e filtros rígidos.
- Usa chunks para limitar memória no Termux.
- Inclui otimização local opcional e auditoria final.
- Mantém as análises históricas, walk-forward e menu de opções.

IMPORTANTE:
Cobertura Monte Carlo é uma função de otimização sobre sorteios simulados.
Não prevê o próximo resultado nem altera a probabilidade matemática de uma
aposta individual. Use sementes e parâmetros iguais para comparações justas.
"""

import csv
import math
import random
import hashlib
import warnings
from pathlib import Path
from itertools import combinations
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import hypergeom, binomtest

warnings.filterwarnings("ignore")

VERSION = "2.4"
N_DEZENAS = 60
N_SORTEADAS = 6
SEED_DEFAULT = 20261225
CUSTO_APOSTA = 5.0
PREMIOS_FALLBACK = {4: 900.0, 5: 40000.0, 6: 3500000.0}

PRIMOS = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59}
FIBONACCI = {1,2,3,5,8,13,21,34,55}
QUADRANTES = {
    "q1": set(range(1,16)), "q2": set(range(16,31)),
    "q3": set(range(31,46)), "q4": set(range(46,61))
}
LIMITES = {
    "pares":(0,6), "primos":(0,6), "fibonacci":(0,6),
    "soma":(21,345), "amplitude":(5,59), "consecutivos":(0,5),
    "q1":(0,6), "q2":(0,6), "q3":(0,6), "q4":(0,6)
}
FILTROS = list(LIMITES)

# ============================================================
# VALIDAÇÃO E DADOS
# ============================================================

def parse_dezenas(txt):
    if not txt.strip():
        return []
    vals = [int(x) for x in txt.replace(";",",").replace(" ",",").split(",") if x.strip()]
    if len(vals) != len(set(vals)):
        raise ValueError("Há dezenas repetidas.")
    if any(x < 1 or x > 60 for x in vals):
        raise ValueError("Dezenas devem estar entre 1 e 60.")
    return sorted(vals)


def normalizar_restricoes(fixas=None, semifixas=None, excluidas=None,
                          min_semifixas=0, max_semifixas=None):
    f, s, e = set(fixas or []), set(semifixas or []), set(excluidas or [])
    if f & e:
        raise ValueError(f"Dezenas fixas também excluídas: {sorted(f&e)}")
    if f & s or s & e:
        raise ValueError("Uma dezena não pode pertencer a categorias incompatíveis.")
    if len(f) > 6:
        raise ValueError("Não é possível usar mais de seis fixas.")
    if max_semifixas is None:
        max_semifixas = len(s)
    if min_semifixas < 0 or max_semifixas < min_semifixas or max_semifixas > len(s):
        raise ValueError("Limites de semifixas inválidos.")
    if len(f) + min_semifixas > 6:
        raise ValueError("Fixas + mínimo de semifixas ultrapassam seis.")
    max_semifixas = min(max_semifixas, 6-len(f))
    if 60-len(f)-len(s)-len(e) < 6-len(f)-min_semifixas:
        raise ValueError("Não há dezenas disponíveis suficientes.")
    return sorted(f), sorted(s), sorted(e), min_semifixas, max_semifixas


def carregar_resultados(arquivo="resultados_megasena.csv"):
    p = Path(arquivo)
    if not p.exists():
        print(f"ERRO: arquivo {arquivo} não encontrado. Não serão inventados resultados.")
        return []
    concursos = []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    for row in rows[1:]:
        if len(row) < 8:
            continue
        try:
            num = int(row[0])
            dezenas = sorted(int(x) for x in row[2:8])
            if len(set(dezenas)) != 6 or min(dezenas) < 1 or max(dezenas) > 60:
                continue
            concursos.append({"concurso":num, "data":row[1], "dezenas":dezenas})
        except (ValueError, TypeError):
            continue
    por_numero = {x["concurso"]:x for x in concursos}
    concursos = [por_numero[k] for k in sorted(por_numero)]
    if concursos:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        print(f"Histórico: {len(concursos)} concursos | último {concursos[-1]['concurso']} | SHA256 {digest}")
    return concursos


def carregar_premios(arquivo="premios_megasena.csv"):
    p = Path(arquivo)
    if not p.exists():
        print("Aviso: CSV de prêmios ausente; usando valores aproximados.")
        return {}
    out = {}
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    for row in rows[1:]:
        if len(row) < 4:
            continue
        try:
            out[int(row[0])] = {
                4:float(row[1].replace(",",".")),
                5:float(row[2].replace(",",".")),
                6:float(row[3].replace(",","."))
            }
        except (ValueError, TypeError):
            continue
    return out


# ============================================================
# ESTRUTURA DOS JOGOS
# ============================================================

def extrair_filtro(jogo, nome):
    d = sorted(jogo)
    if nome == "pares": return sum(x%2 == 0 for x in d)
    if nome == "primos": return sum(x in PRIMOS for x in d)
    if nome == "fibonacci": return sum(x in FIBONACCI for x in d)
    if nome == "soma": return sum(d)
    if nome == "amplitude": return d[-1]-d[0]
    if nome == "consecutivos": return sum(d[i+1]-d[i] == 1 for i in range(5))
    if nome in QUADRANTES: return sum(x in QUADRANTES[nome] for x in d)
    raise KeyError(nome)


def jogo_valido(jogo, fixas=None, semifixas=None, excluidas=None,
                min_semifixas=0, max_semifixas=None, faixas=None):
    try:
        d = [int(x) for x in jogo]
    except (ValueError, TypeError):
        return False
    if len(d) != 6 or len(set(d)) != 6 or any(x < 1 or x > 60 for x in d):
        return False
    s, f, sf, ex = set(d), set(fixas or []), set(semifixas or []), set(excluidas or [])
    if not f.issubset(s) or s & ex:
        return False
    if max_semifixas is None:
        max_semifixas = len(sf)
    if not min_semifixas <= len(s & sf) <= max_semifixas:
        return False
    if faixas:
        for nome, (lo, hi) in faixas.items():
            v = extrair_filtro(d, nome)
            if not lo <= v <= hi:
                return False
    return True


def auditar_carteira(carteira, **restricoes):
    vistos = set()
    for jogo in carteira:
        chave = tuple(sorted(jogo))
        if chave in vistos:
            return False, f"Jogo duplicado: {chave}"
        if not jogo_valido(chave, **restricoes):
            return False, f"Jogo inválido: {chave}"
        vistos.add(chave)
    return True, "OK"


def mascara(jogo):
    m = 0
    for x in jogo:
        m |= 1 << int(x)
    return m


def intersecao(m1, m2):
    return (m1 & m2).bit_count()


# ============================================================
# GERADOR COM RESTRIÇÕES
# ============================================================

class Gerador:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def gerar_um(self, fixas=None, semifixas=None, min_semifixas=0,
                 max_semifixas=None, excluidas=None, faixas=None, tentativas=600):
        f, sf, ex, minimo, maximo = normalizar_restricoes(
            fixas, semifixas, excluidas, min_semifixas, max_semifixas
        )
        fs, sfs, es = set(f), set(sf), set(ex)
        disponiveis = sorted(set(range(1,61))-fs-sfs-es)
        for _ in range(tentativas):
            qtd_sf = self.rng.randint(minimo, maximo)
            qtd_rest = 6-len(fs)-qtd_sf
            escolhidas = self.rng.sample(sorted(sfs), qtd_sf) if qtd_sf else []
            if qtd_rest:
                escolhidas += self.rng.sample(disponiveis, qtd_rest)
            jogo = sorted(fs | set(escolhidas))
            if jogo_valido(jogo, f, sf, ex, minimo, maximo, faixas):
                return jogo
        return None

    def gerar_pool(self, quantidade, **kwargs):
        pool, vistos = [], set()
        for _ in range(quantidade):
            jogo = self.gerar_um(**kwargs)
            if jogo is not None and tuple(jogo) not in vistos:
                vistos.add(tuple(jogo))
                pool.append(jogo)
        return pool


# ============================================================
# MONTE CARLO COVERAGE — NÚCLEO DE GERAÇÃO
# ============================================================

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def gerar_sorteios_mc(n_sorteios=20000, seed=SEED_DEFAULT):
    """Gera sorteios uniformes sem reposição; cada linha contém seis dezenas."""
    if n_sorteios < 100:
        raise ValueError("Use pelo menos 100 sorteios Monte Carlo.")
    rng = np.random.default_rng(seed)
    # argsort por linha fornece seis índices distintos em cada sorteio.
    scores = rng.random((n_sorteios, 60), dtype=np.float32)
    idx = np.argpartition(scores, 6, axis=1)[:, :6] + 1
    idx.sort(axis=1)
    return idx.astype(np.uint8)


def jogos_para_mascaras(jogos):
    out = np.zeros(len(jogos), dtype=np.uint64)
    for i, jogo in enumerate(jogos):
        m = 0
        for d in jogo:
            m |= 1 << int(d)
        out[i] = m
    return out


def popcount_matriz_uint64(matriz):
    """Popcount vetorizado por bytes; matriz pequena por causa do chunk."""
    b = matriz.view(np.uint8).reshape(matriz.shape + (8,))
    return _POPCOUNT8[b].sum(axis=-1, dtype=np.uint8)


class MonteCarloCoverage:
    """
    Maximiza cobertura marginal de sorteios simulados.

    Para cada carteira, registra:
      c4: sorteios com ao menos 4 acertos em algum jogo;
      c5: sorteios com ao menos 5 acertos em algum jogo;
      c6: sorteios com 6 acertos em algum jogo.

    Score ponderado = ganho_c4 + peso5*ganho_c5 + peso6*ganho_c6.
    Os pesos são configuráveis e devem ser mantidos iguais nas comparações.
    """
    def __init__(self, n_sorteios=20000, seed=SEED_DEFAULT,
                 peso4=1.0, peso5=8.0, peso6=40.0,
                 chunk_sorteios=10000, chunk_candidatos=64):
        self.seed = int(seed)
        self.draws = gerar_sorteios_mc(n_sorteios, seed)
        self.draw_masks = jogos_para_mascaras(self.draws)
        self.peso4, self.peso5, self.peso6 = float(peso4), float(peso5), float(peso6)
        self.chunk_sorteios = int(chunk_sorteios)
        self.chunk_candidatos = int(chunk_candidatos)
        self.n = len(self.draw_masks)

    def _hits_chunk(self, candidate_masks, draw_masks):
        ands = candidate_masks[:, None] & draw_masks[None, :]
        return popcount_matriz_uint64(ands)

    def avaliar_candidatos(self, jogos, cobertos=None):
        """
        Calcula cobertura marginal para cada candidato contra a máscara atual.
        Não armazena matriz completa candidato x sorteio.
        """
        masks = jogos_para_mascaras(jogos)
        if cobertos is None:
            c4 = np.zeros(self.n, dtype=bool)
            c5 = np.zeros(self.n, dtype=bool)
            c6 = np.zeros(self.n, dtype=bool)
        else:
            c4, c5, c6 = cobertos
        scores = np.zeros(len(jogos), dtype=np.float64)
        gains = []
        for i0 in range(0, len(jogos), self.chunk_candidatos):
            i1 = min(len(jogos), i0+self.chunk_candidatos)
            local_masks = masks[i0:i1]
            local_gain = np.zeros((i1-i0, 3), dtype=np.int64)
            for d0 in range(0, self.n, self.chunk_sorteios):
                d1 = min(self.n, d0+self.chunk_sorteios)
                hits = self._hits_chunk(local_masks, self.draw_masks[d0:d1])
                old4, old5, old6 = c4[d0:d1], c5[d0:d1], c6[d0:d1]
                local_gain[:,0] += np.sum((hits >= 4) & (~old4[None,:]), axis=1)
                local_gain[:,1] += np.sum((hits >= 5) & (~old5[None,:]), axis=1)
                local_gain[:,2] += np.sum((hits >= 6) & (~old6[None,:]), axis=1)
            gains.append(local_gain)
        if gains:
            all_gains = np.vstack(gains)
            scores = (all_gains[:,0]*self.peso4 +
                      all_gains[:,1]*self.peso5 +
                      all_gains[:,2]*self.peso6)
        else:
            all_gains = np.zeros((0,3), dtype=np.int64)
        return scores, all_gains

    def atualizar_cobertura(self, jogo, cobertos):
        m = jogos_para_mascaras([jogo])[0]
        c4, c5, c6 = cobertos
        for d0 in range(0, self.n, self.chunk_sorteios):
            d1 = min(self.n, d0+self.chunk_sorteios)
            h = popcount_matriz_uint64(
                (np.array([m],dtype=np.uint64)[:,None] & self.draw_masks[None,d0:d1])
            )[0]
            c4[d0:d1] |= h >= 4
            c5[d0:d1] |= h >= 5
            c6[d0:d1] |= h >= 6

    def selecionar(self, candidatos, quantidade):
        if len(candidatos) < quantidade:
            raise RuntimeError(f"Candidatos válidos insuficientes: {len(candidatos)} < {quantidade}")
        cobertos = (np.zeros(self.n,bool), np.zeros(self.n,bool), np.zeros(self.n,bool))
        restantes = list(range(len(candidatos)))
        selecionados = []
        relatorio = []
        for pos in range(quantidade):
            lote = [candidatos[i] for i in restantes]
            scores, gains = self.avaliar_candidatos(lote, cobertos)
            idx_local = int(np.argmax(scores))
            idx_global = restantes.pop(idx_local)
            jogo = candidatos[idx_global]
            self.atualizar_cobertura(jogo, cobertos)
            selecionados.append(jogo)
            relatorio.append({
                "jogo":jogo,
                "ganho_4+":int(gains[idx_local,0]),
                "ganho_5+":int(gains[idx_local,1]),
                "ganho_6":int(gains[idx_local,2]),
                "score_marginal":float(scores[idx_local])
            })
            print(f"  MC Coverage {pos+1}/{quantidade}: {jogo} | "
                  f"+4={relatorio[-1]['ganho_4+']} +5={relatorio[-1]['ganho_5+']} "
                  f"+6={relatorio[-1]['ganho_6']}")
        return selecionados, relatorio, cobertos

    def medir_carteira(self, carteira):
        c4=np.zeros(self.n,bool); c5=np.zeros(self.n,bool); c6=np.zeros(self.n,bool)
        cobertos=(c4,c5,c6)
        for jogo in carteira: self.atualizar_cobertura(jogo,cobertos)
        return {
            "sorteios":self.n,
            "cobertura_4+":int(c4.sum()),
            "cobertura_5+":int(c5.sum()),
            "cobertura_6":int(c6.sum()),
            "taxa_4+":float(c4.mean()),
            "taxa_5+":float(c5.mean()),
            "taxa_6":float(c6.mean()),
            "seed":self.seed
        }


# ============================================================
# OTIMIZADOR LOCAL E DIVERSIDADE
# ============================================================

def pares_jogo(jogo):
    return set(combinations(sorted(jogo),2))


def fitness_estrutural(carteira):
    if not carteira: return -1e12
    cobertura=set()
    for g in carteira: cobertura |= pares_jogo(g)
    cov=len(cobertura)/math.comb(60,2)
    masks=jogos_para_mascaras(carteira)
    ovs=[intersecao(masks[i],masks[j]) for i in range(len(masks)) for j in range(i+1,len(masks))]
    diversidade=1-(float(np.mean(ovs)) if ovs else 0)/6
    freq=np.zeros(60)
    for g in carteira:
        for x in g: freq[x-1]+=1
    p=freq[freq>0]/freq.sum()
    ent=-np.sum(p*np.log2(p))/math.log2(60) if len(p) else 0
    return .4*cov+.35*diversidade+.25*ent


def annealing_estrutural(carteira, gerador, restricoes, passos=200, seed=SEED_DEFAULT):
    rng=random.Random(seed)
    atual=[g[:] for g in carteira]
    melhor=[g[:] for g in atual]
    score=fitness_estrutural(atual); best=score
    vistos=set(tuple(g) for g in atual)
    for i in range(passos):
        t=.02*(.0005/.02)**(i/max(1,passos))
        novo=gerador.gerar_um(**restricoes, tentativas=150)
        if novo is None or tuple(novo) in vistos: continue
        idx=rng.randrange(len(atual))
        cand=[g[:] for g in atual]; cand[idx]=novo
        ok,_=auditar_carteira(cand, **restricoes)
        if not ok: continue
        ns=fitness_estrutural(cand); delta=ns-score
        if delta>=0 or (t>0 and rng.random()<math.exp(max(-700,delta/t))):
            vistos.discard(tuple(atual[idx]))
            atual,score=cand,ns
            vistos.add(tuple(novo))
            if score>best: melhor=[g[:] for g in atual]; best=score
    return melhor


# ============================================================
# BACKTEST HISTÓRICO
# ============================================================

def backtest(carteira, teste, premios=None, custo=CUSTO_APOSTA):
    premios=premios or {}
    por_aposta={4:0,5:0,6:0}
    concursos_com={4:0,5:0,6:0}
    bruto=0.0
    masks=jogos_para_mascaras(carteira)
    for concurso in teste:
        dm=mascara(concurso["dezenas"])
        premio=premios.get(concurso["concurso"],PREMIOS_FALLBACK)
        melhor=0
        for pm in masks:
            h=intersecao(int(pm),dm); melhor=max(melhor,h)
            if h>=4:
                por_aposta[h]+=1
                bruto+=float(premio.get(h,0))
        for faixa in (4,5,6):
            if melhor>=faixa: concursos_com[faixa]+=1
    n_apostas=len(carteira)*len(teste)
    total_custo=n_apostas*custo
    taxa= sum(por_aposta.values())/n_apostas if n_apostas else 0
    p_teorica=float(sum(hypergeom.pmf(k,60,6,6) for k in range(4,7)))
    return {
        "apostas":n_apostas,"concursos":len(teste),"por_aposta":por_aposta,
        "concursos_com":concursos_com,"premios":bruto,"custo":total_custo,
        "roi":(bruto-total_custo)/total_custo*100 if total_custo else 0,
        "lift_4mais_por_aposta":taxa/p_teorica if p_teorica else 1
    }


def imprimir_backtest(r,titulo="BACKTEST"):
    print(f"\n{titulo}: apostas={r['apostas']} | concursos={r['concursos']}")
    print(f"Acertos por aposta: quadras={r['por_aposta'][4]} quinas={r['por_aposta'][5]} senas={r['por_aposta'][6]}")
    print(f"Concursos com 4+/5+/6: {r['concursos_com'][4]}/{r['concursos_com'][5]}/{r['concursos_com'][6]}")
    print(f"Lift por aposta 4+={r['lift_4mais_por_aposta']:.3f}x")
    print(f"Prêmios R${r['premios']:,.2f} | custo R${r['custo']:,.2f} | ROI={r['roi']:+.2f}%")


# ============================================================
# ANÁLISES HISTÓRICAS ORIGINAIS
# ============================================================

def ranking_preditivo(concursos, blocos=(50,100,200,500)):
    resultados={}
    for tamanho in blocos:
        print(f"\nBLOCOS DE {tamanho}")
        for nome in FILTROS:
            serie=np.array([extrair_filtro(c["dezenas"],nome) for c in concursos],float)
            n=len(serie)//tamanho
            if n<3: continue
            bs=[serie[i*tamanho:(i+1)*tamanho] for i in range(n)]
            for estrategia in ("reversao","tendencia"):
                acertos=total=0
                for i in range(1,len(bs)):
                    prev=float(np.mean(bs[i-1])); curr=float(np.mean(bs[i]))
                    hist=float(np.mean(serie[:i*tamanho])); total+=1
                    if estrategia=="reversao":
                        ok=(prev>hist and curr<prev) or (prev<=hist and curr>prev)
                    else:
                        ok=(prev>hist and curr>prev) or (prev<hist and curr<prev)
                    acertos+=int(ok)
                p=binomtest(acertos,total,.5,alternative="greater").pvalue if total else 1
                resultados[(nome,estrategia,tamanho)]={"acertos":acertos,"total":total,"p":p}
                print(f"{nome:14} {estrategia:10} {100*acertos/max(1,total):5.1f}% {acertos}/{total} p={p:.4f}")
    return resultados


def controle_monte_carlo_padroes(concursos,n_sim=100,seed=SEED_DEFAULT,blocos=(50,100,200)):
    real=ranking_preditivo(concursos,blocos)
    rng=np.random.default_rng(seed); simulados=defaultdict(list)
    for _ in range(n_sim):
        fake=[{"dezenas":sorted(map(int,rng.choice(np.arange(1,61),6,replace=False)))} for _ in concursos]
        res=ranking_preditivo(fake,blocos)
        for k,v in res.items(): simulados[k].append(v["acertos"]/max(1,v["total"]))
    print("\nCONTROLE REAL vs MC")
    for k,v in real.items():
        real_acc=v["acertos"]/max(1,v["total"]); arr=np.asarray(simulados[k])
        p=(np.sum(arr>=real_acc)+1)/(len(arr)+1)
        print(f"{k}: real={real_acc:.3f} | MC={arr.mean():.3f} | p_emp={p:.4f}")


def teste_concurso_a_concurso(concursos,min_historico=200):
    for nome in FILTROS:
        x=np.array([extrair_filtro(c["dezenas"],nome) for c in concursos],float)
        rev=trend=total=0
        for t in range(min_historico,len(x)-1):
            short=np.mean(x[max(0,t-19):t+1]); long=np.mean(x[:t+1])
            cur=x[t]; nxt=x[t+1]; total+=1
            rev+=int((short>long and nxt<cur) or (short<=long and nxt>cur))
            trend+=int((short>long and nxt>cur) or (short<long and nxt<cur))
        print(f"{nome:14} reversão={100*rev/max(1,total):.1f}% tendência={100*trend/max(1,total):.1f}% n={total}")


def structural_predictor(concursos,metodo="recent"):
    faixas={}
    for nome,(lo,hi) in LIMITES.items():
        x=np.array([extrair_filtro(c["dezenas"],nome) for c in concursos],float)
        if not len(x): faixas[nome]=(lo,hi); continue
        if metodo=="ipe":
            curto=np.mean(x[-20:]); longo=np.mean(x[-200:]); centro=round(curto)
            a,b=(centro,centro) if longo and abs((curto-longo)/longo*100)>10 else (centro-1,centro+1)
        else:
            a=int(np.floor(np.percentile(x[-50:],25)))
            b=int(np.ceil(np.percentile(x[-50:],75)))
        a=max(lo,min(hi,a)); b=max(a,min(hi,b))
        faixas[nome]=(a,b)
        print(f"{nome:14}: {faixas[nome]}")
    return faixas


def walk_forward(concursos,treino=1000,teste=100,passo=50,premios=None,
                 n_mc=10000,n_candidatos=2000):
    resultados=[]; inicio=treino; fold=0
    while inicio+teste<=len(concursos):
        fold+=1; tr=concursos[inicio-treino:inicio]; te=concursos[inicio:inicio+teste]
        try:
            faixas=structural_predictor(tr,"recent")
            seed=SEED_DEFAULT+fold
            ger=Gerador(seed)
            restr={"fixas":[],"semifixas":[],"min_semifixas":0,
                   "max_semifixas":0,"excluidas":[],"faixas":faixas}
            pool=ger.gerar_pool(n_candidatos,**restr)
            mc=MonteCarloCoverage(n_mc,seed)
            carteira,_,_=mc.selecionar(pool,5)
            bt=backtest(carteira,te,premios); resultados.append(bt)
            print(f"Fold {fold} {te[0]['concurso']}-{te[-1]['concurso']} ROI={bt['roi']:+.1f}%")
        except Exception as exc: print(f"Fold {fold}: {exc}")
        inicio+=passo
    if resultados:
        print(f"Walk-forward: folds={len(resultados)} ROI médio={np.mean([x['roi'] for x in resultados]):+.2f}%")
    return resultados


# ============================================================
# GERADOR PRINCIPAL COM MC COVERAGE
# ============================================================

def gerar_carteira_mc(concursos,premios=None):
    print("\n=== GERAÇÃO POR MONTE CARLO COVERAGE ===")
    fixas=parse_dezenas(input("Dezenas fixas: "))
    semifixas=parse_dezenas(input("Dezenas semifixas: "))
    min_sf=int(input(f"Mínimo de semifixas [0]: ").strip() or "0") if semifixas else 0
    max_sf=int(input(f"Máximo de semifixas [{len(semifixas)}]: ").strip() or str(len(semifixas))) if semifixas else 0
    excluidas=parse_dezenas(input("Dezenas excluídas: "))
    faixas=None
    if input("Aplicar filtros estruturais? (s/N): ").strip().lower()=="s":
        faixas={}
        for nome,(lo,hi) in LIMITES.items():
            raw=input(f"{nome} min,max [{lo},{hi}] (ENTER ignora): ").strip()
            if raw:
                a,b=map(int,raw.replace(";",",").split(","))
                if a>b or a<lo or b>hi: raise ValueError(f"Faixa inválida: {nome}")
                faixas[nome]=(a,b)
        if not faixas: faixas=None
    f,s,e,mi,ma=normalizar_restricoes(fixas,semifixas,excluidas,min_sf,max_sf)
    n_jogos=int(input("Quantidade de jogos [5]: ").strip() or "5")
    n_candidatos=int(input("Pool de candidatos [3000]: ").strip() or "3000")
    n_sorteios=int(input("Sorteios Monte Carlo [20000]: ").strip() or "20000")
    seed=int(input(f"Seed [{SEED_DEFAULT}]: ").strip() or str(SEED_DEFAULT))
    peso4=float(input("Peso cobertura 4+ [1]: ").strip() or "1")
    peso5=float(input("Peso cobertura 5+ [8]: ").strip() or "8")
    peso6=float(input("Peso cobertura 6 [40]: ").strip() or "40")
    chunk=int(input("Chunk de sorteios [5000] (Termux: 2000-5000): ").strip() or "5000")

    restr={"fixas":f,"semifixas":s,"min_semifixas":mi,
           "max_semifixas":ma,"excluidas":e,"faixas":faixas}
    ger=Gerador(seed)
    pool=ger.gerar_pool(n_candidatos,**restr)
    print(f"\nPool válido: {len(pool):,} / {n_candidatos:,}")
    if len(pool)<n_jogos:
        raise RuntimeError("Pool insuficiente. Aumente candidatos ou flexibilize filtros.")

    mc=MonteCarloCoverage(n_sorteios,seed,peso4,peso5,peso6,
                          chunk_sorteios=chunk,chunk_candidatos=32)
    carteira,detalhes,_=mc.selecionar(pool,n_jogos)
    ok,msg=auditar_carteira(carteira,**restr)
    if not ok: raise AssertionError("Auditoria final: "+msg)

    metricas=mc.medir_carteira(carteira)
    print("\n=== CARTEIRA FINAL ===")
    for i,j in enumerate(carteira,1):
        print(f"{i:02}. "+" ".join(f"{x:02}" for x in j))
    print("\n=== COBERTURA MONTE CARLO ===")
    print(f"Sorteios simulados: {metricas['sorteios']:,} | seed={metricas['seed']}")
    print(f"4+ : {metricas['cobertura_4+']:,} ({metricas['taxa_4+']:.4%})")
    print(f"5+ : {metricas['cobertura_5+']:,} ({metricas['taxa_5+']:.4%})")
    print(f"6  : {metricas['cobertura_6']:,} ({metricas['taxa_6']:.4%})")
    print(f"Validação: {msg}")

    # Backtest OOS: por padrão, reserva 20% final; geração usa apenas treino.
    if len(concursos)>=300 and input("Executar avaliação OOS no bloco final? (s/N): ").strip().lower()=="s":
        split=int(len(concursos)*.8)
        treino,test=concursos[:split],concursos[split:]
        # A carteira já foi gerada acima sem usar treino separado; não reutilizar
        # para alegar OOS. Refaz a carteira usando somente treino.
        gen_oos=Gerador(seed)
        pool_oos=gen_oos.gerar_pool(n_candidatos,**restr)
        mc_oos=MonteCarloCoverage(n_sorteios,seed,peso4,peso5,peso6,chunk_sorteios=chunk,chunk_candidatos=32)
        carteira_oos,_,_=mc_oos.selecionar(pool_oos,n_jogos)
        imprimir_backtest(backtest(carteira_oos,test,premios),"BACKTEST OOS")
        print("Nota: filtros configurados manualmente; para teste confirmatório, fixe-os antes do período de teste.")
    return carteira


# ============================================================
# MENU PRINCIPAL
# ============================================================

def pedir_int(prompt,default,minimo=None,maximo=None):
    x=int(input(f"{prompt} [{default}]: ").strip() or default)
    if minimo is not None and x<minimo: raise ValueError(f"Mínimo {minimo}")
    if maximo is not None and x>maximo: raise ValueError(f"Máximo {maximo}")
    return x


def main():
    print("="*72)
    print(f"MEGA-SENA LAB v{VERSION} — MONTE CARLO COVERAGE")
    print("="*72)
    arquivo=input("CSV resultados [resultados_megasena.csv]: ").strip() or "resultados_megasena.csv"
    concursos=carregar_resultados(arquivo)
    if not concursos:
        print("Sem histórico válido. Encerrando.")
        return
    premios=carregar_premios(input("CSV prêmios [premios_megasena.csv]: ").strip() or "premios_megasena.csv")

    while True:
        print("""
1. Gerar carteira por MONTE CARLO COVERAGE
2. Backtest temporal com MC Coverage (treino/teste)
3. Ranking de poder preditivo dos filtros
4. Controle Monte Carlo dos padrões
5. Teste concurso a concurso
6. Structural Predictor
7. Walk-forward com MC Coverage
8. Análise de ciclos de cobertura
0. Sair
""")
        op=input("Escolha: ").strip()
        try:
            if op=="1":
                gerar_carteira_mc(concursos,premios)
            elif op=="2":
                split=pedir_int("Concursos no treino",int(len(concursos)*.7),100,len(concursos)-1)
                ng=pedir_int("Quantidade de jogos",5,1,100)
                nc=pedir_int("Pool candidatos",2500,ng,100000)
                nd=pedir_int("Sorteios MC",15000,100,500000)
                seed=pedir_int("Seed",SEED_DEFAULT,0)
                treino,teste=concursos[:split],concursos[split:]
                gen=Gerador(seed)
                pool=gen.gerar_pool(nc)
                mc=MonteCarloCoverage(nd,seed,chunk_sorteios=4000,chunk_candidatos=32)
                carteira,_,_=mc.selecionar(pool,ng)
                imprimir_backtest(backtest(carteira,teste,premios),"BACKTEST OOS")
                print("O bloco de teste não foi usado para gerar a carteira.")
            elif op=="3":
                raw=input("Tamanhos de bloco [50,100,200,500]: ").strip()
                ranking_preditivo(concursos,tuple(map(int,raw.split(","))) if raw else (50,100,200,500))
            elif op=="4":
                n=pedir_int("Simulações",100,1,2000)
                controle_monte_carlo_padroes(concursos,n)
            elif op=="5":
                teste_concurso_a_concurso(concursos,pedir_int("Histórico mínimo",200,1))
            elif op=="6":
                metodo="ipe" if input("1=recente, 2=IPE [1]: ").strip()=="2" else "recent"
                structural_predictor(concursos,metodo)
            elif op=="7":
                walk_forward(concursos,pedir_int("Treino",1000,100),
                             pedir_int("Teste",100,1),pedir_int("Passo",50,1),premios,
                             pedir_int("Sorteios MC por fold",10000,100),
                             pedir_int("Candidatos por fold",2000,5))
            elif op=="8":
                todos=set(range(1,61)); vistos=set(); ciclo=[]
                for c in reversed(concursos):
                    vistos.update(c["dezenas"]); ciclo.append(c["concurso"])
                    if vistos==todos: break
                print(f"Ciclo atual: {len(ciclo)} concursos | ausentes={sorted(todos-vistos)}")
            elif op=="0":
                print("Encerrando.")
                break
            else:
                print("Opção inválida.")
        except KeyboardInterrupt:
            print("\nOperação interrompida.")
        except Exception as exc:
            print(f"\nERRO: {type(exc).__name__}: {exc}")


if __name__=="__main__":
    main()

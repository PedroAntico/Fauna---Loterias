#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MEGA-SENA LAB v2.5 — MONTE CARLO COVERAGE + GRUPOS DE FILTRO
=============================================================

Novidades v2.5:
- GRUPOS DE FILTRO:
    * Pré-definidos do volante (linha1..6, coluna1..10, moldura, centro).
    * Customizados via CSV (`grupos_megasena.csv`: nome;min;max;dezenas).
    * Aplicáveis à geração MC, walk-forward e backtest.
- Performance:
    * Popcount via numpy.bitwise_count (numpy>=2.0) ou fallback tabela.
    * Backtest vetorizado (matriz carteira x concursos).
    * Chunks configuráveis para Termux.
- Robustez:
    * Validação de consistência fixas x grupos x excluídas.
    * Auditoria final estrita (duplicatas, restrições, grupos).
    * Mensagens de erro detalhadas.
- Utilidades:
    * Exportação da carteira para CSV (com metadados).
    * Análise histórica dos grupos.
    * Fallback estrutural quando todos os candidatos adicionam 0 cobertura.

IMPORTANTE:
Cobertura Monte Carlo é uma função de otimização sobre sorteios simulados.
Não prevê o próximo resultado nem altera a probabilidade matemática de
uma aposta individual. Use sementes e parâmetros iguais para comparações
justas.

Formato esperado dos CSVs:
    resultados_megasena.csv : concurso;data;d1;d2;d3;d4;d5;d6
    premios_megasena.csv    : concurso;quadra;quina;sena
    grupos_megasena.csv     : nome;min;max;d1,d2,d3,...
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

# ============================================================
# CONSTANTES
# ============================================================

VERSION = "2.5"
N_DEZENAS = 60
N_SORTEADAS = 6
SEED_DEFAULT = 20261225
CUSTO_APOSTA = 5.0
PREMIOS_FALLBACK = {4: 900.0, 5: 40000.0, 6: 3500000.0}

PRIMOS = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59}
FIBONACCI = {1,2,3,5,8,13,21,34,55}

QUADRANTES = {
    "q1": set(range(1,16)), "q2": set(range(16,31)),
    "q3": set(range(31,46)), "q4": set(range(46,61)),
}

LIMITES = {
    "pares":(0,6), "primos":(0,6), "fibonacci":(0,6),
    "soma":(21,345), "amplitude":(5,59), "consecutivos":(0,5),
    "q1":(0,6), "q2":(0,6), "q3":(0,6), "q4":(0,6),
}
FILTROS = list(LIMITES)

# ============================================================
# GRUPOS PRÉ-DEFINIDOS (VOLANTE 6x10)
# ============================================================

_MOLDURA = (set(range(1,11)) | set(range(51,61))
            | {1,11,21,31,41,51} | {10,20,30,40,50,60})

GRUPOS_VOLANTE = {
    "linha1": set(range(1,11)),
    "linha2": set(range(11,21)),
    "linha3": set(range(21,31)),
    "linha4": set(range(31,41)),
    "linha5": set(range(41,51)),
    "linha6": set(range(51,61)),
    "coluna1": {1,11,21,31,41,51},
    "coluna2": {2,12,22,32,42,52},
    "coluna3": {3,13,23,33,43,53},
    "coluna4": {4,14,24,34,44,54},
    "coluna5": {5,15,25,35,45,55},
    "coluna6": {6,16,26,36,46,56},
    "coluna7": {7,17,27,37,47,57},
    "coluna8": {8,18,28,38,48,58},
    "coluna9": {9,19,29,39,49,59},
    "coluna10": {10,20,30,40,50,60},
    "moldura": set(_MOLDURA),
    "centro": set(range(1,61)) - _MOLDURA,
}

# ============================================================
# POPCOUNT — NUMPY 2.0+ OU FALLBACK TABELA
# ============================================================

try:
    _NP_BITWISE_COUNT = np.bitwise_count  # numpy >= 2.0
except AttributeError:
    _NP_BITWISE_COUNT = None

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount_matriz_uint64(matriz):
    """Conta bits 1 por elemento de uma matriz uint64 (ou ndarray compatível)."""
    if _NP_BITWISE_COUNT is not None:
        return _NP_BITWISE_COUNT(matriz).astype(np.uint8)
    b = matriz.view(np.uint8).reshape(matriz.shape + (8,))
    return _POPCOUNT8[b].sum(axis=-1, dtype=np.uint8)

# ============================================================
# VALIDAÇÃO E DADOS
# ============================================================

def parse_dezenas(txt):
    if not txt or not txt.strip():
        return []
    vals = [int(x) for x in txt.replace(";", ",").replace(" ", ",").split(",") if x.strip()]
    if len(vals) != len(set(vals)):
        raise ValueError("Há dezenas repetidas.")
    if any(x < 1 or x > 60 for x in vals):
        raise ValueError("Dezenas devem estar entre 1 e 60.")
    return sorted(vals)


def normalizar_restricoes(fixas=None, semifixas=None, excluidas=None,
                          min_semifixas=0, max_semifixas=None):
    f, s, e = set(fixas or []), set(semifixas or []), set(excluidas or [])
    if f & e:
        raise ValueError(f"Dezenas fixas também excluídas: {sorted(f & e)}")
    if (f & s) or (s & e):
        raise ValueError("Uma dezena não pode pertencer a categorias incompatíveis.")
    if len(f) > 6:
        raise ValueError("Não é possível usar mais de seis fixas.")
    if max_semifixas is None:
        max_semifixas = len(s)
    if min_semifixas < 0 or max_semifixas < min_semifixas or max_semifixas > len(s):
        raise ValueError("Limites de semifixas inválidos.")
    if len(f) + min_semifixas > 6:
        raise ValueError("Fixas + mínimo de semifixas ultrapassam seis.")
    max_semifixas = min(max_semifixas, 6 - len(f))
    disponiveis = 60 - len(f) - len(s) - len(e)
    if disponiveis < 6 - len(f) - min_semifixas:
        raise ValueError("Não há dezenas disponíveis suficientes.")
    return sorted(f), sorted(s), sorted(e), int(min_semifixas), int(max_semifixas)


def normalizar_grupos_filtros(grupos_filtros):
    """Valida dicionário {nome: (set, (lo, hi))}. Retorna dicionário normalizado."""
    if not grupos_filtros:
        return {}
    out = {}
    for nome, (conj, faixa) in grupos_filtros.items():
        conj = set(int(x) for x in conj)
        if not conj:
            continue
        if any(x < 1 or x > 60 for x in conj):
            raise ValueError(f"Grupo {nome}: dezenas fora de 1-60.")
        lo, hi = int(faixa[0]), int(faixa[1])
        if lo < 0 or hi > len(conj) or lo > hi:
            raise ValueError(f"Grupo {nome}: faixa inválida ({lo},{hi}) para {len(conj)} dezenas.")
        out[nome] = (conj, (lo, hi))
    return out


def validar_grupos_consistencia(grupos_filtros, fixas, excluidas):
    """Verifica se grupos são compatíveis com fixas/excluídas."""
    if not grupos_filtros:
        return
    f, e = set(fixas or []), set(excluidas or [])
    for nome, (conj, (lo, hi)) in grupos_filtros.items():
        if hi == 0 and (f & conj):
            raise ValueError(
                f"Grupo {nome} tem max=0 mas contém dezenas fixas: {sorted(f & conj)}"
            )
        disponiveis_no_grupo = len(conj - f - e) + len(f & conj)
        if lo > disponiveis_no_grupo:
            raise ValueError(
                f"Grupo {nome}: mínimo {lo} impossível "
                f"(disponíveis no grupo: {disponiveis_no_grupo})"
            )


def construir_grupos_disponiveis(custom=None):
    """Retorna dict nome -> set com grupos volante + customizados (só conjuntos)."""
    out = {nome: set(conj) for nome, conj in GRUPOS_VOLANTE.items()}
    if custom:
        out.update({nome: set(conj) for nome, (conj, _) in custom.items()})
    return out


def parse_grupos_filtros(txt, disponiveis):
    """Parse 'nome:min,max;nome2:min,max2' usando grupos disponíveis."""
    if not txt or not txt.strip():
        return None
    out = {}
    for parte in txt.split(";"):
        parte = parte.strip()
        if not parte:
            continue
        if ":" not in parte:
            raise ValueError(f"Formato inválido: {parte} (esperado nome:min,max)")
        nome, faixa = parte.split(":", 1)
        nome = nome.strip()
        if nome not in disponiveis:
            raise ValueError(
                f"Grupo desconhecido: {nome}. Disponíveis: {sorted(disponiveis)}"
            )
        lo_s, hi_s = faixa.replace(" ", "").split(",")
        lo, hi = int(lo_s), int(hi_s)
        conj = disponiveis[nome]
        if lo < 0 or hi > len(conj) or lo > hi:
            raise ValueError(
                f"Faixa inválida para {nome}: ({lo},{hi}) / max {len(conj)}"
            )
        out[nome] = (set(conj), (lo, hi))
    return out or None


def carregar_grupos_custom(arquivo="grupos_megasena.csv"):
    """CSV: nome;min;max;dezenas separadas por vírgula."""
    p = Path(arquivo)
    if not p.exists():
        return {}
    out = {}
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    for row in rows[1:]:
        if len(row) < 4:
            continue
        try:
            nome = row[0].strip()
            lo, hi = int(row[1]), int(row[2])
            dezenas = {int(x.strip()) for x in row[3].split(",") if x.strip()}
            if not nome or not dezenas:
                continue
            if any(x < 1 or x > 60 for x in dezenas):
                continue
            out[nome] = (dezenas, (lo, hi))
        except (ValueError, TypeError):
            continue
    if out:
        print(f"Grupos customizados carregados: {sorted(out)}")
    return out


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
            concursos.append({"concurso": num, "data": row[1], "dezenas": dezenas})
        except (ValueError, TypeError):
            continue
    por_numero = {x["concurso"]: x for x in concursos}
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
                4: float(row[1].replace(",", ".")),
                5: float(row[2].replace(",", ".")),
                6: float(row[3].replace(",", ".")),
            }
        except (ValueError, TypeError):
            continue
    return out

# ============================================================
# ESTRUTURA DOS JOGOS
# ============================================================

def extrair_filtro(jogo, nome):
    d = sorted(jogo)
    if nome == "pares": return sum(x % 2 == 0 for x in d)
    if nome == "primos": return sum(x in PRIMOS for x in d)
    if nome == "fibonacci": return sum(x in FIBONACCI for x in d)
    if nome == "soma": return sum(d)
    if nome == "amplitude": return d[-1] - d[0]
    if nome == "consecutivos": return sum(d[i+1] - d[i] == 1 for i in range(5))
    if nome in QUADRANTES: return sum(x in QUADRANTES[nome] for x in d)
    raise KeyError(nome)


def jogo_valido(jogo, fixas=None, semifixas=None, excluidas=None,
                min_semifixas=0, max_semifixas=None, faixas=None,
                grupos_filtros=None):
    try:
        d = [int(x) for x in jogo]
    except (ValueError, TypeError):
        return False
    if len(d) != 6 or len(set(d)) != 6 or any(x < 1 or x > 60 for x in d):
        return False
    s, f, sf, ex = set(d), set(fixas or []), set(semifixas or []), set(excluidas or [])
    if not f.issubset(s) or (s & ex):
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
    if grupos_filtros:
        for _nome, (conj, (lo, hi)) in grupos_filtros.items():
            if not lo <= len(s & conj) <= hi:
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
# GERADOR COM RESTRIÇÕES (INCLUI GRUPOS)
# ============================================================

class Gerador:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def gerar_um(self, fixas=None, semifixas=None, min_semifixas=0,
                 max_semifixas=None, excluidas=None, faixas=None,
                 grupos_filtros=None, tentativas=600):
        f, sf, ex, minimo, maximo = normalizar_restricoes(
            fixas, semifixas, excluidas, min_semifixas, max_semifixas
        )
        gf = normalizar_grupos_filtros(grupos_filtros)
        fs, sfs, es = set(f), set(sf), set(ex)
        disponiveis = sorted(set(range(1, 61)) - fs - sfs - es)
        for _ in range(tentativas):
            qtd_sf = self.rng.randint(minimo, maximo)
            qtd_rest = 6 - len(fs) - qtd_sf
            escolhidas = self.rng.sample(sorted(sfs), qtd_sf) if qtd_sf else []
            if qtd_rest > 0:
                escolhidas += self.rng.sample(disponiveis, qtd_rest)
            jogo = sorted(fs | set(escolhidas))
            if jogo_valido(jogo, f, sf, ex, minimo, maximo, faixas, gf):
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

def gerar_sorteios_mc(n_sorteios=20000, seed=SEED_DEFAULT):
    """Gera sorteios uniformes sem reposição; cada linha contém seis dezenas."""
    if n_sorteios < 100:
        raise ValueError("Use pelo menos 100 sorteios Monte Carlo.")
    rng = np.random.default_rng(seed)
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


class MonteCarloCoverage:
    """
    Maximiza cobertura marginal de sorteios simulados.

    Para cada carteira, registra:
      c4: sorteios com ao menos 4 acertos em algum jogo;
      c5: sorteios com ao menos 5 acertos em algum jogo;
      c6: sorteios com 6 acertos em algum jogo.

    Score ponderado = ganho_c4 + peso5*ganho_c5 + peso6*ganho_c6.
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
        """Calcula cobertura marginal para cada candidato contra a máscara atual."""
        masks = jogos_para_mascaras(jogos)
        if cobertos is None:
            c4 = np.zeros(self.n, dtype=bool)
            c5 = np.zeros(self.n, dtype=bool)
            c6 = np.zeros(self.n, dtype=bool)
        else:
            c4, c5, c6 = cobertos
        gains = []
        for i0 in range(0, len(jogos), self.chunk_candidatos):
            i1 = min(len(jogos), i0 + self.chunk_candidatos)
            local_masks = masks[i0:i1]
            local_gain = np.zeros((i1 - i0, 3), dtype=np.int64)
            for d0 in range(0, self.n, self.chunk_sorteios):
                d1 = min(self.n, d0 + self.chunk_sorteios)
                hits = self._hits_chunk(local_masks, self.draw_masks[d0:d1])
                old4, old5, old6 = c4[d0:d1], c5[d0:d1], c6[d0:d1]
                local_gain[:, 0] += np.sum((hits >= 4) & (~old4[None, :]), axis=1)
                local_gain[:, 1] += np.sum((hits >= 5) & (~old5[None, :]), axis=1)
                local_gain[:, 2] += np.sum((hits >= 6) & (~old6[None, :]), axis=1)
            gains.append(local_gain)
        if gains:
            all_gains = np.vstack(gains)
            scores = (all_gains[:, 0] * self.peso4 +
                      all_gains[:, 1] * self.peso5 +
                      all_gains[:, 2] * self.peso6)
        else:
            all_gains = np.zeros((0, 3), dtype=np.int64)
            scores = np.zeros(0, dtype=np.float64)
        return scores, all_gains

    def atualizar_cobertura(self, jogo, cobertos):
        m = jogos_para_mascaras([jogo])[0]
        c4, c5, c6 = cobertos
        for d0 in range(0, self.n, self.chunk_sorteios):
            d1 = min(self.n, d0 + self.chunk_sorteios)
            h = popcount_matriz_uint64(
                np.array([m], dtype=np.uint64)[:, None] & self.draw_masks[None, d0:d1]
            )[0]
            c4[d0:d1] |= h >= 4
            c5[d0:d1] |= h >= 5
            c6[d0:d1] |= h >= 6

    def selecionar(self, candidatos, quantidade, verbose=True):
        if len(candidatos) < quantidade:
            raise RuntimeError(
                f"Candidatos válidos insuficientes: {len(candidatos)} < {quantidade}"
            )
        cobertos = (np.zeros(self.n, bool), np.zeros(self.n, bool), np.zeros(self.n, bool))
        restantes = list(range(len(candidatos)))
        selecionados = []
        relatorio = []
        for pos in range(quantidade):
            lote = [candidatos[i] for i in restantes]
            scores, gains = self.avaliar_candidatos(lote, cobertos)
            if scores.size == 0:
                break
            if float(np.max(scores)) == 0.0:
                # Fallback: seleciona o candidato com menor sobreposição média
                # com os já selecionados (diversidade estrutural).
                best_idx, best_div = 0, -1.0
                for i_local, i_global in enumerate(restantes):
                    jogo = candidatos[i_global]
                    if not selecionados:
                        div = 0.0
                    else:
                        mm = mascara(jogo)
                        ovs = [intersecao(mm, mascara(s)) for s in selecionados]
                        div = -float(np.mean(ovs))
                    if div > best_div:
                        best_div = div
                        best_idx = i_local
                idx_local = best_idx
                if verbose:
                    print(f"  [aviso] cobertura marginal zero; usando fallback estrutural")
            else:
                idx_local = int(np.argmax(scores))
            idx_global = restantes.pop(idx_local)
            jogo = candidatos[idx_global]
            self.atualizar_cobertura(jogo, cobertos)
            selecionados.append(jogo)
            relatorio.append({
                "jogo": jogo,
                "ganho_4+": int(gains[idx_local, 0]),
                "ganho_5+": int(gains[idx_local, 1]),
                "ganho_6": int(gains[idx_local, 2]),
                "score_marginal": float(scores[idx_local]),
            })
            if verbose:
                print(f"  MC Coverage {pos+1}/{quantidade}: {jogo} | "
                      f"+4={relatorio[-1]['ganho_4+']} +5={relatorio[-1]['ganho_5+']} "
                      f"+6={relatorio[-1]['ganho_6']}")
        return selecionados, relatorio, cobertos

    def medir_carteira(self, carteira):
        c4 = np.zeros(self.n, bool)
        c5 = np.zeros(self.n, bool)
        c6 = np.zeros(self.n, bool)
        cobertos = (c4, c5, c6)
        for jogo in carteira:
            self.atualizar_cobertura(jogo, cobertos)
        return {
            "sorteios": self.n,
            "cobertura_4+": int(c4.sum()),
            "cobertura_5+": int(c5.sum()),
            "cobertura_6": int(c6.sum()),
            "taxa_4+": float(c4.mean()),
            "taxa_5+": float(c5.mean()),
            "taxa_6": float(c6.mean()),
            "seed": self.seed,
        }

# ============================================================
# OTIMIZADOR LOCAL E DIVERSIDADE
# ============================================================

def pares_jogo(jogo):
    return set(combinations(sorted(jogo), 2))


def fitness_estrutural(carteira):
    if not carteira:
        return -1e12
    cobertura = set()
    for g in carteira:
        cobertura |= pares_jogo(g)
    cov = len(cobertura) / math.comb(60, 2)
    masks = jogos_para_mascaras(carteira)
    ovs = [intersecao(masks[i], masks[j])
           for i in range(len(masks)) for j in range(i + 1, len(masks))]
    diversidade = 1 - (float(np.mean(ovs)) if ovs else 0) / 6
    freq = np.zeros(60)
    for g in carteira:
        for x in g:
            freq[x - 1] += 1
    p = freq[freq > 0] / freq.sum() if freq.sum() > 0 else freq
    ent = -np.sum(p[p > 0] * np.log2(p[p > 0])) / math.log2(60) if len(p) else 0
    return 0.4 * cov + 0.35 * diversidade + 0.25 * ent


def annealing_estrutural(carteira, gerador, restricoes, passos=200,
                         seed=SEED_DEFAULT):
    rng = random.Random(seed)
    atual = [g[:] for g in carteira]
    melhor = [g[:] for g in atual]
    score = fitness_estrutural(atual)
    best = score
    vistos = set(tuple(g) for g in atual)
    for i in range(passos):
        t = 0.02 * (0.0005 / 0.02) ** (i / max(1, passos))
        novo = gerador.gerar_um(**restricoes, tentativas=150)
        if novo is None or tuple(novo) in vistos:
            continue
        idx = rng.randrange(len(atual))
        cand = [g[:] for g in atual]
        cand[idx] = novo
        ok, _ = auditar_carteira(cand, **restricoes)
        if not ok:
            continue
        ns = fitness_estrutural(cand)
        delta = ns - score
        if delta >= 0 or (t > 0 and rng.random() < math.exp(max(-700, delta / t))):
            vistos.discard(tuple(atual[idx]))
            atual, score = cand, ns
            vistos.add(tuple(novo))
            if score > best:
                melhor = [g[:] for g in atual]
                best = score
    return melhor

# ============================================================
# BACKTEST HISTÓRICO (VETORIZADO)
# ============================================================

def backtest(carteira, teste, premios=None, custo=CUSTO_APOSTA):
    premios = premios or {}
    if not carteira or not teste:
        return {
            "apostas": 0, "concursos": len(teste),
            "por_aposta": {4: 0, 5: 0, 6: 0},
            "concursos_com": {4: 0, 5: 0, 6: 0},
            "premios": 0.0, "custo": 0.0, "roi": 0.0,
            "lift_4mais_por_aposta": 1.0,
        }

    cart_masks = jogos_para_mascaras(carteira)
    test_masks = np.array([mascara(c["dezenas"]) for c in teste], dtype=np.uint64)

    # hits[i, j] = acertos da aposta i no concurso j
    hits = popcount_matriz_uint64(cart_masks[:, None] & test_masks[None, :])
    melhor_por_concurso = hits.max(axis=0)

    por_aposta = {4: 0, 5: 0, 6: 0}
    for h in (4, 5, 6):
        por_aposta[h] = int(np.sum(hits == h))

    concursos_com = {4: 0, 5: 0, 6: 0}
    for h in (4, 5, 6):
        concursos_com[h] = int(np.sum(melhor_por_concurso >= h))

    bruto = 0.0
    for j, concurso in enumerate(teste):
        premio = premios.get(concurso["concurso"], PREMIOS_FALLBACK)
        for i in range(len(carteira)):
            h = int(hits[i, j])
            if h >= 4:
                bruto += float(premio.get(h, 0.0))

    n_apostas = len(carteira) * len(teste)
    total_custo = n_apostas * custo
    taxa = sum(por_aposta.values()) / n_apostas if n_apostas else 0.0
    p_teorica = float(sum(hypergeom.pmf(k, 60, 6, 6) for k in range(4, 7)))
    return {
        "apostas": n_apostas,
        "concursos": len(teste),
        "por_aposta": por_aposta,
        "concursos_com": concursos_com,
        "premios": bruto,
        "custo": total_custo,
        "roi": (bruto - total_custo) / total_custo * 100 if total_custo else 0.0,
        "lift_4mais_por_aposta": taxa / p_teorica if p_teorica else 1.0,
    }


def imprimir_backtest(r, titulo="BACKTEST"):
    print(f"\n{titulo}: apostas={r['apostas']} | concursos={r['concursos']}")
    print(f"Acertos por aposta: quadras={r['por_aposta'][4]} "
          f"quinas={r['por_aposta'][5]} senas={r['por_aposta'][6]}")
    print(f"Concursos com 4+/5+/6: {r['concursos_com'][4]}/"
          f"{r['concursos_com'][5]}/{r['concursos_com'][6]}")
    print(f"Lift por aposta 4+={r['lift_4mais_por_aposta']:.3f}x")
    print(f"Prêmios R${r['premios']:,.2f} | custo R${r['custo']:,.2f} | "
          f"ROI={r['roi']:+.2f}%")

# ============================================================
# ANÁLISES HISTÓRICAS
# ============================================================

def ranking_preditivo(concursos, blocos=(50, 100, 200, 500)):
    resultados = {}
    for tamanho in blocos:
        print(f"\nBLOCOS DE {tamanho}")
        for nome in FILTROS:
            serie = np.array([extrair_filtro(c["dezenas"], nome) for c in concursos], float)
            n = len(serie) // tamanho
            if n < 3:
                continue
            bs = [serie[i * tamanho:(i + 1) * tamanho] for i in range(n)]
            for estrategia in ("reversao", "tendencia"):
                acertos = total = 0
                for i in range(1, len(bs)):
                    prev = float(np.mean(bs[i - 1]))
                    curr = float(np.mean(bs[i]))
                    hist = float(np.mean(serie[:i * tamanho]))
                    total += 1
                    if estrategia == "reversao":
                        ok = (prev > hist and curr < prev) or (prev <= hist and curr > prev)
                    else:
                        ok = (prev > hist and curr > prev) or (prev < hist and curr < prev)
                    acertos += int(ok)
                p = binomtest(acertos, total, .5, alternative="greater").pvalue if total else 1
                resultados[(nome, estrategia, tamanho)] = {
                    "acertos": acertos, "total": total, "p": p,
                }
                print(f"{nome:14} {estrategia:10} "
                      f"{100 * acertos / max(1, total):5.1f}% "
                      f"{acertos}/{total} p={p:.4f}")
    return resultados


def controle_monte_carlo_padroes(concursos, n_sim=100, seed=SEED_DEFAULT,
                                 blocos=(50, 100, 200)):
    real = ranking_preditivo(concursos, blocos)
    rng = np.random.default_rng(seed)
    simulados = defaultdict(list)
    for _ in range(n_sim):
        fake = [{"dezenas": sorted(map(int, rng.choice(np.arange(1, 61), 6, replace=False)))}
                for _ in concursos]
        res = ranking_preditivo(fake, blocos)
        for k, v in res.items():
            simulados[k].append(v["acertos"] / max(1, v["total"]))
    print("\nCONTROLE REAL vs MC")
    for k, v in real.items():
        real_acc = v["acertos"] / max(1, v["total"])
        arr = np.asarray(simulados[k])
        p = (np.sum(arr >= real_acc) + 1) / (len(arr) + 1)
        print(f"{k}: real={real_acc:.3f} | MC={arr.mean():.3f} | p_emp={p:.4f}")


def teste_concurso_a_concurso(concursos, min_historico=200):
    for nome in FILTROS:
        x = np.array([extrair_filtro(c["dezenas"], nome) for c in concursos], float)
        rev = trend = total = 0
        for t in range(min_historico, len(x) - 1):
            short = np.mean(x[max(0, t - 19):t + 1])
            long = np.mean(x[:t + 1])
            cur = x[t]
            nxt = x[t + 1]
            total += 1
            rev += int((short > long and nxt < cur) or (short <= long and nxt > cur))
            trend += int((short > long and nxt > cur) or (short < long and nxt < cur))
        print(f"{nome:14} reversão={100 * rev / max(1, total):.1f}% "
              f"tendência={100 * trend / max(1, total):.1f}% n={total}")


def structural_predictor(concursos, metodo="recent"):
    faixas = {}
    for nome, (lo, hi) in LIMITES.items():
        x = np.array([extrair_filtro(c["dezenas"], nome) for c in concursos], float)
        if not len(x):
            faixas[nome] = (lo, hi)
            continue
        if metodo == "ipe":
            curto = np.mean(x[-20:])
            longo = np.mean(x[-200:])
            centro = round(curto)
            a, b = (centro, centro) if longo and abs((curto - longo) / longo * 100) > 10 \
                else (centro - 1, centro + 1)
        else:
            a = int(np.floor(np.percentile(x[-50:], 25)))
            b = int(np.ceil(np.percentile(x[-50:], 75)))
        a = max(lo, min(hi, a))
        b = max(a, min(hi, b))
        faixas[nome] = (a, b)
        print(f"{nome:14}: {faixas[nome]}")
    return faixas


def walk_forward(concursos, treino=1000, teste=100, passo=50, premios=None,
                 n_mc=10000, n_candidatos=2000, grupos_filtros=None):
    resultados = []
    inicio = treino
    fold = 0
    while inicio + teste <= len(concursos):
        fold += 1
        tr = concursos[inicio - treino:inicio]
        te = concursos[inicio:inicio + teste]
        try:
            faixas = structural_predictor(tr, "recent")
            seed = SEED_DEFAULT + fold
            ger = Gerador(seed)
            restr = {
                "fixas": [], "semifixas": [], "min_semifixas": 0,
                "max_semifixas": 0, "excluidas": [],
                "faixas": faixas, "grupos_filtros": grupos_filtros,
            }
            pool = ger.gerar_pool(n_candidatos, **restr)
            mc = MonteCarloCoverage(n_mc, seed)
            carteira, _, _ = mc.selecionar(pool, 5, verbose=False)
            bt = backtest(carteira, te, premios)
            resultados.append(bt)
            print(f"Fold {fold} {te[0]['concurso']}-{te[-1]['concurso']} "
                  f"ROI={bt['roi']:+.1f}%")
        except Exception as exc:
            print(f"Fold {fold}: {exc}")
        inicio += passo
    if resultados:
        print(f"Walk-forward: folds={len(resultados)} "
              f"ROI médio={np.mean([x['roi'] for x in resultados]):+.2f}%")
    return resultados

# ============================================================
# UTILIDADES DA CARTEIRA
# ============================================================

def exportar_carteira(carteira, arquivo, meta=None):
    with open(arquivo, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";")
        if meta:
            for k, v in meta.items():
                w.writerow([f"# {k}={v}"])
        w.writerow(["jogo", "d1", "d2", "d3", "d4", "d5", "d6"])
        for i, j in enumerate(sorted(carteira), 1):
            w.writerow([i] + sorted(j))
    print(f"Carteira exportada para {arquivo}")


def resumo_carteira(carteira):
    """Imprime frequência de dezenas e distribuição de filtros."""
    freq = Counter()
    for g in carteira:
        freq.update(g)
    print("\n=== RESUMO DA CARTEIRA ===")
    print("Frequência de dezenas (top 12):")
    for d, c in freq.most_common(12):
        print(f"  {d:02}: {c}")
    ausentes = sorted(set(range(1, 61)) - set(freq))
    if ausentes:
        print(f"Dezenas ausentes: {ausentes}")
    print("Filtros agregados:")
    for nome in FILTROS:
        vals = [extrair_filtro(g, nome) for g in carteira]
        print(f"  {nome:14}: min={min(vals)} max={max(vals)} "
              f"média={np.mean(vals):.2f}")


def analise_grupos_historicos(concursos, grupos_disponiveis):
    print("\n=== GRUPOS — FREQUÊNCIA HISTÓRICA ===")
    for nome, conj in grupos_disponiveis.items():
        vals = [len(set(c["dezenas"]) & conj) for c in concursos]
        if not vals:
            continue
        arr = np.array(vals)
        print(f"{nome:12} ({len(conj):2} dez): "
              f"min={arr.min()} q1={np.percentile(arr,25):.0f} "
              f"med={np.median(arr):.0f} q3={np.percentile(arr,75):.0f} "
              f"max={arr.max()}")

# ============================================================
# GERADOR PRINCIPAL COM MC COVERAGE + GRUPOS
# ============================================================

def _configurar_grupos_menu(disponiveis):
    """Pergunta ao usuário se quer aplicar filtros de grupo; retorna dict ou None."""
    if not input("Aplicar filtros de GRUPOS? (s/N): ").strip().lower() == "s":
        return None
    print("\nGrupos disponíveis:")
    for nome in sorted(disponiveis):
        conj = disponiveis[nome]
        preview = f"{min(conj)}-{max(conj)}" if len(conj) > 3 else ",".join(map(str, sorted(conj)))
        print(f"  {nome:10} ({len(conj):2} dez): {preview}")
    print("\nDigite filtros no formato 'nome:min,max;nome2:min,max2'")
    print("Exemplo: linha1:0,2;moldura:2,4;coluna5:0,1")
    txt = input("> ").strip()
    return parse_grupos_filtros(txt, disponiveis)


def gerar_carteira_mc(concursos, premios=None, grupos_disponiveis=None):
    print("\n=== GERAÇÃO POR MONTE CARLO COVERAGE ===")
    fixas = parse_dezenas(input("Dezenas fixas: "))
    semifixas = parse_dezenas(input("Dezenas semifixas: "))
    min_sf = int(input("Mínimo de semifixas [0]: ").strip() or "0") if semifixas else 0
    max_sf = int(input(f"Máximo de semifixas [{len(semifixas)}]: ").strip()
                 or str(len(semifixas))) if semifixas else 0
    excluidas = parse_dezenas(input("Dezenas excluídas: "))

    faixas = None
    if input("Aplicar filtros estruturais? (s/N): ").strip().lower() == "s":
        faixas = {}
        for nome, (lo, hi) in LIMITES.items():
            raw = input(f"{nome} min,max [{lo},{hi}] (ENTER ignora): ").strip()
            if raw:
                a, b = map(int, raw.replace(";", ",").split(","))
                if a > b or a < lo or b > hi:
                    raise ValueError(f"Faixa inválida: {nome}")
                faixas[nome] = (a, b)
        if not faixas:
            faixas = None

    if grupos_disponiveis is None:
        grupos_disponiveis = construir_grupos_disponiveis()
    grupos_filtros = _configurar_grupos_menu(grupos_disponiveis)

    f, s, e, mi, ma = normalizar_restricoes(fixas, semifixas, excluidas, min_sf, max_sf)
    gf = normalizar_grupos_filtros(grupos_filtros)
    validar_grupos_consistencia(gf, f, e)

    n_jogos = int(input("Quantidade de jogos [5]: ").strip() or "5")
    n_candidatos = int(input("Pool de candidatos [3000]: ").strip() or "3000")
    n_sorteios = int(input("Sorteios Monte Carlo [20000]: ").strip() or "20000")
    seed = int(input(f"Seed [{SEED_DEFAULT}]: ").strip() or str(SEED_DEFAULT))
    peso4 = float(input("Peso cobertura 4+ [1]: ").strip() or "1")
    peso5 = float(input("Peso cobertura 5+ [8]: ").strip() or "8")
    peso6 = float(input("Peso cobertura 6 [40]: ").strip() or "40")
    chunk = int(input("Chunk de sorteios [5000] (Termux: 2000-5000): ").strip() or "5000")

    restr = {
        "fixas": f, "semifixas": s, "min_semifixas": mi,
        "max_semifixas": ma, "excluidas": e,
        "faixas": faixas, "grupos_filtros": gf,
    }
    ger = Gerador(seed)
    pool = ger.gerar_pool(n_candidatos, **restr)
    print(f"\nPool válido: {len(pool):,} / {n_candidatos:,}")
    if len(pool) < n_jogos:
        raise RuntimeError(
            "Pool insuficiente. Aumente candidatos ou flexibilize filtros/grupos."
        )

    mc = MonteCarloCoverage(n_sorteios, seed, peso4, peso5, peso6,
                            chunk_sorteios=chunk, chunk_candidatos=32)
    carteira, detalhes, _ = mc.selecionar(pool, n_jogos)
    ok, msg = auditar_carteira(carteira, **restr)
    if not ok:
        raise AssertionError("Auditoria final: " + msg)

    metricas = mc.medir_carteira(carteira)
    print("\n=== CARTEIRA FINAL ===")
    for i, j in enumerate(carteira, 1):
        print(f"{i:02}. " + " ".join(f"{x:02}" for x in j))
    print("\n=== COBERTURA MONTE CARLO ===")
    print(f"Sorteios simulados: {metricas['sorteios']:,} | seed={metricas['seed']}")
    print(f"4+ : {metricas['cobertura_4+']:,} ({metricas['taxa_4+']:.4%})")
    print(f"5+ : {metricas['cobertura_5+']:,} ({metricas['taxa_5+']:.4%})")
    print(f"6  : {metricas['cobertura_6']:,} ({metricas['taxa_6']:.4%})")
    print(f"Validação: {msg}")
    resumo_carteira(carteira)

    if input("\nExportar carteira para CSV? (s/N): ").strip().lower() == "s":
        arq = input("Arquivo [carteira_megasena.csv]: ").strip() or "carteira_megasena.csv"
        exportar_carteira(carteira, arq, meta={
            "versao": VERSION,
            "seed": seed,
            "n_jogos": n_jogos,
            "n_sorteios": n_sorteios,
            "n_candidatos": n_candidatos,
            "cobertura_4+": metricas["cobertura_4+"],
            "cobertura_5+": metricas["cobertura_5+"],
            "cobertura_6": metricas["cobertura_6"],
            "peso4": peso4, "peso5": peso5, "peso6": peso6,
        })

    if len(concursos) >= 300 and \
            input("Executar avaliação OOS no bloco final? (s/N): ").strip().lower() == "s":
        split = int(len(concursos) * 0.8)
        treino, test = concursos[:split], concursos[split:]
        # Reconstrói carteira usando apenas a mesma configuração (não usa treino)
        gen_oos = Gerador(seed)
        pool_oos = gen_oos.gerar_pool(n_candidatos, **restr)
        mc_oos = MonteCarloCoverage(n_sorteios, seed, peso4, peso5, peso6,
                                    chunk_sorteios=chunk, chunk_candidatos=32)
        carteira_oos, _, _ = mc_oos.selecionar(pool_oos, n_jogos, verbose=False)
        imprimir_backtest(backtest(carteira_oos, test, premios), "BACKTEST OOS")
        print("Nota: filtros configurados manualmente; para teste confirmatório, "
              "fixe-os antes do período de teste.")
    return carteira

# ============================================================
# MENU PRINCIPAL
# ============================================================

def pedir_int(prompt, default, minimo=None, maximo=None):
    x = int(input(f"{prompt} [{default}]: ").strip() or default)
    if minimo is not None and x < minimo:
        raise ValueError(f"Mínimo {minimo}")
    if maximo is not None and x > maximo:
        raise ValueError(f"Máximo {maximo}")
    return x


def menu_configurar_grupos(grupos_disponiveis):
    print("\n=== GRUPOS DISPONÍVEIS ===")
    for nome in sorted(grupos_disponiveis):
        conj = grupos_disponiveis[nome]
        preview = ", ".join(map(str, sorted(conj)[:8])) + ("..." if len(conj) > 8 else "")
        print(f"  {nome:10} ({len(conj):2} dez): {preview}")
    print("\nGrupos customizados podem ser adicionados em 'grupos_megasena.csv'")
    print("Formato: nome;min;max;dezenas_separadas_por_virgula")
    if input("Recarregar grupos customizados do CSV? (s/N): ").strip().lower() == "s":
        custom = carregar_grupos_custom()
        grupos_disponiveis = construir_grupos_disponiveis(custom)
        print(f"Grupos recarregados: {len(grupos_disponiveis)}")
    return grupos_disponiveis


def main():
    print("=" * 72)
    print(f"MEGA-SENA LAB v{VERSION} — MONTE CARLO COVERAGE + GRUPOS")
    print("=" * 72)
    arquivo = input("CSV resultados [resultados_megasena.csv]: ").strip() \
        or "resultados_megasena.csv"
    concursos = carregar_resultados(arquivo)
    if not concursos:
        print("Sem histórico válido. Encerrando.")
        return
    premios = carregar_premios(
        input("CSV prêmios [premios_megasena.csv]: ").strip() or "premios_megasena.csv"
    )

    custom_grupos = carregar_grupos_custom()
    grupos_disponiveis = construir_grupos_disponiveis(custom_grupos)

    while True:
        print("""
1. Gerar carteira por MONTE CARLO COVERAGE (com grupos)
2. Backtest temporal com MC Coverage (treino/teste)
3. Ranking de poder preditivo dos filtros
4. Controle Monte Carlo dos padrões
5. Teste concurso a concurso
6. Structural Predictor
7. Walk-forward com MC Coverage (com grupos)
8. Análise de ciclos de cobertura
9. Grupos — visualizar / recarregar / análise histórica
0. Sair
""")
        op = input("Escolha: ").strip()
        try:
            if op == "1":
                gerar_carteira_mc(concursos, premios, grupos_disponiveis)
            elif op == "2":
                split = pedir_int("Concursos no treino", int(len(concursos) * 0.7),
                                  100, len(concursos) - 1)
                ng = pedir_int("Quantidade de jogos", 5, 1, 100)
                nc = pedir_int("Pool candidatos", 2500, ng, 100000)
                nd = pedir_int("Sorteios MC", 15000, 100, 500000)
                seed = pedir_int("Seed", SEED_DEFAULT, 0)
                gf = _configurar_grupos_menu(grupos_disponiveis)
                gf = normalizar_grupos_filtros(gf)
                treino, teste = concursos[:split], concursos[split:]
                gen = Gerador(seed)
                pool = gen.gerar_pool(nc, grupos_filtros=gf)
                mc = MonteCarloCoverage(nd, seed, chunk_sorteios=4000,
                                        chunk_candidatos=32)
                carteira, _, _ = mc.selecionar(pool, ng)
                imprimir_backtest(backtest(carteira, teste, premios), "BACKTEST OOS")
                print("O bloco de teste não foi usado para gerar a carteira.")
            elif op == "3":
                raw = input("Tamanhos de bloco [50,100,200,500]: ").strip()
                ranking_preditivo(concursos,
                                  tuple(map(int, raw.split(","))) if raw
                                  else (50, 100, 200, 500))
            elif op == "4":
                n = pedir_int("Simulações", 100, 1, 2000)
                controle_monte_carlo_padroes(concursos, n)
            elif op == "5":
                teste_concurso_a_concurso(concursos, pedir_int("Histórico mínimo", 200, 1))
            elif op == "6":
                metodo = "ipe" if input("1=recente, 2=IPE [1]: ").strip() == "2" \
                    else "recent"
                structural_predictor(concursos, metodo)
            elif op == "7":
                gf = _configurar_grupos_menu(grupos_disponiveis)
                gf = normalizar_grupos_filtros(gf)
                walk_forward(concursos,
                             pedir_int("Treino", 1000, 100),
                             pedir_int("Teste", 100, 1),
                             pedir_int("Passo", 50, 1),
                             premios,
                             pedir_int("Sorteios MC por fold", 10000, 100),
                             pedir_int("Candidatos por fold", 2000, 5),
                             grupos_filtros=gf)
            elif op == "8":
                todos = set(range(1, 61))
                vistos = set()
                ciclo = []
                for c in reversed(concursos):
                    vistos.update(c["dezenas"])
                    ciclo.append(c["concurso"])
                    if vistos == todos:
                        break
                print(f"Ciclo atual: {len(ciclo)} concursos | "
                      f"ausentes={sorted(todos - vistos)}")
            elif op == "9":
                grupos_disponiveis = menu_configurar_grupos(grupos_disponiveis)
                if input("Rodar análise histórica dos grupos? (s/N): ").strip().lower() == "s":
                    analise_grupos_historicos(concursos, grupos_disponiveis)
            elif op == "0":
                print("Encerrando.")
                break
            else:
                print("Opção inválida.")
        except KeyboardInterrupt:
            print("\nOperação interrompida.")
        except Exception as exc:
            print(f"\nERRO: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()

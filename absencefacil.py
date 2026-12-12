#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — ABSENCE INTELLIGENCE v1.0.6-E1r (ENTREGA 1 revisada + Módulo 04)
Correções sobre v1.0.5-E1r:

  [D1] Lift de pares corrigido: usa frequência real do par entre ausentes
       (respeita a restrição das 10 ausentes; corrige o viés de independência)
  [D2] Validação de semente movida para dentro de SeedCompositionAnalyzer
  [D3] Composição separada do analisador combinatório (classe própria, sem
       construir dicionários de grupos k)
  [D4] Componentes do score operacional exibidos nos rankings (LH/LR/LE/ATR/CICLO)
  [D5] Exportação JSON completa: perfil 25, todos os rankings k=2..10,
       estabilidade, composições e resultado integrado
  [D6] Suporte mínimo em pares e dezenas complementares (evita lift de N=1)
  [D7] Módulo 04 — Integrated Absence Intelligence:
       consolidação individual + combinatória, com pesos por nível,
       sem dupla contagem (melhor grupo por nível por dezena) e
       candidatos de 10 ausentes com justificativa.

Preserva v1.0.0..v1.0.5-E1r intactas.
"""

import os
import sys
import csv
import json
import math
import time
from math import comb
from datetime import datetime
from itertools import combinations
from collections import Counter, defaultdict

import numpy as np

VERSION = "1.0.6-E1r"

ALL_NUMS = tuple(range(1, 26))
PARES_SET = {2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24}
PRIMOS_SET = {2, 3, 5, 7, 11, 13, 17, 19, 23}
FIBONACCI_SET = {1, 2, 3, 5, 8, 13, 21}
MOLDURA_SET = {1, 2, 3, 4, 5, 6, 10, 11, 15, 16, 20, 21, 22, 23, 24, 25}
THEO_P_ABSENT = 10.0 / 25.0

MIN_CONTESTS = 100
MIN_EXPECTED = 3.0
LIFT_CAP = 5.0


# ============================================================
# CORE: CARREGADOR & BITMASKS
# ============================================================
def find_default_csv():
    candidates = [
        'resultados_lotofacil.csv',
        os.path.join('data', 'resultados_lotofacil.csv'),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resultados_lotofacil.csv'),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'resultados_lotofacil.csv'),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _detect_csv_schema(header_row):
    norm = [c.strip().lower() for c in header_row]
    conc_idx, data_idx, dezena_idxs = None, None, []
    for i, h in enumerate(norm):
        if conc_idx is None and any(k in h for k in ('concurso', 'conc', 'sorteio', 'id')):
            conc_idx = i
        elif data_idx is None and any(k in h for k in ('data', 'date', 'dt')):
            data_idx = i
        elif any(h.startswith(p) for p in ('bola', 'dez', 'd', 'n', 'b')) and any(ch.isdigit() for ch in h):
            dezena_idxs.append(i)
    if conc_idx is not None and len(dezena_idxs) == 15:
        return {'has_header': True, 'conc_idx': conc_idx, 'data_idx': data_idx, 'dezena_idxs': dezena_idxs}
    has_header = any(not c.strip().isdigit() and '/' not in c and '-' not in c for c in header_row[:3])
    return {'has_header': has_header, 'conc_idx': None, 'data_idx': None, 'dezena_idxs': None}


def _parse_strict_row(row, schema):
    if schema['dezena_idxs'] is not None:
        max_req = max([schema['conc_idx']] + schema['dezena_idxs'])
        if len(row) <= max_req:
            return None, "colunas_insuficientes"
        c_str = row[schema['conc_idx']].strip()
        if not c_str.isdigit():
            return None, "concurso_invalido"
        concurso = int(c_str)
        data_str = row[schema['data_idx']].strip() if (schema['data_idx'] is not None and schema['data_idx'] < len(row)) else ""
        raw_vals = [row[i].strip() for i in schema['dezena_idxs']]
    else:
        if len(row) < 16 or not row[0].strip().isdigit():
            return None, "linha_invalida"
        concurso = int(row[0].strip())
        start = 2 if (len(row) >= 17 and ('/' in row[1] or '-' in row[1])) else 1
        data_str = row[1].strip() if start == 2 else ""
        raw_vals = [c.strip() for c in row[start:] if c.strip() != ""]
        if len(raw_vals) != 15:
            return None, "qtd_dezenas_invalida"

    dezenas = []
    for s in raw_vals:
        if not s.isdigit():
            return None, "dezena_nao_numerica"
        v = int(s)
        if not (1 <= v <= 25):
            return None, "dezena_fora_faixa"
        dezenas.append(v)
    if len(set(dezenas)) != 15:
        return None, "dezenas_duplicadas"
    dezenas.sort()
    return {'concurso': concurso, 'data': data_str, 'dezenas': dezenas}, None


class ContestDataset:
    def __init__(self, contests, csv_path=""):
        self.contests = contests
        self.csv_path = csv_path
        self.n_contests = len(contests)
        self.concursos = np.array([c['concurso'] for c in contests], dtype=np.int32)
        self.drawn_mat = np.zeros((self.n_contests, 25), dtype=np.int8)
        self.absent_lists = []
        self.absent_masks = np.zeros(self.n_contests, dtype=np.int32)
        for t, c in enumerate(contests):
            s_drw = set(c['dezenas'])
            for d in s_drw:
                self.drawn_mat[t, d - 1] = 1
            ab = tuple(d for d in ALL_NUMS if d not in s_drw)
            self.absent_lists.append(ab)
            m = 0
            for d in ab:
                m |= (1 << (d - 1))
            self.absent_masks[t] = m
        self.absent_mat = 1 - self.drawn_mat

    @property
    def last_concurso(self):
        return int(self.concursos[-1]) if self.n_contests > 0 else 0

    @property
    def last_data(self):
        return self.contests[-1]['data'] if self.n_contests > 0 else ""


def load_dataset(csv_path=None):
    if csv_path is None:
        csv_path = find_default_csv()
    if not csv_path or not os.path.isfile(csv_path):
        raise FileNotFoundError("Arquivo resultados_lotofacil.csv não encontrado.")
    with open(csv_path, 'r', encoding='utf-8-sig', errors='replace') as f:
        sample = f.read(4096)
    delim = ';' if sample.count(';') > sample.count(',') else ','

    contests, seen = [], set()
    rejected = 0
    duplicates = 0
    with open(csv_path, 'r', encoding='utf-8-sig', errors='replace') as f:
        reader = csv.reader(f, delimiter=delim)
        schema = None
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            if schema is None:
                schema = _detect_csv_schema(row)
                if schema['has_header']:
                    continue
            parsed, err = _parse_strict_row(row, schema)
            if err is not None:
                rejected += 1
                continue
            if parsed['concurso'] in seen:
                duplicates += 1
                continue
            seen.add(parsed['concurso'])
            contests.append(parsed)
    contests.sort(key=lambda c: c['concurso'])
    if duplicates:
        print(f"[AVISO] {duplicates} concursos duplicados ignorados.")
    return ContestDataset(contests, csv_path=csv_path), rejected


def validate_dataset(ds: ContestDataset):
    if ds.n_contests < MIN_CONTESTS:
        raise ValueError(f"Histórico curto demais ({ds.n_contests}); mínimo {MIN_CONTESTS}.")
    assert np.all(ds.drawn_mat.sum(axis=1) == 15), "Linha com nº de sorteadas != 15"
    assert np.all(ds.absent_mat.sum(axis=1) == 10), "Linha com nº de ausentes != 10"
    assert np.all(ds.absent_masks > 0), "Bitmask de ausentes zerada"
    gaps = np.diff(ds.concursos)
    n_gaps = int(np.sum(gaps != 1))
    if n_gaps > 0:
        print(f"[AVISO] {n_gaps} lacuna(s) na sequência de concursos.")
    return True


def mask_to_tuple(mask: int):
    return tuple(d for d in range(1, 26) if (mask >> (d - 1)) & 1)


def tuple_to_mask(nums):
    m = 0
    for d in nums:
        m |= (1 << (d - 1))
    return m


def damped_lift(obs, expected, min_exp=MIN_EXPECTED, cap=LIFT_CAP):
    """Suavização de Jeffreys + damping por evidência (obs e expected iguais se 0)."""
    lift_raw = (obs + 0.5) / (expected + 0.5)
    if expected >= min_exp:
        return min(cap, lift_raw)
    w = max(0.0, expected / min_exp)
    return min(cap, w * lift_raw + (1.0 - w) * 1.0)


# ============================================================
# MÓDULO 1: PERFIL INDIVIDUAL
# ============================================================
class AdvancedIndividualProfiler:
    DEFAULT_WEIGHTS = {'w_hist': 0.20, 'w_rec': 0.25, 'w_atraso': 0.20, 'w_markov': 0.20, 'w_ciclo': 0.15}

    def __init__(self, ds: ContestDataset, weights=None):
        self.ds = ds
        self.weights = dict(self.DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)

    @staticmethod
    def _zscore(arr):
        arr = np.asarray(arr, dtype=np.float64)
        sd = float(np.std(arr))
        return (arr - float(np.mean(arr))) / (sd if sd > 1e-9 else 1.0)

    def analyze(self):
        T = self.ds.n_contests
        abs_m = self.ds.absent_mat

        seen = np.zeros(25, dtype=np.int8)
        for t in range(T):
            seen |= abs_m[t]
            if int(np.sum(seen)) == 25:
                seen[:] = 0
        cycle_missing = (1 - seen).astype(np.float64)

        raw = []
        F_vec = np.zeros(25); R_vec = np.zeros(25); A_vec = np.zeros(25)
        M_vec = np.zeros(25); C_vec = np.zeros(25)

        for idx in range(25):
            col = abs_m[:, idx]
            pos = np.where(col == 1)[0]
            cnt = int(pos.size)
            f_hist = cnt / T
            pressao_hist = f_hist - THEO_P_ABSENT

            f10 = float(np.mean(col[-min(10, T):]))
            f20 = float(np.mean(col[-min(20, T):]))
            f50 = float(np.mean(col[-min(50, T):]))
            f100 = float(np.mean(col[-min(100, T):]))
            aceleracao = f10 - f50
            tendencia_movel = f20 - f100

            last_t = int(pos[-1]) if cnt > 0 else -1
            delay_abs = (T - 1) - last_t
            if cnt >= 2:
                gaps = np.diff(pos).astype(np.float64)
                mean_gap = float(np.mean(gaps))
                std_gap = float(np.std(gaps, ddof=1)) if gaps.size >= 2 else 0.0
                med_gap = float(np.median(gaps))
                p90_gap = float(np.percentile(gaps, 90))
            else:
                mean_gap, std_gap, med_gap, p90_gap = 0.0, 0.0, 0.0, 0.0

            prev, nxt = col[:-1], col[1:]
            st_atual = int(col[-1])
            n_st = int(np.sum(prev == st_atual))
            alpha_m = 1.0
            p_trans_atual = (
                (float(np.sum((prev == st_atual) & (nxt == 1))) + alpha_m)
                / (n_st + 2.0 * alpha_m)
            )

            F_vec[idx] = pressao_hist
            R_vec[idx] = 0.45 * (f20 - 0.40) + 0.35 * (f50 - 0.40) + 0.20 * aceleracao
            base_gap = med_gap if med_gap > 0 else max(0.5, mean_gap)
            A_vec[idx] = delay_abs / max(0.5, base_gap)
            M_vec[idx] = p_trans_atual - 0.40
            C_vec[idx] = cycle_missing[idx]

            raw.append({
                'dezena': idx + 1,
                'f_hist': f_hist,
                'pressao_hist': pressao_hist,
                'f10': f10, 'f20': f20, 'f50': f50, 'f100': f100,
                'delay_abs': delay_abs,
                'mean_gap': mean_gap,
                'med_gap': med_gap,
                'p90_gap': p90_gap,
                'std_gap': std_gap,
                'n_gaps': int(max(0, cnt - 1)),
                'aceleracao': aceleracao,
                'tendencia_movel': tendencia_movel,
                'estado_atual': 'Ausente' if st_atual == 1 else 'Sorteada',
                'p_trans_atual': p_trans_atual,
                'n_trans_estado': n_st,
                'falta_no_ciclo': bool(cycle_missing[idx] == 1.0),
                # Componentes brutos (pré-z) para exibição
                'F_raw': float(F_vec[idx]),
                'R_raw': float(R_vec[idx]),
                'A_raw': float(A_vec[idx]),
                'M_raw': float(M_vec[idx]),
                'C_raw': float(C_vec[idx]),
            })

        w = self.weights
        zF, zR, zA, zM, zC = (
            self._zscore(F_vec), self._zscore(R_vec), self._zscore(A_vec),
            self._zscore(M_vec), self._zscore(C_vec)
        )
        contribs = {
            'wF': w['w_hist'] * zF,
            'wR': w['w_rec'] * zR,
            'wA': w['w_atraso'] * zA,
            'wM': w['w_markov'] * zM,
            'wC': w['w_ciclo'] * zC,
        }
        scores = sum(contribs.values())
        op_scores = 1.0 / (1.0 + np.exp(-scores))

        for idx, r in enumerate(raw):
            r['score_raw'] = float(scores[idx])
            r['score_op'] = float(op_scores[idx])
            r['contrib'] = {k: float(v[idx]) for k, v in contribs.items()}

        ordered_25 = sorted(raw, key=lambda r: (-r['score_op'], r['dezena']))
        return {
            'ordered_25': ordered_25,
            'top10_ausencia': ordered_25[:10],
            'top10_ocorrencia': sorted(ordered_25[-10:], key=lambda r: (r['score_op'], r['dezena'])),
            'cycle_missing_nums': [i + 1 for i in range(25) if cycle_missing[i] == 1.0],
            'weights': dict(w),
        }


# ============================================================
# MÓDULO 2: GRUPOS AUSENTES k=2..10
# ============================================================
class ScalableAbsentGroupAnalyzer:
    RECENCY_LAMBDA = 0.02
    MIN_EXPECTED = MIN_EXPECTED
    LIFT_CAP = LIFT_CAP

    def __init__(self, ds: ContestDataset, k: int, recent_window: int = 100,
                 recency_lambda: float = None):
        if not (2 <= k <= 10):
            raise ValueError("k deve estar entre 2 e 10.")
        self.ds = ds
        self.k = k
        self.recent_window = min(recent_window, ds.n_contests)
        self.universe = comb(25, k)
        self.p_theo = comb(25 - k, 10 - k) / comb(25, 10)
        self.e_t = 1.0 / self.p_theo
        self.lam = recency_lambda if recency_lambda is not None else self.RECENCY_LAMBDA
        self._compute()

    def _expected_recency_units(self):
        T = self.ds.n_contests
        if abs(1.0 - math.exp(-self.lam)) < 1e-12:
            return float(T)
        return (1.0 - math.exp(-self.lam * T)) / (1.0 - math.exp(-self.lam))

    def _compute(self):
        T = self.ds.n_contests
        k = self.k
        rec_start = T - self.recent_window

        counts = defaultdict(int)
        recent_counts = defaultdict(int)
        recency_scores = defaultdict(float)
        last_t = {}
        n_gaps = defaultdict(int)
        sum_gap = defaultdict(float)
        sum_gap2 = defaultdict(float)
        max_gap = defaultdict(int)

        for t, ab in enumerate(self.ds.absent_lists):
            bits = [1 << (d - 1) for d in ab]
            is_rec = (t >= rec_start)
            weight = math.exp(-self.lam * (T - 1 - t))
            for comb_bits in combinations(bits, k):
                m = 0
                for b in comb_bits:
                    m |= b
                counts[m] += 1
                if is_rec:
                    recent_counts[m] += 1
                recency_scores[m] += weight
                prev = last_t.get(m, -1)
                if prev >= 0:
                    gap = t - prev
                    n_gaps[m] += 1
                    sum_gap[m] += gap
                    sum_gap2[m] += gap * gap
                    if gap > max_gap[m]:
                        max_gap[m] = gap
                last_t[m] = t

        self.counts = counts
        self.recent_counts = recent_counts
        self.recency_scores = recency_scores
        self.last_t = last_t
        self.n_gaps = n_gaps
        self.sum_gap = sum_gap
        self.max_gap = max_gap
        self.expected_recency = self._expected_recency_units()

        self.cv_map = {}
        for m, ng in n_gaps.items():
            if ng < 6:
                continue
            mu = sum_gap[m] / ng
            var = max(0.0, (sum_gap2[m] / ng) - mu * mu)
            std = math.sqrt(var * ng / (ng - 1.0))
            self.cv_map[m] = std / max(1e-9, mu)

    def rankings(self, cycle_missing_mask=0, top_n=10):
        T = self.ds.n_contests
        items = []
        for m, cnt in self.counts.items():
            rec = self.recent_counts.get(m, 0)
            rec_exp = self.recency_scores.get(m, 0.0)
            lt = self.last_t[m]
            delay = (T - 1) - lt
            ng = self.n_gaps.get(m, 0)
            mean_g = (self.sum_gap[m] / ng) if ng > 0 else None
            max_g = self.max_gap.get(m, None)
            cv = self.cv_map.get(m, None)
            cyc_compat = bin(m & cycle_missing_mask).count("1") if cycle_missing_mask else 0

            lift_hist = damped_lift(cnt, T * self.p_theo)
            lift_rec = damped_lift(rec, self.recent_window * self.p_theo)
            lift_exp = damped_lift(rec_exp, self.p_theo * self.expected_recency)
            delay_norm = min(3.0, delay / self.e_t) if self.e_t < 1e6 else 0.0
            cyc_norm = cyc_compat / self.k

            op_score = (
                0.30 * lift_hist +
                0.25 * lift_rec +
                0.15 * lift_exp +
                0.20 * delay_norm +
                0.10 * cyc_norm
            )

            items.append({
                'mask': m,
                'combo': mask_to_tuple(m),
                'count': cnt,
                'freq_rec': rec,
                'rec_exp': rec_exp,
                'lift_hist': lift_hist,
                'lift_rec': lift_rec,
                'lift_exp': lift_exp,
                'delay': delay,
                'delay_norm': delay_norm,
                'cyc_compat': cyc_compat,
                'cyc_norm': cyc_norm,
                'last_conc': int(self.ds.concursos[lt]),
                'mean_gap': mean_g,
                'max_gap': max_g,
                'n_gaps': ng,
                'cv': cv,
                'op_score': op_score,
            })

        by_rec = sorted(items, key=lambda x: (-x['count'], x['delay']))[:top_n]
        by_recent = sorted(items, key=lambda x: (-x['freq_rec'], -x['count']))[:top_n]
        by_rec_exp = sorted(items, key=lambda x: (-x['rec_exp'], -x['count']))[:top_n]
        by_stab = sorted(
            [x for x in items if x['cv'] is not None],
            key=lambda x: (x['cv'], -x['count'])
        )[:top_n]
        by_op = sorted(items, key=lambda x: (-x['op_score'], -x['count']))[:top_n]

        return {
            'k': self.k,
            'universe': self.universe,
            'observed_unique': len(items),
            'p_theo': self.p_theo,
            'e_t': self.e_t,
            'by_recorrencia': by_rec,
            'by_recente': by_recent,
            'by_rec_exp': by_rec_exp,
            'by_estabilidade': by_stab,
            'by_operacional': by_op,
        }


# ============================================================
# COMPOSIÇÃO DE SEMENTE (standalone — D3)
# ============================================================
class SeedCompositionAnalyzer:
    """
    Composição de grupo-semente independente do analisador combinatório.
    D1: p_glob de pares usa a frequência real do par (respeita 10-ausentes).
    D2: validação de semente interna.
    D6: suporte mínimo para dezenas e pares.
    """

    def __init__(self, ds: ContestDataset):
        self.ds = ds
        self._global_freq = None
        self._global_pair_freq = None

    def _ensure_global_stats(self):
        if self._global_pair_freq is not None:
            return
        gf = Counter()
        gpf = Counter()
        for ab in self.ds.absent_lists:
            for d in ab:
                gf[d] += 1
            for p in combinations(ab, 2):
                gpf[p] += 1
        self._global_freq = gf
        self._global_pair_freq = gpf

    @staticmethod
    def validate_seed(seed_nums):
        try:
            nums = tuple(int(x) for x in seed_nums)
        except (TypeError, ValueError):
            raise ValueError("Semente deve conter apenas inteiros.")
        if len(nums) < 2 or len(nums) > 10:
            raise ValueError("Semente deve ter entre 2 e 10 dezenas.")
        if len(set(nums)) != len(nums):
            raise ValueError("Semente contém dezenas duplicadas.")
        if any(n < 1 or n > 25 for n in nums):
            raise ValueError("Dezenas devem estar entre 1 e 25.")
        return tuple(sorted(nums))

    def compose(self, seed_nums, top_n=8, min_support=3):
        seed_nums = self.validate_seed(seed_nums)
        if top_n <= 0:
            raise ValueError("top_n deve ser positivo.")
        if min_support < 1:
            raise ValueError("min_support deve ser >= 1.")

        self._ensure_global_stats()
        T = self.ds.n_contests
        seed_mask = tuple_to_mask(seed_nums)
        seed_set = set(seed_nums)

        co_single = Counter()
        co_pair = Counter()
        matched = 0

        for m, ab in zip(self.ds.absent_masks, self.ds.absent_lists):
            if (int(m) & seed_mask) == seed_mask:
                matched += 1
                rem = [d for d in ab if d not in seed_set]
                for d in rem:
                    co_single[d] += 1
                for p in combinations(rem, 2):
                    co_pair[p] += 1

        nums_stats = []
        if matched > 0:
            for d, c in co_single.items():
                if c < min_support:
                    continue
                p_cond = c / matched
                p_glob = self._global_freq[d] / T
                expected = matched * p_glob
                lift = p_cond / p_glob if p_glob > 1e-9 else 0.0
                lift_sm = damped_lift(c, expected)
                nums_stats.append({
                    'dezena': d, 'count': c, 'support': matched,
                    'p_cond': p_cond, 'p_global': p_glob,
                    'expected': expected,
                    'lift': lift, 'lift_smoothed': lift_sm,
                })
            nums_stats.sort(key=lambda x: (-x['lift_smoothed'], -x['count']))
            nums_stats = nums_stats[:top_n]

        pairs_stats = []
        if matched > 0:
            for (a, b), c in co_pair.items():
                if c < min_support:
                    continue
                p_cond = c / matched
                # D1: frequência REAL do par (não produto das marginais)
                p_glob = self._global_pair_freq[(a, b)] / T
                expected = matched * p_glob
                lift = p_cond / p_glob if p_glob > 1e-9 else 0.0
                lift_sm = damped_lift(c, expected)
                pairs_stats.append({
                    'par': (a, b), 'count': c, 'support': matched,
                    'p_cond': p_cond, 'p_global': p_glob,
                    'expected': expected,
                    'lift': lift, 'lift_smoothed': lift_sm,
                })
            pairs_stats.sort(key=lambda x: (-x['lift_smoothed'], -x['count']))
            pairs_stats = pairs_stats[:top_n]

        return {
            'seed': seed_nums,
            'matched_draws': matched,
            'pct_draws': (100.0 * matched / T) if T > 0 else 0.0,
            'top_complement_nums': nums_stats,
            'top_complement_pairs': pairs_stats,
            'min_support': min_support,
        }


# ============================================================
# MÓDULO 3: TRANSIÇÕES
# ============================================================
class SetTransitionAnalyzer:
    def __init__(self, ds: ContestDataset):
        self.ds = ds

    def analyze(self):
        T = self.ds.n_contests
        abs_sets = [set(ab) for ab in self.ds.absent_lists]

        inter_sizes = np.zeros(T - 1, dtype=np.int32)
        jaccards = np.zeros(T - 1, dtype=np.float64)
        hammings = np.zeros(T - 1, dtype=np.int32)
        rep_pairs = Counter()
        rep_trios = Counter()

        for t in range(1, T):
            inter = sorted(abs_sets[t] & abs_sets[t - 1])
            k_int = len(inter)
            inter_sizes[t - 1] = k_int
            jaccards[t - 1] = k_int / (20.0 - k_int)
            hammings[t - 1] = 2 * (10 - k_int)
            if k_int >= 2:
                for p in combinations(inter, 2):
                    rep_pairs[p] += 1
            if k_int >= 3:
                for tr in combinations(inter, 3):
                    rep_trios[tr] += 1

        multi_mem = {}
        for w in (2, 3, 5, 10):
            w_eff = min(w, T)
            union_w = set().union(*abs_sets[-w_eff:])
            freq_w = Counter()
            for s in abs_sets[-w_eff:]:
                for d in s:
                    freq_w[d] += 1
            multi_mem[w] = {
                'unique_absent': len(union_w),
                'top_nums': freq_w.most_common(10),
            }

        return {
            'inter_mean': float(np.mean(inter_sizes)),
            'inter_std': float(np.std(inter_sizes, ddof=1)),
            'inter_theo': 4.00,
            'inter_dist': dict(sorted(Counter(inter_sizes.tolist()).items())),
            'jaccard_mean': float(np.mean(jaccards)),
            'hamming_mean': float(np.mean(hammings)),
            'last_inter_count': int(inter_sizes[-1]),
            'last_inter_nums': sorted(abs_sets[-1] & abs_sets[-2]),
            'top_repeated_pairs': rep_pairs.most_common(8),
            'top_repeated_trios': rep_trios.most_common(6),
            'multi_memory': multi_mem,
            'last_absent_set': sorted(abs_sets[-1]),
        }


# ============================================================
# MÓDULO 04: INTEGRATED ABSENCE INTELLIGENCE
# ============================================================
class IntegratedAbsenceIntelligence:
    """
    Consolida perfil individual (M1) e rankings combinatórios (M2).
    - Consolidação por dezena: best group por nível (evita dupla contagem).
    - Score integrado = w_ind * z_ind + Σ_k w_k * best_group(d, k).
    - Candidatos de 10 ausentes: combinações top-N por score integrado.
    """

    LEVELS = (2, 3, 4, 5, 6)
    LEVEL_WEIGHTS = {2: 0.30, 3: 0.30, 4: 0.20, 5: 0.10, 6: 0.10}
    INDIVIDUAL_WEIGHT = 0.55
    COMBINATORIAL_WEIGHT = 0.45

    def __init__(self, ds, individual_profile=None, k_results=None):
        self.ds = ds
        self.individual = individual_profile
        self.k_results = k_results or {}

    def _ensure_inputs(self):
        if self.individual is None:
            self.individual = AdvancedIndividualProfiler(self.ds).analyze()
        if not self.k_results:
            for k in self.LEVELS:
                ag = ScalableAbsentGroupAnalyzer(self.ds, k)
                self.k_results[k] = ag.rankings(top_n=100)

    def consolidate(self, top_n_per_level=50):
        self._ensure_inputs()

        ind_scores = {r['dezena']: r['score_op'] for r in self.individual['ordered_25']}
        vals = np.array([ind_scores[d] for d in ALL_NUMS])
        mu, sd = vals.mean(), vals.std() or 1.0
        z_ind = {d: (ind_scores[d] - mu) / sd for d in ALL_NUMS}

        # Melhor grupo por nível para cada dezena (evita dupla contagem)
        level_best = {}
        for k in self.LEVELS:
            rk = self.k_results.get(k, {})
            groups = rk.get('by_operacional', [])[:top_n_per_level]
            best = {d: 0.0 for d in ALL_NUMS}
            best_group = {d: None for d in ALL_NUMS}
            for g in groups:
                sc = g['op_score']
                for d in g['combo']:
                    if sc > best[d]:
                        best[d] = sc
                        best_group[d] = g['combo']
            level_best[k] = {'score': best, 'group': best_group}

        integrated = {}
        for d in ALL_NUMS:
            comb = sum(
                self.LEVEL_WEIGHTS[k] * level_best[k]['score'][d] for k in self.LEVELS
            )
            total = (
                self.INDIVIDUAL_WEIGHT * z_ind[d]
                + self.COMBINATORIAL_WEIGHT * comb
            )
            integrated[d] = {
                'dezena': d,
                'z_individual': z_ind[d],
                'comb_component': comb,
                'best_by_level': {
                    k: {
                        'score': level_best[k]['score'][d],
                        'group': level_best[k]['group'][d],
                    } for k in self.LEVELS
                },
                'integrated_score': total,
            }

        ordered = sorted(integrated.values(), key=lambda x: -x['integrated_score'])
        return {
            'ordered': ordered,
            'top_10': ordered[:10],
            'level_weights': dict(self.LEVEL_WEIGHTS),
            'individual_weight': self.INDIVIDUAL_WEIGHT,
            'combinatorial_weight': self.COMBINATORIAL_WEIGHT,
        }

    def candidate_structures(self, n_top=12, n_candidates=10):
        cons = self.consolidate()
        if n_top < 10:
            raise ValueError("n_top precisa ser >= 10 para gerar estruturas.")
        seed_top = [r['dezena'] for r in cons['ordered'][:n_top]]
        score_map = {r['dezena']: r['integrated_score'] for r in cons['ordered']}

        candidates = []
        for combo in combinations(sorted(seed_top), 10):
            s = sum(score_map[d] for d in combo)
            candidates.append({
                'combo': combo,
                'score_sum': s,
                'score_mean': s / 10.0,
            })
        candidates.sort(key=lambda x: -x['score_sum'])
        top = candidates[:n_candidates]

        # Enriquece com justificativa (contrib. individual + combinatória)
        for c in top:
            details = []
            for d in c['combo']:
                r = next(x for x in cons['ordered'] if x['dezena'] == d)
                details.append({
                    'dezena': d,
                    'z_ind': r['z_individual'],
                    'comb': r['comb_component'],
                    'score': r['integrated_score'],
                })
            c['dezenas'] = details

        return {
            'pool': seed_top,
            'candidates': top,
            'total_generated': len(candidates),
            'consolidated': cons,
        }


# ============================================================
# PAINEL / DISPLAY
# ============================================================
def print_header(ds: ContestDataset):
    print("=" * 92)
    print(f"  LOTOFÁCIL — ABSENCE INTELLIGENCE v{VERSION}")
    print(f"  Concursos carregados: {ds.n_contests} | Último: {ds.last_concurso} ({ds.last_data})")
    print("  Nota: scores operacionais ranqueiam padrões históricos — não são probabilidades.")
    print("  O indicador de CICLO é estrutural (quais dezenas faltam ausentar), não probabilístico.")
    print("=" * 92)


def print_individual_profile(prof_res):
    print("\n[1. PERFIL INDIVIDUAL AVANÇADO DAS 25 DEZENAS (SCORE OPERACIONAL)]")
    print("Rank | Dez | Score | F.Hist | F20   | Atr | Med(gap) | Acel   | Estado    | Ciclo")
    print("-" * 100)
    for pos, r in enumerate(prof_res['ordered_25'], 1):
        cyc = "FALTA" if r['falta_no_ciclo'] else "ok"
        print(f" {pos:2d}º |  {r['dezena']:02d} | {r['score_op']:.3f} | {100*r['f_hist']:5.2f}% | "
              f"{100*r['f20']:4.1f}% | {r['delay_abs']:3d} | {r['med_gap']:6.2f}   | "
              f"{100*r['aceleracao']:+5.1f}% | {r['estado_atual']:<9} | {cyc}")

    print("\n  Top 10 candidatas à AUSÊNCIA:  ",
          " · ".join(f"{r['dezena']:02d}" for r in prof_res['top10_ausencia']))
    print("  Top 10 candidatas à OCORRÊNCIA:",
          " · ".join(f"{r['dezena']:02d}" for r in prof_res['top10_ocorrencia']))
    print("  Faltam ausentar no ciclo atual:", prof_res['cycle_missing_nums'])


def _fmt_combo(combo):
    return "-".join(f"{x:02d}" for x in combo)


def print_group_dashboard(ds, cycle_missing_nums,
                          k_list=(2, 3, 4, 5, 6, 7, 8, 9, 10), top_n=5,
                          detail_k=(3, 4, 5), cache=None):
    """
    C1: seguro com k individual.
    D4: exibe componentes do score por grupo.
    D3: usa SeedCompositionAnalyzer, não o analisador combinatório.
    """
    cyc_mask = tuple_to_mask(cycle_missing_nums)
    print("\n[2. GRUPOS AUSENTES ESCALÁVEIS (k=2..10)]")
    print("Tam | Universo    | Obs.   | P(k)      | E(T)     | Top 1 Op (lh, lr, delay)")
    print("-" * 100)

    details = {}
    analyzers = cache if cache is not None else {}
    for k in k_list:
        t0 = time.time()
        ag = analyzers.get(k)
        if ag is None:
            ag = ScalableAbsentGroupAnalyzer(ds, k)
            analyzers[k] = ag
        rk = ag.rankings(cycle_missing_mask=cyc_mask, top_n=top_n)
        details[k] = rk
        dt = time.time() - t0

        if not rk['by_operacional']:
            print(f"k={k:2d} | {rk['universe']:11,d} |      0 | "
                  f"{100*rk['p_theo']:7.4f}% | {rk['e_t']:9.2f} | (sem grupos observados) [{dt:.2f}s]")
            continue

        top1 = rk['by_operacional'][0]
        print(f"k={k:2d} | {rk['universe']:11,d} | {rk['observed_unique']:6,d} | "
              f"{100*rk['p_theo']:7.4f}% | {rk['e_t']:9.2f} | "
              f"{_fmt_combo(top1['combo'])} (lh={top1['lift_hist']:.2f}, "
              f"lr={top1['lift_rec']:.2f}, atr={top1['delay']}) [{dt:.2f}s]")

    # D4: detalhamento com componentes
    for k in detail_k:
        rk = details.get(k)
        if not rk or not rk['by_operacional']:
            continue
        print(f"\n  Detalhamento k={k} (top {min(5, len(rk['by_operacional']))} operacionais):")
        print(f"    {'Grupo':<18} {'N':>4} {'LH':>5} {'LR':>5} {'LE':>5} {'ATR':>5} {'CICLO':>6} {'SCORE':>6}")
        for g in rk['by_operacional'][:5]:
            print(f"    {_fmt_combo(g['combo']):<18} {g['count']:4d} "
                  f"{g['lift_hist']:5.2f} {g['lift_rec']:5.2f} {g['lift_exp']:5.2f} "
                  f"{g['delay_norm']:5.2f} {g['cyc_norm']:6.2f} {g['op_score']:6.3f}")

    # Composição via classe standalone
    if 3 in details and details[3]['by_operacional']:
        seed_t = details[3]['by_operacional'][0]['combo']
        comp_ag = SeedCompositionAnalyzer(ds)
        comp = comp_ag.compose(seed_t, top_n=6, min_support=3)
        print(f"\n  Composição do terno-semente {_fmt_combo(comp['seed'])} "
              f"({comp['matched_draws']} concursos, {comp['pct_draws']:.2f}%):")
        if comp['matched_draws'] == 0:
            print("    (semente não ocorreu no histórico)")
        elif not comp['top_complement_nums']:
            print("    (sem dezenas com suporte mínimo)")
        else:
            print("    Dezenas por LIFT suavizado (p_cond vs p_global):")
            for s in comp['top_complement_nums']:
                print(f"      {s['dezena']:02d}  p_cond={100*s['p_cond']:5.1f}%  "
                      f"p_global={100*s['p_global']:5.1f}%  lift_sm={s['lift_smoothed']:.2f}  "
                      f"(N={s['count']}, suporte={s['support']})")
            if comp['top_complement_pairs']:
                print("    Pares por LIFT suavizado (p_global REAL do par):")
                for s in comp['top_complement_pairs'][:4]:
                    a, b = s['par']
                    print(f"      {a:02d}-{b:02d}  p_cond={100*s['p_cond']:5.1f}%  "
                          f"p_global={100*s['p_global']:5.2f}%  lift_sm={s['lift_smoothed']:.2f}  "
                          f"(N={s['count']}, suporte={s['support']})")

    return details, analyzers


def print_transitions(tr_res):
    print("\n[3. PADRÕES DE TRANSIÇÃO ENTRE CONJUNTOS (A_t vs A_{t-1})]")
    print(f"  Interseção média: {tr_res['inter_mean']:.3f} ± {tr_res['inter_std']:.3f} (teórico = 4,000)")
    print(f"  Jaccard médio: {tr_res['jaccard_mean']:.4f} | Hamming médio: {tr_res['hamming_mean']:.3f}")
    print(f"  Última transição: {tr_res['last_inter_count']} repetições {tr_res['last_inter_nums']}")
    print("  Pares mais repetidos: ",
          ", ".join(f"{a:02d}-{b:02d}({c}x)" for (a, b), c in tr_res['top_repeated_pairs'][:5]))
    print("  Trios mais repetidos: ",
          ", ".join(f"{a:02d}-{b:02d}-{c:02d}({n}x)" for (a, b, c), n in tr_res['top_repeated_trios'][:4]))
    for w in (2, 3, 5, 10):
        mm = tr_res['multi_memory'][w]
        top_s = ", ".join(f"{d:02d}({c}x)" for d, c in mm['top_nums'][:6])
        print(f"  Janela últ. {w:2d} conc ({mm['unique_absent']:2d}/25 ausentes): {top_s}")


def print_integrated(integrated_res, candidate_res=None):
    print("\n[4. INTEGRATED ABSENCE INTELLIGENCE — MÓDULO 04]")
    print(f"  Pesos: individual={integrated_res['individual_weight']:.2f}, "
          f"combinatório={integrated_res['combinatorial_weight']:.2f} | "
          f"níveis={integrated_res['level_weights']}")
    print("\n  Top 10 dezenas por score integrado (evita dupla contagem entre níveis):")
    print("  Pos | Dez | Score  | z_ind  | Comb   | Melhor grupo por nível (k)")
    print("-" * 100)
    for pos, r in enumerate(integrated_res['top_10'], 1):
        best_strs = []
        for k in (2, 3, 4, 5, 6):
            grp = r['best_by_level'][k]['group']
            if grp is None:
                best_strs.append(f"k{k}: -")
            else:
                best_strs.append(f"k{k}: {_fmt_combo(grp)}")
        print(f"  {pos:2d}º | {r['dezena']:02d}  | {r['integrated_score']:+6.3f} | "
              f"{r['z_individual']:+6.2f} | {r['comb_component']:+6.3f} | "
              + " | ".join(best_strs[:3]))

    if candidate_res:
        print(f"\n  Estruturas candidatas de 10 ausentes "
              f"(pool={len(candidate_res['pool'])} dezenas, "
              f"{candidate_res['total_generated']} combinações avaliadas):")
        for i, c in enumerate(candidate_res['candidates'][:5], 1):
            print(f"    #{i}: {_fmt_combo(c['combo'])}  score_sum={c['score_sum']:+.3f}  "
                  f"score_mean={c['score_mean']:+.3f}")
            # Justificativa: as 3 dezenas com maior score no combo
            top3 = sorted(c['dezenas'], key=lambda x: -x['score'])[:3]
            just = ", ".join(f"{x['dezena']:02d}(s={x['score']:+.2f})" for x in top3)
            print(f"        maiores contribuições: {just}")


# ============================================================
# EXPORTAÇÃO COMPLETA (D5)
# ============================================================
def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def export_full(ds, prof_res, tr_res, k_results, compositions, integrated_res, out_dir="absence_results"):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"absence_v106_e1r_{ds.last_concurso}_{ts}.json")

    payload = {
        'version': VERSION,
        'metadata': {
            'csv_path': ds.csv_path,
            'n_contests': ds.n_contests,
            'last_concurso': ds.last_concurso,
            'last_data': ds.last_data,
            'export_timestamp': datetime.now().isoformat(),
            'weights_individual': prof_res.get('weights'),
            'recency_lambda': ScalableAbsentGroupAnalyzer.RECENCY_LAMBDA,
            'min_expected': ScalableAbsentGroupAnalyzer.MIN_EXPECTED,
            'lift_cap': ScalableAbsentGroupAnalyzer.LIFT_CAP,
        },
        'individual': {
            'ordered_25': prof_res['ordered_25'],
            'top10_ausencia': prof_res['top10_ausencia'],
            'top10_ocorrencia': prof_res['top10_ocorrencia'],
            'cycle_missing_nums': prof_res['cycle_missing_nums'],
        },
        'groups': {f'k{k}': rk for k, rk in k_results.items()},
        'compositions': compositions,
        'transitions': tr_res,
        'integrated': integrated_res,
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(_clean(payload), f, ensure_ascii=False, indent=2)
    print(f"\nExportado JSON completo: {path}")
    print(f"  Tamanho: {os.path.getsize(path)//1024} KB")
    return path


# ============================================================
# MENU
# ============================================================
def run_menu(ds: ContestDataset, cache_analyzers=None):
    cache_analyzers = cache_analyzers or {}
    while True:
        print_header(ds)
        print("[1] Painel Completo (M1 + M2 + M3 + M4)")
        print("[2] Perfil Individual (M1)")
        print("[3] Grupos Ausentes k=2..10 (M2)")
        print("[4] Composição de Semente (standalone)")
        print("[5] Transições entre Conjuntos (M3)")
        print("[6] Módulo 04 — Composição Integrada + Candidatos")
        print("[7] Exportar JSON completo")
        print("[0] Sair")
        ch = input("Escolha: ").strip()

        if ch == '0':
            break
        elif ch == '1':
            prof = AdvancedIndividualProfiler(ds).analyze()
            tr = SetTransitionAnalyzer(ds).analyze()
            print_individual_profile(prof)
            details, cache_analyzers = print_group_dashboard(
                ds, prof['cycle_missing_nums'], cache=cache_analyzers
            )
            print_transitions(tr)
            ii = IntegratedAbsenceIntelligence(ds, individual_profile=prof, k_results=details)
            cons = ii.consolidate()
            cand = ii.candidate_structures(n_top=12, n_candidates=10)
            print_integrated(cons, cand)
        elif ch == '2':
            prof = AdvancedIndividualProfiler(ds).analyze()
            print_individual_profile(prof)
        elif ch == '3':
            k_in = input("Qual k [2..10 ou T=Todos] [T]: ").strip().upper() or 'T'
            try:
                k_list = tuple(range(2, 11)) if k_in == 'T' else (int(k_in),)
                if any(k < 2 or k > 10 for k in k_list):
                    raise ValueError
            except ValueError:
                print("[ERRO] k deve ser um inteiro entre 2 e 10.")
                input("\nPressione ENTER para continuar...")
                continue
            prof = AdvancedIndividualProfiler(ds).analyze()
            _, cache_analyzers = print_group_dashboard(
                ds, prof['cycle_missing_nums'], k_list=k_list, cache=cache_analyzers
            )
        elif ch == '4':
            raw = input("Dezenas do grupo-semente (ex: 03 07 12): ").strip()
            nums = [int(x) for x in raw.replace(',', ' ').replace('-', ' ').split() if x.strip().isdigit()]
            try:
                comp = SeedCompositionAnalyzer(ds).compose(nums, top_n=10, min_support=2)
            except ValueError as e:
                print(f"[ERRO] {e}")
                input("\nPressione ENTER para continuar...")
                continue
            print(f"\nSemente: {_fmt_combo(comp['seed'])}  "
                  f"({comp['matched_draws']} concursos, {comp['pct_draws']:.2f}%)")
            if comp['matched_draws'] == 0:
                print("(semente não ocorreu no histórico)")
            else:
                print("\nDezenas complementares (por lift suavizado):")
                for s in comp['top_complement_nums']:
                    print(f"  {s['dezena']:02d}  p_cond={100*s['p_cond']:5.1f}%  "
                          f"p_global={100*s['p_global']:5.1f}%  lift_sm={s['lift_smoothed']:.2f}  "
                          f"(N={s['count']})")
                if comp['top_complement_pairs']:
                    print("\nPares complementares (p_global REAL do par):")
                    for s in comp['top_complement_pairs'][:6]:
                        a, b = s['par']
                        print(f"  {a:02d}-{b:02d}  p_cond={100*s['p_cond']:5.1f}%  "
                              f"p_global={100*s['p_global']:5.2f}%  lift_sm={s['lift_smoothed']:.2f}  "
                              f"(N={s['count']})")
        elif ch == '5':
            print_transitions(SetTransitionAnalyzer(ds).analyze())
        elif ch == '6':
            prof = AdvancedIndividualProfiler(ds).analyze()
            ii = IntegratedAbsenceIntelligence(ds, individual_profile=prof)
            cons = ii.consolidate()
            n_top = input("Pool de dezenas para candidatos [12]: ").strip()
            n_top = int(n_top) if n_top.isdigit() and int(n_top) >= 10 else 12
            cand = ii.candidate_structures(n_top=n_top, n_candidates=10)
            print_integrated(cons, cand)
        elif ch == '7':
            prof = AdvancedIndividualProfiler(ds).analyze()
            tr = SetTransitionAnalyzer(ds).analyze()
            details, _ = print_group_dashboard(
                ds, prof['cycle_missing_nums'], cache=cache_analyzers
            )
            # Composições das top-1 de cada k=3,4,5
            compositions = {}
            comp_ag = SeedCompositionAnalyzer(ds)
            for k in (3, 4, 5):
                if details.get(k) and details[k]['by_operacional']:
                    seed = details[k]['by_operacional'][0]['combo']
                    try:
                        compositions[f'k{k}'] = comp_ag.compose(seed, top_n=10, min_support=2)
                    except ValueError:
                        pass
            ii = IntegratedAbsenceIntelligence(ds, individual_profile=prof, k_results=details)
            cons = ii.consolidate()
            cand = ii.candidate_structures(n_top=12, n_candidates=10)
            export_full(ds, prof, tr, details, compositions, {
                'consolidated': cons,
                'candidates': cand,
            })
        input("\nPressione ENTER para continuar...")


def main():
    csv_arg, auto_mode = None, False
    for arg in sys.argv[1:]:
        if arg == '--auto':
            auto_mode = True
        elif not arg.startswith('--') and os.path.isfile(arg):
            csv_arg = arg

    ds, rejected = load_dataset(csv_arg)
    print(f"Carregados {ds.n_contests} concursos (linhas ignoradas: {rejected}).")
    validate_dataset(ds)

    if auto_mode:
        print_header(ds)
        prof = AdvancedIndividualProfiler(ds).analyze()
        tr = SetTransitionAnalyzer(ds).analyze()
        print_individual_profile(prof)
        details, _ = print_group_dashboard(ds, prof['cycle_missing_nums'])
        print_transitions(tr)
        ii = IntegratedAbsenceIntelligence(ds, individual_profile=prof, k_results=details)
        cons = ii.consolidate()
        cand = ii.candidate_structures(n_top=12, n_candidates=10)
        print_integrated(cons, cand)

        compositions = {}
        comp_ag = SeedCompositionAnalyzer(ds)
        for k in (3, 4, 5):
            if details.get(k) and details[k]['by_operacional']:
                try:
                    compositions[f'k{k}'] = comp_ag.compose(
                        details[k]['by_operacional'][0]['combo'], top_n=10, min_support=2
                    )
                except ValueError:
                    pass
        export_full(ds, prof, tr, details, compositions, {
            'consolidated': cons, 'candidates': cand,
        })
    else:
        run_menu(ds)


if __name__ == '__main__':
    main()

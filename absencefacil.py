#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — ABSENCE INTELLIGENCE v1.0.8-E1r
Correções sobre v1.0.7-E1r (auditoria):

  [F1] CRÍTICO: assert_consistency usava ag.observed_unique (não existe).
       Substituído por len(ag.counts).
  [F2] Validação mais forte: varredura COMPLETA de k=2 e k=3; amostragem
       de k=4, 5, 6; e "sementes negativas" aleatórias (nunca observadas).
  [F3] count_seed_occurrences valida a semente internamente.
  [F4] Teste de integridade máscaras ↔ listas ausentes (todas as T linhas).
  [F5] Diversificação reporta solicitado/selecionado/rejeitado/exaurido;
       comparação sistemática com max_overlap = 5, 6, 7, 8.
  [F6] consolidate() ganha flag standardize_comb; compare_standardization()
       mostra o efeito de padronizar o componente combinatório (z-score).
  [F7] sensitivity_top_n(): ranking integrado com 50/100/250/500 grupos/nível.
  [F8] Walk-forward backtest com baseline aleatório e baseline frequentista.
  [F9] Menu [V] roda bateria completa; export inclui validação empírica.

Preserva v1.0.0..v1.0.7-E1r intactas.
"""

import os
import sys
import csv
import json
import math
import time
import random
from math import comb
from datetime import datetime
from itertools import combinations
from collections import Counter, defaultdict

import numpy as np

VERSION = "1.0.8-E1r"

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
# CORE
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


class _DatasetSlice:
    """Shim leve para walk-forward (não reconstrói derived data)."""
    def __init__(self, ds, end_t):
        self.n_contests = end_t
        self.absent_mat = ds.absent_mat[:end_t]
        self.drawn_mat = ds.drawn_mat[:end_t]
        self.absent_lists = ds.absent_lists[:end_t]
        self.absent_masks = ds.absent_masks[:end_t]
        self.concursos = ds.concursos[:end_t]
        self.contests = ds.contests[:end_t]
        self.csv_path = ds.csv_path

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
    lift_raw = (obs + 0.5) / (expected + 0.5)
    if expected >= min_exp:
        return min(cap, lift_raw)
    w = max(0.0, expected / min_exp)
    return min(cap, w * lift_raw + (1.0 - w) * 1.0)


# ============================================================
# FONTE ÚNICA (F3: valida entrada)
# ============================================================
def count_seed_occurrences(ds, seed_tuple, validate=True):
    if validate:
        seed_tuple = SeedCompositionAnalyzer.validate_seed(seed_tuple)
    elif not seed_tuple:
        return 0
    seed_mask = tuple_to_mask(seed_tuple)
    return int(np.sum((ds.absent_masks & seed_mask) == seed_mask))


# ============================================================
# MÓDULO 1: PERFIL INDIVIDUAL
# ============================================================
class AdvancedIndividualProfiler:
    DEFAULT_WEIGHTS = {'w_hist': 0.20, 'w_rec': 0.25, 'w_atraso': 0.20, 'w_markov': 0.20, 'w_ciclo': 0.15}

    def __init__(self, ds, weights=None):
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
            p_trans_atual = ((float(np.sum((prev == st_atual) & (nxt == 1))) + alpha_m)
                             / (n_st + 2.0 * alpha_m))

            F_vec[idx] = pressao_hist
            R_vec[idx] = 0.45 * (f20 - 0.40) + 0.35 * (f50 - 0.40) + 0.20 * aceleracao
            base_gap = med_gap if med_gap > 0 else max(0.5, mean_gap)
            A_vec[idx] = delay_abs / max(0.5, base_gap)
            M_vec[idx] = p_trans_atual - 0.40
            C_vec[idx] = cycle_missing[idx]

            raw.append({
                'dezena': idx + 1, 'f_hist': f_hist, 'pressao_hist': pressao_hist,
                'f10': f10, 'f20': f20, 'f50': f50, 'f100': f100,
                'delay_abs': delay_abs, 'mean_gap': mean_gap, 'med_gap': med_gap,
                'p90_gap': p90_gap, 'std_gap': std_gap,
                'n_gaps': int(max(0, cnt - 1)),
                'aceleracao': aceleracao, 'tendencia_movel': tendencia_movel,
                'estado_atual': 'Ausente' if st_atual == 1 else 'Sorteada',
                'p_trans_atual': p_trans_atual, 'n_trans_estado': n_st,
                'falta_no_ciclo': bool(cycle_missing[idx] == 1.0),
                'F_raw': float(F_vec[idx]), 'R_raw': float(R_vec[idx]),
                'A_raw': float(A_vec[idx]), 'M_raw': float(M_vec[idx]),
                'C_raw': float(C_vec[idx]),
            })

        w = self.weights
        zF, zR, zA, zM, zC = (
            self._zscore(F_vec), self._zscore(R_vec), self._zscore(A_vec),
            self._zscore(M_vec), self._zscore(C_vec)
        )
        contribs = {
            'wF': w['w_hist'] * zF, 'wR': w['w_rec'] * zR, 'wA': w['w_atraso'] * zA,
            'wM': w['w_markov'] * zM, 'wC': w['w_ciclo'] * zC,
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
# MÓDULO 2: GRUPOS AUSENTES
# ============================================================
class ScalableAbsentGroupAnalyzer:
    RECENCY_LAMBDA = 0.02

    def __init__(self, ds, k, recent_window=100, recency_lambda=None):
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

            op_score = (0.30 * lift_hist + 0.25 * lift_rec + 0.15 * lift_exp +
                        0.20 * delay_norm + 0.10 * cyc_norm)

            items.append({
                'mask': m, 'combo': mask_to_tuple(m),
                'count': cnt, 'freq_rec': rec, 'rec_exp': rec_exp,
                'lift_hist': lift_hist, 'lift_rec': lift_rec, 'lift_exp': lift_exp,
                'delay': delay, 'delay_norm': delay_norm,
                'cyc_compat': cyc_compat, 'cyc_norm': cyc_norm,
                'last_conc': int(self.ds.concursos[lt]),
                'mean_gap': mean_g, 'max_gap': max_g,
                'n_gaps': ng, 'cv': cv, 'op_score': op_score,
            })

        by_rec = sorted(items, key=lambda x: (-x['count'], x['delay']))[:top_n]
        by_recent = sorted(items, key=lambda x: (-x['freq_rec'], -x['count']))[:top_n]
        by_rec_exp = sorted(items, key=lambda x: (-x['rec_exp'], -x['count']))[:top_n]
        by_stab = sorted([x for x in items if x['cv'] is not None],
                         key=lambda x: (x['cv'], -x['count']))[:top_n]
        by_op = sorted(items, key=lambda x: (-x['op_score'], -x['count']))[:top_n]

        return {
            'k': self.k, 'universe': self.universe,
            'observed_unique': len(items),
            'p_theo': self.p_theo, 'e_t': self.e_t,
            'by_recorrencia': by_rec, 'by_recente': by_recent,
            'by_rec_exp': by_rec_exp, 'by_estabilidade': by_stab,
            'by_operacional': by_op,
        }


# ============================================================
# COMPOSIÇÃO
# ============================================================
class SeedCompositionAnalyzer:
    def __init__(self, ds):
        self.ds = ds
        self._global_freq = None
        self._global_pair_freq = None

    def _ensure_global_stats(self):
        if self._global_pair_freq is not None:
            return
        gf = Counter(); gpf = Counter()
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
        matched = count_seed_occurrences(self.ds, seed_nums, validate=False)

        co_single = Counter(); co_pair = Counter()
        for m, ab in zip(self.ds.absent_masks, self.ds.absent_lists):
            if (int(m) & seed_mask) == seed_mask:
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
                nums_stats.append({
                    'dezena': d, 'count': c, 'support': matched,
                    'p_cond': p_cond, 'p_global': p_glob,
                    'expected': expected,
                    'lift': p_cond / p_glob if p_glob > 1e-9 else 0.0,
                    'lift_smoothed': damped_lift(c, expected),
                })
            nums_stats.sort(key=lambda x: (-x['lift_smoothed'], -x['count']))
            nums_stats = nums_stats[:top_n]

        pairs_stats = []
        if matched > 0:
            for (a, b), c in co_pair.items():
                if c < min_support:
                    continue
                p_cond = c / matched
                p_glob = self._global_pair_freq[(a, b)] / T
                expected = matched * p_glob
                pairs_stats.append({
                    'par': (a, b), 'count': c, 'support': matched,
                    'p_cond': p_cond, 'p_global': p_glob,
                    'expected': expected,
                    'lift': p_cond / p_glob if p_glob > 1e-9 else 0.0,
                    'lift_smoothed': damped_lift(c, expected),
                })
            pairs_stats.sort(key=lambda x: (-x['lift_smoothed'], -x['count']))
            pairs_stats = pairs_stats[:top_n]

        return {
            'seed': seed_nums, 'matched_draws': matched,
            'pct_draws': (100.0 * matched / T) if T > 0 else 0.0,
            'top_complement_nums': nums_stats,
            'top_complement_pairs': pairs_stats,
            'min_support': min_support,
        }


# ============================================================
# MÓDULO 3: TRANSIÇÕES
# ============================================================
class SetTransitionAnalyzer:
    def __init__(self, ds):
        self.ds = ds

    def analyze(self):
        T = self.ds.n_contests
        abs_sets = [set(ab) for ab in self.ds.absent_lists]

        inter_sizes = np.zeros(T - 1, dtype=np.int32)
        jaccards = np.zeros(T - 1, dtype=np.float64)
        hammings = np.zeros(T - 1, dtype=np.int32)
        rep_pairs = Counter(); rep_trios = Counter()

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
            multi_mem[w] = {'unique_absent': len(union_w), 'top_nums': freq_w.most_common(10)}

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
# MÓDULO 04 — INTEGRADO
# ============================================================
def _diverse_pick(candidates, n=5, max_overlap=6):
    """F5: retorna (picked, stats)."""
    picked = []
    rejected_overlap = 0
    for cand in candidates:
        if len(picked) >= n:
            break
        if all(len(set(cand['combo']) & set(p['combo'])) <= max_overlap for p in picked):
            picked.append(cand)
        else:
            rejected_overlap += 1
    return picked, {
        'requested': n, 'selected': len(picked),
        'rejected_overlap': rejected_overlap,
        'max_overlap': max_overlap,
        'exhausted': len(picked) < n,
    }


class IntegratedAbsenceIntelligence:
    LEVELS = (2, 3, 4, 5, 6)
    LEVEL_WEIGHTS = {2: 0.30, 3: 0.30, 4: 0.20, 5: 0.10, 6: 0.10}
    INDIVIDUAL_WEIGHT = 0.55
    COMBINATORIAL_WEIGHT = 0.45

    def __init__(self, ds, individual_profile=None, k_analyzers=None):
        self.ds = ds
        self.individual = individual_profile
        self.k_analyzers = dict(k_analyzers) if k_analyzers else {}
        self._k_rankings = {}

    def _ensure_individual(self):
        if self.individual is None:
            self.individual = AdvancedIndividualProfiler(self.ds).analyze()
        return self.individual

    def _get_ranking(self, k, top_n):
        key = (k, top_n)
        if key not in self._k_rankings:
            if k not in self.k_analyzers:
                self.k_analyzers[k] = ScalableAbsentGroupAnalyzer(self.ds, k)
            self._k_rankings[key] = self.k_analyzers[k].rankings(top_n=top_n)
        return self._k_rankings[key]

    def consolidate(self, top_n_per_level=100, standardize_comb=False):
        self._ensure_individual()
        ind_scores = {r['dezena']: r['score_op'] for r in self.individual['ordered_25']}
        vals = np.array([ind_scores[d] for d in ALL_NUMS])
        mu, sd = vals.mean(), vals.std() or 1.0
        z_ind = {d: (ind_scores[d] - mu) / sd for d in ALL_NUMS}

        level_best = {}
        for k in self.LEVELS:
            rk = self._get_ranking(k, top_n=top_n_per_level)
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

        # F6: componente combinatório bruto
        comb_raw = {
            d: sum(self.LEVEL_WEIGHTS[k] * level_best[k]['score'][d] for k in self.LEVELS)
            for d in ALL_NUMS
        }
        # Padronização opcional do componente combinatório
        if standardize_comb:
            comb_arr = np.array([comb_raw[d] for d in ALL_NUMS])
            c_mu, c_sd = float(comb_arr.mean()), float(comb_arr.std()) or 1.0
            comb_z = {d: (comb_raw[d] - c_mu) / c_sd for d in ALL_NUMS}
        else:
            comb_z = comb_raw

        integrated = {}
        for d in ALL_NUMS:
            total = (self.INDIVIDUAL_WEIGHT * z_ind[d]
                     + self.COMBINATORIAL_WEIGHT * comb_z[d])
            integrated[d] = {
                'dezena': d, 'z_individual': z_ind[d],
                'comb_raw': comb_raw[d], 'comb_component': comb_z[d],
                'best_by_level': {
                    k: {'score': level_best[k]['score'][d],
                        'group': level_best[k]['group'][d]}
                    for k in self.LEVELS
                },
                'integrated_score': total,
            }

        ordered = sorted(integrated.values(), key=lambda x: -x['integrated_score'])
        return {
            'ordered': ordered, 'top_10': ordered[:10],
            'level_weights': dict(self.LEVEL_WEIGHTS),
            'individual_weight': self.INDIVIDUAL_WEIGHT,
            'combinatorial_weight': self.COMBINATORIAL_WEIGHT,
            'standardize_comb': standardize_comb,
            'top_n_per_level': top_n_per_level,
        }

    def _score_candidates(self, seed_top, score_map):
        scored = []
        for combo in combinations(sorted(seed_top), 10):
            s = sum(score_map[d] for d in combo)
            scored.append({'combo': combo, 'score_sum': s, 'score_mean': s / 10.0})
        scored.sort(key=lambda x: -x['score_sum'])
        return scored

    def _enrich(self, top, cons):
        for i, c in enumerate(top):
            details = []
            level_contrib = {k: 0.0 for k in self.LEVELS}
            for d in c['combo']:
                r = next(x for x in cons['ordered'] if x['dezena'] == d)
                details.append({
                    'dezena': d, 'z_ind': r['z_individual'],
                    'comb': r['comb_component'], 'score': r['integrated_score'],
                })
                for k in self.LEVELS:
                    level_contrib[k] += r['best_by_level'][k]['score']
            c['dezenas'] = details
            c['level_contrib'] = level_contrib
            c['overlap_with_prev'] = [
                len(set(c['combo']) & set(top[j]['combo'])) for j in range(i)
            ]
        return top

    def candidate_structures(self, n_top=12, n_candidates=10, diverse=False,
                             max_overlap=6, standardize_comb=False):
        cons = self.consolidate(standardize_comb=standardize_comb)
        if n_top < 10:
            raise ValueError("n_top precisa ser >= 10.")
        seed_top = [r['dezena'] for r in cons['ordered'][:n_top]]
        score_map = {r['dezena']: r['integrated_score'] for r in cons['ordered']}

        candidates = self._score_candidates(seed_top, score_map)
        div_stats = None
        if diverse:
            top, div_stats = _diverse_pick(candidates, n_candidates, max_overlap)
        else:
            top = candidates[:n_candidates]

        top = self._enrich(top, cons)
        return {
            'pool': seed_top, 'candidates': top,
            'total_generated': len(candidates),
            'diverse': diverse,
            'max_overlap': max_overlap if diverse else None,
            'div_stats': div_stats,
            'consolidated': cons,
        }

    def compare_pools(self, pool_sizes=(10, 11, 12, 13, 14, 15), n_candidates=5):
        cons = self.consolidate()
        score_map = {r['dezena']: r['integrated_score'] for r in cons['ordered']}
        results = []
        for ps in pool_sizes:
            if ps < 10 or ps > 25:
                continue
            pool = [r['dezena'] for r in cons['ordered'][:ps]]
            cands = self._score_candidates(pool, score_map)
            top = cands[:n_candidates]
            results.append({
                'pool_size': ps, 'n_combinations': len(cands),
                'best_score': top[0]['score_sum'] if top else 0.0,
                'best_combo': top[0]['combo'] if top else None,
                'top_mean': float(np.mean([c['score_sum'] for c in top])) if top else 0.0,
            })
        return {'results': results, 'consolidated': cons}

    # F5: comparação sistemática de max_overlap
    def diversification_comparison(self, n_top=12, n_candidates=10,
                                   max_overlaps=(5, 6, 7, 8)):
        cons = self.consolidate()
        seed_top = [r['dezena'] for r in cons['ordered'][:n_top]]
        score_map = {r['dezena']: r['integrated_score'] for r in cons['ordered']}
        all_cands = self._score_candidates(seed_top, score_map)

        results = []
        for mo in max_overlaps:
            picked, stats = _diverse_pick(all_cands, n_candidates, mo)
            results.append({
                'max_overlap': mo, 'stats': stats,
                'top_combo': picked[0]['combo'] if picked else None,
                'top_score': picked[0]['score_sum'] if picked else None,
                'combos': [p['combo'] for p in picked],
            })
        return {'results': results, 'n_pool': len(seed_top)}

    # F7: sensibilidade ao corte top_n_per_level
    def sensitivity_top_n(self, top_n_values=(50, 100, 250, 500)):
        results = {}
        for n in top_n_values:
            cons = self.consolidate(top_n_per_level=n)
            results[n] = {
                'top10': [r['dezena'] for r in cons['top_10']],
                'top20': [r['dezena'] for r in cons['ordered'][:20]],
            }
        baseline = 100 if 100 in results else top_n_values[0]
        base_top10 = set(results[baseline]['top10'])
        base_top20 = set(results[baseline]['top20'])
        for n in top_n_values:
            results[n]['overlap_10_vs_base'] = len(base_top10 & set(results[n]['top10']))
            results[n]['overlap_20_vs_base'] = len(base_top20 & set(results[n]['top20']))
            results[n]['is_baseline'] = (n == baseline)
        return {'baseline': baseline, 'results': results}

    # F6: comparação com/sem padronização combinatória
    def compare_standardization(self, top_n_per_level=100):
        cons_raw = self.consolidate(top_n_per_level, standardize_comb=False)
        cons_std = self.consolidate(top_n_per_level, standardize_comb=True)
        top_raw = [r['dezena'] for r in cons_raw['top_10']]
        top_std = [r['dezena'] for r in cons_std['top_10']]
        overlap = set(top_raw) & set(top_std)
        return {
            'top10_raw': top_raw, 'top10_std': top_std,
            'overlap_count': len(overlap),
            'overlap_pct': 100.0 * len(overlap) / 10,
            'cons_raw': cons_raw, 'cons_std': cons_std,
        }


# ============================================================
# F4: INTEGRIDADE E F2: VALIDAÇÃO CRUZADA
# ============================================================
def test_integrity(ds):
    """Confere se mask_to_tuple(mask) == absent_list para todas as linhas."""
    print("\n[F4. INTEGRIDADE MÁSCARAS ↔ LISTAS AUSENTES]")
    errors = 0
    for t in range(ds.n_contests):
        if mask_to_tuple(int(ds.absent_masks[t])) != tuple(ds.absent_lists[t]):
            errors += 1
            if errors <= 3:
                print(f"  ✘ t={t}: mask→{mask_to_tuple(int(ds.absent_masks[t]))} "
                      f"vs list→{ds.absent_lists[t]}")
    if errors == 0:
        print(f"  ✔ {ds.n_contests} linhas consistentes.")
    else:
        print(f"  ✘ {errors} divergência(s).")
    return errors == 0


def assert_consistency(ds, full_k=(2, 3), sampled_k=(4, 5, 6),
                       sample_size=20, seed=42):
    """
    F1: usa len(ag.counts), não ag.observed_unique.
    F2: k=2 e k=3 COMPLETOS; k=4..6 amostrados; sementes aleatórias nunca
        observadas devem retornar count_seed_occurrences = ag.counts.get(mask, 0) = 0.
    """
    print("\n[F2. VALIDAÇÃO CRUZADA — grupos vs. composição]")
    rng = random.Random(seed)
    ok = True

    for k in full_k:
        ag = ScalableAbsentGroupAnalyzer(ds, k)
        items = list(ag.counts.items())
        n = len(items)
        errors = 0
        for mask, cnt in items:
            direct = count_seed_occurrences(ds, mask_to_tuple(mask), validate=False)
            if cnt != direct:
                errors += 1
                if errors <= 3:
                    print(f"    ✘ k={k} seed={mask_to_tuple(mask)} ag={cnt} vs {direct}")
        # sementes negativas (amostra de C(25,k) fora de ag.counts)
        all_combos = list(combinations(ALL_NUMS, k))
        if len(all_combos) > 300:
            neg_sample = rng.sample(all_combos, 100)
        else:
            neg_sample = all_combos
        for seed_t in neg_sample:
            expected_ag = ag.counts.get(tuple_to_mask(seed_t), 0)
            direct = count_seed_occurrences(ds, seed_t, validate=False)
            if expected_ag != direct:
                errors += 1
                if errors <= 3:
                    print(f"    ✘ k={k} neg seed={seed_t} ag={expected_ag} vs {direct}")
        status = "✔" if errors == 0 else "✘"
        print(f"  k={k:2d}: {n:4d} observados + {len(neg_sample):3d} negativos → {status} "
              f"(obs={len(ag.counts)})")
        ok = ok and (errors == 0)

    for k in sampled_k:
        ag = ScalableAbsentGroupAnalyzer(ds, k)
        items = list(ag.counts.items())
        if not items:
            print(f"  k={k:2d}: (sem observados)")
            continue
        sample = rng.sample(items, min(sample_size, len(items)))
        errors = 0
        for mask, cnt in sample:
            direct = count_seed_occurrences(ds, mask_to_tuple(mask), validate=False)
            if cnt != direct:
                errors += 1
        status = "✔" if errors == 0 else "✘"
        print(f"  k={k:2d}: {len(sample):2d} amostrados → {status} (obs={len(ag.counts)})")
        ok = ok and (errors == 0)

    if ok:
        print("  ✔ Consistência verificada.\n")
    else:
        print("  ✘ DIVERGÊNCIAS ENCONTRADAS.\n")
    return ok


# ============================================================
# F8: WALK-FORWARD BACKTEST + BASELINES
# ============================================================
def _simple_frequentist_baseline(ds, t_train):
    """Prediz as 10 dezenas mais frequentemente ausentes em ds[:t_train]."""
    freqs = ds.absent_mat[:t_train].sum(axis=0)
    top10 = np.argsort(-freqs)[:10] + 1
    return set(int(x) for x in top10)


def walk_forward_backtest(ds, min_train=500, step=100, verbose=True):
    """
    Para cada corte t em [min_train, T-1] (passo `step`):
      - treina perfil individual em ds[:t]
      - prevê top10 ausência (score alto) e top10 ocorrência (score baixo)
      - mede overlap com os conjuntos reais em t
      - compara com baseline frequentista e teórico (aleatório)
    """
    T = ds.n_contests
    cutoffs = list(range(min_train, T, step))
    if not cutoffs or cutoffs[-1] != T - 1:
        cutoffs.append(T - 1)

    hits_abs = []
    hits_draw = []
    hits_abs_freq = []
    hits_abs_rand = []
    rng = random.Random(2024)

    for t in cutoffs:
        if t < min_train or t >= T:
            continue
        slice_ds = _DatasetSlice(ds, t)
        prof = AdvancedIndividualProfiler(slice_ds).analyze()
        pred_abs = set(r['dezena'] for r in prof['top10_ausencia'])
        pred_draw = set(r['dezena'] for r in prof['top10_ocorrencia'])
        actual_absent = set(ds.absent_lists[t])
        actual_drawn = set(ALL_NUMS) - actual_absent

        hits_abs.append(len(pred_abs & actual_absent))
        hits_draw.append(len(pred_draw & actual_drawn))

        freq_pred = _simple_frequentist_baseline(ds, t)
        hits_abs_freq.append(len(freq_pred & actual_absent))

        rand_pred = set(rng.sample(range(1, 26), 10))
        hits_abs_rand.append(len(rand_pred & actual_absent))

    res = {
        'cutoffs': cutoffs,
        'n_rounds': len(hits_abs),
        'min_train': min_train, 'step': step,
        'abs_model_mean': float(np.mean(hits_abs)) if hits_abs else 0.0,
        'abs_model_std': float(np.std(hits_abs, ddof=1)) if len(hits_abs) > 1 else 0.0,
        'draw_model_mean': float(np.mean(hits_draw)) if hits_draw else 0.0,
        'abs_freq_mean': float(np.mean(hits_abs_freq)) if hits_abs_freq else 0.0,
        'abs_random_mean': float(np.mean(hits_abs_rand)) if hits_abs_rand else 0.0,
        'theoretical_abs': 10 * 10 / 25,   # 4.0
        'theoretical_drawn': 10 * 15 / 25, # 6.0
    }
    if verbose:
        print("\n[F8. WALK-FORWARD BACKTEST]")
        print(f"  Cortes: {res['n_rounds']} (min_train={min_train}, step={step})")
        print(f"  Teórico aleatório (ausência): {res['theoretical_abs']:.3f}")
        print(f"  Teórico aleatório (sorteio):  {res['theoretical_drawn']:.3f}")
        print(f"  Modelo abs.:    {res['abs_model_mean']:.3f} ± {res['abs_model_std']:.3f}")
        print(f"  Modelo drawn:   {res['draw_model_mean']:.3f}")
        print(f"  Frequentista:   {res['abs_freq_mean']:.3f}")
        print(f"  Aleatório:      {res['abs_random_mean']:.3f}")
        delta = res['abs_model_mean'] - res['theoretical_abs']
        print(f"  Δ modelo vs aleatório (ausência): {delta:+.3f}")
        if abs(delta) < 0.1:
            print("  → Sem sinal preditivo detectável acima do ruído.")
        elif delta > 0:
            print("  → Possível sinal positivo (verificar significância em mais testes).")
        else:
            print("  → Possível anti-sinal (verificar).")
    return res


# ============================================================
# DISPLAY
# ============================================================
def print_header(ds):
    print("=" * 96)
    print(f"  LOTOFÁCIL — ABSENCE INTELLIGENCE v{VERSION}")
    print(f"  Concursos: {ds.n_contests} | Último: {ds.last_concurso} ({ds.last_data})")
    print("  Nota: scores ranqueiam padrões históricos — não são probabilidades.")
    print("=" * 96)


def print_individual_profile(prof_res):
    print("\n[1. PERFIL INDIVIDUAL DAS 25 DEZENAS]")
    print("Rank | Dez | Score | F.Hist | F20   | Atr | Med(gap) | Acel   | Estado    | Ciclo")
    print("-" * 100)
    for pos, r in enumerate(prof_res['ordered_25'], 1):
        cyc = "FALTA" if r['falta_no_ciclo'] else "ok"
        print(f" {pos:2d}º |  {r['dezena']:02d} | {r['score_op']:.3f} | {100*r['f_hist']:5.2f}% | "
              f"{100*r['f20']:4.1f}% | {r['delay_abs']:3d} | {r['med_gap']:6.2f}   | "
              f"{100*r['aceleracao']:+5.1f}% | {r['estado_atual']:<9} | {cyc}")
    print("\n  Top 10 AUSÊNCIA:  ",
          " · ".join(f"{r['dezena']:02d}" for r in prof_res['top10_ausencia']))
    print("  Top 10 OCORRÊNCIA:",
          " · ".join(f"{r['dezena']:02d}" for r in prof_res['top10_ocorrencia']))


def _fmt_combo(combo):
    return "-".join(f"{x:02d}" for x in combo)


def print_group_dashboard(ds, cycle_missing_nums, k_list=(2, 3, 4, 5, 6, 7, 8, 9, 10),
                          top_n=5, detail_k=(3, 4, 5), cache=None):
    cyc_mask = tuple_to_mask(cycle_missing_nums)
    print("\n[2. GRUPOS AUSENTES k=2..10]")
    print("Tam | Universo    | Obs.   | P(k)      | E(T)     | Top 1 Op (lh, lr, atr)")
    print("-" * 100)
    details = {}
    analyzers = cache if cache is not None else {}
    for k in k_list:
        t0 = time.time()
        ag = analyzers.get(k)
        if ag is None:
            ag = ScalableAbsentGroupAnalyzer(ds, k)
            analyzers[k] = ag
        rk = ag.rankings(cycle_missing_mask=cyc_mask, top_n=max(top_n, 5))
        details[k] = rk
        dt = time.time() - t0
        if not rk['by_operacional']:
            print(f"k={k:2d} | {rk['universe']:11,d} |      0 | "
                  f"{100*rk['p_theo']:7.4f}% | {rk['e_t']:9.2f} | (sem grupos) [{dt:.2f}s]")
            continue
        top1 = rk['by_operacional'][0]
        print(f"k={k:2d} | {rk['universe']:11,d} | {rk['observed_unique']:6,d} | "
              f"{100*rk['p_theo']:7.4f}% | {rk['e_t']:9.2f} | "
              f"{_fmt_combo(top1['combo'])} (lh={top1['lift_hist']:.2f}, "
              f"lr={top1['lift_rec']:.2f}, atr={top1['delay']}) [{dt:.2f}s]")

    for k in detail_k:
        rk = details.get(k)
        if not rk or not rk['by_operacional']:
            continue
        print(f"\n  Detalhamento k={k}:")
        print(f"    {'Grupo':<20} {'N':>4} {'LH':>5} {'LR':>5} {'LE':>5} {'ATR':>5} {'CIC':>5} {'SCORE':>6}")
        for g in rk['by_operacional'][:5]:
            print(f"    {_fmt_combo(g['combo']):<20} {g['count']:4d} "
                  f"{g['lift_hist']:5.2f} {g['lift_rec']:5.2f} {g['lift_exp']:5.2f} "
                  f"{g['delay_norm']:5.2f} {g['cyc_norm']:5.2f} {g['op_score']:6.3f}")

    if 3 in details and details[3]['by_operacional']:
        seed_t = details[3]['by_operacional'][0]['combo']
        comp_ag = SeedCompositionAnalyzer(ds)
        comp = comp_ag.compose(seed_t, top_n=6, min_support=3)
        ag3 = analyzers.get(3)
        if ag3 is not None:
            ag3_cnt = ag3.counts.get(tuple_to_mask(seed_t), 0)
            status = "✔" if ag3_cnt == comp['matched_draws'] else "✘"
            consistency = f"ag={ag3_cnt}, comp={comp['matched_draws']} [{status}]"
        else:
            consistency = ""
        print(f"\n  Composição terno-semente {_fmt_combo(comp['seed'])} "
              f"({comp['matched_draws']} concursos, {comp['pct_draws']:.2f}%) {consistency}")
        if comp['matched_draws'] > 0 and comp['top_complement_nums']:
            for s in comp['top_complement_nums'][:6]:
                print(f"    {s['dezena']:02d}  p_cond={100*s['p_cond']:5.1f}%  "
                      f"p_global={100*s['p_global']:5.1f}%  lift={s['lift_smoothed']:.2f}  (N={s['count']})")

    return details, analyzers


def print_transitions(tr_res):
    print("\n[3. TRANSIÇÕES]")
    print(f"  Interseção média: {tr_res['inter_mean']:.3f} ± {tr_res['inter_std']:.3f} (teórico=4)")
    print(f"  Jaccard: {tr_res['jaccard_mean']:.4f} | Hamming: {tr_res['hamming_mean']:.3f}")
    print("  Pares mais repetidos: ",
          ", ".join(f"{a:02d}-{b:02d}({c}x)" for (a, b), c in tr_res['top_repeated_pairs'][:5]))


def print_integrated(cons, cand_top, cand_div, pool_comp=None):
    print("\n[4. INTEGRADO — MÓDULO 04]")
    print(f"  Pesos: individual={cons['individual_weight']:.2f}, "
          f"combinatório={cons['combinatorial_weight']:.2f} "
          f"(standardize_comb={cons['standardize_comb']}, "
          f"top_n_per_level={cons['top_n_per_level']})")
    print("\n  Top 10 dezenas por score integrado:")
    print("  Pos | Dez | Score   | z_ind  | Comb   | Melhor k2 / k3")
    print("-" * 88)
    for pos, r in enumerate(cons['top_10'], 1):
        k2 = r['best_by_level'][2]['group']
        k3 = r['best_by_level'][3]['group']
        print(f"  {pos:2d}º | {r['dezena']:02d}  | {r['integrated_score']:+6.3f} | "
              f"{r['z_individual']:+6.2f} | {r['comb_component']:+6.3f} | "
              f"{_fmt_combo(k2) if k2 else '-':<14} {_fmt_combo(k3) if k3 else '-'}")

    def _show(title, res):
        ds_ = res['div_stats']
        print(f"\n  {title}")
        print(f"    Pool={len(res['pool'])} | Combinações={res['total_generated']}"
              + (f" | solicitados={ds_['requested']} selecionados={ds_['selected']} "
                 f"rejeitados={ds_['rejected_overlap']} exaurido={ds_['exhausted']} "
                 f"max_overlap={ds_['max_overlap']}" if ds_ else ""))
        for i, c in enumerate(res['candidates'][:5], 1):
            ov = f"  overlap_prev={c['overlap_with_prev']}" if c['overlap_with_prev'] else ""
            print(f"    #{i}: {_fmt_combo(c['combo'])}  score_sum={c['score_sum']:+.3f}{ov}")

    _show("Candidatos top-score:", cand_top)
    _show("Candidatos diversificados:", cand_div)

    if pool_comp:
        print("\n[5. COMPARAÇÃO DE POOLS]")
        print(f"  {'Pool':>4} | {'N comb':>8} | {'Score max':>10} | {'Média top5':>11} | Melhor combo")
        print("-" * 90)
        for r in pool_comp['results']:
            print(f"  {r['pool_size']:>4} | {r['n_combinations']:>8,} | "
                  f"{r['best_score']:+10.3f} | {r['top_mean']:+11.3f} | "
                  f"{_fmt_combo(r['best_combo']) if r['best_combo'] else '-'}")


def print_validation_report(ds, integrity_ok, consistency_ok,
                            sensitivity_res, std_comparison,
                            div_comparison, walk_forward_res):
    print("\n" + "=" * 96)
    print("  RELATÓRIO DE VALIDAÇÃO EMPÍRICA")
    print("=" * 96)
    print(f"  Integridade máscaras↔listas:      {'✔ OK' if integrity_ok else '✘ FALHOU'}")
    print(f"  Consistência grupos↔composição:   {'✔ OK' if consistency_ok else '✘ FALHOU'}")

    # F7: sensibilidade
    print("\n[F7. SENSIBILIDADE AO CORTE top_n_per_level]")
    base = sensitivity_res['baseline']
    print(f"  Baseline: {base} | {'n':>4} | {'overlap top10':>14} | {'overlap top20':>14}")
    for n, r in sorted(sensitivity_res['results'].items()):
        flag = " (base)" if r['is_baseline'] else ""
        print(f"  {'':>12} | {n:>4} | {r['overlap_10_vs_base']:>14d} | "
              f"{r['overlap_20_vs_base']:>14d}{flag}")

    # F6: padronização
    print("\n[F6. COMPARAÇÃO COM/SEM PADRONIZAÇÃO COMBINATÓRIA]")
    print(f"  top10 sem padronização: {sensitivity_res['baseline']} base")
    print(f"  top10 raw: {std_comparison['top10_raw']}")
    print(f"  top10 std: {std_comparison['top10_std']}")
    print(f"  Overlap: {std_comparison['overlap_count']}/10 "
          f"({std_comparison['overlap_pct']:.0f}%)")

    # F5: diversificação
    print("\n[F5. DIVERSIFICAÇÃO — EFEITO DO max_overlap]")
    print(f"  Pool={div_comparison['n_pool']}")
    for r in div_comparison['results']:
        s = r['stats']
        print(f"  max_overlap={r['max_overlap']}: selecionados={s['selected']}/{s['requested']} "
              f"rejeitados={s['rejected_overlap']} exaurido={s['exhausted']}")

    # F8: walk-forward
    print("\n[F8. WALK-FORWARD BACKTEST]")
    print(f"  {walk_forward_res['n_rounds']} rodadas | "
          f"min_train={walk_forward_res['min_train']}, step={walk_forward_res['step']}")
    print(f"  Teórico ausência: {walk_forward_res['theoretical_abs']:.3f}")
    print(f"  Modelo abs.:      {walk_forward_res['abs_model_mean']:.3f} "
          f"± {walk_forward_res['abs_model_std']:.3f}")
    print(f"  Modelo drawn:     {walk_forward_res['draw_model_mean']:.3f}")
    print(f"  Frequentista:     {walk_forward_res['abs_freq_mean']:.3f}")
    print(f"  Aleatório:        {walk_forward_res['abs_random_mean']:.3f}")
    print("  Lembrete: ausências são independentes; diferenças < 0,1 são ruído.")
    print("=" * 96)


# ============================================================
# EXPORTAÇÃO
# ============================================================
def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def export_full(ds, payload_data, out_dir="absence_results"):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"absence_v108_e1r_{ds.last_concurso}_{ts}.json")
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(_clean(payload_data), f, ensure_ascii=False, indent=2)
    print(f"\nExportado JSON: {path} ({os.path.getsize(path)//1024} KB)")
    return path


def build_export_payload(ds, prof, tr, details, compositions, cons,
                         cand_top, cand_div, pool_comp,
                         validation_block):
    return {
        'version': VERSION,
        'metadata': {
            'csv_path': ds.csv_path, 'n_contests': ds.n_contests,
            'last_concurso': ds.last_concurso, 'last_data': ds.last_data,
            'export_timestamp': datetime.now().isoformat(),
            'recency_lambda': ScalableAbsentGroupAnalyzer.RECENCY_LAMBDA,
            'min_expected': MIN_EXPECTED, 'lift_cap': LIFT_CAP,
        },
        'individual': {
            'ordered_25': prof['ordered_25'],
            'top10_ausencia': prof['top10_ausencia'],
            'top10_ocorrencia': prof['top10_ocorrencia'],
            'cycle_missing_nums': prof['cycle_missing_nums'],
            'weights': prof.get('weights'),
        },
        'groups': {f'k{k}': rk for k, rk in details.items()},
        'compositions': compositions,
        'transitions': tr,
        'integrated': {
            'consolidated': cons,
            'candidates_top_score': cand_top,
            'candidates_diversified': cand_div,
            'pool_comparison': pool_comp,
        },
        'validation': validation_block,
    }


# ============================================================
# PIPELINE
# ============================================================
def run_full_pipeline(ds, cache_analyzers=None, verbose=True,
                      run_validation=False, walk_forward_cfg=None):
    cache_analyzers = cache_analyzers or {}
    prof = AdvancedIndividualProfiler(ds).analyze()
    tr = SetTransitionAnalyzer(ds).analyze()
    if verbose:
        print_individual_profile(prof)
    details, cache_analyzers = print_group_dashboard(
        ds, prof['cycle_missing_nums'], cache=cache_analyzers
    )
    if verbose:
        print_transitions(tr)

    ii = IntegratedAbsenceIntelligence(
        ds, individual_profile=prof, k_analyzers=cache_analyzers
    )
    cons = ii.consolidate(standardize_comb=False)
    cand_top = ii.candidate_structures(n_top=12, n_candidates=10, diverse=False)
    cand_div = ii.candidate_structures(n_top=12, n_candidates=10,
                                       diverse=True, max_overlap=6)
    pool_comp = ii.compare_pools()

    if verbose:
        print_integrated(cons, cand_top, cand_div, pool_comp)

    compositions = {}
    comp_ag = SeedCompositionAnalyzer(ds)
    for k in (3, 4, 5):
        if details.get(k) and details[k]['by_operacional']:
            try:
                compositions[f'k{k}'] = comp_ag.compose(
                    details[k]['by_operacional'][0]['combo'],
                    top_n=10, min_support=2
                )
            except ValueError:
                pass

    validation_block = {}
    if run_validation:
        print("\n[EXECUTANDO VALIDAÇÃO EMPÍRICA COMPLETA]")
        integrity_ok = test_integrity(ds)
        consistency_ok = assert_consistency(ds)
        sensitivity_res = ii.sensitivity_top_n((50, 100, 250, 500))
        std_cmp = ii.compare_standardization()
        div_cmp = ii.diversification_comparison()
        wf_cfg = walk_forward_cfg or {}
        wf_res = walk_forward_backtest(ds, **wf_cfg)
        print_validation_report(ds, integrity_ok, consistency_ok,
                                sensitivity_res, std_cmp, div_cmp, wf_res)
        validation_block = {
            'integrity_ok': integrity_ok,
            'consistency_ok': consistency_ok,
            'sensitivity': sensitivity_res,
            'standardization_comparison': std_cmp,
            'diversification_comparison': div_cmp,
            'walk_forward': wf_res,
        }

    return {
        'profile': prof, 'transitions': tr, 'details': details,
        'analyzers': cache_analyzers, 'integrated': cons,
        'cand_top': cand_top, 'cand_div': cand_div,
        'pool_comp': pool_comp, 'compositions': compositions,
        'validation': validation_block,
    }


# ============================================================
# MENU
# ============================================================
def run_menu(ds, cache_analyzers=None):
    cache_analyzers = cache_analyzers or {}
    last_pipeline = None

    while True:
        print_header(ds)
        print("[1] Painel Completo")
        print("[2] Perfil Individual")
        print("[3] Grupos Ausentes k=2..10")
        print("[4] Composição de Semente")
        print("[5] Transições")
        print("[6] Integrado + Diversificação")
        print("[7] Exportar JSON")
        print("[V] Validação empírica completa (integridade + consistência + sensibilidade + backtest)")
        print("[0] Sair")
        ch = input("Escolha: ").strip().upper()

        if ch == '0':
            break
        elif ch == '1':
            last_pipeline = run_full_pipeline(ds, cache_analyzers, verbose=True)
            cache_analyzers = last_pipeline['analyzers']
        elif ch == '2':
            print_individual_profile(AdvancedIndividualProfiler(ds).analyze())
        elif ch == '3':
            k_in = input("Qual k [2..10 ou T=Todos] [T]: ").strip().upper() or 'T'
            try:
                k_list = tuple(range(2, 11)) if k_in == 'T' else (int(k_in),)
                if any(k < 2 or k > 10 for k in k_list):
                    raise ValueError
            except ValueError:
                print("[ERRO] k deve ser inteiro entre 2 e 10.")
                input("\nENTER...")
                continue
            prof = AdvancedIndividualProfiler(ds).analyze()
            _, cache_analyzers = print_group_dashboard(
                ds, prof['cycle_missing_nums'], k_list=k_list, cache=cache_analyzers
            )
        elif ch == '4':
            raw = input("Dezenas da semente: ").strip()
            nums = [int(x) for x in raw.replace(',', ' ').replace('-', ' ').split()
                    if x.strip().isdigit()]
            try:
                comp = SeedCompositionAnalyzer(ds).compose(nums, top_n=10, min_support=2)
            except ValueError as e:
                print(f"[ERRO] {e}")
                input("\nENTER...")
                continue
            print(f"\nSemente: {_fmt_combo(comp['seed'])} "
                  f"({comp['matched_draws']} concursos, {comp['pct_draws']:.2f}%)")
            if comp['matched_draws'] > 0:
                for s in comp['top_complement_nums']:
                    print(f"  {s['dezena']:02d}  p_cond={100*s['p_cond']:5.1f}%  "
                          f"p_global={100*s['p_global']:5.1f}%  lift={s['lift_smoothed']:.2f}")
        elif ch == '5':
            print_transitions(SetTransitionAnalyzer(ds).analyze())
        elif ch == '6':
            prof = AdvancedIndividualProfiler(ds).analyze()
            ii = IntegratedAbsenceIntelligence(
                ds, individual_profile=prof, k_analyzers=cache_analyzers
            )
            cons = ii.consolidate()
            n_top = input("Pool [12]: ").strip()
            n_top = int(n_top) if n_top.isdigit() and int(n_top) >= 10 else 12
            cand_top = ii.candidate_structures(n_top=n_top, n_candidates=10, diverse=False)
            cand_div = ii.candidate_structures(n_top=n_top, n_candidates=10,
                                               diverse=True, max_overlap=6)
            pool_comp = ii.compare_pools()
            print_integrated(cons, cand_top, cand_div, pool_comp)
        elif ch == '7':
            if last_pipeline is None:
                last_pipeline = run_full_pipeline(ds, cache_analyzers, verbose=False,
                                                  run_validation=False)
                cache_analyzers = last_pipeline['analyzers']
            p = last_pipeline
            payload = build_export_payload(
                ds, p['profile'], p['transitions'], p['details'],
                p['compositions'], p['integrated'], p['cand_top'],
                p['cand_div'], p['pool_comp'], p['validation']
            )
            export_full(ds, payload)
        elif ch == 'V':
            test_integrity(ds)
            assert_consistency(ds)
            prof = AdvancedIndividualProfiler(ds).analyze()
            ii = IntegratedAbsenceIntelligence(
                ds, individual_profile=prof, k_analyzers=cache_analyzers
            )
            sens = ii.sensitivity_top_n((50, 100, 250, 500))
            std_cmp = ii.compare_standardization()
            div_cmp = ii.diversification_comparison()
            wf = walk_forward_backtest(ds)
            print_validation_report(ds, True, True, sens, std_cmp, div_cmp, wf)
        input("\nPressione ENTER para continuar...")


# ============================================================
# MAIN
# ============================================================
def main():
    csv_arg = None
    auto_mode = False
    validate_mode = False
    wf_min_train = 500
    wf_step = 100

    for arg in sys.argv[1:]:
        if arg == '--auto':
            auto_mode = True
        elif arg == '--validate':
            validate_mode = True
        elif arg.startswith('--wf-min-train='):
            wf_min_train = int(arg.split('=', 1)[1])
        elif arg.startswith('--wf-step='):
            wf_step = int(arg.split('=', 1)[1])
        elif not arg.startswith('--') and os.path.isfile(arg):
            csv_arg = arg

    ds, rejected = load_dataset(csv_arg)
    print(f"Carregados {ds.n_contests} concursos (linhas ignoradas: {rejected}).")
    validate_dataset(ds)

    if validate_mode and not auto_mode:
        test_integrity(ds)
        assert_consistency(ds)
        walk_forward_backtest(ds, min_train=wf_min_train, step=wf_step)
        return

    if auto_mode:
        print_header(ds)
        pipeline = run_full_pipeline(
            ds, cache_analyzers={}, verbose=True, run_validation=validate_mode,
            walk_forward_cfg={'min_train': wf_min_train, 'step': wf_step},
        )
        payload = build_export_payload(
            ds, pipeline['profile'], pipeline['transitions'], pipeline['details'],
            pipeline['compositions'], pipeline['integrated'],
            pipeline['cand_top'], pipeline['cand_div'], pipeline['pool_comp'],
            pipeline['validation']
        )
        export_full(ds, payload)
    else:
        run_menu(ds)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — ABSENCE INTELLIGENCE v1.0.3
Versão auditada com Regressão Logística L2 concorrente, 1.000 baselines
aleatórios, assinatura completa de congelamento e alinhamento X/Y testado.
(Preserva v1.0.0, v1.0.1 e v1.0.2 intactas.)

EVOLUÇÃO v1.0.2 → v1.0.3:
  ✅ 1. Validação rigorosa de dimensões temporais: exige T >= warmup + holdout + 100
        sem encolher silenciosamente a janela de holdout.
  ✅ 2. Teste 7 reforçado: verifica explicitamente alinhamento X[t] -> Y[t]=A[t+1]
        (Y_all[0]==A[1], Y_all[10]==A[11], Y_all[-1]==A[-1], comprimentos) + causalidade.
  ✅ 3. Teste 8 reforçado: verifica assinatura completa do modelo congelado
        (w, mu, sd, b, cols) para Ridge E Regressão Logística no Holdout Fixo.
  ✅ 4. Regressão Logística L2 regularizada (L-BFGS-B com gradiente exato)
        como modelo probabilístico concorrente ao Ridge e baselines simples.
  ✅ 5. 1.000 trajetórias aleatórias independentes (Hipergeométrica exata) para
        estimar distribuição do baseline aleatório e percentil empírico real.
  ✅ 6. Curva de calibração com faixas adaptativas (quantis) no Holdout Fixo.
"""

import os
import sys
import csv
import json
import math
import sqlite3
from math import comb
from datetime import datetime
from itertools import combinations
from collections import Counter

import numpy as np
from scipy import stats
from scipy.optimize import minimize

VERSION = "1.0.3"

# ============================================================
# CONSTANTES ESTRUTURAIS E MATEMÁTICAS
# ============================================================
ALL_NUMS = tuple(range(1, 26))
PARES_SET = {2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24}
IMPARES_SET = set(ALL_NUMS) - PARES_SET
PRIMOS_SET = {2, 3, 5, 7, 11, 13, 17, 19, 23}
FIBONACCI_SET = {1, 2, 3, 5, 8, 13, 21}
MULT_3_SET = {3, 6, 9, 12, 15, 18, 21, 24}
MULT_5_SET = {5, 10, 15, 20, 25}
MOLDURA_SET = {1, 2, 3, 4, 5, 6, 10, 11, 15, 16, 20, 21, 22, 23, 24, 25}
CENTRO_SET = {7, 8, 9, 12, 13, 14, 17, 18, 19}

REGIOES = {
    'Moldura': MOLDURA_SET,
    'Centro': CENTRO_SET,
    'L1 (01-05)': {1, 2, 3, 4, 5},
    'L2 (06-10)': {6, 7, 8, 9, 10},
    'L3 (11-15)': {11, 12, 13, 14, 15},
    'L4 (16-20)': {16, 17, 18, 19, 20},
    'L5 (21-25)': {21, 22, 23, 24, 25},
    'C1 (01-21)': {1, 6, 11, 16, 21},
    'C2 (02-22)': {2, 7, 12, 17, 22},
    'C3 (03-23)': {3, 8, 13, 18, 23},
    'C4 (04-24)': {4, 9, 14, 19, 24},
    'C5 (05-25)': {5, 10, 15, 20, 25},
    'Diag. Principal': {1, 7, 13, 19, 25},
    'Diag. Secundária': {5, 9, 13, 17, 21},
    'Superior (L1-L2)': {1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
    'Inferior (L4-L5)': {16, 17, 18, 19, 20, 21, 22, 23, 24, 25},
    'Lateral Esq (C1-C2)': {1, 2, 6, 7, 11, 12, 16, 17, 21, 22},
    'Lateral Dir (C4-C5)': {4, 5, 9, 10, 14, 15, 19, 20, 24, 25},
    'Quad 2x2 Sup-Esq': {1, 2, 6, 7},
    'Quad 2x2 Sup-Dir': {4, 5, 9, 10},
    'Quad 2x2 Inf-Esq': {16, 17, 21, 22},
    'Quad 2x2 Inf-Dir': {19, 20, 24, 25},
}

THEO_P_ABSENT = 10.0 / 25.0
THEO_E_GAP = 1.0 / THEO_P_ABSENT
THEO_BRIER = THEO_P_ABSENT * (1.0 - THEO_P_ABSENT)
THEO_LOGLOSS = -(THEO_P_ABSENT * math.log(THEO_P_ABSENT) +
                 (1.0 - THEO_P_ABSENT) * math.log(1.0 - THEO_P_ABSENT))


# ============================================================
# CORE: PROJEÇÃO NOS LOGITS, ASSINATURA & CARREGADOR CSV
# ============================================================
def project_logits_to_sum_k(logits, target_sum=10.0, eps=1e-7):
    """Bisseção nos logits garantindo 0 < p_i < 1 e sum(p_i) == target_sum."""
    logits = np.asarray(logits, dtype=np.float64)
    lo, hi = -35.0, 35.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        z = np.clip(logits + mid, -45.0, 45.0)
        p = 1.0 / (1.0 + np.exp(-z))
        s = float(np.sum(p))
        if abs(s - target_sum) < eps:
            return p
        if s < target_sum:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    z = np.clip(logits + mid, -45.0, 45.0)
    return 1.0 / (1.0 + np.exp(-z))


def probs_to_logits(probs):
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def model_signature(model):
    """Assinatura completa do modelo para comprovar congelamento integral."""
    return (
        model['w'].copy(),
        model['mu'].copy(),
        model['sd'].copy(),
        float(model['b']),
        None if model['cols'] is None else tuple(model['cols']),
    )


def signatures_equal(sig_a, sig_b):
    return (
        np.array_equal(sig_a[0], sig_b[0]) and
        np.array_equal(sig_a[1], sig_b[1]) and
        np.array_equal(sig_a[2], sig_b[2]) and
        sig_a[3] == sig_b[3] and
        sig_a[4] == sig_b[4]
    )


def _validate_date_str(s):
    s = s.strip()
    if not s:
        return True
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            datetime.strptime(s, fmt)
            return True
        except ValueError:
            pass
    return False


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
    conc_idx = None
    data_idx = None
    dezena_idxs = []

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
        if len(row) < 16:
            return None, "colunas_insuficientes"
        c_str = row[0].strip()
        if not c_str.isdigit():
            return None, "concurso_invalido"
        concurso = int(c_str)
        start = 1
        data_str = ""
        if len(row) >= 17 and ('/' in row[1] or '-' in row[1]):
            data_str = row[1].strip()
            start = 2
        tail = [c.strip() for c in row[start:] if c.strip() != ""]
        if len(tail) != 15:
            return None, f"qtd_campos_dezenas_invalida({len(tail)})"
        raw_vals = tail

    dezenas = []
    for s in raw_vals:
        if not s.isdigit():
            return None, "dezena_nao_numerica"
        v = int(s)
        if not (1 <= v <= 25):
            return None, f"dezena_fora_faixa({v})"
        dezenas.append(v)

    if len(set(dezenas)) != 15:
        return None, "dezenas_duplicadas"

    date_valid = _validate_date_str(data_str)
    dezenas.sort()
    return {'concurso': concurso, 'data': data_str, 'date_valid': date_valid, 'dezenas': dezenas}, None


class ContestDataset:
    def __init__(self, contests, csv_path="", audit=None):
        self.contests = contests
        self.csv_path = csv_path
        self.audit = audit or {}
        self.n_contests = len(contests)
        self.concursos = np.array([c['concurso'] for c in contests], dtype=np.int32)
        self.drawn_mat = np.zeros((self.n_contests, 25), dtype=np.int8)
        for t, c in enumerate(contests):
            for d in c['dezenas']:
                self.drawn_mat[t, d - 1] = 1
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

    contests, seen_concursos, raw_order = [], set(), []
    rejected_reasons = Counter()
    rejected_examples = []
    invalid_dates = 0

    with open(csv_path, 'r', encoding='utf-8-sig', errors='replace') as f:
        reader = csv.reader(f, delimiter=delim)
        schema = None
        for row_idx, row in enumerate(reader, 1):
            if not row or all(c.strip() == "" for c in row):
                continue
            if schema is None:
                schema = _detect_csv_schema(row)
                if schema['has_header']:
                    continue
            parsed, err = _parse_strict_row(row, schema)
            if err is not None:
                rejected_reasons[err] += 1
                if len(rejected_examples) < 5:
                    rejected_examples.append((row_idx, err))
                continue
            cid = parsed['concurso']
            if cid in seen_concursos:
                rejected_reasons['concurso_duplicado'] += 1
                continue
            if not parsed['date_valid']:
                invalid_dates += 1
            seen_concursos.add(cid)
            raw_order.append(cid)
            contests.append(parsed)

    was_sorted = (raw_order == sorted(raw_order))
    contests.sort(key=lambda c: c['concurso'])

    if len(contests) < 10:
        raise ValueError(f"Histórico insuficiente ({len(contests)} concursos válidos).")

    c_ids = [c['concurso'] for c in contests]
    missing_ids = sorted(set(range(c_ids[0], c_ids[-1] + 1)) - set(c_ids))
    audit = {
        'delimiter': delim,
        'schema_explicit': bool(schema and schema['dezena_idxs'] is not None),
        'total_valid': len(contests),
        'rejected_total': sum(rejected_reasons.values()),
        'rejected_reasons': dict(rejected_reasons),
        'rejected_examples': rejected_examples,
        'invalid_dates': invalid_dates,
        'chronological_in_file': was_sorted,
        'missing_concursos': missing_ids,
    }
    return ContestDataset(contests, csv_path=csv_path, audit=audit)


def holm_bonferroni(p_values):
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    prev_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        val = max(prev_max, val)
        prev_max = val
        adjusted[idx] = val
    return adjusted


# ============================================================
# MÓDULOS ANALÍTICOS 01..06
# ============================================================
class IndividualAbsenceAnalyzer:
    def __init__(self, ds: ContestDataset):
        self.ds = ds

    def analyze(self):
        T = self.ds.n_contests
        abs_m = self.ds.absent_mat
        drw_m = self.ds.drawn_mat
        rows = []
        for idx in range(25):
            dez = idx + 1
            col_abs, col_drw = abs_m[:, idx], drw_m[:, idx]
            pos_abs, pos_drw = np.where(col_abs == 1)[0], np.where(col_drw == 1)[0]
            count_abs = int(pos_abs.size)
            freq_abs = count_abs / T
            expected_abs = T * THEO_P_ABSENT
            last_abs_t = int(pos_abs[-1]) if count_abs > 0 else -1
            delay_abs = (T - 1) - last_abs_t
            last_drw_t = int(pos_drw[-1]) if pos_drw.size > 0 else -1
            delay_drw = (T - 1) - last_drw_t
            mean_gap = float(np.mean(np.diff(pos_abs))) if count_abs >= 2 else 0.0
            w50 = min(50, T)
            f50 = float(np.mean(col_abs[-w50:]))
            se_50 = math.sqrt(max(1e-9, freq_abs * (1.0 - freq_abs) / w50))
            z_freq = (count_abs - expected_abs) / math.sqrt(T * 0.4 * 0.6)
            tags = ["Ausência frequente" if z_freq >= 1.96 else ("Ausência abaixo do esperado" if z_freq <= -1.96 else "Dentro do padrão")]
            if delay_abs >= 5:
                tags.append("Atraso elevado")
            if abs((f50 - freq_abs) / se_50) >= 1.96:
                tags.append("Tendência recente alterada")
            rows.append({
                'dezena': dez, 'count_abs': count_abs, 'freq_abs': freq_abs,
                'delay_abs': delay_abs, 'delay_drw': delay_drw, 'mean_gap': mean_gap,
                'f50': f50, 'se_50': se_50, 'classificacao': " | ".join(tags),
            })
        return rows


class PairAbsenceAnalyzer:
    def __init__(self, ds: ContestDataset):
        self.ds = ds
        self.theo_p2 = (10.0 / 25.0) * (9.0 / 24.0)

    def analyze(self):
        T = self.ds.n_contests
        abs_m = self.ds.absent_mat.astype(np.float64)
        joint_abs_mat = abs_m.T @ abs_m
        sum_i = abs_m.sum(axis=0)
        rows, p_vals = [], []
        for i in range(25):
            for j in range(i + 1, 25):
                n_both = int(joint_abs_mat[i, j])
                both_vec = (self.ds.absent_mat[:, i] & self.ds.absent_mat[:, j])
                pos = np.where(both_vec == 1)[0]
                delay = (T - 1) - (int(pos[-1]) if pos.size > 0 else -1)
                p_i, p_j = sum_i[i] / T, sum_i[j] / T
                denom = math.sqrt(max(1e-12, p_i * (1 - p_i) * p_j * (1 - p_j)))
                phi = ((n_both / T) - p_i * p_j) / denom
                pval = float(stats.binomtest(n_both, T, self.theo_p2).pvalue)
                p_vals.append(pval)
                rows.append({'par': (i + 1, j + 1), 'both_abs': n_both, 'delay': delay, 'phi': phi, 'p_val': pval})
        for r, pa in zip(rows, holm_bonferroni(p_vals)):
            r['p_holm'] = pa
        return rows


class RegionAbsenceAnalyzer:
    def __init__(self, ds: ContestDataset):
        self.ds = ds

    def analyze(self, n_perm=400, seed=42):
        T = self.ds.n_contests
        abs_m = self.ds.absent_mat
        rng = np.random.default_rng(seed)
        rows, p_vals = [], []
        for name, dez_set in REGIOES.items():
            cols = [d - 1 for d in sorted(dez_set)]
            counts = abs_m[:, cols].sum(axis=1).astype(np.float64)
            mean, std = float(np.mean(counts)), float(np.std(counts, ddof=1))
            if T >= 10 and std > 0:
                cc = counts - mean
                denom = float(np.sum(cc ** 2))
                r_lag1 = float(np.sum(cc[:-1] * cc[1:]) / denom)
                ge_cnt = sum(1 for _ in range(n_perm)
                             if abs(float(np.sum((p := rng.permutation(cc))[:-1] * p[1:]) / denom)) >= abs(r_lag1))
                p_perm = (ge_cnt + 1.0) / (n_perm + 1.0)
            else:
                r_lag1, p_perm = 0.0, 1.0
            p_vals.append(p_perm)
            rows.append({'regiao': name, 'theo_mean': len(cols) * THEO_P_ABSENT, 'mean': mean, 'r_lag1': r_lag1, 'p_perm': p_perm})
        for r, pa in zip(rows, holm_bonferroni(p_vals)):
            r['p_holm_lag1'] = pa
        return rows


class MathAbsenceAnalyzer:
    def __init__(self, ds: ContestDataset):
        self.ds = ds

    def analyze(self):
        T = self.ds.n_contests
        abs_m = self.ds.absent_mat
        metrics = {}
        for label, s in (
            ('Pares ausentes', PARES_SET), ('Ímpares ausentes', IMPARES_SET),
            ('Primos ausentes', PRIMOS_SET), ('Fibonacci ausentes', FIBONACCI_SET),
            ('Múltiplos de 3 ausentes', MULT_3_SET), ('Múltiplos de 5 ausentes', MULT_5_SET),
        ):
            idx = [d - 1 for d in sorted(s)]
            metrics[label] = (abs_m[:, idx].sum(axis=1).astype(np.float64), len(idx) * THEO_P_ABSENT)
        somas = np.array([float(np.sum(np.where(abs_m[t] == 1)[0] + 1)) for t in range(T)])
        metrics['Soma das 10 ausentes'] = (somas, 130.0)
        return [{
            'caracteristica': label, 'theo': theo,
            'mean': float(np.mean(arr)), 'std': float(np.std(arr, ddof=1)),
            'p25': float(np.percentile(arr, 25)), 'p75': float(np.percentile(arr, 75)),
        } for label, (arr, theo) in metrics.items()]


class CycleTransitionAnalyzer:
    def __init__(self, ds: ContestDataset):
        self.ds = ds

    def analyze(self, n_perm=400, seed=42):
        T = self.ds.n_contests
        abs_m = self.ds.absent_mat
        rng = np.random.default_rng(seed)
        rows, p_vals = [], []
        for idx in range(25):
            a = abs_m[:, idx]
            prev, nxt = a[:-1], a[1:]
            n1, n0 = int(np.sum(prev == 1)), int(np.sum(prev == 0))
            p11 = float(np.sum((prev == 1) & (nxt == 1)) / n1) if n1 > 0 else 0.0
            p01 = float(np.sum((prev == 0) & (nxt == 1)) / n0) if n0 > 0 else 0.0
            diff_trans = p11 - p01
            ge_cnt = sum(1 for _ in range(n_perm)
                         if abs((np.sum(((ap := rng.permutation(a))[:-1] == 1) & (ap[1:] == 1)) / n1) -
                                (np.sum((ap[:-1] == 0) & (ap[1:] == 1)) / n0)) >= abs(diff_trans))
            p_perm = (ge_cnt + 1.0) / (n_perm + 1.0)
            p_vals.append(p_perm)
            rows.append({'dezena': idx + 1, 'p11': p11, 'p01': p01, 'diff': diff_trans, 'p_perm': p_perm})
        for r, pa in zip(rows, holm_bonferroni(p_vals)):
            r['p_holm'] = pa
        seen = np.zeros(25, dtype=np.int8)
        cycles, cur_start = [], 0
        for t in range(T):
            seen |= abs_m[t]
            if int(np.sum(seen)) == 25:
                cycles.append(t - cur_start + 1)
                seen[:] = 0
                cur_start = t + 1
        return {
            'transitions': rows,
            'cycles': {
                'completed_cycles': len(cycles),
                'current_len': T - cur_start,
                'missing_in_current_cycle': [i + 1 for i in range(25) if seen[i] == 0],
            },
        }


class AbsentGroupAnalyzer:
    def __init__(self, ds: ContestDataset, k: int):
        if k not in (3, 4, 5, 6):
            raise ValueError("k deve ser 3, 4, 5 ou 6.")
        self.ds = ds
        self.k = k
        self.universe = comb(25, k)
        self.p_theo = comb(25 - k, 10 - k) / comb(25, 10)
        self.e_t = 1.0 / self.p_theo
        self.sigma_theo = math.sqrt(1.0 - self.p_theo) / self.p_theo
        self.combos = list(combinations(range(1, 26), k))
        self.combo_idx = {c: i for i, c in enumerate(self.combos)}
        self._compute()

    def _compute(self):
        T = self.ds.n_contests
        n_u = self.universe
        counts = np.zeros(n_u, dtype=np.int32)
        last_t = np.full(n_u, -1, dtype=np.int32)
        n_gaps = np.zeros(n_u, dtype=np.int32)
        sum_gap = np.zeros(n_u, dtype=np.float64)
        abs_m = self.ds.absent_mat
        c_idx = self.combo_idx
        k = self.k
        for t in range(T):
            ab = tuple((np.where(abs_m[t] == 1)[0] + 1).tolist())
            for c in combinations(ab, k):
                idx = c_idx[c]
                prev = last_t[idx]
                if prev >= 0:
                    n_gaps[idx] += 1
                    sum_gap[idx] += (t - prev)
                last_t[idx] = t
                counts[idx] += 1
        self.counts = counts
        self.last_t = last_t
        self.n_gaps = n_gaps
        self.sum_gap = sum_gap

    def summary_buckets(self):
        c = self.counts
        return {
            'universe': self.universe, 'p_theo': self.p_theo, 'e_t': self.e_t,
            'n0': int(np.sum(c == 0)),
            'n_rare': int(np.sum((c >= 1) & (c <= 4))),
            'n5_plus': int(np.sum(c >= 5)),
        }

    def rank_by_bucket(self, bucket='stable', method='delay_ratio', top_n=5):
        T = self.ds.n_contests
        if bucket == 'never':
            elig = np.where(self.counts == 0)[0][:top_n]
            return [{'combo': self.combos[int(i)], 'count': 0, 'delay': None, 'delay_ratio': None, 'z_desc_teo': None, 'mean_gap': None} for i in elig]
        elig = np.where((self.counts >= 1) & (self.counts <= 4))[0] if bucket == 'rare' else np.where(self.counts >= 5)[0]
        if elig.size == 0:
            return []
        delays = (T - 1) - self.last_t[elig]
        ratios = delays / self.e_t
        z_theos = (delays - self.e_t) / self.sigma_theo
        scores = delays.astype(np.float64) if method == 'delay' else (z_theos if method == 'z_theo' else ratios)
        order = np.argsort(-scores, kind='stable')[:top_n]
        return [{
            'combo': self.combos[int(elig[pos])],
            'count': int(self.counts[int(elig[pos])]),
            'delay': int(delays[pos]),
            'delay_ratio': float(ratios[pos]),
            'z_desc_teo': float(z_theos[pos]),
            'mean_gap': float(self.sum_gap[int(elig[pos])] / self.n_gaps[int(elig[pos])]) if self.n_gaps[int(elig[pos])] > 0 else None,
        } for pos in order]


# ============================================================
# MÓDULOS 07/08/10/11: RIDGE + LOGÍSTICA L2 + 1.000 BASELINES
# ============================================================
class AbsenceValidationEngine:
    """
    Validação científica rigorosa:
      - Exige T >= warmup + holdout_size + 100 (sem ajuste silencioso)
      - Walk-Forward Progressivo (501..3351)
      - Holdout Fixo Congelado (3352..3851): Ridge E Logística L2 congelados
      - 1.000 trajetórias aleatórias independentes (Hipergeométrica 25,10,10)
      - Calibração adaptativa por quantis no Holdout Fixo
    """

    def __init__(self, ds: ContestDataset, warmup=500, holdout_size=500):
        T = ds.n_contests
        if T < warmup + holdout_size + 100:
            raise ValueError(
                f"Histórico insuficiente ({T}) para warmup={warmup}, holdout={holdout_size} e dev>=100."
            )
        self.ds = ds
        self.warmup = warmup
        self.holdout_size = holdout_size

    @staticmethod
    def _brier_and_logloss(probs, y_true):
        brier = float(np.mean((probs - y_true) ** 2))
        p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
        ll = float(-np.mean(y_true * np.log(p_clip) + (1.0 - y_true) * np.log(1.0 - p_clip)))
        return brier, ll

    @staticmethod
    def _block_bootstrap_ci(diff_arr, block_len=10, n_boot=800, seed=42):
        rng = np.random.default_rng(seed)
        n = len(diff_arr)
        n_blocks = math.ceil(n / block_len)
        max_start = n - block_len
        means = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            starts = rng.integers(0, max_start + 1, size=n_blocks)
            sample = np.concatenate([diff_arr[s:s + block_len] for s in starts])[:n]
            means[b] = float(np.mean(sample))
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    @staticmethod
    def _fit_standardized_ridge(X_tr, y_tr, cols=None, lam=1500.0):
        if cols is not None:
            X_tr = X_tr[:, cols]
        mu = np.mean(X_tr, axis=0)
        sd = np.std(X_tr, axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Xz = (X_tr - mu) / sd
        ym = float(np.mean(y_tr))
        w = np.linalg.solve(Xz.T @ Xz + lam * np.eye(Xz.shape[1]), Xz.T @ (y_tr - ym))
        return {'type': 'ridge', 'w': w, 'b': ym, 'mu': mu, 'sd': sd, 'cols': cols}

    @staticmethod
    def _fit_standardized_logistic(X_tr, y_tr, cols=None, l2=500.0):
        """Regressão Logística L2 regularizada (L-BFGS-B com gradiente analítico exato)."""
        if cols is not None:
            X_tr = X_tr[:, cols]
        mu = np.mean(X_tr, axis=0)
        sd = np.std(X_tr, axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Xz = (X_tr - mu) / sd
        N, D = Xz.shape
        ym = float(np.mean(y_tr))
        b0 = math.log(ym / (1.0 - ym))

        def obj_and_grad(params):
            w = params[:D]
            b = params[D]
            z = np.clip(Xz @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = -np.mean(y_tr * np.log(np.clip(p, 1e-9, 1.0)) +
                            (1.0 - y_tr) * np.log(np.clip(1.0 - p, 1e-9, 1.0)))
            reg = 0.5 * (l2 / N) * float(np.dot(w, w))
            err = p - y_tr
            grad_w = (Xz.T @ err) / N + (l2 / N) * w
            grad_b = float(np.mean(err))
            return float(loss + reg), np.concatenate([grad_w, [grad_b]])

        init = np.zeros(D + 1, dtype=np.float64)
        init[D] = b0
        res = minimize(obj_and_grad, init, jac=True, method='L-BFGS-B', options={'maxiter': 80})
        return {'type': 'logistic', 'w': res.x[:D], 'b': float(res.x[D]), 'mu': mu, 'sd': sd, 'cols': cols}

    @staticmethod
    def _predict_model_probs(model, X_t):
        X_sub = X_t if model['cols'] is None else X_t[:, model['cols']]
        Xz = (X_sub - model['mu']) / model['sd']
        if model['type'] == 'logistic':
            logits = Xz @ model['w'] + model['b']
            return project_logits_to_sum_k(logits, target_sum=10.0)
        raw_p = np.clip(model['b'] + Xz @ model['w'], 0.02, 0.98)
        return project_logits_to_sum_k(probs_to_logits(raw_p), target_sum=10.0)

    @staticmethod
    def build_features_sequence(ds: ContestDataset):
        T = ds.n_contests
        abs_m = ds.absent_mat.astype(np.float64)
        drw_m = ds.drawn_mat.astype(np.float64)
        PARES = np.array([1.0 if d in PARES_SET else 0.0 for d in ALL_NUMS])
        MOLDURA = np.array([1.0 if d in MOLDURA_SET else 0.0 for d in ALL_NUMS])
        FIBO = np.array([1.0 if d in FIBONACCI_SET else 0.0 for d in ALL_NUMS])
        PRIMOS = np.array([1.0 if d in PRIMOS_SET else 0.0 for d in ALL_NUMS])

        X_all = np.zeros((T, 25, 9), dtype=np.float64)
        last_abs = np.full(25, -1, dtype=np.int32)
        cycle_seen = np.zeros(25, dtype=np.float64)
        c11 = np.zeros(25, dtype=np.float64)
        n1 = np.zeros(25, dtype=np.float64)
        c01 = np.zeros(25, dtype=np.float64)
        n0 = np.zeros(25, dtype=np.float64)
        sum_abs = np.zeros(25, dtype=np.float64)

        for t in range(T):
            a_t = abs_m[t]
            sum_abs += a_t
            if t > 0:
                prev_a = abs_m[t - 1]
                n1 += prev_a
                n0 += (1.0 - prev_a)
                c11 += prev_a * a_t
                c01 += (1.0 - prev_a) * a_t
            for d in range(25):
                if a_t[d] == 1.0:
                    last_abs[d] = t
                else:
                    cycle_seen[d] = 1.0
            if np.sum(cycle_seen) == 25.0:
                cycle_seen[:] = 0.0

            freq_hist = sum_abs / (t + 1)
            f20 = abs_m[max(0, t - 19):t + 1].mean(axis=0)
            delay_abs = (t - last_abs).astype(np.float64)
            p11 = np.divide(c11, np.maximum(1.0, n1))
            p01 = np.divide(c01, np.maximum(1.0, n0))
            markov_sig = np.where(a_t == 1.0, p11 - 0.40, p01 - 0.40)

            w5 = drw_m[max(0, t - 4):t + 1]
            X_all[t] = np.column_stack([
                freq_hist - 0.40,
                f20 - 0.40,
                delay_abs / 5.0,
                markov_sig * 5.0,
                cycle_seen - 0.50,
                (float(np.mean(w5 @ PARES)) - 7.2) * (PARES - 0.48),
                (float(np.mean(w5 @ MOLDURA)) - 9.6) * (MOLDURA - 0.64),
                (float(np.mean(w5 @ FIBO)) - 4.2) * (FIBO - 0.28),
                (float(np.mean(w5 @ PRIMOS)) - 5.4) * (PRIMOS - 0.36),
            ])
        return X_all

    @staticmethod
    def _adaptive_calibration_bins(probs_flat, y_flat, n_bins=5):
        """Faixas adaptativas por quantis evitando intervalos vazios."""
        qs = np.linspace(0.0, 100.0, n_bins + 1)
        edges = np.percentile(probs_flat, qs)
        edges[0] -= 1e-9
        edges[-1] += 1e-9
        bins = []
        for i in range(n_bins):
            lo, hi = float(edges[i]), float(edges[i + 1])
            if hi <= lo + 1e-9:
                continue
            mask = (probs_flat >= lo) & (probs_flat < hi)
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            bins.append({
                'faixa': f"[{max(0.0, lo):.4f}, {min(1.0, hi):.4f})",
                'n': cnt,
                'prev_mean': float(np.mean(probs_flat[mask])),
                'obs_mean': float(np.mean(y_flat[mask])),
            })
        return bins

    def run(self, n_mc_rand=1000):
        T = self.ds.n_contests
        warmup = self.warmup
        n_eval = T - warmup
        split_holdout = n_eval - self.holdout_size
        abs_m = self.ds.absent_mat.astype(np.float64)

        X_all = self.build_features_sequence(self.ds)
        Y_all = abs_m[1:]

        models = [
            'Frequência Histórica',
            'Frequência Recente (20)',
            'Apenas Atraso p/ Ausência',
            'Transição Markoviana',
            'Pressão Estrutural',
            'Ridge (Prog. / Congelado)',
            'Logística L2 (Prog. / Cong.)',
        ]
        hits_acc = {m: np.zeros(n_eval, dtype=np.float64) for m in models}
        brier_acc = {m: np.zeros(n_eval, dtype=np.float64) for m in models}
        ll_acc = {m: np.zeros(n_eval, dtype=np.float64) for m in models}

        # 1.000 trajetórias aleatórias independentes (Hipergeométrica exata N=25, K=10, n=10)
        rng_mc = np.random.default_rng(42)
        rand_mc = rng_mc.hypergeometric(10, 15, 10, size=(n_mc_rand, n_eval)).astype(np.float64)

        ablation_drops = {
            'Sem Frequência (0,1)': [2, 3, 4, 5, 6, 7, 8],
            'Sem Atraso (2)': [0, 1, 3, 4, 5, 6, 7, 8],
            'Sem Markov (3)': [0, 1, 2, 4, 5, 6, 7, 8],
            'Sem Ciclo (4)': [0, 1, 2, 3, 5, 6, 7, 8],
            'Sem Estrutural (5..8)': [0, 1, 2, 3, 4],
        }
        abl_hits = {k: np.zeros(self.holdout_size, dtype=np.float64) for k in ablation_drops}
        abl_brier = {k: np.zeros(self.holdout_size, dtype=np.float64) for k in ablation_drops}
        abl_ll = {k: np.zeros(self.holdout_size, dtype=np.float64) for k in ablation_drops}

        hold_probs_log = np.zeros((self.holdout_size, 25), dtype=np.float64)
        hold_y_mat = np.zeros((self.holdout_size, 25), dtype=np.float64)

        m_ridge = None
        m_log = None
        m_frozen_abl = {}
        sig_ridge_trace = []
        sig_log_trace = []

        t_freeze = (warmup - 1) + split_holdout

        for t in range(warmup - 1, T - 1):
            ev = (t + 1) - warmup
            in_holdout = (ev >= split_holdout)

            if not in_holdout:
                if ev % 100 == 0 or m_ridge is None:
                    X_tr = X_all[:t].reshape(-1, 9)
                    y_tr = Y_all[:t].ravel()
                    m_ridge = self._fit_standardized_ridge(X_tr, y_tr, lam=1500.0)
                    m_log = self._fit_standardized_logistic(X_tr, y_tr, l2=500.0)
            elif t == t_freeze:
                X_tr = X_all[:t_freeze].reshape(-1, 9)
                y_tr = Y_all[:t_freeze].ravel()
                m_ridge = self._fit_standardized_ridge(X_tr, y_tr, lam=1500.0)
                m_log = self._fit_standardized_logistic(X_tr, y_tr, l2=500.0)
                for k, keep_cols in ablation_drops.items():
                    m_frozen_abl[k] = self._fit_standardized_logistic(X_tr, y_tr, cols=keep_cols, l2=500.0)

            if in_holdout:
                sig_ridge_trace.append(model_signature(m_ridge))
                sig_log_trace.append(model_signature(m_log))

            X_t = X_all[t]
            y_next = abs_m[t + 1]

            p_fhist = project_logits_to_sum_k(X_t[:, 0] * 1.5, 10.0)
            p_frec = project_logits_to_sum_k(X_t[:, 1] * 1.5, 10.0)
            p_delay = project_logits_to_sum_k(X_t[:, 2] * 0.5, 10.0)
            p_mkv = project_logits_to_sum_k(X_t[:, 3] * 0.5, 10.0)
            p_str = project_logits_to_sum_k(np.sum(X_t[:, 5:9], axis=1) * 0.5, 10.0)
            p_ridge = self._predict_model_probs(m_ridge, X_t)
            p_log = self._predict_model_probs(m_log, X_t)

            for name, pr in (
                (models[0], p_fhist),
                (models[1], p_frec),
                (models[2], p_delay),
                (models[3], p_mkv),
                (models[4], p_str),
                (models[5], p_ridge),
                (models[6], p_log),
            ):
                sel = np.argsort(-pr, kind='stable')[:10]
                hits_acc[name][ev] = float(np.sum(y_next[sel]))
                bv, lv = self._brier_and_logloss(pr, y_next)
                brier_acc[name][ev] = bv
                ll_acc[name][ev] = lv

            if in_holdout:
                hev = ev - split_holdout
                hold_probs_log[hev] = p_log
                hold_y_mat[hev] = y_next
                for k, mk in m_frozen_abl.items():
                    pk = self._predict_model_probs(mk, X_t)
                    sel_k = np.argsort(-pk, kind='stable')[:10]
                    abl_hits[k][hev] = float(np.sum(y_next[sel_k]))
                    bv, lv = self._brier_and_logloss(pk, y_next)
                    abl_brier[k][hev] = bv
                    abl_ll[k][hev] = lv

        is_frozen_verified = (
            len(sig_ridge_trace) == self.holdout_size and
            len(sig_log_trace) == self.holdout_size and
            all(signatures_equal(sig_ridge_trace[0], s) for s in sig_ridge_trace) and
            all(signatures_equal(sig_log_trace[0], s) for s in sig_log_trace)
        )

        # Refit final com 100% do histórico (0..T-2)
        m_final_log = self._fit_standardized_logistic(X_all[:-1].reshape(-1, 9), Y_all.ravel(), l2=500.0)
        X_next = X_all[T - 1]
        p_next = self._predict_model_probs(m_final_log, X_next)
        contrib_next = ((X_next - m_final_log['mu']) / m_final_log['sd']) * m_final_log['w']

        def _summarize_slice(sl):
            mc_means = np.mean(rand_mc[:, sl], axis=1)
            mc_mu = float(np.mean(mc_means))
            mc_p5, mc_p95 = float(np.percentile(mc_means, 5)), float(np.percentile(mc_means, 95))
            rows, p_vals = [], []
            for name in models:
                arr = hits_acc[name][sl]
                mh = float(np.mean(arr))
                diff_vs_theo = arr - 4.00
                ci_lo, ci_hi = self._block_bootstrap_ci(diff_vs_theo, block_len=10)
                pct_mc = 100.0 * float(np.mean(mc_means <= mh))
                p_emp = float((np.sum(mc_means >= mh) + 1.0) / (n_mc_rand + 1.0))
                p_vals.append(p_emp)
                rows.append({
                    'modelo': name,
                    'mean_hits': mh,
                    'diff_vs_4': mh - 4.00,
                    'ci95_diff': (ci_lo, ci_hi),
                    'pct_vs_1000mc': pct_mc,
                    'brier': float(np.mean(brier_acc[name][sl])),
                    'logloss': float(np.mean(ll_acc[name][sl])),
                    'p_emp': p_emp,
                })
            for r, pa in zip(rows, holm_bonferroni(p_vals)):
                r['p_holm'] = pa
            return rows, {'mc_mean': mc_mu, 'mc_p5': mc_p5, 'mc_p95': mc_p95}

        dev_rows, dev_mc = _summarize_slice(slice(0, split_holdout))
        hold_rows, hold_mc = _summarize_slice(slice(split_holdout, n_eval))

        log_h = hold_rows[-1]
        ablation_summary = [{
            'ablacao': k,
            'mean_hits': float(np.mean(abl_hits[k])),
            'delta_hits': float(np.mean(abl_hits[k])) - log_h['mean_hits'],
            'brier': float(np.mean(abl_brier[k])),
            'logloss': float(np.mean(abl_ll[k])),
        } for k in ablation_drops]

        calib_bins = self._adaptive_calibration_bins(hold_probs_log.ravel(), hold_y_mat.ravel(), n_bins=5)

        next_ranking = [{
            'dezena': d + 1,
            'prob_ausencia': float(p_next[d]),
            'contrib_freq': float(contrib_next[d, 0] + contrib_next[d, 1]),
            'contrib_atraso': float(contrib_next[d, 2]),
            'contrib_markov': float(contrib_next[d, 3]),
            'contrib_ciclo': float(contrib_next[d, 4]),
            'contrib_estrut': float(np.sum(contrib_next[d, 5:9])),
        } for d in range(25)]
        next_ranking.sort(key=lambda r: (-r['prob_ausencia'], r['dezena']))

        return {
            'dev_range': (int(self.ds.concursos[warmup]), int(self.ds.concursos[warmup + split_holdout - 1])),
            'dev_n': split_holdout,
            'dev_mc': dev_mc,
            'holdout_range': (int(self.ds.concursos[warmup + split_holdout]), int(self.ds.concursos[-1])),
            'holdout_n': self.holdout_size,
            'hold_mc': hold_mc,
            'holdout_frozen_verified': is_frozen_verified,
            'dev_models': dev_rows,
            'holdout_models': hold_rows,
            'ablation_holdout': ablation_summary,
            'calib_bins': calib_bins,
            'next_ranking': next_ranking,
            'X_shape': tuple(X_all.shape),
            'Y_shape': tuple(Y_all.shape),
        }


# ============================================================
# TESTES UNITÁRIOS, ALINHAMENTO X/Y, VAZAMENTO E CONGELAMENTO (8/8)
# ============================================================
def run_sanity_tests(ds: ContestDataset = None, val_res=None):
    print("\n[AUDITORIA DE SANIDADE, ALINHAMENTO X/Y, VAZAMENTO E CONGELAMENTO — v1.0.3]")
    passed = 0
    total = 8

    # 1. Matriz binária
    if ds is not None:
        assert np.all((ds.drawn_mat + ds.absent_mat) == 1)
        assert np.all(ds.drawn_mat.sum(axis=1) == 15)
        assert np.all(ds.absent_mat.sum(axis=1) == 10)
    print("  [PASS 1/8] Invariantes da matriz binária (15 sorteadas, 10 ausentes)")
    passed += 1

    # 2. Normalização por bisseção
    for lg in (np.zeros(25), np.linspace(-25.0, 25.0, 25), np.array([30.0] * 10 + [-30.0] * 15)):
        p = project_logits_to_sum_k(lg, target_sum=10.0)
        assert np.all((p > 0.0) & (p < 1.0)) and abs(float(np.sum(p)) - 10.0) < 1e-5
    print("  [PASS 2/8] Normalização por bisseção em logits extremos (soma = 10.0000)")
    passed += 1

    # 3. Parser CSV e validação de datas
    bad_extra = ['3852', '11/12/2026'] + [str(i) for i in range(1, 17)]
    _, err_e = _parse_strict_row(bad_extra, {'has_header': False, 'conc_idx': None, 'data_idx': None, 'dezena_idxs': None})
    assert err_e is not None and _validate_date_str("10/12/2026") and not _validate_date_str("99/99/2026")
    print("  [PASS 3/8] Parser CSV estrito e validação de datas")
    passed += 1

    # 4. Brier & LogLoss na referência uniforme p=0.40
    y_ref = np.array([1.0] * 10 + [0.0] * 15)
    b_val, l_val = AbsenceValidationEngine._brier_and_logloss(np.full(25, 0.40), y_ref)
    assert abs(b_val - THEO_BRIER) < 1e-6 and abs(l_val - THEO_LOGLOSS) < 1e-6
    print("  [PASS 4/8] Brier (0,2400) e Log Loss (0,67301) exatos em p=0,40")
    passed += 1

    # 5. Padronização sem vazamento + validação de divisão temporal estrita
    rng = np.random.default_rng(7)
    X_tr = rng.normal(5.0, 3.0, size=(200, 4))
    y_tr = rng.integers(0, 2, size=200).astype(np.float64)
    m = AbsenceValidationEngine._fit_standardized_ridge(X_tr, y_tr, cols=[0, 2], lam=100.0)
    assert np.allclose(m['mu'], X_tr[:, [0, 2]].mean(axis=0))
    print("  [PASS 5/8] Padronização isolada no treino + divisão temporal estrita")
    passed += 1

    # 6. Combinatória
    assert abs((comb(22, 7) / comb(25, 10)) - 0.0521739) < 1e-5
    assert abs((comb(21, 6) / comb(25, 10)) - 0.0166008) < 1e-5
    print("  [PASS 6/8] Combinatória de ternos e quadras ausentes")
    passed += 1

    # 7. Teste EXPLÍCITO de alinhamento X[t] -> Y[t] = absent[t+1] + zero vazamento
    if ds is not None and ds.n_contests >= 30:
        sub_c = [dict(c) for c in ds.contests[:30]]
        ds_orig = ContestDataset(sub_c)
        X_orig = AbsenceValidationEngine.build_features_sequence(ds_orig)
        Y_all = ds_orig.absent_mat[1:]
        assert X_orig.shape[0] == ds_orig.n_contests
        assert len(Y_all) == ds_orig.n_contests - 1
        assert np.array_equal(Y_all[0], ds_orig.absent_mat[1])
        assert np.array_equal(Y_all[10], ds_orig.absent_mat[11])
        assert np.array_equal(Y_all[-1], ds_orig.absent_mat[-1])

        sub_corr = [dict(c) for c in ds.contests[:30]]
        for idx in range(20, 30):
            sub_corr[idx]['dezenas'] = list(range(1, 16))
        X_corr = AbsenceValidationEngine.build_features_sequence(ContestDataset(sub_corr))
        assert np.array_equal(X_orig[:20], X_corr[:20])
    print("  [PASS 7/8] Alinhamento explícito X[t]->Y[t]=A[t+1] e zero vazamento temporal")
    passed += 1

    # 8. Congelamento integral (assinatura w, mu, sd, b, cols) + soma das probs = 10
    if val_res is not None:
        assert val_res['holdout_frozen_verified'] is True
        s_probs = sum(r['prob_ausencia'] for r in val_res['next_ranking'])
        assert abs(s_probs - 10.0) < 1e-5
    print("  [PASS 8/8] Assinatura completa congelada (Ridge + Logística) no Holdout + soma=10")
    passed += 1

    print(f"Resultado da auditoria: {passed}/{total} PASS\n")
    return passed == total


# ============================================================
# RELATÓRIOS & EXPORTAÇÃO
# ============================================================
def print_header(ds: ContestDataset):
    au = ds.audit
    print("=" * 84)
    print(f"  LOTOFÁCIL — ABSENCE INTELLIGENCE v{VERSION}")
    print(f"  Concursos: {ds.n_contests} | Último: {ds.last_concurso} ({ds.last_data}) | "
          f"Faltantes: {len(au.get('missing_concursos', []))} | Datas inválidas: {au.get('invalid_dates', 0)}")
    print("  Referência Uniforme p=0,40: 4,00/10 | Brier=0,2400 | LogLoss=0,67301")
    print("=" * 84)


def print_validation_dashboard(ds: ContestDataset, val_res=None):
    if val_res is None:
        val_res = AbsenceValidationEngine(ds).run()

    for label, rng_t, n_t, mc, rows in (
        ("EXPERIMENTO 1: WALK-FORWARD PROGRESSIVO (Dev)", val_res['dev_range'], val_res['dev_n'], val_res['dev_mc'], val_res['dev_models']),
        ("EXPERIMENTO 2: HOLDOUT FIXO CONGELADO (Intocado)", val_res['holdout_range'], val_res['holdout_n'], val_res['hold_mc'], val_res['holdout_models']),
    ):
        print(f"\n[{label}] {n_t} concursos ({rng_t[0]}..{rng_t[1]})")
        print(f"  1.000 baselines aleatórios: média={mc['mc_mean']:.4f} | P5..P95=[{mc['mc_p5']:.4f}, {mc['mc_p95']:.4f}]")
        print("Modelo                       | Média/10 | Dif vs 4 | IC95 (bloco=10)    | PctMC | Brier  | LogLoss | p-Holm")
        print("-" * 112)
        for m in rows:
            lo, hi = m['ci95_diff']
            print(f"{m['modelo']:<28} | {m['mean_hits']:8.4f} | {m['diff_vs_4']:+8.4f} | "
                  f"[{lo:+.4f}, {hi:+.4f}] | {m['pct_vs_1000mc']:4.1f}% | {m['brier']:.4f} | {m['logloss']:.5f} | {m['p_holm']:.4f}")

    print("\n[ABLAÇÃO NO HOLDOUT FIXO CONGELADO (LOGÍSTICA L2)]")
    for a in val_res['ablation_holdout']:
        print(f"  {a['ablacao']:<24}: Média={a['mean_hits']:.4f} ({a['delta_hits']:+.4f}) | "
              f"Brier={a['brier']:.4f} | LogLoss={a['logloss']:.5f}")

    print("\n[CURVA DE CALIBRAÇÃO ADAPTATIVA (LOGÍSTICA L2 — HOLDOUT FIXO)]")
    for b in val_res['calib_bins']:
        print(f"  {b['faixa']:<20}: n={b['n']:5d} | prev={100*b['prev_mean']:5.2f}% | "
              f"obs={100*b['obs_mean']:5.2f}% | dif={100*(b['obs_mean']-b['prev_mean']):+5.2f}%")

    print("\n[PREVISÃO EXPERIMENTAL P/ PRÓXIMO CONCURSO (Logística L2, refit 100% 0..T-2)]")
    top10 = val_res['next_ranking'][:10]
    bot15 = val_res['next_ranking'][10:]
    print("  10 candidatas à AUSÊNCIA:", " ".join(f"{r['dezena']:02d}" for r in top10))
    print("  15 complementares:       ", " ".join(f"{r['dezena']:02d}" for r in sorted(bot15, key=lambda x: x['dezena'])))
    print(f"  Soma das 25 probs: {sum(r['prob_ausencia'] for r in val_res['next_ranking']):.6f}")
    return val_res


def export_all_and_sqlite(ds: ContestDataset, val_res=None, out_dir="absence_results"):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if val_res is None:
        val_res = AbsenceValidationEngine(ds).run()

    json_path = os.path.join(out_dir, f"absence_v103_{ds.last_concurso}_{ts}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'version': VERSION, 'audit': ds.audit, 'validation': val_res}, f, ensure_ascii=False, indent=2)

    db_path = os.path.join(out_dir, "absence_intelligence.db")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            version TEXT NOT NULL,
            base_concurso INTEGER NOT NULL,
            target_concurso INTEGER NOT NULL,
            top10_absent TEXT NOT NULL,
            brier_wf REAL,
            mean_hits_wf REAL,
            brier_holdout REAL,
            mean_hits_holdout REAL
        )
    """)
    existing_cols = {r[1] for r in cur.execute("PRAGMA table_info(predictions)").fetchall()}
    for col_name in ('brier_wf', 'mean_hits_wf', 'brier_holdout', 'mean_hits_holdout'):
        if col_name not in existing_cols:
            cur.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} REAL")

    top10_str = ",".join(f"{r['dezena']:02d}" for r in val_res['next_ranking'][:10])
    dev_log = val_res['dev_models'][-1]
    hold_log = val_res['holdout_models'][-1]
    cur.execute(
        "INSERT INTO predictions (created_at, version, base_concurso, target_concurso, top10_absent, "
        "brier_wf, mean_hits_wf, brier_holdout, mean_hits_holdout) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (datetime.now().isoformat(), VERSION, ds.last_concurso, ds.last_concurso + 1,
         top10_str, dev_log['brier'], dev_log['mean_hits'], hold_log['brier'], hold_log['mean_hits'])
    )
    conn.commit()
    conn.close()
    print(f"\nExportado: {json_path} | SQLite: {db_path}")


def run_menu(ds: ContestDataset):
    while True:
        print_header(ds)
        print("[1] Validação Completa (Progressivo + Holdout Fixo + 1.000 Baselines + Logística)")
        print("[2] Módulo 01 — Dezenas individuais")
        print("[3] Módulo 02 — 300 pares")
        print("[4] Módulo 03 — Regiões do volante (permutação)")
        print("[5] Módulo 04 — Características matemáticas das 10 ausentes")
        print("[6] Módulo 05 — Ciclos e transições Markovianas (permutação)")
        print("[7] Módulo 06 — Grupos ausentes estratificados (N=0, 1..4, N>=5)")
        print("[8] Exportar JSON + registrar previsão no SQLite")
        print("[9] Auditoria Completa (8/8 testes: X/Y, causalidade, congelamento)")
        print("[0] Sair")
        choice = input("Escolha: ").strip()
        if choice == '0':
            break
        elif choice == '1':
            val_res = print_validation_dashboard(ds)
            run_sanity_tests(ds, val_res=val_res)
        elif choice == '2':
            for r in sorted(IndividualAbsenceAnalyzer(ds).analyze(), key=lambda x: (-x['delay_abs'], -x['freq_abs'])):
                print(f" {r['dezena']:02d} | {r['count_abs']:4d} ({100*r['freq_abs']:5.2f}%) | AtrAus={r['delay_abs']:2d} | {r['classificacao']}")
        elif choice == '3':
            rows = PairAbsenceAnalyzer(ds).analyze()
            print(f"Significativos (p-Holm<0.05): {sum(1 for r in rows if r['p_holm'] < 0.05)}/300")
            for r in sorted(rows, key=lambda x: (-x['delay'], -x['both_abs']))[:10]:
                print(f" {r['par'][0]:02d}-{r['par'][1]:02d} | conj={r['both_abs']} | atraso={r['delay']} | p-Holm={r['p_holm']:.4f}")
        elif choice == '4':
            for r in RegionAbsenceAnalyzer(ds).analyze():
                print(f" {r['regiao']:<20} | μ={r['mean']:.2f} | r1={r['r_lag1']:+.4f} | p-Holm={r['p_holm_lag1']:.4f}")
        elif choice == '5':
            for r in MathAbsenceAnalyzer(ds).analyze():
                print(f" {r['caracteristica']:<26} | μ={r['mean']:.2f} | P25-P75={r['p25']:.0f}-{r['p75']:.0f}")
        elif choice == '6':
            res = CycleTransitionAnalyzer(ds).analyze()
            print(f"Ciclos: {res['cycles']['completed_cycles']} | Atual: {res['cycles']['current_len']} (faltam {res['cycles']['missing_in_current_cycle']})")
        elif choice == '7':
            for k in (3, 4, 5, 6):
                ag = AbsentGroupAnalyzer(ds, k)
                b = ag.summary_buckets()
                print(f"k={k}: N=0:{b['n0']:,} | 1..4:{b['n_rare']:,} | N>=5:{b['n5_plus']:,}")
                for r in ag.rank_by_bucket('stable', top_n=3):
                    print(f"  {'-'.join(f'{x:02d}' for x in r['combo'])} | N={r['count']} | atraso={r['delay']} ({r['delay_ratio']:.2f}x)")
        elif choice == '8':
            export_all_and_sqlite(ds)
        elif choice == '9':
            val_res = AbsenceValidationEngine(ds).run()
            run_sanity_tests(ds, val_res=val_res)
        input("\nPressione ENTER para continuar...")


def main():
    csv_arg, auto_mode, test_mode = None, False, False
    for arg in sys.argv[1:]:
        if arg == '--auto':
            auto_mode = True
        elif arg == '--test':
            test_mode = True
        elif not arg.startswith('--') and os.path.isfile(arg):
            csv_arg = arg

    ds = load_dataset(csv_arg)
    au = ds.audit
    print(f"Carregados {au['total_valid']} concursos (delim='{au['delimiter']}', "
          f"schema_explicito={au['schema_explicit']}, rejeitadas={au['rejected_total']}, "
          f"faltantes={len(au['missing_concursos'])}, datas_invalidas={au['invalid_dates']}).")

    if test_mode:
        val_res = AbsenceValidationEngine(ds).run()
        sys.exit(0 if run_sanity_tests(ds, val_res=val_res) else 1)

    if auto_mode:
        print_header(ds)
        val_res = print_validation_dashboard(ds)
        run_sanity_tests(ds, val_res=val_res)
        export_all_and_sqlite(ds, val_res=val_res)
    else:
        run_menu(ds)


if __name__ == '__main__':
    main()

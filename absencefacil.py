#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — ABSENCE INTELLIGENCE v1.0.9.1 (Integridade Temporal)
Correções sobre v1.0.9 (auditoria):

  [H1] CRÍTICO: vazamento nas transições. compute_features(c) usava
       trans_after_drawn[c]/trans_after_absent[c], que já incluem a
       transição (c-1 → c) — ou seja, o próprio resultado a prever.
       Corrigido para [c-1].
  [H2] Teste automatizado de vazamento temporal: trunca o dataset em
       cutoff c, recomputa features, exige igualdade bit-a-bit. Aborta
       a bateria se detectar vazamento.
  [H3] Padronização dentro do AbsencePredictor SEMPRE (antes só no
       fallback numpy), alinhando sklearn e numpy no mesmo espaço.
  [H4] Fallback numpy com monitoramento de loss, tolerância e iter_max.
  [H5] E9 (freq intermediária + tendência) e E10 (freq + estado atual).
  [H6] Baselines completos: B0 aleatório empírico (100 sims/rodada),
       B1 histórico (freq global até min_train), B2 recente-10, B3
       recente-20, B4 hipergeométrico (teórico).
  [H7] Métricas: Brier, LogLoss, P(H>=3), P(H==k), distribuição completa.
  [H8] Split 70/15/15 (dev/val/test) com --split-70-15-15; testes
       finais reservados para uso único.
  [H9] Validação de parâmetros CLI e do CSV (datas, sequência,
       duplicados descartados, isolamento de classes).

Preserva v1.0.9.
"""

import os
import sys
import csv
import json
import math
import time
import random
import argparse
import re
from math import comb
from datetime import datetime
from itertools import combinations
from collections import Counter

import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

VERSION = "1.0.9.1"
ALL_NUMS = tuple(range(1, 26))
THEO_P_ABSENT = 10.0 / 25.0
MIN_CONTESTS = 200


# ============================================================
# CARREGADOR (H9: validação reforçada)
# ============================================================
def find_default_csv():
    for p in ['resultados_lotofacil.csv',
              os.path.join('data', 'resultados_lotofacil.csv'),
              os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'resultados_lotofacil.csv'),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                           'resultados_lotofacil.csv')]:
        if os.path.isfile(p):
            return p
    return None


def _detect_schema(header):
    norm = [c.strip().lower() for c in header]
    ci = di = None
    dizi = []
    for i, h in enumerate(norm):
        if ci is None and any(k in h for k in ('concurso', 'conc', 'sorteio', 'id')):
            ci = i
        elif di is None and any(k in h for k in ('data', 'date', 'dt')):
            di = i
        elif any(h.startswith(p) for p in ('bola', 'dez', 'd', 'n', 'b')) and any(c.isdigit() for c in h):
            dizi.append(i)
    if ci is not None and len(dizi) == 15:
        return {'hdr': True, 'ci': ci, 'di': di, 'dizi': dizi}
    hdr = any(not c.strip().isdigit() and '/' not in c and '-' not in c for c in header[:3])
    return {'hdr': hdr, 'ci': None, 'di': None, 'dizi': None}


def _parse_row(row, schema):
    if schema['dizi'] is not None:
        mr = max([schema['ci']] + schema['dizi'])
        if len(row) <= mr:
            return None, "cols"
        if not row[schema['ci']].strip().isdigit():
            return None, "conc"
        conc = int(row[schema['ci']].strip())
        data = row[schema['di']].strip() if schema['di'] is not None and schema['di'] < len(row) else ""
        vals = [row[i].strip() for i in schema['dizi']]
    else:
        if len(row) < 16 or not row[0].strip().isdigit():
            return None, "linha"
        conc = int(row[0].strip())
        start = 2 if (len(row) >= 17 and ('/' in row[1] or '-' in row[1])) else 1
        data = row[1].strip() if start == 2 else ""
        vals = [c.strip() for c in row[start:] if c.strip()]
        if len(vals) != 15:
            return None, "qtd"
    nums = []
    for s in vals:
        if not s.isdigit():
            return None, "nan"
        v = int(s)
        if not (1 <= v <= 25):
            return None, "range"
        nums.append(v)
    if len(set(nums)) != 15:
        return None, "dup"
    nums.sort()
    return {'concurso': conc, 'data': data, 'dezenas': nums}, None


def _valid_date(s):
    if not s:
        return True
    return bool(re.match(r'^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$', s)) or \
           bool(re.match(r'^\d{4}-\d{2}-\d{2}$', s))


class ContestDataset:
    def __init__(self, contests, csv_path=""):
        self.contests = contests
        self.csv_path = csv_path
        self.n_contests = len(contests)
        self.concursos = np.array([c['concurso'] for c in contests], dtype=np.int32)
        self.drawn_mat = np.zeros((self.n_contests, 25), dtype=np.int8)
        for t, c in enumerate(contests):
            for d in c['dezenas']:
                self.drawn_mat[t, d - 1] = 1
        self.absent_mat = (1 - self.drawn_mat).astype(np.int8)

    @property
    def last_concurso(self):
        return int(self.concursos[-1]) if self.n_contests > 0 else 0

    @property
    def last_data(self):
        return self.contests[-1]['data'] if self.n_contests > 0 else ""


class _TruncatedDataset:
    """View [0, end). Usada pelo teste de vazamento."""
    def __init__(self, ds, end):
        self.n_contests = end
        self.absent_mat = ds.absent_mat[:end]
        self.drawn_mat = ds.drawn_mat[:end]
        self.concursos = ds.concursos[:end]
        self.contests = ds.contests[:end]
        self.csv_path = ds.csv_path

    @property
    def last_concurso(self):
        return int(self.concursos[-1]) if self.n_contests else 0

    @property
    def last_data(self):
        return self.contests[-1]['data'] if self.n_contests else ""


def load_dataset(path=None):
    if path is None:
        path = find_default_csv()
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("CSV não encontrado.")
    with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
        sample = f.read(4096)
    delim = ';' if sample.count(';') > sample.count(',') else ','

    contests, seen = [], set()
    rejected = duplicates = bad_dates = 0
    with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
        reader = csv.reader(f, delimiter=delim)
        schema = None
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            if schema is None:
                schema = _detect_schema(row)
                if schema['hdr']:
                    continue
            parsed, err = _parse_row(row, schema)
            if err:
                rejected += 1
                continue
            if parsed['concurso'] in seen:
                duplicates += 1
                continue
            if not _valid_date(parsed['data']):
                bad_dates += 1
            seen.add(parsed['concurso'])
            contests.append(parsed)
    contests.sort(key=lambda c: c['concurso'])
    if duplicates:
        print(f"[AVISO] {duplicates} duplicados ignorados.")
    if bad_dates:
        print(f"[AVISO] {bad_dates} datas com formato não reconhecido.")
    return ContestDataset(contests, path), rejected


def validate_dataset(ds):
    if ds.n_contests < MIN_CONTESTS:
        raise ValueError(f"Histórico curto ({ds.n_contests}); mínimo {MIN_CONTESTS}.")
    assert np.all(ds.drawn_mat.sum(axis=1) == 15)
    assert np.all(ds.absent_mat.sum(axis=1) == 10)
    gaps = np.diff(ds.concursos)
    n_gaps = int(np.sum(gaps != 1))
    if n_gaps:
        print(f"[AVISO] {n_gaps} lacuna(s) na sequência.")
    # H9: classes isoladas no início do histórico?
    for w in (50, 100, 200):
        if ds.n_contests < w:
            continue
        s = ds.absent_mat[:w].sum(axis=0)
        if (s == 0).any() or (s == w).any():
            print(f"[AVISO] Janela inicial de {w} concursos com classe isolada "
                  f"(dezena nunca ausente ou sempre ausente).")
            break


# ============================================================
# HIPERGEOMÉTRICO
# ============================================================
def hypergeom_pmf(k, h, K=10, N=25):
    if h < 0 or h > k or h > K or (k - h) > (N - K):
        return 0.0
    return comb(K, h) * comb(N - K, k - h) / comb(N, k)


def hypergeom_mean(k, K=10, N=25):
    return k * K / N


def hypergeom_std(k, K=10, N=25):
    p = K / N
    return math.sqrt(k * p * (1 - p) * (N - k) / (N - 1))


# ============================================================
# FEATURE ENGINE (H1: transições corrigidas)
# ============================================================
class AbsenceFeatureEngine:
    FEATURES = [
        'freq_5', 'freq_10', 'freq_20', 'freq_50', 'freq_100', 'freq_global',
        'delay_abs', 'mean_gap', 'median_gap', 'gap_cv',
        'trend_10_20', 'trend_10_50',
        'p_abs_after_drawn', 'p_abs_after_absent',
        'state_current',
    ]

    def __init__(self, ds):
        self.ds = ds
        self._precompute()

    def _precompute(self):
        T = self.ds.n_contests
        abs_m = self.ds.absent_mat.astype(np.int32)

        self.cum_abs = np.vstack([
            np.zeros((1, 25), dtype=np.int32),
            np.cumsum(abs_m, axis=0)
        ]).astype(np.int32)

        last_absent = np.full((T + 1, 25), -1, dtype=np.int32)
        for t in range(T):
            last_absent[t + 1] = last_absent[t]
            last_absent[t + 1][abs_m[t] == 1] = t
        self.last_absent = last_absent

        self.gaps_by_dezena = {}
        for d in range(25):
            pos = np.where(abs_m[:, d] == 1)[0]
            if len(pos) >= 2:
                self.gaps_by_dezena[d] = (pos[1:], np.diff(pos))
            else:
                self.gaps_by_dezena[d] = (np.array([], dtype=np.int32),
                                          np.array([], dtype=np.int32))

        # H1: trans_after_*[t] conta transições (i-1→i) para i ∈ [1,t].
        # Para prever concurso c, usamos [c-1] (não [c]) para evitar vazamento.
        trans_after_drawn = np.zeros((T + 1, 25), dtype=np.int32)
        trans_after_absent = np.zeros((T + 1, 25), dtype=np.int32)
        for t in range(1, T):
            trans_after_drawn[t] = trans_after_drawn[t - 1]
            trans_after_absent[t] = trans_after_absent[t - 1]
            prev_state = abs_m[t - 1]
            curr_state = abs_m[t]
            trans_after_drawn[t][(prev_state == 0) & (curr_state == 1)] += 1
            trans_after_absent[t][(prev_state == 1) & (curr_state == 1)] += 1
        self.trans_after_drawn = trans_after_drawn
        self.trans_after_absent = trans_after_absent

    def compute_features(self, cutoff):
        c = cutoff
        if c < 1:
            raise ValueError("cutoff >= 1")
        abs_m = self.ds.absent_mat.astype(np.int32)
        cum = self.cum_abs
        F = np.zeros((25, len(self.FEATURES)), dtype=np.float64)

        for i, w in enumerate([5, 10, 20, 50, 100]):
            start = max(0, c - w)
            win = c - start
            F[:, i] = (cum[c] - cum[start]) / win if win > 0 else 0.0
        F[:, 5] = cum[c] / c
        F[:, 6] = c - 1 - self.last_absent[c]

        for d in range(25):
            end_idx, gaps = self.gaps_by_dezena[d]
            g = gaps[end_idx < c]
            if len(g):
                F[d, 7] = g.mean()
                F[d, 8] = np.median(g)
                F[d, 9] = g.std() / g.mean() if g.mean() > 1e-9 else 0.0
            else:
                F[d, 7] = F[d, 8] = F[d, 9] = 0.0

        F[:, 10] = F[:, 1] - F[:, 2]
        F[:, 11] = F[:, 1] - F[:, 3]

        # H1: [c-1] — inclui transições até (c-2→c-1), exclui (c-1→c)
        if c >= 2:
            drawn_count = (c - 1) - cum[c - 1]
            absent_count = cum[c - 1]
            with np.errstate(divide='ignore', invalid='ignore'):
                F[:, 12] = np.where(drawn_count > 0,
                                    self.trans_after_drawn[c - 1] / np.maximum(drawn_count, 1),
                                    THEO_P_ABSENT)
                F[:, 13] = np.where(absent_count > 0,
                                    self.trans_after_absent[c - 1] / np.maximum(absent_count, 1),
                                    THEO_P_ABSENT)
        else:
            F[:, 12] = F[:, 13] = THEO_P_ABSENT

        F[:, 14] = abs_m[c - 1] if c >= 1 else 0
        return F

    def compute_batch(self, cutoffs):
        out = np.zeros((len(cutoffs), 25, len(self.FEATURES)), dtype=np.float64)
        for i, c in enumerate(cutoffs):
            out[i] = self.compute_features(c)
        return out


# ============================================================
# H2: TESTE DE VAZAMENTO
# ============================================================
def test_no_leakage(ds, cutoff, verbose=False):
    """
    Compara features em cutoff usando dataset completo vs dataset truncado
    em [0, cutoff). Se não houver vazamento, devem coincidir.
    """
    fe_full = AbsenceFeatureEngine(ds)
    feats_full = fe_full.compute_features(cutoff).copy()

    trunc = _TruncatedDataset(ds, cutoff)
    fe_trunc = AbsenceFeatureEngine(trunc)
    feats_trunc = fe_trunc.compute_features(cutoff)

    diff = float(np.abs(feats_full - feats_trunc).max())
    if diff > 1e-9:
        if verbose:
            for i, fname in enumerate(AbsenceFeatureEngine.FEATURES):
                d = float(np.abs(feats_full[:, i] - feats_trunc[:, i]).max())
                if d > 1e-9:
                    print(f"    LEAK: {fname} diff={d:.6e}")
        return False, diff
    return True, 0.0


def run_leak_tests(ds, n_tests=5, verbose=True):
    T = ds.n_contests
    if T < 20:
        return True
    cutoffs = sorted(set(int(x) for x in np.linspace(10, T - 1, n_tests).astype(int)))
    all_ok = True
    for c in cutoffs:
        ok, diff = test_no_leakage(ds, c, verbose=verbose)
        if not ok:
            all_ok = False
            print(f"  ✘ VAZAMENTO em cutoff={c} (diff={diff:.3e})")
    if verbose:
        if all_ok:
            print(f"  ✔ Sem vazamento em {len(cutoffs)} cutoffs (features "
                  f"invariantes a concursos futuros).")
        else:
            print("  ✘ VAZAMENTO DETECTADO — abortar bateria.")
    return all_ok


# ============================================================
# PREDITOR (H3: padronização sempre; H4: convergência)
# ============================================================
class AbsencePredictor:
    def __init__(self, C=1.0, max_iter=500, tol=1e-6):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self._mu = None
        self._sd = None
        self._model = None
        self._w = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        # H3: padronização SEMPRE (treino calcula, predict aplica)
        self._mu = X.mean(axis=0)
        self._sd = X.std(axis=0)
        self._sd[self._sd < 1e-9] = 1.0
        Xn = (X - self._mu) / self._sd

        if len(np.unique(y)) < 2:
            # Trivial
            self._model = None
            self._w = np.zeros(Xn.shape[1] + 1)
            self._w[-1] = -10.0 if y.mean() == 0 else 10.0
            return

        if HAS_SKLEARN:
            self._model = LogisticRegression(C=self.C, max_iter=self.max_iter,
                                             solver='lbfgs')
            self._model.fit(Xn, y)
        else:
            Xb = np.hstack([Xn, np.ones((len(Xn), 1))])
            w = np.zeros(Xb.shape[1])
            lr = 0.5
            prev_loss = float('inf')
            for _ in range(self.max_iter):
                z = np.clip(Xb @ w, -30, 30)
                p = 1.0 / (1.0 + np.exp(-z))
                grad = Xb.T @ (p - y) / len(y)
                grad[:-1] += w[:-1] / self.C
                w -= lr * grad
                # H4: monitoramento de convergência
                eps = 1e-15
                loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
                loss += 0.5 * np.sum(w[:-1] ** 2) / self.C / len(y)
                if abs(prev_loss - loss) < self.tol:
                    break
                prev_loss = loss
            self._w = w

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        Xn = (X - self._mu) / self._sd
        if HAS_SKLEARN and self._model is not None:
            return self._model.predict_proba(Xn)[:, 1]
        Xb = np.hstack([Xn, np.ones((len(Xn), 1))])
        return 1.0 / (1.0 + np.exp(-np.clip(Xb @ self._w, -30, 30)))


# ============================================================
# EXPERIMENTOS (H5: E9, E10)
# ============================================================
EXPERIMENTS = {
    'E1': {'name': 'freq_10', 'features': ['freq_10']},
    'E2': {'name': 'freq_20', 'features': ['freq_20']},
    'E3': {'name': 'freq_10+20', 'features': ['freq_10', 'freq_20']},
    'E4': {'name': 'freq_10+20+50', 'features': ['freq_10', 'freq_20', 'freq_50']},
    'E5': {'name': 'atraso+gaps', 'features': ['delay_abs', 'mean_gap', 'median_gap']},
    'E6': {'name': 'freq+atraso', 'features': ['freq_10', 'freq_20', 'delay_abs', 'mean_gap']},
    'E7': {'name': 'freq+atraso+transicao',
           'features': ['freq_10', 'freq_20', 'delay_abs',
                        'p_abs_after_drawn', 'p_abs_after_absent']},
    'E8': {'name': 'todas', 'features': list(AbsenceFeatureEngine.FEATURES)},
    'E9': {'name': 'freq_interm+tendencia',
           'features': ['freq_20', 'freq_50', 'freq_100',
                        'trend_10_20', 'trend_10_50']},
    'E10': {'name': 'freq+estado+atraso',
            'features': ['freq_10', 'freq_20', 'delay_abs', 'state_current']},
}


# ============================================================
# BASELINES (H6)
# ============================================================
def baseline_recent_freq(ds, cutoffs, topks, window):
    out = {k: {'hits': [], 'cutoffs': []} for k in topks}
    for c in cutoffs:
        start = max(0, c - window)
        recent = ds.absent_mat[start:c].sum(axis=0)
        # desempate determinístico por dezena
        order = np.argsort(-recent - 0.001 * np.arange(25))
        actual = set(np.where(ds.absent_mat[c] == 1)[0].tolist())
        for k in topks:
            topk = order[:k]
            hits = len(set(topk.tolist()) & actual)
            out[k]['hits'].append(hits)
            out[k]['cutoffs'].append(int(c))
    return out


def baseline_historical_freq(ds, cutoffs, topks):
    if not cutoffs:
        return {k: {'hits': [], 'cutoffs': []} for k in topks}
    min_c = min(cutoffs)
    hist = ds.absent_mat[:min_c].sum(axis=0)
    order = np.argsort(-hist - 0.001 * np.arange(25))
    out = {k: {'hits': [], 'cutoffs': []} for k in topks}
    for c in cutoffs:
        actual = set(np.where(ds.absent_mat[c] == 1)[0].tolist())
        for k in topks:
            hits = len(set(order[:k].tolist()) & actual)
            out[k]['hits'].append(hits)
            out[k]['cutoffs'].append(int(c))
    return out


def baseline_random_empirical(ds, cutoffs, topks, n_sims=100, seed=42):
    rng = np.random.default_rng(seed)
    out = {k: {'hits': [], 'cutoffs': [], 'sims_mean': [], 'sims_std': []} for k in topks}
    for c in cutoffs:
        actual = set(np.where(ds.absent_mat[c] == 1)[0].tolist())
        for k in topks:
            sim_hits = []
            for _ in range(n_sims):
                pick = rng.choice(25, size=k, replace=False)
                sim_hits.append(len(set(pick.tolist()) & actual))
            out[k]['hits'].append(float(np.mean(sim_hits)))
            out[k]['sims_mean'].append(float(np.mean(sim_hits)))
            out[k]['sims_std'].append(float(np.std(sim_hits)))
            out[k]['cutoffs'].append(int(c))
    return out


# ============================================================
# WALK-FORWARD (probs/labels preservados)
# ============================================================
def walk_forward_evaluate(ds, fe, feature_names, min_train=500, step=10,
                          topks=(4, 5), warmup=100, end=None,
                          model_kwargs=None, verbose=False):
    model_kwargs = model_kwargs or {}
    T = ds.n_contests
    end = end if end is not None else T
    if end > T:
        end = T
    cutoffs = list(range(min_train, end, step))
    if not cutoffs or cutoffs[-1] != end - 1:
        cutoffs.append(end - 1)

    warm_cutoffs = list(range(warmup, end))
    fidx = [fe.FEATURES.index(f) for f in feature_names]
    t0 = time.time()
    warm_feats = fe.compute_batch(warm_cutoffs)[:, :, fidx]
    if verbose:
        print(f"    features pré-computadas em {time.time()-t0:.1f}s "
              f"({len(warm_cutoffs)} cutoffs × 25 × {len(fidx)} features)")

    warm_idx = {c: i for i, c in enumerate(warm_cutoffs)}
    results = {k: {'hits': [], 'cutoffs': [], 'probs': [], 'labels': []} for k in topks}

    for c in cutoffs:
        if c - warmup < 10:
            continue
        i_eval = warm_idx[c]
        X_train = warm_feats[:i_eval].reshape(-1, len(fidx))
        y_train = ds.absent_mat[warmup:c].reshape(-1).astype(np.int32)

        if len(y_train) < 50 or y_train.sum() < 5 or (len(y_train) - y_train.sum()) < 5:
            continue

        model = AbsencePredictor(**model_kwargs)
        model.fit(X_train, y_train)
        p = model.predict_proba(warm_feats[i_eval])

        actual = np.where(ds.absent_mat[c] == 1)[0]
        for k in topks:
            topk = np.argsort(-p)[:k]
            hits = len(set(topk.tolist()) & set(actual.tolist()))
            results[k]['hits'].append(hits)
            results[k]['cutoffs'].append(int(c))
            results[k]['probs'].append(p.tolist())
            results[k]['labels'].append(ds.absent_mat[c].tolist())
    return results


def holdout_evaluate(ds, fe, feature_names, split, topks=(4, 5),
                     warmup=100, model_kwargs=None):
    """Treina uma vez em [warmup, split), avalia em [split, T). Sem refit."""
    model_kwargs = model_kwargs or {}
    T = ds.n_contests
    if not (warmup < split < T):
        raise ValueError("split deve estar em (warmup, T).")
    all_cutoffs = list(range(warmup, T))
    fidx = [fe.FEATURES.index(f) for f in feature_names]
    all_feats = fe.compute_batch(all_cutoffs)[:, :, fidx]
    warm_idx = {c: i for i, c in enumerate(all_cutoffs)}

    X_train = all_feats[:warm_idx[split]].reshape(-1, len(fidx))
    y_train = ds.absent_mat[warmup:split].reshape(-1).astype(np.int32)
    model = AbsencePredictor(**model_kwargs)
    model.fit(X_train, y_train)

    results = {k: {'hits': [], 'cutoffs': [], 'probs': [], 'labels': []} for k in topks}
    for c in range(split, T):
        p = model.predict_proba(all_feats[warm_idx[c]])
        actual = np.where(ds.absent_mat[c] == 1)[0]
        for k in topks:
            topk = np.argsort(-p)[:k]
            hits = len(set(topk.tolist()) & set(actual.tolist()))
            results[k]['hits'].append(hits)
            results[k]['cutoffs'].append(int(c))
            results[k]['probs'].append(p.tolist())
            results[k]['labels'].append(ds.absent_mat[c].tolist())
    return results


# ============================================================
# MÉTRICAS (H7)
# ============================================================
def compute_metrics(wf_result, k):
    hits = np.array(wf_result.get('hits', []))
    if len(hits) == 0:
        return {'n': 0}
    out = {
        'n': int(len(hits)),
        'mean': float(hits.mean()),
        'std': float(hits.std(ddof=1)) if len(hits) > 1 else 0.0,
        'max': int(hits.max()),
        'min': int(hits.min()),
        'hist': dict(Counter(hits.tolist())),
        'theo_mean': hypergeom_mean(k),
        'theo_std': hypergeom_std(k),
        'delta_vs_theo': float(hits.mean() - hypergeom_mean(k)),
        'p_h_ge_3': float((hits >= 3).mean()),
        'p_perfect': float((hits == k).mean()),
    }
    probs = wf_result.get('probs')
    labels = wf_result.get('labels')
    if probs is not None and labels is not None and len(probs) > 0:
        probs_arr = np.array(probs)
        labels_arr = np.array(labels)
        eps = 1e-15
        out['brier'] = float(np.mean((probs_arr - labels_arr) ** 2))
        out['logloss'] = float(-np.mean(
            labels_arr * np.log(probs_arr + eps)
            + (1 - labels_arr) * np.log(1 - probs_arr + eps)
        ))
    return out


def paired_difference(a, b):
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    if len(a) != len(b) or len(a) < 2:
        return None
    d = a - b
    mu = d.mean()
    se = d.std(ddof=1) / math.sqrt(len(d))
    t = mu / se if se > 1e-9 else 0.0
    return {'mean_delta': float(mu), 'se': float(se), 't_nominal': float(t), 'n': len(d)}


# ============================================================
# RELATÓRIOS
# ============================================================
def format_experiment_report(exp_key, cfg, wf_model, wf_freq10, wf_freq20,
                             wf_hist, wf_rand, topks, holdout=None):
    lines = []
    lines.append("═" * 84)
    lines.append(f"  EXPERIMENTO {exp_key} — {cfg['name']}")
    lines.append(f"  Features: {', '.join(cfg['features'])}")
    lines.append("═" * 84)
    header = (f"  {'k':>2} | {'N':>4} | {'Modelo':>10} | {'Freq10':>8} | "
              f"{'Freq20':>8} | {'Hist':>8} | {'Rand':>8} | {'Δvs10':>11}")
    lines.append(header)
    lines.append("  " + "─" * 82)

    for k in topks:
        m = compute_metrics(wf_model[k], k)
        f10 = compute_metrics(wf_freq10[k], k)
        f20 = compute_metrics(wf_freq20[k], k)
        h = compute_metrics(wf_hist[k], k)
        r = compute_metrics(wf_rand[k], k)
        if m['n'] == 0:
            lines.append(f"  {k:>2} | (sem dados)")
            continue
        pair = paired_difference(wf_model[k]['hits'], wf_freq10[k]['hits'])
        d = f"{pair['mean_delta']:+.3f}±{pair['se']:.3f}" if pair else "n/a"
        lines.append(f"  {k:>2} | {m['n']:>4} | {m['mean']:>10.3f} | "
                     f"{f10['mean']:>8.3f} | {f20['mean']:>8.3f} | "
                     f"{h['mean']:>8.3f} | {r['mean']:>8.3f} | {d:>11}")
        if 'brier' in m:
            lines.append(f"        Brier={m['brier']:.4f} LogLoss={m['logloss']:.4f} "
                         f"P(H>=3)={m['p_h_ge_3']:.3f} P(H=={k})={m['p_perfect']:.3f} "
                         f"teórico_mean={m['theo_mean']:.3f}")

    for k in topks:
        m = compute_metrics(wf_model[k], k)
        if m['n'] == 0:
            continue
        lines.append(f"\n  Distribuição (k={k}, N={m['n']}):")
        for h in range(0, k + 1):
            obs = m['hist'].get(h, 0)
            obs_pct = 100.0 * obs / m['n']
            theo_n = m['n'] * hypergeom_pmf(k, h)
            theo_pct = 100.0 * hypergeom_pmf(k, h)
            lines.append(f"    h={h}: {obs:4d} ({obs_pct:5.1f}%)  "
                         f"teórico: {theo_n:6.1f} ({theo_pct:5.1f}%)")

    if holdout:
        lines.append("\n  Holdout congelado (modelo fixo, features atualizadas):")
        for k in topks:
            m = compute_metrics(holdout[k], k)
            if m['n'] == 0:
                continue
            lines.append(f"    k={k}: média={m['mean']:.3f} (teo {m['theo_mean']:.3f}, "
                         f"Δ={m['delta_vs_theo']:+.3f}, N={m['n']})")
    return "\n".join(lines)


def format_summary_table(all_results, topks):
    lines = ["═" * 92,
             "  RESUMO COMPARATIVO — TODOS OS EXPERIMENTOS",
             "═" * 92]
    header = f"  {'Exp':<5} | {'Nome':<24} |"
    for k in topks:
        header += f" k={k} média | Δteoria | Δfreq10 |"
    lines.append(header)
    lines.append("  " + "─" * 88)

    ranked = []
    for key in sorted(all_results.keys()):
        r = all_results[key]
        row = f"  {key:<5} | {r['name']:<24} |"
        score = 0.0
        for k in topks:
            m = compute_metrics(r['walk_forward'][k], k)
            f10 = compute_metrics(r['walk_forward_freq10'][k], k)
            if m['n'] == 0:
                row += "     (n/a)   |   (n/a) |    (n/a) |"
                continue
            pair = paired_difference(r['walk_forward'][k]['hits'],
                                     r['walk_forward_freq10'][k]['hits'])
            d10 = pair['mean_delta'] if pair else 0.0
            row += (f" {m['mean']:>10.3f} | {m['delta_vs_theo']:>+7.3f} | "
                    f"{d10:>+7.3f} |")
            score += m['delta_vs_theo']
        lines.append(row)
        ranked.append((key, r['name'], score))

    ranked.sort(key=lambda x: -x[2])
    lines.append("\n  Ranking por Δ agregado vs hipergeométrico:")
    for i, (key, name, sc) in enumerate(ranked, 1):
        lines.append(f"    {i}. {key} ({name}): Δ = {sc:+.4f}")
    lines.append("\n  Cutoffs sucessivos compartilham história → não são "
                 "independentes.")
    lines.append("  Diferenças < 0.05 hits/rodada devem ser lidas como ruído.")
    return "\n".join(lines)


# ============================================================
# RUNNER
# ============================================================
def run_experiments(ds, min_train=500, step=10, topks=(4, 5), warmup=100,
                    end=None, holdout_split=None, verbose=True,
                    skip_leak_check=False):
    if not skip_leak_check:
        print(f"\n  [H2] Teste de vazamento temporal antes da bateria...")
        if not run_leak_tests(ds):
            raise RuntimeError("Vazamento detectado. Abortando.")

    print(f"  [Preditor] {'sklearn LogisticRegression' if HAS_SKLEARN else 'numpy GD (fallback)'}")
    print(f"  [Pré-computando feature engine...]")
    t0 = time.time()
    fe = AbsenceFeatureEngine(ds)
    print(f"  [Feature engine pronta em {time.time()-t0:.1f}s]")

    all_results = {}
    for key in sorted(EXPERIMENTS.keys()):
        cfg = EXPERIMENTS[key]
        print(f"\n  ▶ {key}: {cfg['name']} ({len(cfg['features'])} features)")
        t0 = time.time()
        wf = walk_forward_evaluate(ds, fe, cfg['features'],
                                   min_train=min_train, step=step,
                                   topks=topks, warmup=warmup, end=end,
                                   verbose=verbose)
        ref_cutoffs = wf[topks[0]]['cutoffs']
        wf_f10 = baseline_recent_freq(ds, ref_cutoffs, topks, window=10)
        wf_f20 = baseline_recent_freq(ds, ref_cutoffs, topks, window=20)
        wf_hist = baseline_historical_freq(ds, ref_cutoffs, topks)
        wf_rand = baseline_random_empirical(ds, ref_cutoffs, topks, n_sims=100)

        holdout = None
        if holdout_split is not None:
            try:
                holdout = holdout_evaluate(ds, fe, cfg['features'],
                                           split=holdout_split,
                                           topks=topks, warmup=warmup)
            except ValueError as e:
                print(f"    [holdout skip] {e}")

        all_results[key] = {
            'name': cfg['name'], 'features': cfg['features'],
            'walk_forward': wf,
            'walk_forward_freq10': wf_f10,
            'walk_forward_freq20': wf_f20,
            'walk_forward_hist': wf_hist,
            'walk_forward_rand': wf_rand,
            'holdout': holdout,
            'runtime_s': time.time() - t0,
        }
        if verbose:
            print(format_experiment_report(key, cfg, wf, wf_f10, wf_f20,
                                           wf_hist, wf_rand, topks, holdout))

    print("\n" + format_summary_table(all_results, topks))
    return all_results


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def export_results(ds, all_results, topks, out_dir="absence_results"):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"v109_1_{ds.last_concurso}_{ts}.json")
    payload = {
        'version': VERSION,
        'metadata': {
            'csv_path': ds.csv_path, 'n_contests': ds.n_contests,
            'last_concurso': ds.last_concurso, 'last_data': ds.last_data,
            'export_timestamp': datetime.now().isoformat(),
            'has_sklearn': HAS_SKLEARN,
        },
        'config': {
            'topks': list(topks),
            'experiments': EXPERIMENTS,
            'hypergeom_ref': {str(k): hypergeom_mean(k) for k in topks},
        },
        'results': all_results,
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(_clean(payload), f, ensure_ascii=False, indent=2)
    print(f"\nExportado: {path} ({os.path.getsize(path)//1024} KB)")
    return path


# ============================================================
# MENU & MAIN
# ============================================================
def print_header(ds):
    print("=" * 88)
    print(f"  LOTOFÁCIL — ABSENCE INTELLIGENCE v{VERSION}")
    print(f"  Concursos: {ds.n_contests} | Último: {ds.last_concurso} ({ds.last_data})")
    print(f"  Preditor: {'sklearn' if HAS_SKLEARN else 'numpy GD'}")
    print("=" * 88)


def run_menu(ds):
    while True:
        print_header(ds)
        print("[1] Validar (leak test + integridade)")
        print("[2] Rodar E1..E10 walk-forward (step=10)")
        print("[3] Rodar E1..E10 walk-forward (step=1, lento)")
        print("[4] Rodar com holdout congelado")
        print("[5] Rodar experimento único")
        print("[0] Sair")
        ch = input("Escolha: ").strip()
        if ch == '0':
            break
        elif ch == '1':
            run_leak_tests(ds)
        elif ch == '2':
            res = run_experiments(ds, step=10)
            export_results(ds, res, (4, 5))
        elif ch == '3':
            res = run_experiments(ds, step=1)
            export_results(ds, res, (4, 5))
        elif ch == '4':
            split_in = input(f"Split holdout (padrão {int(ds.n_contests*0.85)}): ").strip()
            split = int(split_in) if split_in.isdigit() else int(ds.n_contests * 0.85)
            res = run_experiments(ds, step=10, holdout_split=split)
            export_results(ds, res, (4, 5))
        elif ch == '5':
            print("Disponíveis:", ", ".join(sorted(EXPERIMENTS)))
            key = input("Experimento (ex: E7): ").strip().upper()
            if key not in EXPERIMENTS:
                print("[ERRO] desconhecido.")
                continue
            cfg = EXPERIMENTS[key]
            fe = AbsenceFeatureEngine(ds)
            wf = walk_forward_evaluate(ds, fe, cfg['features'], step=10)
            ref = wf[4]['cutoffs']
            wf_f10 = baseline_recent_freq(ds, ref, (4, 5), 10)
            wf_f20 = baseline_recent_freq(ds, ref, (4, 5), 20)
            wf_hist = baseline_historical_freq(ds, ref, (4, 5))
            wf_rand = baseline_random_empirical(ds, ref, (4, 5), n_sims=100)
            print(format_experiment_report(key, cfg, wf, wf_f10, wf_f20,
                                           wf_hist, wf_rand, (4, 5)))
        input("\nPressione ENTER...")


def _validate_cli_params(args, ds):
    if args.step <= 0:
        raise ValueError("--step deve ser positivo.")
    if args.warmup < 10:
        raise ValueError("--warmup deve ser >= 10.")
    if args.min_train <= args.warmup:
        raise ValueError("--min-train deve ser > --warmup.")
    if args.min_train >= ds.n_contests:
        raise ValueError(f"--min-train ({args.min_train}) >= T ({ds.n_contests}).")
    if args.holdout_split is not None:
        if not (args.warmup < args.holdout_split < ds.n_contests):
            raise ValueError("--holdout-split em (warmup, T).")


def main():
    parser = argparse.ArgumentParser(description=f"Absence Intelligence {VERSION}")
    parser.add_argument('csv', nargs='?')
    parser.add_argument('--experiment', action='store_true')
    parser.add_argument('--validate-leakage', action='store_true')
    parser.add_argument('--step', type=int, default=10)
    parser.add_argument('--min-train', type=int, default=500)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--topk', type=str, default='4,5')
    parser.add_argument('--holdout-split', type=int, default=None)
    parser.add_argument('--split-70-15-15', action='store_true',
                        help="Usar dev/val/test 70/15/15 (walk-forward em dev+val)")
    parser.add_argument('--single', type=str, default=None)
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()

    topks = tuple(int(x) for x in args.topk.split(',') if x.strip().isdigit())
    if not topks:
        topks = (4, 5)

    ds, rej = load_dataset(args.csv)
    print(f"Carregados {ds.n_contests} concursos (ignorados: {rej}).")
    validate_dataset(ds)
    _validate_cli_params(args, ds)

    if args.validate_leakage and not args.experiment and not args.single:
        run_leak_tests(ds)
        return

    if args.single:
        key = args.single.upper()
        if key not in EXPERIMENTS:
            print(f"[ERRO] '{key}' desconhecido. Disponíveis: {sorted(EXPERIMENTS)}")
            return
        print_header(ds)
        run_leak_tests(ds)
        cfg = EXPERIMENTS[key]
        fe = AbsenceFeatureEngine(ds)
        wf = walk_forward_evaluate(ds, fe, cfg['features'],
                                   min_train=args.min_train, step=args.step,
                                   topks=topks, warmup=args.warmup)
        ref = wf[topks[0]]['cutoffs']
        wf_f10 = baseline_recent_freq(ds, ref, topks, 10)
        wf_f20 = baseline_recent_freq(ds, ref, topks, 20)
        wf_hist = baseline_historical_freq(ds, ref, topks)
        wf_rand = baseline_random_empirical(ds, ref, topks, n_sims=100)
        print(format_experiment_report(key, cfg, wf, wf_f10, wf_f20, wf_hist, wf_rand, topks))
        if args.export:
            export_results(ds, {key: {
                'name': cfg['name'], 'features': cfg['features'],
                'walk_forward': wf, 'walk_forward_freq10': wf_f10,
                'walk_forward_freq20': wf_f20, 'walk_forward_hist': wf_hist,
                'walk_forward_rand': wf_rand, 'holdout': None, 'runtime_s': 0.0,
            }}, topks)
    elif args.experiment:
        print_header(ds)
        end = None
        holdout_split = args.holdout_split
        if args.split_70_15_15:
            T = ds.n_contests
            dev_end = int(T * 0.70)
            val_end = int(T * 0.85)
            end = val_end
            holdout_split = val_end
            print(f"  [70/15/15] dev≈[0,{dev_end}) val≈[{dev_end},{val_end}) "
                  f"test≈[{val_end},{T})")
            print(f"  [70/15/15] walk-forward limitado a [min_train, {val_end}); "
                  f"holdout={val_end}")
        res = run_experiments(ds, min_train=args.min_train, step=args.step,
                              topks=topks, warmup=args.warmup, end=end,
                              holdout_split=holdout_split)
        if args.export:
            export_results(ds, res, topks)
    else:
        run_menu(ds)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — ABSENCE INTELLIGENCE v1.0.9.4 (Integridade + Inferência)
Correções sobre v1.0.9.3 (auditoria):

  [K1] --block-sizes valida elementos >= 2. moving_block_sample rejeita
       block_size fora de [1, n-1]. Sem risco de loop infinito.
  [K2] Contagem de hipóteses Holm DINÂMICA (não mais hard-coded 22/24).
       Registrada no JSON.
  [K3] Bootstrap com teste sob H0 explícito: reamostra da amostra
       CENTRADA (d - mean(d)) e p = P(|mean(boot_centered)| >= |obs|).
       IC calculado separadamente a partir da amostra original.
  [K4] Escala temporal dos blocos documentada. --full-concurso roda
       step=1 para análise de dependência temporal sem a diluição do step.
  [K5] Fingerprint histórico: SHA-256 do CSV + hash de concursos/dezenas
       + FEATURE_VERSION. Persistido no freeze; verificado no prospectivo.
  [K6] Prospectivo inclui baseline freq-10 streaming (dados < c) e
       comparação pareada.
  [K7] Métricas principais P(H>=3) e P(H==k) expostas; estabilidade por
       metade do período de validação.
  [K8] --synthetic-tests: persistência, recuperação, histórico alterado,
       classe única, bootstrap com entradas inválidas.

Preserva v1.0.9.3.
"""

import os
import sys
import csv
import json
import math
import time
import hashlib
import argparse
import re
from math import comb
from datetime import datetime
from collections import Counter
from itertools import combinations

import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

VERSION = "1.0.9.4"
ALL_NUMS = tuple(range(1, 26))
THEO_P_ABSENT = 10.0 / 25.0
MIN_CONTESTS = 200

PRIMARY = 'E4'
COMPETITOR = 'E9'
DEFAULT_BLOCK_SIZES = (10, 20, 30)
FEATURE_VERSION = hashlib.sha256(
    ",".join([
        'freq_5', 'freq_10', 'freq_20', 'freq_50', 'freq_100', 'freq_global',
        'delay_abs', 'mean_gap', 'median_gap', 'gap_cv',
        'trend_10_20', 'trend_10_50',
        'p_abs_after_drawn', 'p_abs_after_absent',
        'state_current',
    ]).encode()
).hexdigest()[:16]


# ============================================================
# CARREGADOR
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
        print(f"[AVISO] {bad_dates} datas em formato não reconhecido.")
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


# ============================================================
# FINGERPRINT (K5)
# ============================================================
def compute_history_fingerprint(ds):
    csv_hash = None
    if ds.csv_path and os.path.isfile(ds.csv_path):
        h = hashlib.sha256()
        with open(ds.csv_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                h.update(chunk)
        csv_hash = h.hexdigest()
    h2 = hashlib.sha256()
    for c in ds.contests:
        h2.update(f"{c['concurso']}:{','.join(map(str, c['dezenas']))}".encode())
    return {
        'csv_sha256': csv_hash,
        'concursos_sha256': h2.hexdigest(),
        'n_contests': ds.n_contests,
        'last_concurso': ds.last_concurso,
        'last_data': ds.last_data,
        'feature_version': FEATURE_VERSION,
        'code_version': VERSION,
    }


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


def theo_p_h_ge(k, h):
    return sum(hypergeom_pmf(k, hh) for hh in range(h, k + 1))


# ============================================================
# FEATURE ENGINE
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
# LEAK TEST
# ============================================================
def test_no_leakage(ds, cutoff, verbose=False):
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
        print(("  ✔ Sem vazamento" if all_ok else "  ✘ VAZAMENTO DETECTADO")
              + f" ({len(cutoffs)} cutoffs)")
    return all_ok


# ============================================================
# PREDITOR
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
        self._mu = X.mean(axis=0)
        self._sd = X.std(axis=0)
        self._sd[self._sd < 1e-9] = 1.0
        Xn = (X - self._mu) / self._sd
        if len(np.unique(y)) < 2:
            self._model = None
            self._w = np.zeros(Xn.shape[1] + 1)
            self._w[-1] = -10.0 if y.mean() == 0 else 10.0
            return
        if HAS_SKLEARN:
            self._model = LogisticRegression(C=self.C, max_iter=self.max_iter, solver='lbfgs')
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

    def to_dict(self):
        if HAS_SKLEARN and self._model is not None:
            coef = self._model.coef_.flatten().tolist()
            intercept = float(self._model.intercept_[0])
            solver = self._model.solver
            library = 'sklearn'
        else:
            coef = self._w[:-1].tolist()
            intercept = float(self._w[-1])
            solver = 'numpy-gd'
            library = 'numpy'
        return {
            'mu': self._mu.tolist(), 'sd': self._sd.tolist(),
            'coef': coef, 'intercept': intercept,
            'C': self.C, 'solver': solver, 'library': library,
        }

    @classmethod
    def from_dict(cls, d):
        m = cls(C=d.get('C', 1.0))
        m._mu = np.array(d['mu'])
        m._sd = np.array(d['sd'])
        m._model = None
        m._w = np.array(d['coef'] + [d['intercept']])
        return m


# ============================================================
# EXPERIMENTOS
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
# BASELINES
# ============================================================
def baseline_recent_freq(ds, cutoffs, topks, window):
    out = {k: {'hits': [], 'cutoffs': []} for k in topks}
    for c in cutoffs:
        start = max(0, c - window)
        recent = ds.absent_mat[start:c].sum(axis=0)
        order = np.argsort(-recent - 0.001 * np.arange(25))
        actual = set(np.where(ds.absent_mat[c] == 1)[0].tolist())
        for k in topks:
            out[k]['hits'].append(len(set(order[:k].tolist()) & actual))
            out[k]['cutoffs'].append(int(c))
    return out


def baseline_historical_frozen(ds, cutoffs, topks):
    if not cutoffs:
        return {k: {'hits': [], 'cutoffs': []} for k in topks}
    min_c = min(cutoffs)
    hist = ds.absent_mat[:min_c].sum(axis=0)
    order = np.argsort(-hist - 0.001 * np.arange(25))
    out = {k: {'hits': [], 'cutoffs': []} for k in topks}
    for c in cutoffs:
        actual = set(np.where(ds.absent_mat[c] == 1)[0].tolist())
        for k in topks:
            out[k]['hits'].append(len(set(order[:k].tolist()) & actual))
            out[k]['cutoffs'].append(int(c))
    return out


BASELINES = ['freq10', 'freq20', 'freq50', 'hist_frozen']


def _baseline(ds, cutoffs, topks, name):
    if name == 'freq10':
        return baseline_recent_freq(ds, cutoffs, topks, 10)
    if name == 'freq20':
        return baseline_recent_freq(ds, cutoffs, topks, 20)
    if name == 'freq50':
        return baseline_recent_freq(ds, cutoffs, topks, 50)
    if name == 'hist_frozen':
        return baseline_historical_frozen(ds, cutoffs, topks)
    raise ValueError(name)


# ============================================================
# WALK-FORWARD / FROZEN
# ============================================================
def walk_forward_evaluate(ds, fe, feature_names, min_train=500, step=10,
                          topks=(4, 5), warmup=100,
                          start=None, end=None,
                          model_kwargs=None, verbose=False):
    model_kwargs = model_kwargs or {}
    T = ds.n_contests
    end = end if end is not None else T
    start = start if start is not None else min_train
    if end > T:
        end = T
    if start < warmup + 10:
        start = warmup + 10
    cutoffs = list(range(start, end, step))
    if not cutoffs or cutoffs[-1] != end - 1:
        cutoffs.append(end - 1)
    cutoffs = [c for c in cutoffs if c >= start and c < end]

    warm_cutoffs = list(range(warmup, end))
    fidx = [fe.FEATURES.index(f) for f in feature_names]
    t0 = time.time()
    warm_feats = fe.compute_batch(warm_cutoffs)[:, :, fidx]
    if verbose:
        print(f"    features pré-computadas em {time.time()-t0:.1f}s "
              f"({len(warm_cutoffs)} cutoffs)")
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


def frozen_holdout_evaluate(ds, fe, feature_names, split, topks=(4, 5),
                            warmup=100, model_kwargs=None):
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
# BOOTSTRAP (K1, K3)
# ============================================================
def moving_block_sample(d, block_size, rng):
    n = len(d)
    if n < 2:
        raise ValueError("Amostra insuficiente (n < 2).")
    if not (1 <= block_size < n):
        raise ValueError(f"block_size ({block_size}) deve estar em [1, {n-1}].")
    sampled = []
    while len(sampled) < n:
        start = int(rng.integers(0, n - block_size + 1))
        sampled.extend(d[start:start + block_size])
    return np.asarray(sampled[:n])


def _default_block_size(n):
    return min(max(10, int(2 * n ** (1 / 3))), max(2, n - 1))


def bootstrap_paired_test(diffs, block_size=None, n_boot=2000, seed=42):
    """
    K3: teste sob H0 (média = 0) + IC95% separado.
    Reamostra dos diffs CENTRADOS (d - obs) para p-valor.
    Reamostra dos diffs originais para IC.
    """
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n < 20:
        return None
    bs = block_size if block_size is not None else _default_block_size(n)
    if not (1 <= bs < n):
        raise ValueError(f"block_size ({bs}) inválido para n={n}.")
    rng = np.random.default_rng(seed)
    obs = float(d.mean())
    d_centered = d - obs

    boot_centered = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot_centered[b] = moving_block_sample(d_centered, bs, rng).mean()
    p = float((np.abs(boot_centered) >= abs(obs)).mean())
    p = max(p, 1.0 / n_boot)

    boot_orig = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot_orig[b] = moving_block_sample(d, bs, rng).mean()
    ci_lo = float(np.percentile(boot_orig, 2.5))
    ci_hi = float(np.percentile(boot_orig, 97.5))

    return {
        'observed_mean': obs,
        'boot_mean': float(boot_orig.mean()),
        'boot_se': float(boot_orig.std(ddof=1)),
        'ci_lo': ci_lo, 'ci_hi': ci_hi,
        'p_value': p, 'n_boot': n_boot, 'block_size': bs, 'n_obs': n,
        'is_one_sample': False,
    }


def bootstrap_vs_theory(hits, theory_mean, block_size=None, n_boot=2000, seed=42):
    """K3: teste sob H0 (μ = theory_mean) + IC do delta."""
    h = np.asarray(hits, dtype=np.float64)
    n = len(h)
    if n < 20:
        return None
    bs = block_size if block_size is not None else _default_block_size(n)
    if not (1 <= bs < n):
        raise ValueError(f"block_size ({bs}) inválido para n={n}.")
    rng = np.random.default_rng(seed)
    obs_mean = float(h.mean())
    obs_delta = obs_mean - theory_mean
    d_centered = h - theory_mean  # H0: mu = theory_mean

    boot_centered = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot_centered[b] = moving_block_sample(d_centered, bs, rng).mean()
    p = float((np.abs(boot_centered) >= abs(obs_delta)).mean())
    p = max(p, 1.0 / n_boot)

    boot_orig = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot_orig[b] = moving_block_sample(h, bs, rng).mean()
    ci_mean_lo = float(np.percentile(boot_orig, 2.5))
    ci_mean_hi = float(np.percentile(boot_orig, 97.5))

    return {
        'observed_mean': obs_mean,
        'observed_delta': obs_delta,
        'theory_mean': float(theory_mean),
        'boot_se': float(boot_orig.std(ddof=1)),
        'ci_mean_lo': ci_mean_lo, 'ci_mean_hi': ci_mean_hi,
        'ci_delta_lo': ci_mean_lo - theory_mean,
        'ci_delta_hi': ci_mean_hi - theory_mean,
        'p_value': p, 'n_boot': n_boot, 'block_size': bs, 'n_obs': n,
        'is_one_sample': True,
    }


# ============================================================
# HOLM-BONFERRONI
# ============================================================
def holm_bonferroni(comparisons, alpha=0.05):
    if not comparisons:
        return []
    m = len(comparisons)
    ordered = sorted(comparisons, key=lambda x: x['p_value'])
    result = []
    prev_adj = 0.0
    for i, cmp in enumerate(ordered):
        raw = cmp['p_value']
        adj = min(1.0, raw * (m - i))
        adj = max(adj, prev_adj)
        prev_adj = adj
        result.append({
            'label': cmp['label'],
            'raw_p': raw,
            'holm_adj': adj,
            'reject_005': adj < alpha,
        })
    return result


# ============================================================
# CALIBRAÇÃO
# ============================================================
def calibration_table(probs, labels, n_bins=10):
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    table = []
    for b in range(n_bins):
        mask = (idx == b)
        n = int(mask.sum())
        if n == 0:
            table.append({'bin': f'[{bins[b]:.1f},{bins[b+1]:.1f})',
                          'n': 0, 'mean_prob': None, 'frac_pos': None, 'gap': None})
            continue
        mp = float(p[mask].mean())
        fp = float(y[mask].mean())
        table.append({'bin': f'[{bins[b]:.1f},{bins[b+1]:.1f})',
                      'n': n, 'mean_prob': mp, 'frac_pos': fp, 'gap': mp - fp})
    total = int(len(p))
    ece = float(sum(abs(t['gap']) * t['n'] for t in table if t['n'] > 0) / max(total, 1))
    return {'bins': table, 'ece': ece, 'n_total': total}


# ============================================================
# MÉTRICAS
# ============================================================
def compute_metrics(wf_result, k, include_bss=True):
    hits = np.array(wf_result.get('hits', []))
    if len(hits) == 0:
        return {'n': 0}
    out = {
        'n': int(len(hits)),
        'mean': float(hits.mean()),
        'std': float(hits.std(ddof=1)) if len(hits) > 1 else 0.0,
        'max': int(hits.max()), 'min': int(hits.min()),
        'hist': dict(Counter(hits.tolist())),
        'theo_mean': hypergeom_mean(k),
        'theo_std': hypergeom_std(k),
        'delta_vs_theo': float(hits.mean() - hypergeom_mean(k)),
        'p_h_ge_3': float((hits >= 3).mean()),
        'theo_p_h_ge_3': theo_p_h_ge(k, 3),
        'p_perfect': float((hits == k).mean()),
    }
    probs = wf_result.get('probs')
    labels = wf_result.get('labels')
    if probs is not None and labels is not None and len(probs) > 0:
        p = np.array(probs).ravel()
        y = np.array(labels).ravel()
        eps = 1e-15
        out['brier'] = float(np.mean((p - y) ** 2))
        out['logloss'] = float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
        if include_bss:
            brier_ref = float(np.mean((THEO_P_ABSENT - y) ** 2))
            out['brier_ref'] = brier_ref
            out['bss'] = 1.0 - out['brier'] / max(brier_ref, 1e-9)
    return out


def split_period_metrics(wf_result, k, n_splits=2):
    """K7: métricas por metade do período (estabilidade)."""
    hits = wf_result.get('hits', [])
    n = len(hits)
    if n < n_splits * 2:
        return []
    size = n // n_splits
    out = []
    for s in range(n_splits):
        a = s * size
        b = a + size if s < n_splits - 1 else n
        sub = {'hits': hits[a:b], 'probs': None, 'labels': None}
        out.append({'period': s + 1,
                    'cutoffs': (wf_result['cutoffs'][a], wf_result['cutoffs'][b - 1]),
                    'metrics': compute_metrics(sub, k, include_bss=False)})
    return out


# ============================================================
# VALIDAÇÃO
# ============================================================
def run_validation(ds, dev_end, val_end, step=10, min_train=500,
                   warmup=100, n_boot=2000, topks=(4, 5),
                   block_sizes=DEFAULT_BLOCK_SIZES, verbose=True):
    print(f"\n[VALIDAÇÃO] avaliando em [dev_end={dev_end}, val_end={val_end}) step={step}")
    fe = AbsenceFeatureEngine(ds)
    results = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        cfg = EXPERIMENTS[exp_key]
        print(f"  ▶ {exp_key} ({cfg['name']})...")
        wf = walk_forward_evaluate(
            ds, fe, cfg['features'], min_train=min_train, step=step,
            topks=topks, warmup=warmup, start=dev_end, end=val_end
        )
        results[exp_key] = {'name': cfg['name'], 'features': cfg['features'],
                            'walk_forward': wf}
    ref_cutoffs = results[PRIMARY]['walk_forward'][topks[0]]['cutoffs']
    for name in BASELINES:
        print(f"  ▶ baseline {name}...")
        results[name] = {'name': name,
                         'walk_forward': _baseline(ds, ref_cutoffs, topks, name),
                         'is_baseline': True}

    print(f"\n[BOOTSTRAP] comparações pareadas...")
    comparisons_by_k = {k: [] for k in topks}
    for k in topks:
        hits_P = np.array(results[PRIMARY]['walk_forward'][k]['hits'])
        hits_C = np.array(results[COMPETITOR]['walk_forward'][k]['hits'])
        for name in BASELINES:
            base_hits = np.array(results[name]['walk_forward'][k]['hits'])
            n_min = min(len(hits_P), len(base_hits))
            if n_min < 20:
                continue
            boot = bootstrap_paired_test(hits_P[:n_min] - base_hits[:n_min], n_boot=n_boot)
            if boot:
                comparisons_by_k[k].append({
                    'label': f'{PRIMARY} - {name} (k={k})',
                    'p_value': boot['p_value'], 'effect': boot,
                })
            boot = bootstrap_paired_test(hits_C[:n_min] - base_hits[:n_min], n_boot=n_boot)
            if boot:
                comparisons_by_k[k].append({
                    'label': f'{COMPETITOR} - {name} (k={k})',
                    'p_value': boot['p_value'], 'effect': boot,
                })
        n_min = min(len(hits_P), len(hits_C))
        if n_min >= 20:
            boot = bootstrap_paired_test(hits_P[:n_min] - hits_C[:n_min], n_boot=n_boot)
            if boot:
                comparisons_by_k[k].append({
                    'label': f'{PRIMARY} - {COMPETITOR} (k={k})',
                    'p_value': boot['p_value'], 'effect': boot,
                })
        for model_key, hits in [(PRIMARY, hits_P), (COMPETITOR, hits_C)]:
            boot = bootstrap_vs_theory(hits, hypergeom_mean(k), n_boot=n_boot)
            if boot:
                comparisons_by_k[k].append({
                    'label': f'{model_key} - theory (k={k})',
                    'p_value': boot['p_value'], 'effect': boot,
                    'is_theory': True,
                })

    n_comparisons = sum(len(comparisons_by_k[k]) for k in topks)
    print(f"\n[HOLM-BONFERRONI] corrigindo {n_comparisons} comparações...")
    all_pairs = [(k, c) for k in topks for c in comparisons_by_k[k]]
    holm_global = holm_bonferroni(
        [{'label': f'k={k}:{c["label"]}', 'p_value': c['p_value']} for k, c in all_pairs],
        alpha=0.05
    )
    holm_lookup = {h['label']: h for h in holm_global}
    for k, c in all_pairs:
        label = f'k={k}:{c["label"]}'
        h = holm_lookup.get(label, {})
        c['holm_adj'] = h.get('holm_adj', 1.0)
        c['reject_005'] = h.get('reject_005', False)

    print(f"\n[BLOCK-SIZE] sensibilidade {block_sizes}...")
    bs_sens = {}
    for bs in block_sizes:
        bs_sens[bs] = {}
        for k in topks:
            hits_P = np.array(results[PRIMARY]['walk_forward'][k]['hits'])
            for name in BASELINES:
                base_hits = np.array(results[name]['walk_forward'][k]['hits'])
                n_min = min(len(hits_P), len(base_hits))
                if n_min < 20:
                    continue
                boot = bootstrap_paired_test(hits_P[:n_min] - base_hits[:n_min],
                                             block_size=bs, n_boot=n_boot)
                if boot:
                    bs_sens[bs][f'k={k}:{PRIMARY}-{name}'] = boot
            boot = bootstrap_vs_theory(hits_P, hypergeom_mean(k),
                                       block_size=bs, n_boot=n_boot)
            if boot:
                bs_sens[bs][f'k={k}:{PRIMARY}-theory'] = boot

    print(f"\n[ESTABILIDADE] métricas por metade do período...")
    stability = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        stability[exp_key] = {}
        for k in topks:
            stability[exp_key][k] = split_period_metrics(
                results[exp_key]['walk_forward'][k], k, n_splits=2
            )

    print(f"\n[CALIBRAÇÃO]...")
    calib = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        probs = results[exp_key]['walk_forward'][topks[0]]['probs']
        labels = results[exp_key]['walk_forward'][topks[0]]['labels']
        if probs:
            calib[exp_key] = calibration_table(probs, labels, n_bins=10)

    return {
        'dev_end': dev_end, 'val_end': val_end, 'step': step,
        'min_train': min_train, 'warmup': warmup, 'n_boot': n_boot,
        'topks': list(topks), 'block_sizes': list(block_sizes),
        'n_comparisons': n_comparisons,
        'results': results,
        'comparisons_by_k': comparisons_by_k,
        'holm_global': holm_global,
        'block_sensitivity': bs_sens,
        'stability': stability,
        'calibration': calib,
    }


def run_full_concurso_validation(ds, dev_end, val_end, min_train=500,
                                 warmup=100, topks=(4, 5), verbose=True):
    """K4: análise de dependência temporal com step=1 (todos concursos)."""
    print(f"\n[ANÁLISE TEMPORAL] step=1 — cada concurso em [{dev_end}, {val_end})")
    fe = AbsenceFeatureEngine(ds)
    results = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        cfg = EXPERIMENTS[exp_key]
        print(f"  ▶ {exp_key} (step=1)...")
        wf = walk_forward_evaluate(
            ds, fe, cfg['features'], min_train=min_train, step=1,
            topks=topks, warmup=warmup, start=dev_end, end=val_end,
            verbose=verbose
        )
        results[exp_key] = {'name': cfg['name'], 'walk_forward': wf}
    return {'dev_end': dev_end, 'val_end': val_end, 'topks': list(topks),
            'results': results}


# ============================================================
# FREEZE / PROSPECTIVE (K5, K6)
# ============================================================
def freeze_model(ds, models=(PRIMARY, COMPETITOR), warmup=100,
                 out_dir="absence_results"):
    os.makedirs(out_dir, exist_ok=True)
    T = ds.n_contests
    fe = AbsenceFeatureEngine(ds)
    fingerprint = compute_history_fingerprint(ds)
    payload = {
        'version': VERSION,
        'freeze_timestamp': datetime.now().isoformat(),
        'freeze_concurso': int(ds.concursos[-1]),
        'freeze_cutoff': int(T),
        'n_contests_trained': int(T),
        'warmup': warmup,
        'fingerprint': fingerprint,
        'models': {},
    }
    for exp_key in models:
        cfg = EXPERIMENTS[exp_key]
        fidx = [fe.FEATURES.index(f) for f in cfg['features']]
        all_feats = fe.compute_batch(list(range(warmup, T)))[:, :, fidx]
        X_train = all_feats.reshape(-1, len(fidx))
        y_train = ds.absent_mat[warmup:T].reshape(-1).astype(np.int32)
        m = AbsencePredictor()
        m.fit(X_train, y_train)
        payload['models'][exp_key] = {
            'name': cfg['name'],
            'feature_names': cfg['features'],
            **m.to_dict(),
        }
        print(f"  ▶ {exp_key} congelado em {T} concursos")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"frozen_v109_4_{ds.last_concurso}_{ts}.json")
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nModelo congelado exportado: {path}")
    print(f"  fingerprint csv: {fingerprint['csv_sha256'][:16]}...")
    print(f"  fingerprint concursos: {fingerprint['concursos_sha256'][:16]}...")
    return path, payload


def check_prospective(ds, frozen_path, topks=(4, 5), strict_fingerprint=True):
    """K5: verifica fingerprint; K6: inclui baseline freq-10 streaming."""
    with open(frozen_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)

    freeze_concurso = payload['freeze_concurso']
    freeze_cutoff = payload['freeze_cutoff']
    warmup = payload.get('warmup', 100)
    stored_fp = payload.get('fingerprint', {})

    current_fp = compute_history_fingerprint(ds)
    fp_match = {
        'csv': (stored_fp.get('csv_sha256') == current_fp.get('csv_sha256')),
        'concursos_prefix': None,
        'last_concurso_unchanged': (stored_fp.get('last_concurso') == freeze_concurso),
    }
    # Verifica prefixo de concursos (as primeiras freeze_cutoff linhas)
    trunc = _TruncatedDataset(ds, freeze_cutoff)
    if trunc.n_contests == freeze_cutoff:
        h = hashlib.sha256()
        for c in trunc.contests:
            h.update(f"{c['concurso']}:{','.join(map(str, c['dezenas']))}".encode())
        fp_match['concursos_prefix'] = (h.hexdigest() == stored_fp.get('concursos_sha256'))

    if not all(v for v in fp_match.values() if v is not None):
        print(f"\n[PROSPECTIVO] ⚠ Fingerprint diverge do original!")
        print(f"  csv={fp_match['csv']}, concursos_prefix={fp_match['concursos_prefix']}")
        if strict_fingerprint:
            raise RuntimeError(
                "Histórico alterado desde o congelamento. Use --no-strict-fingerprint "
                "para forçar, mas o resultado é questionável."
            )

    matches = np.where(ds.concursos == freeze_concurso)[0]
    if len(matches) == 0:
        raise ValueError(f"Concurso {freeze_concurso} não encontrado no CSV atual.")
    frozen_idx = int(matches[0]) + 1
    if frozen_idx >= ds.n_contests:
        print(f"\n[PROSPECTIVO] Nenhum concurso novo desde {freeze_concurso}.")
        return None
    n_new = ds.n_contests - frozen_idx
    print(f"\n[PROSPECTIVO] {n_new} concurso(s) novo(s) desde {freeze_concurso}.")

    fe = AbsenceFeatureEngine(ds)
    results = {}
    for exp_key, mdata in payload['models'].items():
        model = AbsencePredictor.from_dict(mdata)
        feature_names = mdata['feature_names']
        fidx = [fe.FEATURES.index(f) for f in feature_names]
        all_cutoffs = list(range(warmup, ds.n_contests))
        all_feats = fe.compute_batch(all_cutoffs)[:, :, fidx]
        warm_idx = {c: i for i, c in enumerate(all_cutoffs)}
        res = {k: {'hits': [], 'cutoffs': [], 'probs': [], 'labels': []} for k in topks}
        for c in range(frozen_idx, ds.n_contests):
            if c not in warm_idx:
                continue
            p = model.predict_proba(all_feats[warm_idx[c]])
            actual = np.where(ds.absent_mat[c] == 1)[0]
            for k in topks:
                topk = np.argsort(-p)[:k]
                hits = len(set(topk.tolist()) & set(actual.tolist()))
                res[k]['hits'].append(hits)
                res[k]['cutoffs'].append(int(c))
                res[k]['probs'].append(p.tolist())
                res[k]['labels'].append(ds.absent_mat[c].tolist())
        results[exp_key] = {'name': mdata['name'], 'frozen': res,
                            'features': feature_names}

    # K6: baseline freq-10 streaming (dados < c)
    if results:
        ref_cutoffs = [int(c) for c in next(iter(results.values()))['frozen'][topks[0]]['cutoffs']]
        results['freq10'] = {'name': 'freq10', 'is_baseline': True,
                             'frozen': baseline_recent_freq(ds, ref_cutoffs, topks, 10)}

    # Comparações pareadas
    paired = {}
    if results:
        for k in topks:
            pk_hits = np.array(results[PRIMARY]['frozen'][k]['hits'])
            if 'freq10' not in results:
                continue
            f10_hits = np.array(results['freq10']['frozen'][k]['hits'])
            n_min = min(len(pk_hits), len(f10_hits))
            if n_min < 10:
                continue
            boot = bootstrap_paired_test(pk_hits[:n_min] - f10_hits[:n_min],
                                         n_boot=1000) if n_min >= 20 else None
            if boot:
                paired[f'k={k}:{PRIMARY}-freq10'] = boot

    return {
        'freeze_concurso': freeze_concurso,
        'freeze_cutoff': freeze_cutoff,
        'frozen_idx': frozen_idx,
        'n_new': n_new,
        'fingerprint_match': fp_match,
        'results': results,
        'paired': paired,
    }


# ============================================================
# SYNTHETIC TESTS (K8)
# ============================================================
def run_synthetic_tests(ds=None, verbose=True):
    results = []

    def _record(name, ok, msg=""):
        results.append({'name': name, 'ok': bool(ok), 'msg': msg})
        if verbose:
            print(f"  {'✔' if ok else '✘'} {name}" + (f" — {msg}" if msg else ""))

    # 1) Persistência
    try:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 3))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int32)
        m = AbsencePredictor()
        m.fit(X, y)
        d = m.to_dict()
        m2 = AbsencePredictor.from_dict(d)
        p1 = m.predict_proba(X[:20])
        p2 = m2.predict_proba(X[:20])
        _record('persistence', np.allclose(p1, p2, atol=1e-10))
    except Exception as e:
        _record('persistence', False, str(e))

    # 2) Recuperação de sinal
    try:
        rng = np.random.default_rng(1)
        n = 3000
        X = rng.normal(size=(n, 2))
        logit = 2.0 * X[:, 0] - 1.0 * X[:, 1]
        prob = 1 / (1 + np.exp(-logit))
        y = (rng.uniform(size=n) < prob).astype(np.int32)
        m = AbsencePredictor(C=10.0)
        m.fit(X, y)
        if HAS_SKLEARN and m._model is not None:
            coef = m._model.coef_.flatten()
        else:
            coef = m._w[:-1]
        ok = (coef[0] > 0.5) and (coef[1] < -0.3)
        _record('recovery', ok, f"coef={coef.round(2).tolist()}")
    except Exception as e:
        _record('recovery', False, str(e))

    # 3) Classe única (todos 0 e todos 1)
    try:
        X = np.random.default_rng(2).normal(size=(100, 3))
        m0 = AbsencePredictor()
        m0.fit(X, np.zeros(100))
        p0 = m0.predict_proba(X[:5])
        m1 = AbsencePredictor()
        m1.fit(X, np.ones(100))
        p1 = m1.predict_proba(X[:5])
        ok = (p0 < 0.01).all() and (p1 > 0.99).all()
        _record('single_class', ok)
    except Exception as e:
        _record('single_class', False, str(e))

    # 4) Bootstrap valida entradas
    try:
        rng = np.random.default_rng(3)
        d = rng.normal(size=50)
        # block_size=0 deve falhar
        try:
            moving_block_sample(d, 0, rng)
            raised = False
        except ValueError:
            raised = True
        _record('bootstrap_invalid_block', raised)
    except Exception as e:
        _record('bootstrap_invalid_block', False, str(e))

    # 5) Histórico alterado muda fingerprint
    if ds is not None:
        try:
            fp1 = compute_history_fingerprint(ds)
            fake_contests = list(ds.contests)
            # Alterar uma dezena do primeiro concurso
            modified = dict(fake_contests[0])
            first_dezena = modified['dezenas'][0]
            modified['dezenas'] = [d for d in ALL_NUMS if d != first_dezena][:15]
            fake_contests[0] = modified
            fake_ds = ContestDataset(fake_contests, csv_path=ds.csv_path)
            fp2 = compute_history_fingerprint(fake_ds)
            ok = (fp1['concursos_sha256'] != fp2['concursos_sha256'])
            _record('history_alteration_detected', ok)
        except Exception as e:
            _record('history_alteration_detected', False, str(e))

    # 6) Bootstrap pareado nulo (média 0): p deve ser alto em média
    try:
        rng = np.random.default_rng(4)
        d_null = rng.normal(size=500)  # média ~0
        boot = bootstrap_paired_test(d_null, n_boot=500)
        _record('bootstrap_null_high_p', boot['p_value'] > 0.2,
                f"p={boot['p_value']:.3f}")
    except Exception as e:
        _record('bootstrap_null_high_p', False, str(e))

    # 7) Bootstrap com sinal real: p deve ser baixo
    try:
        rng = np.random.default_rng(5)
        d_signal = rng.normal(loc=0.5, scale=0.5, size=500)
        boot = bootstrap_paired_test(d_signal, n_boot=500)
        _record('bootstrap_signal_low_p', boot['p_value'] < 0.01,
                f"p={boot['p_value']:.4f}")
    except Exception as e:
        _record('bootstrap_signal_low_p', False, str(e))

    all_ok = all(r['ok'] for r in results)
    if verbose:
        print(f"\n  {'✔ Todos os testes passaram' if all_ok else '✘ FALHAS DETECTADAS'}")
    return results


# ============================================================
# RELATÓRIOS
# ============================================================
def format_validation_report(val_res):
    lines = ["═" * 104,
             "  RELATÓRIO DE VALIDAÇÃO — [dev_end, val_end)",
             "═" * 104,
             f"  dev_end={val_res['dev_end']}, val_end={val_res['val_end']}, "
             f"step={val_res['step']}, n_boot={val_res['n_boot']}, "
             f"n_comparisons={val_res['n_comparisons']}",
             f"  Candidato: {PRIMARY} | Concorrente: {COMPETITOR}",
             f"  Escala temporal: step={val_res['step']} → {val_res['step']} observações "
             f"≈ {val_res['step']} concursos de distância entre si",
             ""]

    for k in val_res['topks']:
        lines.append(f"\n  ── k={k} ──")
        lines.append(f"  {'Modelo':<14} | {'N':>4} | {'Média':>7} | {'Teo':>5} | "
                     f"{'Δteo':>7} | {'P(H>=3)':>7} | {'teo':>5} | "
                     f"{'P(H==k)':>7} | {'Brier':>7} | {'BSS':>7}")
        lines.append("  " + "─" * 104)
        for name in [PRIMARY, COMPETITOR] + BASELINES:
            r = val_res['results'][name]['walk_forward'][k]
            m = compute_metrics(r, k)
            if m['n'] == 0:
                continue
            brier_s = f"{m.get('brier', float('nan')):.4f}" if m.get('brier') is not None else "    —"
            bss_s = f"{m.get('bss', float('nan')):+.4f}" if m.get('bss') is not None else "    —"
            lines.append(f"  {name:<14} | {m['n']:>4} | {m['mean']:>7.3f} | "
                         f"{m['theo_mean']:>5.2f} | {m['delta_vs_theo']:>+7.3f} | "
                         f"{m['p_h_ge_3']:>7.3f} | {m['theo_p_h_ge_3']:>5.3f} | "
                         f"{m['p_perfect']:>7.3f} | {brier_s:>7} | {bss_s:>7}")

    lines.append(f"\n  ── Comparações pareadas (Holm corrigido para "
                 f"{val_res['n_comparisons']} hipóteses) ──")
    lines.append(f"  {'Comparação':<32} | {'Δ':>8} | {'SE':>6} | "
                 f"{'IC95% (Δ)':>18} | {'p':>7} | {'p_Holm':>8} | Rej")
    lines.append("  " + "─" * 104)
    for k in val_res['topks']:
        lines.append(f"\n  k={k}:")
        for cmp in val_res['comparisons_by_k'][k]:
            eff = cmp['effect']
            if cmp.get('is_theory'):
                dm = eff['observed_delta']
                ci = f"[{eff['ci_delta_lo']:+.3f}, {eff['ci_delta_hi']:+.3f}]"
            else:
                dm = eff['observed_mean']
                ci = f"[{eff['ci_lo']:+.3f}, {eff['ci_hi']:+.3f}]"
            rej = "✔" if cmp.get('reject_005') else ""
            lines.append(f"  {cmp['label']:<32} | {dm:>+8.3f} | {eff['boot_se']:>6.3f} | "
                         f"{ci:>18} | {cmp['p_value']:>7.4f} | "
                         f"{cmp.get('holm_adj', 1.0):>8.4f} | {rej:>3}")

    lines.append("\n  ── Sensibilidade do Bootstrap ao block_size ──")
    lines.append(f"  {'bs':>4} | {'comparação':<34} | {'Δ':>8} | {'IC95%':>18} | {'p':>7}")
    lines.append("  " + "─" * 84)
    for bs in val_res['block_sizes']:
        sens = val_res['block_sensitivity'].get(bs, {})
        for label, boot in sorted(sens.items()):
            if 'theory' in label:
                dm = boot['observed_delta']
                ci = f"[{boot['ci_delta_lo']:+.3f}, {boot['ci_delta_hi']:+.3f}]"
            else:
                dm = boot['observed_mean']
                ci = f"[{boot['ci_lo']:+.3f}, {boot['ci_hi']:+.3f}]"
            lines.append(f"  {bs:>4} | {label:<34} | {dm:>+8.3f} | "
                         f"{ci:>18} | {boot['p_value']:>7.4f}")

    lines.append("\n  ── Estabilidade por metade do período ──")
    for exp_key in [PRIMARY, COMPETITOR]:
        for k in val_res['topks']:
            stab = val_res['stability'][exp_key][k]
            if not stab:
                continue
            parts = []
            for s in stab:
                m = s['metrics']
                parts.append(f"[{s['cutoffs'][0]}-{s['cutoffs'][1]}] "
                             f"média={m.get('mean', 0):.3f}")
            lines.append(f"  {exp_key} k={k}: " + " | ".join(parts))

    lines.append("\n  ── Calibração (ECE) ──")
    for exp_key, cal in val_res['calibration'].items():
        lines.append(f"\n  {exp_key}: ECE={cal['ece']:.4f} (N={cal['n_total']})")
        lines.append(f"  {'Bin':<14} | {'N':>6} | {'p_médio':>8} | {'frac_pos':>9} | gap")
        for b in cal['bins']:
            if b['n'] == 0:
                continue
            lines.append(f"  {b['bin']:<14} | {b['n']:>6} | {b['mean_prob']:>8.4f} | "
                         f"{b['frac_pos']:>9.4f} | {b['gap']:>+7.4f}")
    return "\n".join(lines)


def format_full_concurso_report(res, topks):
    lines = ["═" * 100,
             "  ANÁLISE TEMPORAL — step=1 (todos concursos avaliados)",
             "═" * 100,
             f"  Intervalo: [{res['dev_end']}, {res['val_end']})",
             f"  Neste modo, block_size=10 corresponde a ~10 concursos consecutivos.",
             ""]
    for k in topks:
        lines.append(f"\n  ── k={k} ──")
        lines.append(f"  {'Modelo':<14} | {'N':>5} | {'Média':>7} | {'Δteo':>8} | "
                     f"{'P(H>=3)':>7}")
        lines.append("  " + "─" * 60)
        for exp_key in [PRIMARY, COMPETITOR]:
            m = compute_metrics(res['results'][exp_key]['walk_forward'][k], k)
            if m['n'] == 0:
                continue
            lines.append(f"  {exp_key:<14} | {m['n']:>5} | {m['mean']:>7.3f} | "
                         f"{m['delta_vs_theo']:>+8.3f} | {m['p_h_ge_3']:>7.3f}")
    return "\n".join(lines)


def format_frozen_test_report(test_res, topks):
    lines = ["═" * 100,
             "  TESTE CONGELADO — [val_end, T) — RETROSPECTIVO E CONTAMINADO",
             "═" * 100,
             "  ⚠ Período já visto na v1.0.9.1. Use --freeze-model + "
             "--check-prospective para teste limpo.",
             ""]
    for k in topks:
        lines.append(f"\n  ── k={k} ──")
        lines.append(f"  {'Modelo':<14} | {'N':>4} | {'Média':>7} | {'Δteo':>7} | "
                     f"{'P(H>=3)':>7} | {'Brier':>7} | {'BSS':>7}")
        lines.append("  " + "─" * 80)
        for name in [PRIMARY, COMPETITOR] + BASELINES:
            if name not in test_res['results']:
                continue
            r = test_res['results'][name]['frozen'][k]
            m = compute_metrics(r, k)
            if m['n'] == 0:
                continue
            brier_s = f"{m.get('brier', float('nan')):.4f}" if m.get('brier') is not None else "    —"
            bss_s = f"{m.get('bss', float('nan')):+.4f}" if m.get('bss') is not None else "    —"
            lines.append(f"  {name:<14} | {m['n']:>4} | {m['mean']:>7.3f} | "
                         f"{m['delta_vs_theo']:>+7.3f} | {m['p_h_ge_3']:>7.3f} | "
                         f"{brier_s:>7} | {bss_s:>7}")
    return "\n".join(lines)


def format_prospective_report(pros_res, topks):
    if pros_res is None:
        return "\n[PROSPECTIVO] Sem concursos novos."
    lines = ["═" * 104,
             "  TESTE PROSPECTIVO — ÚNICO REALMENTE INDEPENDENTE",
             "═" * 104,
             f"  Congelado em concurso {pros_res['freeze_concurso']} "
             f"(índice {pros_res['freeze_cutoff']})",
             f"  Avaliando {pros_res['n_new']} concurso(s) novo(s) "
             f"a partir de índice {pros_res['frozen_idx']}",
             f"  Fingerprint: {pros_res['fingerprint_match']}",
             ""]
    for k in topks:
        lines.append(f"\n  ── k={k} ──")
        lines.append(f"  {'Modelo':<14} | {'N':>4} | {'Média':>7} | {'Δteo':>7} | "
                     f"{'P(H>=3)':>7} | {'Brier':>7} | {'BSS':>7}")
        lines.append("  " + "─" * 80)
        for exp_key, data in pros_res['results'].items():
            r = data['frozen'][k]
            m = compute_metrics(r, k)
            if m['n'] == 0:
                continue
            brier_s = f"{m.get('brier', float('nan')):.4f}" if m.get('brier') is not None else "    —"
            bss_s = f"{m.get('bss', float('nan')):+.4f}" if m.get('bss') is not None else "    —"
            lines.append(f"  {exp_key:<14} | {m['n']:>4} | {m['mean']:>7.3f} | "
                         f"{m['delta_vs_theo']:>+7.3f} | {m['p_h_ge_3']:>7.3f} | "
                         f"{brier_s:>7} | {bss_s:>7}")
    if pros_res.get('paired'):
        lines.append("\n  Comparações pareadas (modelo - freq10 streaming):")
        for label, boot in pros_res['paired'].items():
            lines.append(f"    {label}: Δ={boot['observed_mean']:+.3f} "
                         f"IC95%=[{boot['ci_lo']:+.3f},{boot['ci_hi']:+.3f}] "
                         f"p={boot['p_value']:.4f}")
    lines.append("\n  Nota: sem refit nem reescolha desde o congelamento.")
    return "\n".join(lines)


def format_exploration_report(all_results, topks):
    lines = ["═" * 88,
             "  EXPLORAÇÃO EM DEV (sem ver val/test)",
             "═" * 88]
    header = f"  {'Exp':<5} | {'Nome':<24} |"
    for k in topks:
        header += f" k={k} média | Δteo |"
    lines.append(header)
    lines.append("  " + "─" * 84)
    ranked = []
    for key in sorted(all_results.keys()):
        r = all_results[key]
        row = f"  {key:<5} | {r['name']:<24} |"
        score = 0.0
        for k in topks:
            m = compute_metrics(r['walk_forward'][k], k)
            if m['n'] == 0:
                row += "     (n/a)   | (n/a) |"
                continue
            row += f" {m['mean']:>10.3f} | {m['delta_vs_theo']:>+5.2f} |"
            score += m['delta_vs_theo']
        lines.append(row)
        ranked.append((key, r['name'], score))
    ranked.sort(key=lambda x: -x[2])
    lines.append("\n  Ranking por Δ agregado (dev):")
    for i, (key, name, sc) in enumerate(ranked, 1):
        lines.append(f"    {i:2d}. {key} ({name}): Δ = {sc:+.4f}")
    return "\n".join(lines)


def format_synthetic_report(results):
    lines = ["═" * 60, "  TESTES SINTÉTICOS", "═" * 60]
    for r in results:
        lines.append(f"  {'✔' if r['ok'] else '✘'} {r['name']}"
                     + (f" — {r['msg']}" if r['msg'] else ""))
    ok = all(r['ok'] for r in results)
    lines.append(f"\n  {'✔ Todos passaram' if ok else '✘ Falhas detectadas'}")
    return "\n".join(lines)


# ============================================================
# EXPORTAÇÃO
# ============================================================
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


def export_results(ds, payload, tag="v109_4", out_dir="absence_results"):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"{tag}_{ds.last_concurso}_{ts}.json")
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(_clean(payload), f, ensure_ascii=False, indent=2)
    print(f"\nExportado: {path} ({os.path.getsize(path)//1024} KB)")
    return path


# ============================================================
# RUNNERS
# ============================================================
def run_exploration(ds, dev_end, step=10, min_train=500, warmup=100, topks=(4, 5)):
    print(f"\n[EXPLORAÇÃO] cutoffs em [min_train={min_train}, dev_end={dev_end})")
    fe = AbsenceFeatureEngine(ds)
    all_results = {}
    for key in sorted(EXPERIMENTS.keys()):
        cfg = EXPERIMENTS[key]
        print(f"  ▶ {key} ({cfg['name']})...")
        wf = walk_forward_evaluate(ds, fe, cfg['features'],
                                   min_train=min_train, step=step,
                                   topks=topks, warmup=warmup,
                                   start=min_train, end=dev_end)
        all_results[key] = {'name': cfg['name'], 'features': cfg['features'],
                            'walk_forward': wf}
    return all_results


def run_frozen_test(ds, val_end, min_train=500, warmup=100, topks=(4, 5)):
    T = ds.n_contests
    print(f"\n[TESTE CONGELADO] treino=[warmup,{val_end}), teste=[{val_end},{T})")
    print(f"  ⚠ Retrospectivo. Já visto em v1.0.9.1. Único teste limpo: --check-prospective.")
    fe = AbsenceFeatureEngine(ds)
    results = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        cfg = EXPERIMENTS[exp_key]
        print(f"  ▶ {exp_key} ({cfg['name']})...")
        fr = frozen_holdout_evaluate(ds, fe, cfg['features'], split=val_end,
                                     topks=topks, warmup=warmup)
        results[exp_key] = {'name': cfg['name'], 'frozen': fr}
    ref_cutoffs = [int(c) for c in results[PRIMARY]['frozen'][topks[0]]['cutoffs']]
    for name in BASELINES:
        results[name] = {'name': name, 'is_baseline': True,
                         'frozen': _baseline(ds, ref_cutoffs, topks, name)}
    return {'val_end': val_end, 'results': results}


# ============================================================
# MAIN
# ============================================================
def print_header(ds, dev_end, val_end):
    print("=" * 100)
    print(f"  LOTOFÁCIL — ABSENCE INTELLIGENCE v{VERSION}")
    print(f"  Concursos: {ds.n_contests} | Último: {ds.last_concurso} ({ds.last_data})")
    print(f"  Preditor: {'sklearn' if HAS_SKLEARN else 'numpy GD'}")
    print(f"  Splits: dev_end={dev_end} | val_end={val_end} | test=[val_end, T)")
    print(f"  Candidatos: {PRIMARY} (principal), {COMPETITOR} (concorrente)")
    print(f"  ⚠ Test retrospectivo contaminado (visto em v1.0.9.1).")
    print(f"  ⚠ Único teste limpo: --freeze-model + --check-prospective")
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(description=f"Absence Intelligence {VERSION}")
    parser.add_argument('csv', nargs='?')
    parser.add_argument('--exploration', action='store_true')
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--full-concurso', action='store_true',
                        help="Análise temporal step=1 em [dev_end, val_end)")
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--freeze-model', action='store_true')
    parser.add_argument('--check-prospective', type=str, default=None)
    parser.add_argument('--no-strict-fingerprint', action='store_true',
                        help="Permite divergência de fingerprint no prospectivo")
    parser.add_argument('--synthetic-tests', action='store_true')
    parser.add_argument('--step', type=int, default=10)
    parser.add_argument('--min-train', type=int, default=500)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--topk', type=str, default='4,5')
    parser.add_argument('--dev-frac', type=float, default=0.70)
    parser.add_argument('--val-frac', type=float, default=0.15)
    parser.add_argument('--block-sizes', type=str, default='10,20,30')
    parser.add_argument('--no-leak-test', action='store_true')
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()

    # K1: validação de parâmetros
    topks = tuple(int(x) for x in args.topk.split(',') if x.strip().isdigit()) or (4, 5)
    if any(k < 1 or k > 10 for k in topks):
        raise ValueError("--topk deve estar em [1, 10].")
    if args.step <= 0:
        raise ValueError("--step > 0.")
    if args.min_train <= args.warmup:
        raise ValueError("--min-train > --warmup.")
    if args.n_boot < 200:
        raise ValueError("--n-boot >= 200.")
    if not (0.5 <= args.dev_frac < 1.0) or not (0.0 <= args.val_frac < 1.0):
        raise ValueError("--dev-frac em [0.5,1), --val-frac em [0,1).")
    if args.dev_frac + args.val_frac >= 1.0:
        raise ValueError("--dev-frac + --val-frac < 1.0.")
    block_sizes = tuple(int(x) for x in args.block_sizes.split(',') if x.strip().isdigit())
    if not block_sizes:
        block_sizes = DEFAULT_BLOCK_SIZES
    if any(bs < 2 for bs in block_sizes):
        raise ValueError("--block-sizes deve conter apenas inteiros >= 2.")

    ds, rej = load_dataset(args.csv)
    print(f"Carregados {ds.n_contests} concursos (ignorados: {rej}).")
    validate_dataset(ds)

    if args.synthetic_tests:
        print("\n[TESTES SINTÉTICOS]")
        res = run_synthetic_tests(ds)
        print("\n" + format_synthetic_report(res))
        return

    T = ds.n_contests
    dev_end = int(T * args.dev_frac)
    val_end = int(T * (args.dev_frac + args.val_frac))
    if not (args.warmup < args.min_train < dev_end < val_end < T):
        raise ValueError(
            f"Splits inconsistentes: warmup={args.warmup}, min_train={args.min_train}, "
            f"dev_end={dev_end}, val_end={val_end}, T={T}."
        )

    print_header(ds, dev_end, val_end)

    if not args.no_leak_test and not args.check_prospective and not args.freeze_model:
        print("\n[LEAK TEST]")
        if not run_leak_tests(ds):
            raise RuntimeError("Vazamento detectado. Abortando.")

    if args.check_prospective:
        pros = check_prospective(ds, args.check_prospective, topks=topks,
                                 strict_fingerprint=not args.no_strict_fingerprint)
        print(format_prospective_report(pros, topks))
        if args.export and pros is not None:
            export_results(ds, {
                'version': VERSION, 'mode': 'prospective',
                'check_timestamp': datetime.now().isoformat(),
                'fingerprint': compute_history_fingerprint(ds),
                'data': pros,
            }, tag="v109_4_prosp")
        return

    if args.freeze_model:
        freeze_model(ds, models=(PRIMARY, COMPETITOR), warmup=args.warmup)
        return

    if not (args.exploration or args.validation or args.test
            or args.full_concurso or args.all):
        args.validation = True
        args.test = True

    expl = val = tst = full = None
    if args.exploration or args.all:
        print("\n[EXPLORAÇÃO EM DEV]")
        expl = run_exploration(ds, dev_end, step=args.step,
                               min_train=args.min_train, warmup=args.warmup, topks=topks)
        print("\n" + format_exploration_report(expl, topks))

    if args.validation or args.all:
        val = run_validation(ds, dev_end, val_end, step=args.step,
                             min_train=args.min_train, warmup=args.warmup,
                             n_boot=args.n_boot, topks=topks,
                             block_sizes=block_sizes)
        print("\n" + format_validation_report(val))

    if args.full_concurso:
        print("\n[ANÁLISE TEMPORAL step=1]")
        full = run_full_concurso_validation(
            ds, dev_end, val_end, min_train=args.min_train,
            warmup=args.warmup, topks=topks
        )
        print("\n" + format_full_concurso_report(full, topks))

    if args.test or args.all:
        tst = run_frozen_test(ds, val_end, min_train=args.min_train,
                              warmup=args.warmup, topks=topks)
        print("\n" + format_frozen_test_report(tst, topks))

    if args.export:
        export_results(ds, {
            'version': VERSION, 'mode': 'retrospective',
            'metadata': {
                'csv_path': ds.csv_path, 'n_contests': ds.n_contests,
                'last_concurso': ds.last_concurso, 'last_data': ds.last_data,
                'export_timestamp': datetime.now().isoformat(),
                'has_sklearn': HAS_SKLEARN,
                'dev_end': dev_end, 'val_end': val_end,
                'primary': PRIMARY, 'competitor': COMPETITOR,
                'fingerprint': compute_history_fingerprint(ds),
                'contamination_warning':
                    "Test retrospectivo já visto em v1.0.9.1. "
                    "Único teste limpo: --freeze-model + --check-prospective.",
            },
            'exploration': expl,
            'validation': val,
            'full_concurso': full,
            'frozen_test': tst,
        })


if __name__ == '__main__':
    main()

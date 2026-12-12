#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — ABSENCE INTELLIGENCE v1.0.9.7 (Integridade das Sugestões + Bootstrap)
Sobre v1.0.9.6 — correções da auditoria:

  [N1]  CRÍTICO: bootstrap_temporal_probs divide por n_valid (não n_bootstrap).
        Registra n_valid e n_rejected no payload. Erro explícito se n_valid=0.
  [N2]  generate_suggestions garante UM candidato por método (E4, E9, BOOT).
        Diversificação soft: se dois métodos produzem a mesma combinação,
        tenta o próximo candidato do segundo método. Nunca substitui método.
  [N3]  Verificação final: len(suggestions) == len(topks) * 3 ou erro.
  [N4]  min_train_obs efetivamente aplicado em walk_forward, frozen_holdout
        e freeze_model. min_train não é mais só um número cosmético.
  [N5]  NumPy loss: calculada ANTES da atualização de w, consistente com o p
        usado. Monitoramento de convergência correto.
  [N6]  format_synthetic_report implementado (estava ausente).
  [N7]  Joint probability NÃO é estimada. Cada sugestão expõe
        sum_probability (soma) e mean_probability (média). Nenhum produto
        de marginais é apresentado como probabilidade conjunta.
  [N8]  M6: block_span em unidades de cutoff E em concursos reais;
        span total do período também reportado.
  [N9]  M8: paired_by_cutoff() — alinha séries por cutoff exato, não por
        truncamento de comprimento.
  [N10] M9: per-dezena Brier + Brier por cutoff (média/std/min/max).
  [N11] M10: _header("MODO: ...") em todos os relatórios; separação
        explícita dev/val/test/prospectivo.
  [N12] Inferência bootstrap: CI (percentil corrigido) e p-value
        (null shifted) são ESTIMADORES DISTINTOS. Relatório expõe
        ambos separadamente + coluna "concorda?" com nota explicando
        que discordância indica instabilidade, não erro.

Preserva v1.0.9.6.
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
from itertools import combinations
from collections import Counter

import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

VERSION = "1.0.9.7"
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
# FINGERPRINT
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


def _concursos_sha256_prefix(ds, end):
    trunc = _TruncatedDataset(ds, end)
    if trunc.n_contests != end:
        return None
    h = hashlib.sha256()
    for c in trunc.contests:
        h.update(f"{c['concurso']}:{','.join(map(str, c['dezenas']))}".encode())
    return h.hexdigest()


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
def test_no_leakage(ds, cutoff):
    fe_full = AbsenceFeatureEngine(ds)
    feats_full = fe_full.compute_features(cutoff).copy()
    trunc = _TruncatedDataset(ds, cutoff)
    fe_trunc = AbsenceFeatureEngine(trunc)
    feats_trunc = fe_trunc.compute_features(cutoff)
    diff = float(np.abs(feats_full - feats_trunc).max())
    return diff <= 1e-9, diff


def run_leak_tests(ds, n_tests=5, verbose=True):
    T = ds.n_contests
    if T < 20:
        return True
    cutoffs = sorted(set(int(x) for x in np.linspace(10, T - 1, n_tests).astype(int)))
    all_ok = True
    for c in cutoffs:
        ok, diff = test_no_leakage(ds, c)
        if not ok:
            all_ok = False
            print(f"  ✘ VAZAMENTO em cutoff={c} (diff={diff:.3e})")
    if verbose:
        print(("  ✔ Sem vazamento" if all_ok else "  ✘ VAZAMENTO DETECTADO")
              + f" ({len(cutoffs)} cutoffs)")
    return all_ok


# ============================================================
# PREDITOR (N5: loss consistente)
# ============================================================
class AbsencePredictor:
    def __init__(self, C=1.0, max_iter=500, tol=1e-6, force_numpy=False):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.force_numpy = force_numpy
        self._mu = None
        self._sd = None
        self._model = None
        self._w = None
        self._final_loss = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        N = len(y)
        self._mu = X.mean(axis=0)
        self._sd = X.std(axis=0)
        self._sd[self._sd < 1e-9] = 1.0
        Xn = (X - self._mu) / self._sd
        if len(np.unique(y)) < 2:
            self._model = None
            self._w = np.zeros(Xn.shape[1] + 1)
            self._w[-1] = -10.0 if y.mean() == 0 else 10.0
            self._final_loss = 0.0
            return
        if HAS_SKLEARN and not self.force_numpy:
            self._model = LogisticRegression(C=self.C, max_iter=self.max_iter, solver='lbfgs')
            self._model.fit(Xn, y)
        else:
            Xb = np.hstack([Xn, np.ones((N, 1))])
            w = np.zeros(Xb.shape[1])
            lr = 0.5
            eps = 1e-15
            prev_loss = float('inf')
            loss = float('inf')
            for _ in range(self.max_iter):
                # N5: loss e gradiente usam o MESMO w (antes da atualização)
                z = np.clip(Xb @ w, -30, 30)
                p = 1.0 / (1.0 + np.exp(-z))
                loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
                loss += 0.5 * np.sum(w[:-1] ** 2) / (N * self.C)
                if abs(prev_loss - loss) < self.tol:
                    break
                prev_loss = loss
                grad = Xb.T @ (p - y) / N
                grad[:-1] += w[:-1] / (N * self.C)
                w -= lr * grad
            self._w = w
            self._final_loss = float(loss)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        Xn = (X - self._mu) / self._sd
        if HAS_SKLEARN and self._model is not None and not self.force_numpy:
            return self._model.predict_proba(Xn)[:, 1]
        Xb = np.hstack([Xn, np.ones((len(Xn), 1))])
        return 1.0 / (1.0 + np.exp(-np.clip(Xb @ self._w, -30, 30)))

    def to_dict(self):
        if HAS_SKLEARN and self._model is not None and not self.force_numpy:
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
# WALK-FORWARD (N4: min_train_obs aplicado)
# ============================================================
def walk_forward_evaluate(ds, fe, feature_names, history_start=100, min_train_obs=400,
                          step=10, topks=(4, 5), start=None, end=None,
                          model_kwargs=None, verbose=False):
    model_kwargs = model_kwargs or {}
    T = ds.n_contests
    end = end if end is not None else T
    min_train_cutoff = history_start + min_train_obs
    start = start if start is not None else min_train_cutoff
    if start < min_train_cutoff:
        start = min_train_cutoff
    if end > T:
        end = T
    cutoffs = list(range(start, end, step))
    if not cutoffs or cutoffs[-1] != end - 1:
        cutoffs.append(end - 1)
    cutoffs = [c for c in cutoffs if start <= c < end]

    warm_cutoffs = list(range(history_start, end))
    fidx = [fe.FEATURES.index(f) for f in feature_names]
    t0 = time.time()
    warm_feats = fe.compute_batch(warm_cutoffs)[:, :, fidx]
    if verbose:
        print(f"    features pré-computadas em {time.time()-t0:.1f}s "
              f"({len(warm_cutoffs)} cutoffs)")
    warm_idx = {c: i for i, c in enumerate(warm_cutoffs)}
    results = {k: {'hits': [], 'cutoffs': [], 'probs': [], 'labels': []} for k in topks}

    for c in cutoffs:
        if c - history_start < min_train_obs:
            continue
        i_eval = warm_idx[c]
        X_train = warm_feats[:i_eval].reshape(-1, len(fidx))
        y_train = ds.absent_mat[history_start:c].reshape(-1).astype(np.int32)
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
                            history_start=100, min_train_obs=400, model_kwargs=None):
    model_kwargs = model_kwargs or {}
    T = ds.n_contests
    if not (history_start + min_train_obs < split < T):
        raise ValueError(
            f"split ({split}) deve estar em "
            f"(history_start + min_train_obs = {history_start + min_train_obs}, T={T}).")
    all_cutoffs = list(range(history_start, T))
    fidx = [fe.FEATURES.index(f) for f in feature_names]
    all_feats = fe.compute_batch(all_cutoffs)[:, :, fidx]
    warm_idx = {c: i for i, c in enumerate(all_cutoffs)}

    X_train = all_feats[:warm_idx[split]].reshape(-1, len(fidx))
    y_train = ds.absent_mat[history_start:split].reshape(-1).astype(np.int32)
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
# BOOTSTRAP (N12: inferência honesta)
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


def _inference_diagnostic(obs, ci_lo, ci_hi, p_value):
    """
    N12: CI e p-value usam estimadores DISTINTOS. Concordância é esperada
    mas não garantida. Divergência indica sensibilidade do bootstrap.
    """
    ci_excludes_zero = not (ci_lo <= 0 <= ci_hi)
    p_significant = p_value < 0.05
    return {
        'ci_excludes_zero': ci_excludes_zero,
        'p_significant': p_significant,
        'agreement': ci_excludes_zero == p_significant,
        'note': (
            "CI (percentil corrigido por viés) e p-value (null shifted) são "
            "estimadores distintos. Concordância é esperada, não garantida. "
            "Discordância sugere instabilidade do bootstrap; tente "
            "--full-concurso ou --block-sizes menores."
        ),
    }


def bootstrap_paired_test(diffs, block_size=None, n_boot=2000, seed=42):
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n < 20:
        return None
    bs = block_size if block_size is not None else _default_block_size(n)
    if not (1 <= bs < n):
        raise ValueError(f"block_size ({bs}) inválido para n={n}.")

    rng = np.random.default_rng(seed)
    obs = float(d.mean())

    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot_means[b] = moving_block_sample(d, bs, rng).mean()

    boot_mean_est = float(boot_means.mean())
    boot_se = float(boot_means.std(ddof=1))
    bias = boot_mean_est - obs

    ci_raw_lo = float(np.percentile(boot_means, 2.5))
    ci_raw_hi = float(np.percentile(boot_means, 97.5))
    ci_lo = ci_raw_lo - bias
    ci_hi = ci_raw_hi - bias

    null_dist = boot_means - boot_mean_est
    p_value = float((np.abs(null_dist) >= abs(obs)).mean())
    p_value = max(p_value, 1.0 / n_boot)

    diag = _inference_diagnostic(obs, ci_lo, ci_hi, p_value)
    return {
        'observed_mean': obs, 'boot_mean': boot_mean_est,
        'bias': bias, 'boot_se': boot_se,
        'ci_lo': ci_lo, 'ci_hi': ci_hi,
        'ci_raw_lo': ci_raw_lo, 'ci_raw_hi': ci_raw_hi,
        'p_value': p_value, 'n_boot': n_boot, 'block_size': bs, 'n_obs': n,
        'is_one_sample': False,
        'inference': diag,
    }


def bootstrap_vs_theory(hits, theory_mean, block_size=None, n_boot=2000, seed=42):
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

    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot_means[b] = moving_block_sample(h, bs, rng).mean()

    boot_mean_est = float(boot_means.mean())
    boot_se = float(boot_means.std(ddof=1))
    bias = boot_mean_est - obs_mean

    ci_raw_lo = float(np.percentile(boot_means, 2.5))
    ci_raw_hi = float(np.percentile(boot_means, 97.5))
    ci_mean_lo = ci_raw_lo - bias
    ci_mean_hi = ci_raw_hi - bias
    ci_delta_lo = ci_mean_lo - theory_mean
    ci_delta_hi = ci_mean_hi - theory_mean

    null_dist = boot_means - boot_mean_est
    p_value = float((np.abs(null_dist) >= abs(obs_delta)).mean())
    p_value = max(p_value, 1.0 / n_boot)

    diag = _inference_diagnostic(obs_delta, ci_delta_lo, ci_delta_hi, p_value)
    return {
        'observed_mean': obs_mean, 'observed_delta': obs_delta,
        'theory_mean': float(theory_mean),
        'boot_mean': boot_mean_est, 'bias': bias, 'boot_se': boot_se,
        'ci_mean_lo': ci_mean_lo, 'ci_mean_hi': ci_mean_hi,
        'ci_delta_lo': ci_delta_lo, 'ci_delta_hi': ci_delta_hi,
        'ci_raw_lo': ci_raw_lo, 'ci_raw_hi': ci_raw_hi,
        'p_value': p_value, 'n_boot': n_boot, 'block_size': bs, 'n_obs': n,
        'is_one_sample': True,
        'inference': diag,
    }


# ============================================================
# HOLM
# ============================================================
def holm_bonferroni(comparisons, alpha=0.05):
    if not comparisons:
        return []
    m = len(comparisons)
    ordered = sorted(comparisons, key=lambda x: x['p_value'])
    result = []
    prev_adj = 0.0
    for i, cmp in enumerate(ordered):
        adj = min(1.0, cmp['p_value'] * (m - i))
        adj = max(adj, prev_adj)
        prev_adj = adj
        result.append({
            'label': cmp['label'],
            'raw_p': cmp['p_value'],
            'holm_adj': adj,
            'reject_005': adj < alpha,
        })
    return result


# ============================================================
# N9: PAIRING POR CUTOFF EXATO
# ============================================================
def paired_by_cutoff(hits_a, cutoffs_a, hits_b, cutoffs_b):
    """Alinha por identificação exata de cutoff. Retorna arrays pareadas."""
    map_a = {int(c): h for c, h in zip(cutoffs_a, hits_a)}
    map_b = {int(c): h for c, h in zip(cutoffs_b, hits_b)}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    a = np.array([map_a[c] for c in common])
    b = np.array([map_b[c] for c in common])
    return a, b, common


# ============================================================
# N10: CALIBRAÇÃO (per-dezena + per-cutoff)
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


def per_dezena_brier(probs_matrix, labels_matrix):
    p = np.asarray(probs_matrix, dtype=np.float64)
    y = np.asarray(labels_matrix, dtype=np.float64)
    if p.ndim != 2 or y.ndim != 2 or p.shape != y.shape:
        return None
    brier_per_d = np.mean((p - y) ** 2, axis=0)
    return {f'dezena_{d+1:02d}': float(brier_per_d[d]) for d in range(p.shape[1])}


def brier_per_cutoff(probs_matrix, labels_matrix):
    p = np.asarray(probs_matrix, dtype=np.float64)
    y = np.asarray(labels_matrix, dtype=np.float64)
    if p.ndim != 2 or y.ndim != 2 or p.shape != y.shape:
        return None
    brier_c = np.mean((p - y) ** 2, axis=1)
    return {
        'mean': float(brier_c.mean()),
        'std': float(brier_c.std(ddof=1)) if len(brier_c) > 1 else 0.0,
        'min': float(brier_c.min()), 'max': float(brier_c.max()),
        'n': int(len(brier_c)),
    }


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
# N8: ESCALA TEMPORAL
# ============================================================
def compute_temporal_scale(cutoffs, block_size=None):
    if len(cutoffs) < 2:
        return {'n_cutoffs': len(cutoffs), 'spacing_mean': 0,
                'spacing_median': 0, 'spacing_min': 0, 'spacing_max': 0,
                'block_span_cutoffs': 0, 'block_span_concursos': 0,
                'total_span_concursos': 0}
    diffs = np.diff(cutoffs)
    mean_spacing = float(diffs.mean())
    return {
        'n_cutoffs': len(cutoffs),
        'spacing_mean': mean_spacing,
        'spacing_median': float(np.median(diffs)),
        'spacing_min': int(diffs.min()),
        'spacing_max': int(diffs.max()),
        'block_span_cutoffs': int(block_size) if block_size else 0,
        'block_span_concursos': int(block_size * mean_spacing) if block_size else 0,
        'total_span_concursos': int(cutoffs[-1] - cutoffs[0]),
    }


# ============================================================
# N9: ALINHAMENTO
# ============================================================
def assert_cutoff_alignment(results, topks, primary=PRIMARY):
    for k in topks:
        ref = results[primary]['walk_forward'][k]['cutoffs']
        for name, r in results.items():
            if name == primary or 'walk_forward' not in r:
                continue
            if k not in r['walk_forward']:
                continue
            other = r['walk_forward'][k].get('cutoffs', [])
            if len(other) != len(ref):
                raise RuntimeError(
                    f"[N9] Cutoff misalignment k={k}: {name} has {len(other)} "
                    f"vs {primary} has {len(ref)}.")
            for i, (a, b) in enumerate(zip(ref, other)):
                if a != b:
                    raise RuntimeError(
                        f"[N9] Cutoff mismatch index {i}, k={k}: {name}={b} "
                        f"vs {primary}={a}.")


def diagnose_hist_frozen(results, topks, threshold=0.10):
    out = {}
    for k in topks:
        m_p = compute_metrics(results[PRIMARY]['walk_forward'][k], k)
        m_h = compute_metrics(results['hist_frozen']['walk_forward'][k], k)
        if m_p['n'] == 0 or m_h['n'] == 0:
            continue
        delta = m_p['mean'] - m_h['mean']
        out[k] = {
            'primary_mean': m_p['mean'],
            'hist_frozen_mean': m_h['mean'],
            'delta': delta,
            'primary_worse': delta < -threshold,
        }
    return out


# ============================================================
# VALIDAÇÃO
# ============================================================
def run_validation(ds, dev_end, val_end, step=10, history_start=100,
                   min_train_obs=400, n_boot=2000, topks=(4, 5),
                   block_sizes=DEFAULT_BLOCK_SIZES):
    print(f"\n[VALIDAÇÃO] [{dev_end}, {val_end}) | step={step} | "
          f"history_start={history_start} | min_train_obs={min_train_obs}")
    fe = AbsenceFeatureEngine(ds)
    results = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        cfg = EXPERIMENTS[exp_key]
        print(f"  ▶ {exp_key} ({cfg['name']})...")
        wf = walk_forward_evaluate(
            ds, fe, cfg['features'], history_start=history_start,
            min_train_obs=min_train_obs, step=step, topks=topks,
            start=dev_end, end=val_end)
        results[exp_key] = {'name': cfg['name'], 'features': cfg['features'],
                            'walk_forward': wf}
    ref_cutoffs = results[PRIMARY]['walk_forward'][topks[0]]['cutoffs']
    for name in BASELINES:
        print(f"  ▶ baseline {name}...")
        results[name] = {'name': name,
                         'walk_forward': _baseline(ds, ref_cutoffs, topks, name),
                         'is_baseline': True}

    assert_cutoff_alignment(results, topks)
    hf_diag = diagnose_hist_frozen(results, topks)
    if any(d['primary_worse'] for d in hf_diag.values()):
        print(f"  ⚠ hist_frozen supera {PRIMARY} em algum k.")

    print(f"\n[BOOTSTRAP] comparações pareadas (por cutoff exato)...")
    comparisons_by_k = {k: [] for k in topks}
    for k in topks:
        hits_P = np.array(results[PRIMARY]['walk_forward'][k]['hits'])
        cut_P = results[PRIMARY]['walk_forward'][k]['cutoffs']
        hits_C = np.array(results[COMPETITOR]['walk_forward'][k]['hits'])
        cut_C = results[COMPETITOR]['walk_forward'][k]['cutoffs']
        for name in BASELINES:
            base_hits = np.array(results[name]['walk_forward'][k]['hits'])
            base_cut = results[name]['walk_forward'][k]['cutoffs']
            a, b, _ = paired_by_cutoff(hits_P, cut_P, base_hits, base_cut)
            if len(a) < 20:
                continue
            boot = bootstrap_paired_test(a - b, n_boot=n_boot)
            if boot:
                comparisons_by_k[k].append({
                    'label': f'{PRIMARY} - {name} (k={k})',
                    'p_value': boot['p_value'], 'effect': boot})
            a, b, _ = paired_by_cutoff(hits_C, cut_C, base_hits, base_cut)
            if len(a) < 20:
                continue
            boot = bootstrap_paired_test(a - b, n_boot=n_boot)
            if boot:
                comparisons_by_k[k].append({
                    'label': f'{COMPETITOR} - {name} (k={k})',
                    'p_value': boot['p_value'], 'effect': boot})
        a, b, _ = paired_by_cutoff(hits_P, cut_P, hits_C, cut_C)
        if len(a) >= 20:
            boot = bootstrap_paired_test(a - b, n_boot=n_boot)
            if boot:
                comparisons_by_k[k].append({
                    'label': f'{PRIMARY} - {COMPETITOR} (k={k})',
                    'p_value': boot['p_value'], 'effect': boot})
        for model_key, hits in [(PRIMARY, hits_P), (COMPETITOR, hits_C)]:
            boot = bootstrap_vs_theory(hits, hypergeom_mean(k), n_boot=n_boot)
            if boot:
                comparisons_by_k[k].append({
                    'label': f'{model_key} - theory (k={k})',
                    'p_value': boot['p_value'], 'effect': boot,
                    'is_theory': True})

    n_comparisons = sum(len(comparisons_by_k[k]) for k in topks)
    print(f"\n[HOLM] {n_comparisons} comparações...")
    all_pairs = [(k, c) for k in topks for c in comparisons_by_k[k]]
    holm_global = holm_bonferroni(
        [{'label': f'k={k}:{c["label"]}', 'p_value': c['p_value']}
         for k, c in all_pairs], alpha=0.05)
    holm_lookup = {h['label']: h for h in holm_global}
    for k, c in all_pairs:
        h = holm_lookup.get(f'k={k}:{c["label"]}', {})
        c['holm_adj'] = h.get('holm_adj', 1.0)
        c['reject_005'] = h.get('reject_005', False)

    print(f"\n[BLOCK-SIZE] {block_sizes}...")
    bs_sens = {}
    for bs in block_sizes:
        bs_sens[bs] = {}
        for k in topks:
            hits_P = np.array(results[PRIMARY]['walk_forward'][k]['hits'])
            cut_P = results[PRIMARY]['walk_forward'][k]['cutoffs']
            for name in BASELINES:
                base_hits = np.array(results[name]['walk_forward'][k]['hits'])
                base_cut = results[name]['walk_forward'][k]['cutoffs']
                a, b, _ = paired_by_cutoff(hits_P, cut_P, base_hits, base_cut)
                if len(a) < 20:
                    continue
                boot = bootstrap_paired_test(a - b, block_size=bs, n_boot=n_boot)
                if boot:
                    bs_sens[bs][f'k={k}:{PRIMARY}-{name}'] = boot
            boot = bootstrap_vs_theory(hits_P, hypergeom_mean(k),
                                       block_size=bs, n_boot=n_boot)
            if boot:
                bs_sens[bs][f'k={k}:{PRIMARY}-theory'] = boot

    stability = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        stability[exp_key] = {k: split_period_metrics(
            results[exp_key]['walk_forward'][k], k, n_splits=2) for k in topks}

    calib = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        probs = results[exp_key]['walk_forward'][topks[0]]['probs']
        labels = results[exp_key]['walk_forward'][topks[0]]['labels']
        if probs:
            calib[exp_key] = {
                'calibration_table': calibration_table(probs, labels, n_bins=10),
                'per_dezena_brier': per_dezena_brier(probs, labels),
                'brier_per_cutoff': brier_per_cutoff(probs, labels),
            }

    temporal_scale = compute_temporal_scale(
        ref_cutoffs, block_size=_default_block_size(len(ref_cutoffs)))

    return {
        'dev_end': dev_end, 'val_end': val_end, 'step': step,
        'history_start': history_start, 'min_train_obs': min_train_obs,
        'n_boot': n_boot, 'topks': list(topks),
        'block_sizes': list(block_sizes),
        'n_comparisons': n_comparisons,
        'results': results,
        'comparisons_by_k': comparisons_by_k,
        'holm_global': holm_global,
        'block_sensitivity': bs_sens,
        'stability': stability,
        'calibration': calib,
        'hist_frozen_diagnosis': hf_diag,
        'temporal_scale': temporal_scale,
    }


# ============================================================
# FREEZE / PROSPECTIVE
# ============================================================
def freeze_model(ds, models=(PRIMARY, COMPETITOR), history_start=100,
                 min_train_obs=400, out_dir="absence_results"):
    T = ds.n_contests
    if T - history_start < min_train_obs:
        raise ValueError(
            f"Histórico insuficiente para congelar: T - history_start = "
            f"{T - history_start} < min_train_obs={min_train_obs}.")
    os.makedirs(out_dir, exist_ok=True)
    fe = AbsenceFeatureEngine(ds)
    fingerprint = compute_history_fingerprint(ds)
    payload = {
        'version': VERSION,
        'freeze_timestamp': datetime.now().isoformat(),
        'freeze_concurso': int(ds.concursos[-1]),
        'freeze_cutoff': int(T),
        'n_contests_trained': int(T),
        'history_start': history_start,
        'min_train_obs': min_train_obs,
        'fingerprint': fingerprint,
        'models': {},
    }
    for exp_key in models:
        cfg = EXPERIMENTS[exp_key]
        fidx = [fe.FEATURES.index(f) for f in cfg['features']]
        all_feats = fe.compute_batch(list(range(history_start, T)))[:, :, fidx]
        X_train = all_feats.reshape(-1, len(fidx))
        y_train = ds.absent_mat[history_start:T].reshape(-1).astype(np.int32)
        m = AbsencePredictor()
        m.fit(X_train, y_train)
        payload['models'][exp_key] = {
            'name': cfg['name'], 'feature_names': cfg['features'],
            **m.to_dict()}
        print(f"  ▶ {exp_key} congelado em {T} concursos")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"frozen_v109_7_{ds.last_concurso}_{ts}.json")
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nCongelado: {path}")
    print(f"  fingerprint prefixo: {fingerprint['concursos_sha256'][:16]}...")
    return path, payload


def check_prospective(ds, frozen_path, topks=(4, 5), strict_prefix=True):
    with open(frozen_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    freeze_concurso = payload['freeze_concurso']
    freeze_cutoff = payload['freeze_cutoff']
    history_start = payload.get('history_start', 100)
    stored_fp = payload.get('fingerprint', {})

    prefix_hash_now = _concursos_sha256_prefix(ds, freeze_cutoff)
    prefix_ok = (prefix_hash_now is not None and
                 prefix_hash_now == stored_fp.get('concursos_sha256'))
    if not prefix_ok and strict_prefix:
        raise RuntimeError(
            "[N3] Prefixo histórico divergiu do original. O modelo congelado "
            "não é comparável. Use --no-strict-fingerprint apenas se souber o que "
            "está fazendo.")

    matches = np.where(ds.concursos == freeze_concurso)[0]
    if len(matches) == 0:
        raise ValueError(f"Concurso {freeze_concurso} não encontrado.")
    frozen_idx = int(matches[0]) + 1
    if frozen_idx >= ds.n_contests:
        print(f"\n[PROSPECTIVO] Nenhum concurso novo desde {freeze_concurso}.")
        return None

    fe = AbsenceFeatureEngine(ds)
    results = {}
    for exp_key, mdata in payload['models'].items():
        model = AbsencePredictor.from_dict(mdata)
        fidx = [fe.FEATURES.index(f) for f in mdata['feature_names']]
        all_cutoffs = list(range(history_start, ds.n_contests))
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
                            'features': mdata['feature_names']}

    if results:
        ref_cutoffs = [int(c) for c in next(iter(results.values()))['frozen'][topks[0]]['cutoffs']]
        for name in BASELINES:
            results[name] = {'name': name, 'is_baseline': True,
                             'frozen': _baseline(ds, ref_cutoffs, topks, name)}

    paired = {}
    if results:
        for k in topks:
            pk_hits = np.array(results[PRIMARY]['frozen'][k]['hits'])
            pk_cut = results[PRIMARY]['frozen'][k]['cutoffs']
            for name in BASELINES:
                base_hits = np.array(results[name]['frozen'][k]['hits'])
                base_cut = results[name]['frozen'][k]['cutoffs']
                a, b, _ = paired_by_cutoff(pk_hits, pk_cut, base_hits, base_cut)
                if len(a) < 10:
                    continue
                boot = bootstrap_paired_test(a - b, n_boot=1000)
                if boot:
                    paired[f'k={k}:{PRIMARY}-{name}'] = boot
            c_hits = np.array(results[COMPETITOR]['frozen'][k]['hits'])
            c_cut = results[COMPETITOR]['frozen'][k]['cutoffs']
            a, b, _ = paired_by_cutoff(pk_hits, pk_cut, c_hits, c_cut)
            if len(a) >= 10:
                boot = bootstrap_paired_test(a - b, n_boot=1000)
                if boot:
                    paired[f'k={k}:{PRIMARY}-{COMPETITOR}'] = boot

    return {
        'freeze_concurso': freeze_concurso, 'freeze_cutoff': freeze_cutoff,
        'frozen_idx': frozen_idx, 'n_new': ds.n_contests - frozen_idx,
        'prefix_ok': prefix_ok,
        'results': results, 'paired': paired,
    }


# ============================================================
# N1: BOOTSTRAP TEMPORAL (denominador correto)
# ============================================================
def bootstrap_temporal_probs(train_feats, train_labels, target_feats,
                             n_bootstrap=30, block_size=None, seed=42,
                             verbose=False):
    """
    Reamostra blocos temporais do treino, retreina e tira a média das probs.
    N1: divide por n_valid (não n_bootstrap).
    """
    rng = np.random.default_rng(seed)
    T_train, _, F_dim = train_feats.shape
    if block_size is None:
        block_size = max(10, T_train // 20)
    block_size = min(block_size, T_train - 1)

    probs_accum = np.zeros(25)
    n_valid = 0
    n_rejected = 0

    for _ in range(n_bootstrap):
        n_blocks = (T_train + block_size - 1) // block_size
        starts = rng.integers(0, T_train - block_size + 1, size=n_blocks)
        indices = np.concatenate([np.arange(s, s + block_size) for s in starts])[:T_train]
        X_b = train_feats[indices].reshape(-1, F_dim)
        y_b = train_labels[indices].reshape(-1)
        if y_b.sum() < 5 or (len(y_b) - y_b.sum()) < 5:
            n_rejected += 1
            continue
        m = AbsencePredictor()
        m.fit(X_b, y_b)
        probs_accum += m.predict_proba(target_feats)
        n_valid += 1

    if n_valid == 0:
        raise RuntimeError(
            f"Nenhum bootstrap válido de {n_bootstrap} tentativas "
            f"(rejected={n_rejected}).")

    if verbose:
        print(f"    BOOT: {n_valid} válidos / {n_bootstrap} tentados "
              f"({n_rejected} rejeitados)")
    return {
        'probs': probs_accum / n_valid,
        'n_valid': n_valid,
        'n_rejected': n_rejected,
        'n_requested': n_bootstrap,
    }


# ============================================================
# SUGESTÕES (N2, N3, N7)
# ============================================================
def _generate_candidates_from_ranking(probs, k, top_n=15):
    probs = np.asarray(probs)
    top_idx = np.argsort(-probs)[:min(top_n, len(probs))]
    cands = []
    for combo in combinations(top_idx, k):
        nums = tuple(sorted(int(i + 1) for i in combo))
        # N7: sum_probability e mean_probability, sem produto de marginais
        sum_p = float(sum(probs[i] for i in combo))
        mean_p = float(np.mean([probs[i] for i in combo]))
        cands.append({'numbers': nums,
                      'sum_probability': sum_p,
                      'mean_probability': mean_p,
                      'score': sum_p})  # mantido para compatibilidade
    cands.sort(key=lambda x: -x['score'])
    return cands


def generate_suggestions(ds, frozen_payload, topks=(4, 5), n_bootstrap=30,
                         seed=42, top_n_candidates=15, verbose=True):
    """
    N2: garante 1 sugestão por método (E4, E9, BOOT) para cada k.
    N3: verifica len(suggestions) == len(topks) * 3 ou erro.
    N7: expõe sum_probability e mean_probability; não estima joint.
    """
    T = ds.n_contests
    history_start = frozen_payload.get('history_start', 100)
    if history_start >= T - 5:
        raise ValueError(f"Histórico insuficiente (T={T}, history_start={history_start}).")

    fe = AbsenceFeatureEngine(ds)
    all_cutoffs = list(range(history_start, T + 1))
    all_feats = fe.compute_batch(all_cutoffs)
    target_feats_all = all_feats[-1]  # cutoff=T

    # Predições E4, E9 (modelos congelados)
    predictions = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        mdata = frozen_payload['models'].get(exp_key)
        if not mdata:
            raise ValueError(f"Modelo {exp_key} ausente no congelado.")
        model = AbsencePredictor.from_dict(mdata)
        fidx = [fe.FEATURES.index(f) for f in mdata['feature_names']]
        predictions[exp_key] = model.predict_proba(target_feats_all[:, fidx])

    # BOOT (E4 reamostrado temporalmente)
    fidx_e4 = [fe.FEATURES.index(f) for f in EXPERIMENTS[PRIMARY]['features']]
    train_feats = all_feats[:-1][:, :, fidx_e4]
    train_labels = ds.absent_mat[history_start:T]
    target_feats_e4 = target_feats_all[:, fidx_e4]
    boot_result = bootstrap_temporal_probs(
        train_feats, train_labels, target_feats_e4,
        n_bootstrap=n_bootstrap, seed=seed, verbose=verbose)
    predictions['BOOT'] = boot_result['probs']

    methods = [PRIMARY, COMPETITOR, 'BOOT']
    suggestions = []
    for k in topks:
        per_method = {}
        for method in methods:
            cands = _generate_candidates_from_ranking(
                predictions[method], k, top_n=top_n_candidates)
            if not cands:
                raise RuntimeError(
                    f"[N2] Método {method} não gerou candidatos para k={k}.")
            per_method[method] = cands

        # N2: top-1 de cada método
        picked = {m: per_method[m][0] for m in methods}

        # Diversificação soft (sem substituir método)
        if tuple(sorted(picked[COMPETITOR]['numbers'])) == \
                tuple(sorted(picked[PRIMARY]['numbers'])):
            for c in per_method[COMPETITOR][1:]:
                if tuple(sorted(c['numbers'])) != tuple(sorted(picked[PRIMARY]['numbers'])):
                    picked[COMPETITOR] = c
                    break

        seen = {
            tuple(sorted(picked[PRIMARY]['numbers'])),
            tuple(sorted(picked[COMPETITOR]['numbers'])),
        }
        if tuple(sorted(picked['BOOT']['numbers'])) in seen:
            for c in per_method['BOOT'][1:]:
                if tuple(sorted(c['numbers'])) not in seen:
                    picked['BOOT'] = c
                    break

        for i, method in enumerate(methods):
            s = picked[method]
            s['method'] = method
            s['id'] = f'top{k}_sug{i+1}'
            s['k'] = k
            s['rank'] = i + 1
            # Overlap com sugestões anteriores do mesmo k
            s['overlap_with_prev'] = [
                len(set(s['numbers']) & set(suggestions[-j]['numbers']))
                for j in range(1, i + 1)
            ] if i > 0 else []
            suggestions.append(s)

    expected = len(topks) * 3
    if len(suggestions) != expected:
        raise RuntimeError(
            f"[N3] Esperado {expected} sugestões, gerado {len(suggestions)}.")

    return {
        'generated_at': datetime.now().isoformat(),
        'code_version': VERSION,
        'frozen_at_concurso': frozen_payload.get('freeze_concurso'),
        'frozen_fingerprint': frozen_payload.get('fingerprint'),
        'history_start': history_start,
        'target_concurso': int(ds.last_concurso) + 1,
        'n_bootstrap': n_bootstrap,
        'bootstrap_stats': {
            'n_requested': boot_result['n_requested'],
            'n_valid': boot_result['n_valid'],
            'n_rejected': boot_result['n_rejected'],
        },
        'seed': seed,
        'methods': methods,
        'probability_note': (
            "sum_probability = soma de P(ausente) marginais. "
            "mean_probability = média. "
            "NÃO é probabilidade conjunta (não calculada nesta versão)."
        ),
        'suggestions': suggestions,
    }


def save_suggestions(payload, out_dir="predictions"):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = payload['target_concurso']
    json_path = os.path.join(out_dir, f"suggestions_{target}_{ts}.json")
    csv_path = os.path.join(out_dir, f"suggestions_{target}_{ts}.csv")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['generated_at', 'target_concurso', 'frozen_at_concurso',
                    'id', 'k', 'method', 'rank', 'numbers',
                    'sum_probability', 'mean_probability'])
        for s in payload['suggestions']:
            w.writerow([
                payload['generated_at'], target,
                payload['frozen_at_concurso'],
                s['id'], s['k'], s['method'], s['rank'],
                ';'.join(f'{x:02d}' for x in s['numbers']),
                f"{s['sum_probability']:.4f}",
                f"{s['mean_probability']:.4f}"])
    print(f"\nSugestões salvas:")
    print(f"  {json_path}")
    print(f"  {csv_path}")
    return json_path, csv_path


def check_predictions(saved_path, ds, topks=(4, 5)):
    with open(saved_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    target = payload['target_concurso']
    matches = np.where(ds.concursos == target)[0]
    if len(matches) == 0:
        return {'error': f'Concurso {target} ainda não no CSV.', 'target': target}
    idx = int(matches[0])
    actual_absent = set(np.where(ds.absent_mat[idx] == 1)[0] + 1)

    per = []
    for s in payload['suggestions']:
        predicted = set(s['numbers'])
        hits = len(predicted & actual_absent)
        per.append({
            'id': s['id'], 'k': s['k'], 'method': s['method'],
            'numbers': list(s['numbers']), 'hits': hits,
            'aproveitamento': hits / s['k'],
            'perfect': hits == s['k'],
        })

    summary = {}
    for k in topks:
        k_sugs = [p for p in per if p['k'] == k]
        if not k_sugs:
            continue
        coverage = set()
        for s in payload['suggestions']:
            if s['k'] == k:
                coverage |= set(s['numbers'])
        summary[k] = {
            'n_suggestions': len(k_sugs),
            'methods': [p['method'] for p in k_sugs],
            'mean_hits': float(np.mean([p['hits'] for p in k_sugs])),
            'theo_mean': hypergeom_mean(k),
            'best_hits': int(max(p['hits'] for p in k_sugs)),
            'worst_hits': int(min(p['hits'] for p in k_sugs)),
            'perfect_count': int(sum(1 for p in k_sugs if p['perfect'])),
            'coverage_size': len(coverage),
            'coverage_hits': len(coverage & actual_absent),
            'coverage_theo_hits': len(coverage) * 10 / 25,
        }
    return {'target': target, 'frozen_at': payload['frozen_at_concurso'],
            'per_suggestion': per, 'summary': summary,
            'actual_absent': sorted(actual_absent)}


def check_all_predictions(pred_dir, ds, topks=(4, 5)):
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError(pred_dir)
    files = sorted([f for f in os.listdir(pred_dir)
                    if f.startswith('suggestions_') and f.endswith('.json')])
    print(f"\n[CHECK-ALL] {len(files)} arquivo(s) em {pred_dir}")
    all_results = []
    skipped = []
    for fn in files:
        path = os.path.join(pred_dir, fn)
        try:
            res = check_predictions(path, ds, topks=topks)
        except Exception as e:
            skipped.append({'file': fn, 'reason': str(e)})
            continue
        if 'error' in res:
            skipped.append({'file': fn, 'reason': res['error']})
            continue
        res['file'] = fn
        all_results.append(res)

    aggregate = {}
    for k in topks:
        hits_all = []
        for r in all_results:
            for p in r['per_suggestion']:
                if p['k'] == k:
                    hits_all.append(p['hits'])
        if hits_all:
            aggregate[k] = {
                'n_suggestions': len(hits_all),
                'mean_hits': float(np.mean(hits_all)),
                'theo_mean': hypergeom_mean(k),
                'delta_vs_theo': float(np.mean(hits_all) - hypergeom_mean(k)),
                'best': int(max(hits_all)),
                'worst': int(min(hits_all)),
            }
    return {'evaluated': all_results, 'skipped': skipped,
            'aggregate': aggregate, 'n_files': len(files)}


# ============================================================
# SYNTHETIC TESTS
# ============================================================
def run_synthetic_tests(ds=None, verbose=True):
    results = []

    def _record(name, ok, msg=""):
        results.append({'name': name, 'ok': bool(ok), 'msg': msg})
        if verbose:
            print(f"  {'✔' if ok else '✘'} {name}" + (f" — {msg}" if msg else ""))

    # 1. Persistência
    try:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 3))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int32)
        m = AbsencePredictor(); m.fit(X, y)
        m2 = AbsencePredictor.from_dict(m.to_dict())
        _record('persistence', np.allclose(
            m.predict_proba(X[:20]), m2.predict_proba(X[:20]), atol=1e-10))
    except Exception as e:
        _record('persistence', False, str(e))

    # 2. Recuperação de sinal
    try:
        rng = np.random.default_rng(1)
        n = 3000
        X = rng.normal(size=(n, 2))
        p = 1 / (1 + np.exp(-(2.0 * X[:, 0] - 1.0 * X[:, 1])))
        y = (rng.uniform(size=n) < p).astype(np.int32)
        m = AbsencePredictor(C=10.0); m.fit(X, y)
        coef = (m._model.coef_.flatten() if HAS_SKLEARN and m._model is not None
                else m._w[:-1])
        _record('recovery', coef[0] > 0.5 and coef[1] < -0.3,
                f"coef={coef.round(2).tolist()}")
    except Exception as e:
        _record('recovery', False, str(e))

    # 3. Classe única
    try:
        X = np.random.default_rng(2).normal(size=(100, 3))
        m0 = AbsencePredictor(); m0.fit(X, np.zeros(100))
        m1 = AbsencePredictor(); m1.fit(X, np.ones(100))
        _record('single_class',
                (m0.predict_proba(X[:5]) < 0.01).all() and
                (m1.predict_proba(X[:5]) > 0.99).all())
    except Exception as e:
        _record('single_class', False, str(e))

    # 4. Bootstrap validação
    try:
        rng = np.random.default_rng(3)
        d = rng.normal(size=50)
        try:
            moving_block_sample(d, 0, rng); raised = False
        except ValueError:
            raised = True
        _record('bootstrap_invalid_block', raised)
    except Exception as e:
        _record('bootstrap_invalid_block', False, str(e))

    # 5. N12: inferência reportada (sem forçar "consistent")
    try:
        rng = np.random.default_rng(6)
        d_null = rng.normal(size=300)
        boot = bootstrap_paired_test(d_null, n_boot=500)
        _record('N12_inference_diagnostic_present',
                'inference' in boot and
                'ci_excludes_zero' in boot['inference'] and
                'p_significant' in boot['inference'])
    except Exception as e:
        _record('N12_inference_diagnostic_present', False, str(e))

    # 6. N1: bootstrap temporal divide por n_valid
    try:
        rng = np.random.default_rng(10)
        T_tr, F = 200, 3
        train_feats = rng.normal(size=(T_tr, 25, F))
        train_labels = (rng.uniform(size=(T_tr, 25)) < 0.4).astype(np.int32)
        # Algumas amostras vão ter classe isolada por construção (raro)
        target_feats = rng.normal(size=(25, F))
        res = bootstrap_temporal_probs(
            train_feats, train_labels, target_feats,
            n_bootstrap=10, seed=0)
        # Soma das probs nunca deve ser < 1e-3 (bug antigo dava probs baixíssimas)
        ok = (res['probs'].sum() > 5.0 and res['n_valid'] > 0 and
              res['n_valid'] + res['n_rejected'] == res['n_requested'])
        _record('N1_bootstrap_valid_denominator', ok,
                f"n_valid={res['n_valid']} probs_sum={res['probs'].sum():.2f}")
    except Exception as e:
        _record('N1_bootstrap_valid_denominator', False, str(e))

    # 7. N3: generate_suggestions retorna 6 (ou erro)
    if ds is not None and ds.n_contests > 200:
        try:
            fake_frozen = {
                'freeze_concurso': 999, 'freeze_cutoff': 999,
                'history_start': 100,
                'models': {
                    'E4': {'name': 'freq_10+20+50',
                           'feature_names': ['freq_10', 'freq_20', 'freq_50'],
                           'mu': [0.0, 0.0, 0.0], 'sd': [1.0, 1.0, 1.0],
                           'coef': [0.1, 0.2, 0.3], 'intercept': -0.5,
                           'C': 1.0, 'solver': 'manual', 'library': 'manual'},
                    'E9': {'name': 'freq_interm+tendencia',
                           'feature_names': ['freq_20', 'freq_50', 'freq_100',
                                              'trend_10_20', 'trend_10_50'],
                           'mu': [0.0]*5, 'sd': [1.0]*5,
                           'coef': [0.1, 0.1, 0.1, 0.05, 0.05], 'intercept': -0.3,
                           'C': 1.0, 'solver': 'manual', 'library': 'manual'},
                }
            }
            payload = generate_suggestions(
                ds, fake_frozen, topks=(4, 5), n_bootstrap=3, seed=42,
                top_n_candidates=10, verbose=False)
            n = len(payload['suggestions'])
            methods_per_k = {}
            for s in payload['suggestions']:
                methods_per_k.setdefault(s['k'], set()).add(s['method'])
            ok = (n == 6 and
                  all(m == {PRIMARY, COMPETITOR, 'BOOT'}
                      for m in methods_per_k.values()))
            _record('N2_N3_exactly_six_suggestions', ok,
                    f"n={n} methods_by_k={methods_per_k}")
        except Exception as e:
            _record('N2_N3_exactly_six_suggestions', False, str(e))
    else:
        _record('N2_N3_exactly_six_suggestions', True, "sem dataset; ignorado")

    # 8. N5: loss do NumPy é finita e razoável
    try:
        rng = np.random.default_rng(99)
        n = 500
        X = rng.normal(size=(n, 3))
        p = 1 / (1 + np.exp(-(0.8*X[:,0] - 0.5*X[:,1] + 0.3*X[:,2])))
        y = (rng.uniform(size=n) < p).astype(np.int32)
        m = AbsencePredictor(C=1.0, force_numpy=True, max_iter=2000)
        m.fit(X, y)
        ok = (m._final_loss is not None and np.isfinite(m._final_loss)
              and 0.0 < m._final_loss < 5.0)
        _record('N5_numpy_loss_finite', ok, f"loss={m._final_loss}")
    except Exception as e:
        _record('N5_numpy_loss_finite', False, str(e))

    # 9. N6: format_synthetic_report
    try:
        s = format_synthetic_report(results)
        _record('N6_format_synthetic_report', isinstance(s, str) and len(s) > 0)
    except Exception as e:
        _record('N6_format_synthetic_report', False, str(e))

    # 10. N9: paired_by_cutoff por ID
    try:
        a, b, common = paired_by_cutoff(
            [1, 2, 3, 4], [10, 11, 12, 13],
            [5, 6, 7], [11, 12, 13])
        ok = (list(common) == [11, 12, 13] and
              list(a) == [2, 3, 4] and list(b) == [5, 6, 7])
        _record('N9_paired_by_cutoff', ok)
    except Exception as e:
        _record('N9_paired_by_cutoff', False, str(e))

    # 11. N10: per-dezena Brier
    try:
        probs = np.random.default_rng(0).uniform(size=(50, 25))
        labels = (np.random.default_rng(1).uniform(size=(50, 25)) < 0.4).astype(int)
        per_d = per_dezena_brier(probs, labels)
        per_c = brier_per_cutoff(probs, labels)
        ok = (per_d is not None and len(per_d) == 25 and
              per_c is not None and 'mean' in per_c)
        _record('N10_calibration_breakdown', ok)
    except Exception as e:
        _record('N10_calibration_breakdown', False, str(e))

    all_ok = all(r['ok'] for r in results)
    if verbose:
        print(f"\n  {'✔ Todos os testes passaram' if all_ok else '✘ FALHAS DETECTADAS'}")
    return results


# ============================================================
# RELATÓRIOS
# ============================================================
def _header(title, sub=""):
    lines = ["═" * 108, f"  {title}"]
    if sub:
        lines.append(f"  {sub}")
    lines.append("═" * 108)
    return lines


def format_synthetic_report(results):
    lines = _header("TESTES SINTÉTICOS")
    for r in results:
        lines.append(f"  {'✔' if r['ok'] else '✘'} {r['name']}"
                     + (f" — {r['msg']}" if r['msg'] else ""))
    ok = all(r['ok'] for r in results)
    lines.append(f"\n  {'✔ Todos passaram' if ok else '✘ Falhas detectadas'}")
    return "\n".join(lines)


def format_validation_report(val_res):
    lines = _header(
        "MODO: VALIDAÇÃO (dev+val)",
        f"dev_end={val_res['dev_end']}, val_end={val_res['val_end']}, "
        f"step={val_res['step']}, n_boot={val_res['n_boot']}, "
        f"n_comparisons={val_res['n_comparisons']}")
    ts = val_res['temporal_scale']
    lines.append(
        f"  [N8] cutoffs={ts['n_cutoffs']}, spacing mediana={ts['spacing_median']:.1f}, "
        f"span={ts['total_span_concursos']} concursos")
    lines.append(
        f"  [N8] block_span: {ts['block_span_cutoffs']} cutoffs "
        f"≈ {ts['block_span_concursos']} concursos")
    lines.append("")

    for k in val_res['topks']:
        lines.append(f"\n  ── k={k} ──")
        lines.append(f"  {'Modelo':<14} | {'N':>4} | {'Média':>7} | {'Teo':>5} | "
                     f"{'Δteo':>7} | {'P(H>=3)':>7} | {'P(H==k)':>7} | "
                     f"{'Brier':>7} | {'BSS':>7}")
        lines.append("  " + "─" * 96)
        for name in [PRIMARY, COMPETITOR] + BASELINES:
            m = compute_metrics(val_res['results'][name]['walk_forward'][k], k)
            if m['n'] == 0:
                continue
            br = f"{m.get('brier', float('nan')):.4f}" if m.get('brier') is not None else "   —"
            bs = f"{m.get('bss', float('nan')):+.4f}" if m.get('bss') is not None else "   —"
            lines.append(f"  {name:<14} | {m['n']:>4} | {m['mean']:>7.3f} | "
                         f"{m['theo_mean']:>5.2f} | {m['delta_vs_theo']:>+7.3f} | "
                         f"{m['p_h_ge_3']:>7.3f} | {m['p_perfect']:>7.3f} | "
                         f"{br:>7} | {bs:>7}")

    lines.append(
        f"\n  ── Comparações pareadas (Holm sobre {val_res['n_comparisons']} "
        f"hipóteses, paired por cutoff exato) ──")
    lines.append(f"  {'Comparação':<32} | {'Δ':>8} | {'IC95%':>18} | "
                 f"{'p':>7} | {'p_Holm':>8} | {'viés':>7} | Conc | Rej")
    lines.append("  " + "─" * 118)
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
            conc = "✔" if eff['inference']['agreement'] else "✘"
            lines.append(f"  {cmp['label']:<32} | {dm:>+8.3f} | {ci:>18} | "
                         f"{cmp['p_value']:>7.4f} | "
                         f"{cmp.get('holm_adj', 1.0):>8.4f} | "
                         f"{eff['bias']:>+7.3f} | {conc:>4} | {rej:>3}")

    lines.append("\n  ── Diagnóstico hist_frozen vs PRIMARY ──")
    for k, d in val_res['hist_frozen_diagnosis'].items():
        marker = "⚠" if d['primary_worse'] else " "
        lines.append(f"  k={k}: PRIMARY={d['primary_mean']:.3f} vs "
                     f"hist_frozen={d['hist_frozen_mean']:.3f} "
                     f"Δ={d['delta']:+.3f}{marker}")

    lines.append("\n  ── Estabilidade por metade ──")
    for exp_key in [PRIMARY, COMPETITOR]:
        for k in val_res['topks']:
            stab = val_res['stability'][exp_key][k]
            if not stab:
                continue
            parts = [f"[{s['cutoffs'][0]}-{s['cutoffs'][1]}] "
                     f"média={s['metrics'].get('mean', 0):.3f}" for s in stab]
            lines.append(f"  {exp_key} k={k}: " + " | ".join(parts))

    lines.append("\n  ── Calibração ──")
    for exp_key, cal in val_res['calibration'].items():
        ct = cal['calibration_table']
        lines.append(f"  {exp_key}: ECE={ct['ece']:.4f} (N={ct['n_total']})")
        bp = cal.get('brier_per_cutoff')
        if bp:
            lines.append(f"    Brier por cutoff: mean={bp['mean']:.4f} "
                         f"std={bp['std']:.4f} range=[{bp['min']:.3f},{bp['max']:.3f}]")
    return "\n".join(lines)


def format_frozen_test_report(test_res, topks):
    lines = _header(
        "MODO: TESTE CONGELADO (retrospectivo — CONTAMINADO)",
        f"[{test_res['val_end']}, T)")
    lines.append("  ⚠ Já visto em versões anteriores. Para evidência limpa, use "
                 "--freeze-model + --check-prospective.")
    for k in topks:
        lines.append(f"\n  ── k={k} ──")
        lines.append(f"  {'Modelo':<14} | {'N':>4} | {'Média':>7} | {'Δteo':>7} | "
                     f"{'Brier':>7}")
        lines.append("  " + "─" * 60)
        for name in [PRIMARY, COMPETITOR] + BASELINES:
            if name not in test_res['results']:
                continue
            m = compute_metrics(test_res['results'][name]['frozen'][k], k)
            if m['n'] == 0:
                continue
            br = f"{m.get('brier', float('nan')):.4f}" if m.get('brier') is not None else "   —"
            lines.append(f"  {name:<14} | {m['n']:>4} | {m['mean']:>7.3f} | "
                         f"{m['delta_vs_theo']:>+7.3f} | {br:>7}")
    return "\n".join(lines)


def format_prospective_report(pros_res, topks):
    if pros_res is None:
        return "\n[PROSPECTIVO] Sem concursos novos."
    lines = _header(
        "MODO: PROSPECTIVO (único limpo)",
        f"congelado em {pros_res['freeze_concurso']}, "
        f"{pros_res['n_new']} novo(s) desde índice {pros_res['frozen_idx']}")
    lines.append(f"  fingerprint prefixo: {'✔' if pros_res['prefix_ok'] else '✘'}")
    for k in topks:
        lines.append(f"\n  ── k={k} ──")
        lines.append(f"  {'Modelo':<14} | {'N':>4} | {'Média':>7} | {'Δteo':>7} | "
                     f"{'P(H>=3)':>7} | {'Brier':>7} | {'BSS':>7}")
        lines.append("  " + "─" * 80)
        for exp_key, data in pros_res['results'].items():
            m = compute_metrics(data['frozen'][k], k)
            if m['n'] == 0:
                continue
            br = f"{m.get('brier', float('nan')):.4f}" if m.get('brier') is not None else "   —"
            bs = f"{m.get('bss', float('nan')):+.4f}" if m.get('bss') is not None else "   —"
            lines.append(f"  {exp_key:<14} | {m['n']:>4} | {m['mean']:>7.3f} | "
                         f"{m['delta_vs_theo']:>+7.3f} | {m['p_h_ge_3']:>7.3f} | "
                         f"{br:>7} | {bs:>7}")
    if pros_res.get('paired'):
        lines.append("\n  Comparações pareadas:")
        for label, boot in pros_res['paired'].items():
            conc = "✔" if boot['inference']['agreement'] else "✘"
            lines.append(f"    {label}: Δ={boot['observed_mean']:+.3f} "
                         f"IC=[{boot['ci_lo']:+.3f},{boot['ci_hi']:+.3f}] "
                         f"p={boot['p_value']:.4f} Conc={conc}")
    return "\n".join(lines)


def format_exploration_report(all_results, topks):
    lines = _header("MODO: EXPLORAÇÃO (só dev)")
    lines.append(f"  {'Exp':<5} | {'Nome':<24} |" +
                 "".join(f" k={k} média | Δteo |" for k in topks))
    lines.append("  " + "─" * 84)
    ranked = []
    for key in sorted(all_results.keys()):
        r = all_results[key]
        row = f"  {key:<5} | {r['name']:<24} |"
        score = 0.0
        for k in topks:
            m = compute_metrics(r['walk_forward'][k], k)
            if m['n'] == 0:
                row += "   (n/a)     | (n/a) |"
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


def format_suggestions_report(payload):
    lines = _header(
        "MODO: SUGESTÕES (próximo concurso)",
        f"target={payload['target_concurso']}, "
        f"frozen_at={payload['frozen_at_concurso']}")
    lines.append(f"  Gerado em {payload['generated_at']}")
    bs = payload.get('bootstrap_stats', {})
    lines.append(
        f"  Bootstrap: {bs.get('n_valid', '?')} válidos / "
        f"{bs.get('n_requested', '?')} tentados "
        f"({bs.get('n_rejected', '?')} rejeitados), seed={payload['seed']}")
    lines.append(f"  Nota: {payload.get('probability_note', '')}")

    for k in (4, 5):
        sugs = [s for s in payload['suggestions'] if s['k'] == k]
        if not sugs:
            continue
        lines.append(f"\n  ── Top-{k} ({len(sugs)} sugestões) ──")
        lines.append(f"  {'ID':<12} | {'Método':<6} | {'Dezenas':<24} | "
                     f"{'sum_P':>6} | {'mean_P':>7} | overlap")
        lines.append("  " + "─" * 90)
        for s in sugs:
            nums = '-'.join(f"{x:02d}" for x in s['numbers'])
            ov = ','.join(str(x) for x in s.get('overlap_with_prev', [])) or "—"
            lines.append(
                f"  {s['id']:<12} | {s['method']:<6} | {nums:<24} | "
                f"{s['sum_probability']:>6.2f} | {s['mean_probability']:>7.3f} | {ov}")
    lines.append("\n  ⚠ Guarde o JSON+CSV antes do sorteio. Não edite o arquivo.")
    return "\n".join(lines)


def format_check_report(res, topks):
    if 'error' in res:
        return f"\n[CHECK] {res['error']}"
    lines = _header(
        "MODO: CHECAGEM DE SUGESTÕES",
        f"target={res['target']}, frozen_at={res['frozen_at']}")
    actual = ', '.join(f"{x:02d}" for x in res['actual_absent'])
    lines.append(f"  Ausentes reais: {actual}")
    for k in topks:
        sugs = [p for p in res['per_suggestion'] if p['k'] == k]
        if not sugs:
            continue
        summ = res['summary'][k]
        lines.append(f"\n  ── Top-{k} ──")
        for p in sugs:
            nums = '-'.join(f"{x:02d}" for x in p['numbers'])
            mark = "★" if p['perfect'] else " "
            lines.append(
                f"  {p['id']:<12} [{p['method']:<4}] {nums:<24} "
                f"hits={p['hits']}/{k} aprox={100*p['aproveitamento']:.0f}% {mark}")
        lines.append(
            f"  Agregado: média={summ['mean_hits']:.3f} "
            f"(teo {summ['theo_mean']:.3f}, Δ={summ['mean_hits']-summ['theo_mean']:+.3f}), "
            f"melhor={summ['best_hits']}, pior={summ['worst_hits']}, "
            f"perfeitos={summ['perfect_count']}")
        lines.append(
            f"  Cobertura ({summ['coverage_size']} dezenas): "
            f"{summ['coverage_hits']} ausentes reais "
            f"(teo {summ['coverage_theo_hits']:.2f})")
    return "\n".join(lines)


def format_check_all_report(res, topks):
    lines = _header("MODO: CHECAGEM AGREGADA")
    lines.append(f"  Arquivos: {res['n_files']} | avaliados: {len(res['evaluated'])} "
                 f"| ignorados: {len(res['skipped'])}")
    if res['skipped']:
        for s in res['skipped'][:5]:
            lines.append(f"    {s['file']}: {s['reason']}")
    for k in topks:
        agg = res['aggregate'].get(k)
        if not agg:
            continue
        lines.append(f"\n  ── k={k} (N={agg['n_suggestions']}) ──")
        lines.append(f"  Média={agg['mean_hits']:.3f} "
                     f"(teo {agg['theo_mean']:.3f}, Δ={agg['delta_vs_theo']:+.3f}) | "
                     f"melhor={agg['best']} pior={agg['worst']}")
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


def export_results(ds, payload, tag="v109_7", out_dir="absence_results"):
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
def run_exploration(ds, dev_end, step=10, history_start=100,
                    min_train_obs=400, topks=(4, 5)):
    print(f"\n[EXPLORAÇÃO] start={history_start + min_train_obs}, end={dev_end}, step={step}")
    fe = AbsenceFeatureEngine(ds)
    all_results = {}
    for key in sorted(EXPERIMENTS.keys()):
        cfg = EXPERIMENTS[key]
        print(f"  ▶ {key} ({cfg['name']})...")
        wf = walk_forward_evaluate(
            ds, fe, cfg['features'], history_start=history_start,
            min_train_obs=min_train_obs, step=step, topks=topks,
            start=history_start + min_train_obs, end=dev_end)
        all_results[key] = {'name': cfg['name'], 'features': cfg['features'],
                            'walk_forward': wf}
    return all_results


def run_frozen_test(ds, val_end, history_start=100, min_train_obs=400, topks=(4, 5)):
    T = ds.n_contests
    print(f"\n[TESTE CONGELADO] treino=[{history_start},{val_end}), teste=[{val_end},{T})")
    fe = AbsenceFeatureEngine(ds)
    results = {}
    for exp_key in [PRIMARY, COMPETITOR]:
        cfg = EXPERIMENTS[exp_key]
        print(f"  ▶ {exp_key} ({cfg['name']})...")
        fr = frozen_holdout_evaluate(
            ds, fe, cfg['features'], split=val_end, topks=topks,
            history_start=history_start, min_train_obs=min_train_obs)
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
    print("=" * 108)
    print(f"  LOTOFÁCIL — ABSENCE INTELLIGENCE v{VERSION}")
    print(f"  Concursos: {ds.n_contests} | Último: {ds.last_concurso} ({ds.last_data})")
    print(f"  Preditor: {'sklearn' if HAS_SKLEARN else 'numpy GD'}")
    print(f"  Splits: dev_end={dev_end} | val_end={val_end} | test=[{val_end}, T)")
    print(f"  Candidatos: {PRIMARY} (principal), {COMPETITOR} (concorrente)")
    print(f"  ⚠ Test retrospectivo contaminado.")
    print(f"  ⚠ Teste limpo: --freeze-model + --check-prospective / -predictions.")
    print("=" * 108)


def main():
    parser = argparse.ArgumentParser(description=f"Absence Intelligence {VERSION}")
    parser.add_argument('csv', nargs='?')
    # Modos
    parser.add_argument('--exploration', action='store_true')
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--freeze-model', action='store_true')
    parser.add_argument('--check-prospective', type=str, default=None)
    parser.add_argument('--no-strict-fingerprint', action='store_true')
    parser.add_argument('--synthetic-tests', action='store_true')
    parser.add_argument('--generate-predictions', action='store_true')
    parser.add_argument('--check-predictions', type=str, default=None)
    parser.add_argument('--check-all', type=str, default=None)
    parser.add_argument('--frozen', type=str, default=None)
    parser.add_argument('--train-now', action='store_true')
    parser.add_argument('--pred-out-dir', type=str, default="predictions")
    parser.add_argument('--n-bootstrap-suggestions', type=int, default=30)
    parser.add_argument('--suggestions-seed', type=int, default=42)
    parser.add_argument('--top-n-candidates', type=int, default=15)
    # Numéricos
    parser.add_argument('--step', type=int, default=10)
    parser.add_argument('--history-start', type=int, default=100)
    parser.add_argument('--min-train-obs', type=int, default=400)
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--topk', type=str, default='4,5')
    parser.add_argument('--dev-frac', type=float, default=0.70)
    parser.add_argument('--val-frac', type=float, default=0.15)
    parser.add_argument('--block-sizes', type=str, default='10,20,30')
    parser.add_argument('--no-leak-test', action='store_true')
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()

    # Validações
    topks = tuple(int(x) for x in args.topk.split(',') if x.strip().isdigit()) or (4, 5)
    if any(k < 1 or k > 10 for k in topks):
        raise ValueError("--topk em [1, 10].")
    if args.step <= 0:
        raise ValueError("--step > 0.")
    if args.n_boot < 200:
        raise ValueError("--n-boot >= 200.")
    if args.n_bootstrap_suggestions < 5:
        raise ValueError("--n-bootstrap-suggestions >= 5.")
    if not (0.5 <= args.dev_frac < 1.0) or not (0.0 <= args.val_frac < 1.0):
        raise ValueError("--dev-frac em [0.5,1), --val-frac em [0,1).")
    if args.dev_frac + args.val_frac >= 1.0:
        raise ValueError("--dev-frac + --val-frac < 1.0.")
    block_sizes = tuple(int(x) for x in args.block_sizes.split(',') if x.strip().isdigit())
    if not block_sizes:
        block_sizes = DEFAULT_BLOCK_SIZES
    if any(bs < 2 for bs in block_sizes):
        raise ValueError("--block-sizes >= 2.")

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
    min_train_cutoff = args.history_start + args.min_train_obs
    if not (args.history_start < min_train_cutoff < dev_end < val_end < T):
        raise ValueError(
            f"Splits inconsistentes: history_start={args.history_start}, "
            f"min_train_cutoff={min_train_cutoff}, dev_end={dev_end}, "
            f"val_end={val_end}, T={T}.")

    print_header(ds, dev_end, val_end)

    if not args.no_leak_test and not any([
            args.check_prospective, args.freeze_model,
            args.generate_predictions, args.check_predictions, args.check_all]):
        print("\n[LEAK TEST]")
        if not run_leak_tests(ds):
            raise RuntimeError("Vazamento detectado.")

    # Modos M
    if args.generate_predictions:
        if args.frozen:
            with open(args.frozen, 'r', encoding='utf-8') as f:
                frozen = json.load(f)
        elif args.train_now:
            print("\n[TRAIN-NOW] Congelando agora...")
            _, frozen = freeze_model(
                ds, history_start=args.history_start,
                min_train_obs=args.min_train_obs,
                out_dir=args.pred_out_dir)
        else:
            raise ValueError("Use --frozen <path> ou --train-now.")

        print(f"\n[GERAR SUGESTÕES] target={ds.last_concurso+1}, "
              f"frozen_at={frozen.get('freeze_concurso')}, "
              f"n_bootstrap={args.n_bootstrap_suggestions}")
        payload = generate_suggestions(
            ds, frozen, topks=topks, n_bootstrap=args.n_bootstrap_suggestions,
            seed=args.suggestions_seed, top_n_candidates=args.top_n_candidates)
        print(format_suggestions_report(payload))
        save_suggestions(payload, out_dir=args.pred_out_dir)
        return

    if args.check_predictions:
        res = check_predictions(args.check_predictions, ds, topks=topks)
        print(format_check_report(res, topks))
        return

    if args.check_all:
        res = check_all_predictions(args.check_all, ds, topks=topks)
        print(format_check_all_report(res, topks))
        return

    if args.check_prospective:
        pros = check_prospective(ds, args.check_prospective, topks=topks,
                                 strict_prefix=not args.no_strict_fingerprint)
        print(format_prospective_report(pros, topks))
        return

    if args.freeze_model:
        freeze_model(ds, history_start=args.history_start,
                     min_train_obs=args.min_train_obs)
        return

    # Modos existentes
    if not (args.exploration or args.validation or args.test or args.all):
        args.validation = True
        args.test = True

    expl = val = tst = None
    if args.exploration or args.all:
        print("\n[EXPLORAÇÃO EM DEV]")
        expl = run_exploration(
            ds, dev_end, step=args.step, history_start=args.history_start,
            min_train_obs=args.min_train_obs, topks=topks)
        print("\n" + format_exploration_report(expl, topks))

    if args.validation or args.all:
        val = run_validation(
            ds, dev_end, val_end, step=args.step,
            history_start=args.history_start,
            min_train_obs=args.min_train_obs,
            n_boot=args.n_boot, topks=topks, block_sizes=block_sizes)
        print("\n" + format_validation_report(val))

    if args.test or args.all:
        tst = run_frozen_test(
            ds, val_end, history_start=args.history_start,
            min_train_obs=args.min_train_obs, topks=topks)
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
                'history_start': args.history_start,
                'min_train_obs': args.min_train_obs,
                'primary': PRIMARY, 'competitor': COMPETITOR,
                'fingerprint': compute_history_fingerprint(ds),
                'contamination_warning':
                    "Test retrospectivo visto em versões anteriores. "
                    "Único teste limpo: --generate-predictions + "
                    "--check-predictions em concursos futuros.",
            },
            'exploration': expl,
            'validation': val,
            'frozen_test': tst,
        })


if __name__ == '__main__':
    main()

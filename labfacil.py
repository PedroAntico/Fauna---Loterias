#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — LABORATÓRIO ESTATÍSTICO E DE BACKTEST  v3.0.0

EVOLUÇÃO v2.0.0 → v3.0.0:
  ✅ PATCH 1.1  CombinationDelayAnalyzer usa CONCURSO REAL (não índice do CSV)
  ✅ PATCH 1.2  Deduplicação obrigatória (bloqueia se dezenas divergirem)
  ✅ PATCH 1.3  prize_mode='historical' NUNCA cai para simulado
                 (levantamento de MissingPrizeError; concurso excluído)
  ✅ PATCH 1.4  Teste bilateral + IC bilateral alinhados
  ✅ NOVO       AdaptiveStructuralProfile (fixas/semifixas/excluídas/faixas
                 + janelas recent/weighted/full/manual + distance/passes)
  ✅ NOVO       FixedNumberAnalyzer (fixas × estrutura condicional)
  ✅ NOVO       StructuralPatternAnalyzer (runs, finais, distâncias, repetições)
  ✅ NOVO       AdaptiveGameScorer (pontua candidatos por distância)
  ✅ NOVO       Menu 9/10/11 + _run_adaptive_backtest walk-forward

AVISO MATEMÁTICO:
  Atraso NÃO é previsão. P(k-comb) = C(25-k,15-k)/C(25,15) é constante
  em sorteio justo. Intervalo atual é CENSURADO (em andamento) e não
  entra em média/desvio dos intervalos concluídos.
"""

import os
import sys
import csv
import time
import math
import random
import warnings
import importlib
import inspect
from collections import defaultdict
from itertools import combinations
from math import comb
from datetime import datetime

import numpy as np
from scipy.stats import norm as _norm, ttest_rel

warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')

# ============================================================
# CONSTANTES
# ============================================================
VERSION = "3.0.0"

PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23}
MOLDURA = {1, 2, 3, 4, 5, 6, 10, 11, 15, 16, 20, 21, 22, 23, 24, 25}
CENTRO = {7, 8, 9, 12, 13, 14, 17, 18, 19}
FIBONACCI = {1, 2, 3, 5, 8, 13, 21}
GRUPOS = {
    'G1': set(range(1, 6)),
    'G2': set(range(6, 11)),
    'G3': set(range(11, 16)),
    'G4': set(range(16, 21)),
    'G5': set(range(21, 26)),
}

SIMULATED_PRIZE_TABLE = {11: 6.0, 12: 12.0, 13: 30.0, 14: 1500.0, 15: 1800000.0}
SIMULATED_CUSTO = 3.5

CSV_RESULTS = 'resultados_lotofacil.csv'
CSV_PRIZES  = 'premios_lotofacil.csv'

_ANALYZER_CACHE = {}


class MissingPrizeError(Exception):
    pass


# ============================================================
# 0. CARREGAMENTO, DEDUPLICAÇÃO E VALIDAÇÃO
# ============================================================
def _try_parse_date(s):
    for fmt in ('%d/%m/%Y', '%Y-%m-%d', '%d-%m-%Y', '%Y/%m/%d'):
        try:
            return datetime.strptime(s.strip(), fmt)
        except Exception:
            continue
    return None


def load_all_contests(csv_file=CSV_RESULTS, verbose=True):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, csv_file)
    if not os.path.exists(path):
        print(f"❌ Arquivo não encontrado: {path}")
        return None

    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    delim = ';'
    for d in (';', ',', '\t'):
        if d in text.split('\n')[0]:
            delim = d
            break

    rows = list(csv.reader(text.splitlines(), delimiter=delim))
    if not rows:
        return []

    header_skipped = False
    if rows and not rows[0][0].strip().isdigit():
        rows = rows[1:]
        header_skipped = True

    contests = []
    rejected = []
    for i, row in enumerate(rows, start=2):
        if not row or len(row) < 17:
            rejected.append((i, 'colunas insuficientes'))
            continue
        try:
            concurso = int(row[0])
            data = row[1].strip()
            dz = [int(x.strip()) for x in row[2:17] if x.strip()]
        except Exception:
            rejected.append((i, 'parse falhou'))
            continue
        if len(dz) != 15 or len(set(dz)) != 15:
            rejected.append((i, f'{len(dz)} dezenas / {len(set(dz))} únicas'))
            continue
        if any(x < 1 or x > 25 for x in dz):
            rejected.append((i, 'dezena fora de 1..25'))
            continue
        contests.append({'concurso': concurso, 'data': data,
                         'dezenas': sorted(dz)})

    contests.sort(key=lambda x: x['concurso'])
    if verbose:
        print(f"✅ {len(contests)} concursos carregados"
              + (" (header auto-detectado)" if header_skipped else ""))
        if rejected:
            print(f"   {len(rejected)} linhas rejeitadas — exemplos:")
            for ln, why in rejected[:5]:
                print(f"     linha {ln}: {why}")
        if contests:
            print(f"   Primeiro: {contests[0]['concurso']} ({contests[0]['data']})")
            print(f"   Último:   {contests[-1]['concurso']} ({contests[-1]['data']})")
    return contests


def dedupe_contests(contests):
    """
    PATCH 1.2: deduplica por concurso.
    - Idêntico → descarta silenciosamente.
    - Divergente → ValueError (erro bloqueante).
    """
    by_conc = {}
    conflicts = []
    for c in contests:
        n = c['concurso']
        if n in by_conc:
            if by_conc[n]['dezenas'] != c['dezenas']:
                conflicts.append(n)
        else:
            by_conc[n] = c
    if conflicts:
        raise ValueError(
            f"Concursos duplicados com dezenas DIFERENTES: "
            f"{conflicts[:10]}{' ...' if len(conflicts) > 10 else ''}")
    return [by_conc[k] for k in sorted(by_conc)]


def validate_contests(contests):
    res = {'blocking': [], 'warnings': []}
    if not contests:
        res['blocking'].append('Histórico vazio')
        return res

    seen = {}
    for c in contests:
        cc = c['concurso']
        if cc in seen:
            if seen[cc] != c['dezenas']:
                res['blocking'].append(
                    f"Concurso {cc} duplicado com dezenas diferentes")
            else:
                res['blocking'].append(
                    f"Concurso {cc} duplicado idêntico (deveria ter sido removido)")
        seen[cc] = c['dezenas']

    concursos = [c['concurso'] for c in contests]
    for a, b in zip(concursos[:-1], concursos[1:]):
        if b <= a:
            res['blocking'].append(f"Ordem não-crescente: {a} → {b}")
        elif b - a > 1:
            res['warnings'].append(f"Gap: {b - a - 1} concursos entre {a} e {b}")

    bad_dates = 0
    dates = []
    for c in contests:
        d = _try_parse_date(c['data'])
        dates.append(d)
        if d is None:
            bad_dates += 1
    if bad_dates:
        res['warnings'].append(f"{bad_dates} datas inválidas/não reconhecidas")

    valid_dates = [(c['concurso'], d) for c, d in zip(contests, dates)
                   if d is not None]
    inversions = 0
    for (_, d1), (_, d2) in zip(valid_dates[:-1], valid_dates[1:]):
        if d2 < d1:
            inversions += 1
    if inversions:
        res['warnings'].append(
            f"{inversions} inversões data↔concurso — suspeitar do CSV")

    return res


def load_historical_prizes(csv_file=CSV_PRIZES, verbose=True):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, csv_file)
    if not os.path.exists(path):
        return None
    table = {}
    with open(path, 'r', encoding='utf-8') as f:
        rows = list(csv.reader(f, delimiter=';'))
    if rows and not rows[0][0].strip().isdigit():
        rows = rows[1:]
    for row in rows:
        try:
            conc = int(row[0])
            prizes = {11: float(row[1]), 12: float(row[2]),
                      13: float(row[3]), 14: float(row[4]),
                      15: float(row[5])}
            custo = float(row[6]) if len(row) > 6 else SIMULATED_CUSTO
            table[conc] = {'prizes': prizes, 'custo': custo}
        except Exception:
            continue
    if verbose:
        print(f"💵 Prêmios históricos carregados: {len(table)} concursos")
    return table if table else None


# ============================================================
# 1. COMBINATÓRIA — ATRASO (PATCH 1.1: usa CONCURSO real)
# ============================================================
class CombinationDelayAnalyzer:
    """
    Atraso por k-subconjunto. Mede distância em CONCURSOS reais,
    não em linhas do CSV. Gaps concluídos entram em μ/σ; atraso atual
    é intervalo CENSURADO (em andamento).
    """
    NAMES = {3: 'TRINCAS', 4: 'QUADRAS', 5: 'QUINAS', 6: 'SENAS'}

    def __init__(self, contests, k=3):
        assert 3 <= k <= 6
        assert contests, "histórico vazio"
        self.k = k
        self.contests = contests
        self.n_contests = len(contests)
        self.last_concurso = contests[-1]['concurso']
        self.p_theoretical = comb(25 - k, 15 - k) / comb(25, 15)
        self.expected_gap = 1.0 / self.p_theoretical
        self.stats = {}
        t0 = time.time()
        self._fit()
        self.fit_time = time.time() - t0

    def _fit(self):
        stats = self.stats
        k = self.k
        for c in self.contests:
            conc = c['concurso']
            dz = sorted(c['dezenas'])
            for combo in combinations(dz, k):
                s = stats.get(combo)
                if s is None:
                    stats[combo] = {
                        'count': 1,
                        'first_conc': conc,
                        'last_conc': conc,
                        'max_gap': 0,
                        'gap_count': 0,
                        'mean_gap': 0.0,
                        'M2': 0.0,
                    }
                else:
                    gap = conc - s['last_conc']  # concursos reais
                    s['count'] += 1
                    s['gap_count'] += 1
                    gc = s['gap_count']
                    delta = gap - s['mean_gap']
                    s['mean_gap'] += delta / gc
                    s['M2'] += delta * (gap - s['mean_gap'])
                    if gap > s['max_gap']:
                        s['max_gap'] = gap
                    s['last_conc'] = conc

    def current_delay(self, s):
        return self.last_concurso - s['last_conc']

    def std_gap(self, s):
        if s['gap_count'] < 2:
            return None
        return (s['M2'] / (s['gap_count'] - 1)) ** 0.5

    def z_score(self, s):
        sd = self.std_gap(s)
        if sd is None or sd == 0:
            return None
        return (self.current_delay(s) - s['mean_gap']) / sd

    def percentile_normal_approx(self, s):
        z = self.z_score(s)
        if z is None:
            return None
        return float(_norm.cdf(z) * 100)

    def excess_ratio(self, s):
        return self.current_delay(s) / max(1, s['max_gap'])

    def empirical_percentile(self, combo):
        combo_set = set(combo)
        appearances = [c['concurso'] for c in self.contests
                       if combo_set <= set(c['dezenas'])]
        if len(appearances) < 2:
            return None, 0
        gaps = [appearances[i+1] - appearances[i]
                for i in range(len(appearances) - 1)]
        if len(gaps) < 5:
            return None, len(gaps)
        current = self.last_concurso - appearances[-1]
        count_le = sum(1 for g in gaps if g <= current)
        return count_le / len(gaps) * 100.0, len(gaps)

    def rank(self, method='z_score', top_n=20, min_count=2):
        rows = []
        for combo, s in self.stats.items():
            if s['count'] < min_count:
                continue
            if method == 'z_score':
                score = self.z_score(s)
            elif method == 'delay':
                score = self.current_delay(s)
            elif method == 'excess':
                score = self.excess_ratio(s)
            elif method == 'mean_ratio':
                score = (self.current_delay(s) / s['mean_gap']
                         if s['mean_gap'] > 0 else None)
            else:
                raise ValueError(f"method inválido: {method}")
            if score is None:
                continue
            rows.append((score, combo, s))
        rows.sort(key=lambda r: r[0], reverse=True)

        out = []
        for score, combo, s in rows[:top_n]:
            emp, n_gaps = self.empirical_percentile(combo)
            out.append({
                'score': float(score), 'combo': combo, 'stats': s,
                'empirical_percentile': emp, 'n_gaps_used': n_gaps,
            })
        return out

    def summary(self):
        total = comb(25, self.k)
        return {
            'k': self.k, 'total_possible': total,
            'appeared_at_least_once': len(self.stats),
            'never_appeared': total - len(self.stats),
            'p_theoretical': self.p_theoretical,
            'expected_gap': self.expected_gap,
            'n_contests': self.n_contests,
            'last_concurso': self.last_concurso,
            'fit_time': self.fit_time,
        }


def get_analyzer(contests, k):
    key = (k, len(contests), contests[-1]['concurso'] if contests else None)
    if key not in _ANALYZER_CACHE:
        _ANALYZER_CACHE[key] = CombinationDelayAnalyzer(contests, k=k)
    return _ANALYZER_CACHE[key]


def print_delay_ranking(analyzer, contests, method='z_score',
                        top_n=15, min_count=2):
    print(f"\n{'='*100}")
    print(f"📊 {CombinationDelayAnalyzer.NAMES[analyzer.k]} "
          f"(k={analyzer.k}) | ranking={method}")
    print(f"{'='*100}")

    summ = analyzer.summary()
    print(f"   Universo C(25,{analyzer.k}) = {summ['total_possible']:,}  |  "
          f"vistas≥1x = {summ['appeared_at_least_once']:,}  |  "
          f"nunca = {summ['never_appeared']:,}")
    print(f"   P(aparecer/concurso) = {summ['p_theoretical']*100:.3f}%  |  "
          f"intervalo esperado = {summ['expected_gap']:.2f}")

    rows = analyzer.rank(method=method, top_n=top_n, min_count=min_count)
    if not rows:
        print(f"\n   ⚠️  Nenhuma combinação com count ≥ {min_count}.")
        return []

    print(f"\n   {'#':>3} │ {'Combinação':<22} │ {'Últ.Conc':>8} │ "
          f"{'Atraso*':>7} │ {'μ(gap)':>6} │ {'σ':>5} │ {'Máx':>4} │ "
          f"{'N':>5} │ {'z':>6} │ {'%ileN':>5} │ {'%ileEmp':>7} │ {'nGaps':>5}")
    print("   " + "─" * 108)

    out = []
    for i, r in enumerate(rows, 1):
        s = r['stats']
        combo_str = '-'.join(f"{x:02d}" for x in r['combo'])
        sd = analyzer.std_gap(s)
        z = analyzer.z_score(s)
        pn = analyzer.percentile_normal_approx(s)
        pe = r['empirical_percentile']
        print(f"   {i:>3} │ {combo_str:<22} │ {s['last_conc']:>8} │ "
              f"{analyzer.current_delay(s):>7} │ "
              f"{s['mean_gap']:>6.2f} │ "
              f"{(f'{sd:.2f}' if sd is not None else '—'):>5} │ "
              f"{s['max_gap']:>4} │ {s['count']:>5} │ "
              f"{(f'{z:.2f}' if z is not None else '—'):>6} │ "
              f"{(f'{pn:.0f}' if pn is not None else '—'):>5} │ "
              f"{(f'{pe:.0f}' if pe is not None else '—'):>7} │ "
              f"{r['n_gaps_used']:>5}")
        out.append({
            'rank': i, 'k': analyzer.k, 'combo': combo_str,
            'last_concurso': s['last_conc'],
            'current_delay': analyzer.current_delay(s),
            'mean_gap': s['mean_gap'], 'std_gap': sd,
            'max_gap': s['max_gap'], 'count': s['count'],
            'z_score': z, 'percentile_normal': pn,
            'empirical_percentile': pe,
            'n_gaps_used': r['n_gaps_used'],
            'excess_ratio': analyzer.excess_ratio(s),
            'method': method,
        })
    print(f"\n   * Atraso atual é intervalo EM ANDAMENTO — NÃO entra em μ/σ.")
    print(f"   * %ileEmp = fração de gaps CONCLUÍDOS ≤ atraso atual.")
    print(f"   * %ileN   = aproximação normal (pode enganar em caudas).")
    return out


def combinatorial_analysis(contests, ks=(3, 4, 5, 6), method='z_score',
                           top_n=15, min_count=2, verbose=True):
    all_rows = []
    for k in ks:
        if verbose:
            print(f"\n⏳ Indexando k={k}...")
        an = get_analyzer(contests, k)
        rows = print_delay_ranking(an, contests, method=method,
                                   top_n=top_n, min_count=min_count)
        all_rows.extend(rows)
    return all_rows


# ============================================================
# 2. ESTRUTURAL
# ============================================================
def _struct_features(dz):
    d = sorted(dz)
    pares = sum(1 for x in d if x % 2 == 0)
    primos = sum(1 for x in d if x in PRIMES)
    moldura = sum(1 for x in d if x in MOLDURA)
    fibo = sum(1 for x in d if x in FIBONACCI)
    grupos_vec = [sum(1 for x in d if x in GRUPOS[g])
                  for g in ('G1', 'G2', 'G3', 'G4', 'G5')]
    return {
        'pares': pares, 'impares': 15 - pares,
        'primos': primos, 'moldura': moldura, 'centro': 15 - moldura,
        'fibo': fibo, 'soma': sum(d), 'amplitude': d[-1] - d[0],
        'grupos_vec': grupos_vec,
    }


class StructuralAnalyzer:
    def __init__(self, contests):
        self.contests = contests
        self.feats = [_struct_features(c['dezenas']) for c in contests]

    def _dist(self, key):
        return np.array([f[key] for f in self.feats], dtype=int)

    def _config_freq(self, key):
        c = defaultdict(int)
        for f in self.feats:
            c[f[key]] += 1
        n = len(self.feats)
        return {k: (v, v / n) for k, v in sorted(c.items())}

    def summary(self, window=20):
        if not self.feats:
            return None
        window = max(1, min(window, len(self.feats)))
        recent = self.feats[-window:]
        out = {'n_total': len(self.contests), 'n_recent': len(recent),
               'window': window}
        for key in ('pares', 'primos', 'moldura', 'fibo', 'soma', 'amplitude'):
            hist = self._dist(key)
            rec = np.array([f[key] for f in recent], dtype=int)
            out[key] = {
                'hist_mean': float(hist.mean()),
                'hist_std': float(hist.std(ddof=0)),
                'hist_p25': int(np.percentile(hist, 25)),
                'hist_p50': int(np.percentile(hist, 50)),
                'hist_p75': int(np.percentile(hist, 75)),
                'hist_p95': int(np.percentile(hist, 95)),
                'rec_mean': float(rec.mean()),
                'rec_min': int(rec.min()),
                'rec_max': int(rec.max()),
                'config_freq': self._config_freq(key),
            }
        return out

    def print_report(self, window=20):
        s = self.summary(window=window)
        if s is None:
            print("   (sem dados)")
            return
        print(f"\n{'='*100}")
        print(f"📐 ANÁLISE ESTRUTURAL (janela recente = {s['n_recent']})")
        print(f"{'='*100}")
        for key, name in [('pares', 'Pares'), ('primos', 'Primos'),
                          ('moldura', 'Moldura'), ('fibo', 'Fibonacci'),
                          ('soma', 'Soma'), ('amplitude', 'Amplitude')]:
            d = s[key]
            print(f"\n   {name}")
            print(f"     Histórico: μ={d['hist_mean']:.2f}  σ={d['hist_std']:.2f}  "
                  f"P25={d['hist_p25']}  P50={d['hist_p50']}  "
                  f"P75={d['hist_p75']}  P95={d['hist_p95']}")
            print(f"     Recente:   μ={d['rec_mean']:.2f}  "
                  f"[{d['rec_min']}..{d['rec_max']}]")
            top = sorted(d['config_freq'].items(),
                         key=lambda kv: kv[1][1], reverse=True)[:5]
            print("     Top configs: " +
                  "  ".join(f"{k}:{v[1]*100:.1f}%" for k, v in top))


# ============================================================
# 3. CICLOS E GRUPOS (máquina de 3 estados)
# ============================================================
class CycleAnalyzer:
    def __init__(self, contests):
        self.contests = contests

    def group_coverage_cycles(self):
        out = {}
        for gname, gset in GRUPOS.items():
            cycles = []
            seen = set()
            partial_start = None
            last_complete_idx = None

            for idx, c in enumerate(self.contests):
                present = gset & set(c['dezenas'])
                if present:
                    if partial_start is None:
                        partial_start = idx
                    seen |= present
                    if seen >= gset:
                        cycles.append(idx - partial_start + 1)
                        seen = set()
                        partial_start = None
                        last_complete_idx = idx

            if partial_start is not None:
                state = 'in_progress'
                current_partial = len(self.contests) - partial_start
                current_seen = sorted(seen)
                missing = sorted(gset - seen)
            else:
                state = ('not_started' if last_complete_idx is None
                         else 'completed')
                current_partial = 0
                current_seen = []
                missing = sorted(gset)

            concursos_desde_ultima = (
                len(self.contests) - 1 - last_complete_idx
                if last_complete_idx is not None else None)

            out[gname] = {
                'state': state, 'cycles': cycles,
                'n_cycles': len(cycles),
                'mean': float(np.mean(cycles)) if cycles else None,
                'median': float(np.median(cycles)) if cycles else None,
                'max': int(max(cycles)) if cycles else None,
                'min': int(min(cycles)) if cycles else None,
                'last_complete_idx': last_complete_idx,
                'concursos_desde_ultima_completa': concursos_desde_ultima,
                'current_partial': current_partial,
                'current_seen': current_seen,
                'missing': missing,
            }
        return out

    def structural_config_recurrence(self):
        c = defaultdict(int)
        for cont in self.contests:
            v = tuple(_struct_features(cont['dezenas'])['grupos_vec'])
            c[v] += 1
        n = len(self.contests)
        top = sorted(c.items(), key=lambda kv: kv[1], reverse=True)[:15]
        return {'n_configs': len(c), 'total': n,
                'top': [(k, v, v / n) for k, v in top]}

    def dezena_gaps(self):
        out = {}
        for d in range(1, 26):
            appearances = [c['concurso'] for c in self.contests
                           if d in c['dezenas']]
            gaps = [appearances[i+1] - appearances[i]
                    for i in range(len(appearances) - 1)]
            last = appearances[-1] if appearances else None
            current_delay = (self.contests[-1]['concurso'] - last
                             if last is not None
                             else self.contests[-1]['concurso'])
            out[d] = {
                'count': len(appearances),
                'mean_gap': float(np.mean(gaps)) if gaps else None,
                'std_gap': float(np.std(gaps, ddof=1)) if len(gaps) > 1 else None,
                'max_gap': int(max(gaps)) if gaps else None,
                'current_delay': current_delay,
            }
        return out

    def print_report(self):
        print(f"\n{'='*100}")
        print("🔄 CICLOS E GRUPOS")
        print(f"{'='*100}")

        print("\n   Ciclos de cobertura por grupo:")
        for g, d in self.group_coverage_cycles().items():
            print(f"     {g}: estado={d['state']}  "
                  f"completos={d['n_cycles']}  μ={d['mean']}  máx={d['max']}  "
                  f"parcial={d['current_partial']}  "
                  f"desde_última={d['concursos_desde_ultima_completa']}  "
                  f"faltam={d['missing']}")

        print("\n   Configurações [n1..n5] (top 10):")
        rec = self.structural_config_recurrence()
        print(f"     {rec['n_configs']} configs distintas em {rec['total']} concursos")
        for cfg, cnt, frac in rec['top'][:10]:
            print(f"     {list(cfg)}: {cnt} ({frac*100:.2f}%)")

        print("\n   Top 10 dezenas por atraso atual:")
        for d, info in sorted(self.dezena_gaps().items(),
                              key=lambda kv: kv[1]['current_delay'],
                              reverse=True)[:10]:
            mg = info['mean_gap']
            mg_s = f"{mg:.2f}" if mg is not None else '—'
            print(f"     {d:02d}: atraso={info['current_delay']}  "
                  f"μ={mg_s}  máx={info['max_gap']}  N={info['count']}")


# ============================================================
# 4. PERFIL SIMPLES (compat com v2.0)
# ============================================================
class StructuralProfile:
    def __init__(self, contests, window=100, pct=(25, 75)):
        assert len(contests) >= 1
        window = max(1, min(window, len(contests)))
        slice_ = contests[-window:]
        feats = [_struct_features(c['dezenas']) for c in slice_]
        self.n = len(feats)
        self.window = window
        self.pct = pct
        self.ranges = {}
        for key in ('pares', 'moldura', 'primos', 'soma', 'amplitude'):
            vals = np.array([f[key] for f in feats], dtype=int)
            self.ranges[key] = (int(np.percentile(vals, pct[0])),
                                int(np.percentile(vals, pct[1])))

    def __repr__(self):
        return f"Profile(n={self.n}, pct={self.pct}, ranges={self.ranges})"


# ============================================================
# 5b. ADAPTIVE STRUCTURAL PROFILE (novo v3.0)
# ============================================================
class AdaptiveStructuralProfile:
    """
    Perfil configurável com fixas/semifixas/excluídas, faixas adaptativas
    por feature e distância normalizada.

    window_mode:
      'recent'   → últimos `n` concursos (default 100)
      'weighted' → mistura ponderada de janelas (default 30/100/300)
      'full'     → todo o histórico
      'manual'   → faixas fornecidas pelo usuário
    """
    FEATURE_KEYS = ('pares', 'moldura', 'primos', 'soma', 'amplitude', 'fibo')

    def __init__(self, contests, fixas=None, semifixas=None,
                 min_semifixas=0, max_semifixas=None, excluidas=None,
                 ranges=None, window_mode='recent',
                 janelas=((30, 0.5), (100, 0.3), (300, 0.2)),
                 pct=(25, 75)):
        assert contests, "histórico vazio"
        assert window_mode in ('recent', 'weighted', 'full', 'manual')

        self.contests = contests
        self.fixas = sorted(set(fixas or []))
        self.semifixas = sorted(set(semifixas or []) - set(self.fixas))
        self.excluidas = sorted(set(excluidas or []) - set(self.fixas)
                                - set(self.semifixas))
        self.min_semifixas = max(0, int(min_semifixas))
        self.max_semifixas = (max_semifixas if max_semifixas is not None
                              else len(self.semifixas))
        self.window_mode = window_mode
        self.janelas = tuple(janelas)
        self.pct = tuple(pct)
        self._manual_ranges = dict(ranges or {})

        if window_mode == 'manual':
            self.ranges = {k: tuple(v) for k, v in self._manual_ranges.items()}
            self.center = {k: (v[0] + v[1]) / 2.0
                           for k, v in self.ranges.items()}
            self.scale = {k: max(1.0, (v[1] - v[0]) / 2.0)
                          for k, v in self.ranges.items()}
            self.source = {k: 'manual' for k in self.ranges}
        else:
            self.compute_ranges()

    def _slice_for(self, n):
        n = max(1, min(n, len(self.contests)))
        return self.contests[-n:]

    def _features_of(self, slice_):
        return [_struct_features(c['dezenas']) for c in slice_]

    def compute_ranges(self):
        ranges, center, scale, source = {}, {}, {}, {}

        if self.window_mode in ('recent', 'full'):
            n = (100 if self.window_mode == 'recent' else len(self.contests))
            feats = self._features_of(self._slice_for(n))
            for key in self.FEATURE_KEYS:
                vals = np.array([f[key] for f in feats], dtype=float)
                ranges[key] = (int(np.percentile(vals, self.pct[0])),
                               int(np.percentile(vals, self.pct[1])))
                center[key] = float(vals.mean())
                scale[key] = max(1.0, float(vals.std(ddof=0)))
                source[key] = f"{self.window_mode}:{len(feats)}"

        elif self.window_mode == 'weighted':
            acc_mu = {k: 0.0 for k in self.FEATURE_KEYS}
            acc_var = {k: 0.0 for k in self.FEATURE_KEYS}
            acc_p25 = {k: 0.0 for k in self.FEATURE_KEYS}
            acc_p75 = {k: 0.0 for k in self.FEATURE_KEYS}
            w_sum = 0.0
            for n, w in self.janelas:
                feats = self._features_of(self._slice_for(n))
                if not feats:
                    continue
                w_sum += w
                for key in self.FEATURE_KEYS:
                    vals = np.array([f[key] for f in feats], dtype=float)
                    acc_mu[key] += w * vals.mean()
                    acc_var[key] += w * (vals.std(ddof=0) ** 2)
                    acc_p25[key] += w * np.percentile(vals, 25)
                    acc_p75[key] += w * np.percentile(vals, 75)
            if w_sum == 0:
                raise ValueError("janelas inválidas em window_mode='weighted'")
            for key in self.FEATURE_KEYS:
                mu = acc_mu[key] / w_sum
                sd = (acc_var[key] / w_sum) ** 0.5
                ranges[key] = (int(round(acc_p25[key] / w_sum)),
                               int(round(acc_p75[key] / w_sum)))
                center[key] = mu
                scale[key] = max(1.0, sd)
                source[key] = f"weighted:{[n for n, _ in self.janelas]}"

        self.ranges = ranges
        self.center = center
        self.scale = scale
        self.source = source

    def passes(self, game):
        gs = set(game)
        if not set(self.fixas).issubset(gs):
            return False
        if gs & set(self.excluidas):
            return False
        n_semi = len(gs & set(self.semifixas))
        if not (self.min_semifixas <= n_semi <= self.max_semifixas):
            return False
        f = _struct_features(game)
        for key, (lo, hi) in self.ranges.items():
            if not (lo <= f[key] <= hi):
                return False
        return True

    def distance(self, game):
        """
        Distância normalizada. 0 = perfeito. Fixas faltando ou excluídas
        presentes somam penalidade de +10 (praticamente rejeita).
        """
        gs = set(game)
        d = 0.0

        if not set(self.fixas).issubset(gs):
            d += 10.0
        if gs & set(self.excluidas):
            d += 10.0
        n_semi = len(gs & set(self.semifixas))
        if n_semi < self.min_semifixas:
            d += (self.min_semifixas - n_semi) * 1.0
        if n_semi > self.max_semifixas:
            d += (n_semi - self.max_semifixas) * 1.0

        f = _struct_features(game)
        for key in self.ranges:
            mu = self.center.get(key)
            sd = self.scale.get(key, 1.0)
            if mu is None:
                continue
            d += abs(f[key] - mu) / sd
        return d

    def describe(self):
        return {
            'fixas': self.fixas, 'semifixas': self.semifixas,
            'excluidas': self.excluidas,
            'min_semifixas': self.min_semifixas,
            'max_semifixas': self.max_semifixas,
            'window_mode': self.window_mode,
            'janelas': list(self.janelas),
            'ranges': dict(self.ranges),
            'center': dict(self.center),
            'scale': dict(self.scale),
            'source': dict(self.source),
            'n_contests': len(self.contests),
            'last_concurso': self.contests[-1]['concurso'],
        }

    def print_summary(self):
        print(f"\n🧭 ADAPTIVE STRUCTURAL PROFILE  (mode={self.window_mode})")
        print(f"   Fixas     : {self.fixas}")
        print(f"   Semifixas : {self.semifixas}  "
              f"[{self.min_semifixas}..{self.max_semifixas}]")
        print(f"   Excluídas : {self.excluidas}")
        print(f"   Histórico : {len(self.contests)} concursos  "
              f"(último={self.contests[-1]['concurso']})")
        print(f"   Ranges (P{self.pct[0]}..P{self.pct[1]}):")
        for k, (lo, hi) in self.ranges.items():
            print(f"     {k:<10}: [{lo:>3}, {hi:>3}]  "
                  f"μ={self.center[k]:.2f}  σ={self.scale[k]:.2f}  "
                  f"src={self.source.get(k, '?')}")


# ============================================================
# 5c. FIXED NUMBER ANALYZER (novo v3.0)
# ============================================================
class FixedNumberAnalyzer:
    def __init__(self, contests, fixas):
        self.contests = contests
        self.fixas = sorted(set(fixas))
        self.fixas_set = set(self.fixas)

    def joint_occurrence(self):
        total = len(self.contests)
        hits = [c for c in self.contests
                if self.fixas_set <= set(c['dezenas'])]
        n = len(hits)
        p_obs = n / total if total else 0.0
        p_exp = 1.0
        for i in range(len(self.fixas)):
            p_exp *= (15 - i) / (25 - i)
        return {'n_total': total, 'n_hits': n,
                'p_observed': p_obs, 'p_expected': p_exp,
                'ratio': (p_obs / p_exp) if p_exp > 0 else None,
                'hits_concursos': [c['concurso'] for c in hits]}

    def _struct_stats(self, slice_):
        feats = [_struct_features(c['dezenas']) for c in slice_]
        out = {'n': len(feats)}
        for key in ('pares', 'moldura', 'primos', 'soma', 'amplitude', 'fibo'):
            vals = np.array([f[key] for f in feats], dtype=float)
            out[key] = {
                'mean': float(vals.mean()),
                'std': float(vals.std(ddof=0)),
                'p25': float(np.percentile(vals, 25)),
                'p50': float(np.percentile(vals, 50)),
                'p75': float(np.percentile(vals, 75)),
            }
        return out

    def conditional_structure(self):
        hits = [c for c in self.contests
                if self.fixas_set <= set(c['dezenas'])]
        if not hits:
            return None
        return self._struct_stats(hits)

    def unconditional_structure(self):
        return self._struct_stats(self.contests)

    def print_report(self):
        j = self.joint_occurrence()
        print(f"\n🎯 FIXAS = {self.fixas}")
        print(f"   Aparecem juntas em {j['n_hits']}/{j['n_total']} concursos  "
              f"({j['p_observed']*100:.2f}%)")
        print(f"   Esperado se uniforme: {j['p_expected']*100:.2f}%  "
              f"(razão obs/exp = {j['ratio']:.2f})")
        if j['n_hits'] < 30:
            print(f"   ⚠️  Amostra pequena (n={j['n_hits']}). "
                  f"Interpretar com cautela.")

        cond = self.conditional_structure()
        uncond = self.unconditional_structure()
        if cond is None:
            print("   ⚠️  Nenhum concurso contém todas as fixas.")
            return

        print(f"\n   Estrutura CONDICIONADA (n={cond['n']}) vs INCONDICIONAL "
              f"(n={uncond['n']}):")
        print(f"   {'feature':<10} │ {'μ_cond':>7} {'μ_uncond':>9} │ "
              f"{'P50_cond':>8} {'P50_uncond':>10}")
        print("   " + "─" * 55)
        for key in ('pares', 'moldura', 'primos', 'soma', 'amplitude', 'fibo'):
            print(f"   {key:<10} │ "
                  f"{cond[key]['mean']:>7.2f} {uncond[key]['mean']:>9.2f} │ "
                  f"{cond[key]['p50']:>8.1f} {uncond[key]['p50']:>10.1f}")


# ============================================================
# 5d. STRUCTURAL PATTERN ANALYZER (novo v3.0)
# ============================================================
class StructuralPatternAnalyzer:
    def __init__(self, contests):
        self.contests = contests

    def consecutive_runs(self):
        max_runs = []
        n_pairs_cons = []
        for c in self.contests:
            d = sorted(c['dezenas'])
            run = 1
            mx = 1
            for i in range(1, len(d)):
                if d[i] - d[i-1] == 1:
                    run += 1
                    mx = max(mx, run)
                else:
                    run = 1
            max_runs.append(mx)
            n_pairs_cons.append(sum(1 for i in range(len(d)-1)
                                    if d[i+1] - d[i] == 1))
        def _stat(vals):
            arr = np.array(vals, dtype=float)
            return {
                'mean': float(arr.mean()),
                'std': float(arr.std(ddof=0)),
                'p50': float(np.percentile(arr, 50)),
                'max': int(arr.max()),
                'distribution': {int(v): int((arr == v).sum())
                                 for v in np.unique(arr)},
            }
        return {'max_run': _stat(max_runs),
                'n_pares_cons': _stat(n_pairs_cons)}

    def final_digits(self):
        counts = np.zeros(10, dtype=int)
        total = 0
        for c in self.contests:
            for x in c['dezenas']:
                counts[x % 10] += 1
                total += 1
        return {'n_total': total, 'counts': counts.tolist(),
                'freq': (counts / total).tolist() if total else [0]*10}

    def adjacent_distances(self):
        all_dist = []
        for c in self.contests:
            d = sorted(c['dezenas'])
            for i in range(len(d) - 1):
                all_dist.append(d[i+1] - d[i])
        arr = np.array(all_dist, dtype=float) if all_dist else np.array([0.0])
        return {'n': len(all_dist),
                'mean': float(arr.mean()),
                'p50': float(np.percentile(arr, 50)),
                'max': float(arr.max()),
                'distribution': {int(v): int((arr == v).sum())
                                 for v in np.unique(arr.astype(int))}}

    def repeated_from_previous(self):
        if len(self.contests) < 2:
            return {'mean': None, 'distribution': {}}
        reps = []
        for i in range(1, len(self.contests)):
            prev = set(self.contests[i-1]['dezenas'])
            curr = set(self.contests[i]['dezenas'])
            reps.append(len(prev & curr))
        arr = np.array(reps, dtype=float)
        return {
            'mean': float(arr.mean()),
            'std': float(arr.std(ddof=0)),
            'p50': float(np.percentile(arr, 50)),
            'distribution': {int(v): int((arr == v).sum())
                             for v in np.unique(arr)},
        }

    def print_report(self):
        print(f"\n{'='*100}")
        print("🔍 PADRÕES PEQUENOS")
        print(f"{'='*100}")

        cons = self.consecutive_runs()
        print(f"\n   Runs consecutivos:")
        print(f"     max_run      : μ={cons['max_run']['mean']:.2f} "
              f"P50={cons['max_run']['p50']:.0f} máx={cons['max_run']['max']}")
        print(f"     n_pares_cons : μ={cons['n_pares_cons']['mean']:.2f} "
              f"P50={cons['n_pares_cons']['p50']:.0f} "
              f"máx={cons['n_pares_cons']['max']}")

        finais = self.final_digits()
        print(f"\n   Terminações (0..9):")
        for d, f in enumerate(finais['freq']):
            print(f"     final {d}: {f*100:>5.2f}%")

        adj = self.adjacent_distances()
        print(f"\n   Distâncias adjacentes: μ={adj['mean']:.2f} "
              f"P50={adj['p50']:.0f} máx={adj['max']:.0f}")

        rep = self.repeated_from_previous()
        if rep.get('mean') is not None:
            print(f"\n   Repetidas do concurso anterior: μ={rep['mean']:.2f} "
                  f"σ={rep['std']:.2f} P50={rep['p50']:.0f}")


# ============================================================
# 5e. ADAPTIVE GAME SCORER (novo v3.0)
# ============================================================
class AdaptiveGameScorer:
    def __init__(self, profile):
        self.profile = profile

    def score(self, game):
        return self.profile.distance(game)

    def rank(self, games):
        scored = [(self.score(g), g) for g in games]
        scored.sort(key=lambda kv: kv[0])
        return scored

    def select_best(self, games, n_select):
        return [g for _, g in self.rank(games)[:n_select]]

    def filter_valid(self, games):
        return [g for g in games if self.profile.passes(g)]


# ============================================================
# 6. GERADORES BASELINE + ADAPTADOR v49.5
# ============================================================
class RandomRestrictedGenerator:
    """Amostragem uniforme sobre {jogos que passam no profile}."""
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def generate(self, profile, n_games, max_attempts=3000):
        out = []
        for _ in range(n_games):
            for _try in range(max_attempts):
                g = sorted(self.rng.sample(range(1, 26), 15))
                if profile.passes(g):
                    out.append(g)
                    break
            else:
                raise RuntimeError(
                    "Rejeição uniforme falhou (perfil muito restrito)")
        return out


def generate_random_unrestricted(rng, n_games):
    return [sorted(rng.sample(range(1, 26), 15)) for _ in range(n_games)]


class GeneratorAdapter:
    """
    Importa opcionalmente v49.5 e chama PortfolioOptimizer.optimize()
    SEM modificar a classe. Se falhar em qualquer ponto, retorna None.
    """
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.module = self._try_import()
        self.signature_ok = self._check_signature()
        self.available = self.module is not None and self.signature_ok
        if verbose:
            if self.available:
                print("✅ v49.5 importado — PortfolioOptimizer disponível")
            else:
                print("⚠️  v49.5 NÃO disponível — backtest com gerador real "
                      "NÃO será executado")

    def _try_import(self):
        for name in ('lotofacil_v495', 'lotofacil_v49_5', 'lotofacil'):
            try:
                return importlib.import_module(name)
            except Exception:
                continue
        return None

    def _check_signature(self):
        if self.module is None:
            return False
        Opt = getattr(self.module, 'PortfolioOptimizer', None)
        if Opt is None:
            return False
        try:
            params = list(inspect.signature(Opt.__init__).parameters.keys())
            return 'contests' in params
        except Exception:
            return False

    def generate(self, contests, profile, n_games, seed=None,
                 n_candidates=10000):
        if not self.available:
            return None
        Opt = getattr(self.module, 'PortfolioOptimizer', None)
        try:
            ranges_map = {
                'range_pares': profile.ranges.get('pares'),
                'range_moldura': profile.ranges.get('moldura'),
                'range_primos': profile.ranges.get('primos'),
                'range_soma': profile.ranges.get('soma'),
                'range_amplitude': profile.ranges.get('amplitude'),
            }
            opt = Opt(contests, use_criteria=False, **ranges_map)
            result = opt.optimize(n_games=n_games,
                                  n_candidates=n_candidates,
                                  method='pair_covering', seed=seed)
            if not isinstance(result, list) or len(result) != n_games:
                return None
            for g in result:
                if (not isinstance(g, list) or len(g) != 15
                        or len(set(g)) != 15
                        or any(x < 1 or x > 25 for x in g)):
                    return None
            return result
        except Exception as e:
            if self.verbose:
                print(f"   ⚠️  GeneratorAdapter.generate erro: {e}")
            return None


# ============================================================
# 7. FINANCEIRO — modo 'historical' NUNCA cai para 'simulated'
# ============================================================
def _prizes_for(draw_concurso, prize_mode, prizes_hist):
    if prize_mode == 'simulated':
        return SIMULATED_PRIZE_TABLE, SIMULATED_CUSTO
    if prizes_hist is None:
        raise MissingPrizeError(
            "prize_mode='historical' mas prizes_hist=None")
    entry = prizes_hist.get(draw_concurso)
    if entry is None:
        raise MissingPrizeError(
            f"Concurso {draw_concurso} sem prêmio em premios_lotofacil.csv")
    return entry['prizes'], entry['custo']


def evaluate_portfolio(portfolio, draws, prize_mode='simulated',
                       prizes_hist=None):
    hits_all = []
    premio_total = 0.0
    custo_total = 0.0
    dist = defaultdict(int)
    draws_with_win = 0
    draws_sem_premio = []

    for draw in draws:
        for g in portfolio:
            h = len(set(g) & set(draw['dezenas']))
            hits_all.append(h)
            dist[h] += 1

        try:
            prizes, custo = _prizes_for(draw['concurso'],
                                        prize_mode, prizes_hist)
        except MissingPrizeError:
            draws_sem_premio.append(draw['concurso'])
            continue

        custo_total += len(portfolio) * custo
        any_win = False
        for g in portfolio:
            h = len(set(g) & set(draw['dezenas']))
            if h >= 11:
                p = prizes.get(h, 0.0)
                premio_total += p
                if p > 0:
                    any_win = True
        if any_win:
            draws_with_win += 1

    hits_arr = np.array(hits_all) if hits_all else np.array([0])
    roi = ((premio_total - custo_total) / custo_total * 100
           if custo_total > 0 else 0.0)

    if draws_sem_premio:
        print(f"   ⚠️  {len(draws_sem_premio)} concursos SEM prêmio histórico"
              f" — excluídos do ROI ({draws_sem_premio[:5]}...)")

    return {
        'n_bets': len(hits_all),
        'mean_hits': float(hits_arr.mean()),
        'max_hits': int(hits_arr.max()),
        'min_hits': int(hits_arr.min()),
        'premio_total': premio_total,
        'custo_total': custo_total,
        'roi': roi,
        'draws_with_win': draws_with_win,
        'draws_with_win_rate': (draws_with_win / len(draws) if draws else 0.0),
        'draws_without_prize': draws_sem_premio,
        'hit_distribution': dict(dist),
        'prize_mode': prize_mode,
    }


# ============================================================
# 8. BACKTEST CLÁSSICO (v2.0 + PATCH 1.4 bilateral)
# ============================================================
def _bootstrap_ci_diff(a, b, n_boot=2000, seed=42):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b) or len(a) < 3:
        return None, None
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = np.mean(a[idx] - b[idx])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def walk_forward_backtest(contests, n_test=20, n_games=5,
                          use_real_generator=True, seed=42,
                          window_profile=100, pct=(25, 75),
                          prize_mode='simulated', prizes_hist=None):
    if n_test <= 0:
        print("❌ n_test deve ser > 0.")
        return None
    if len(contests) <= n_test + window_profile:
        print(f"❌ Histórico insuficiente ({len(contests)}).")
        return None

    adapter = GeneratorAdapter(verbose=True) if use_real_generator else None
    real_available = adapter is not None and adapter.available

    rng = random.Random(seed)
    arms = {}
    if real_available:
        arms['generator_real'] = []
    arms['random_restricted'] = []
    arms['random_unrestricted'] = []

    print(f"\n{'='*100}")
    print(f"🔬 BACKTEST WALK-FORWARD")
    print(f"   n_test={n_test} | n_games={n_games} | seed={seed}")
    print(f"   window_profile={window_profile} | pct={pct} | "
          f"prize_mode={prize_mode}")
    if not real_available:
        print("   ⚠️  v49.5 indisponível → braço 'generator_real' "
              "NÃO será testado")
    print(f"{'='*100}")
    t0 = time.time()

    for i, t in enumerate(range(len(contests) - n_test, len(contests))):
        train = contests[:t]
        test = contests[t]
        try:
            profile = StructuralProfile(train, window=window_profile,
                                        pct=pct)
        except Exception as e:
            print(f"   [{i+1}/{n_test}] conc {test['concurso']}: "
                  f"perfil falhou ({e})")
            continue

        if real_available:
            gen_real = adapter.generate(train, profile, n_games,
                                        seed=seed * 997 + i)
            if gen_real is not None:
                arms['generator_real'].append({
                    'concurso': test['concurso'],
                    'dezenas_sorteadas': test['dezenas'],
                    'games': gen_real,
                    'hits': [len(set(g) & set(test['dezenas']))
                             for g in gen_real],
                })

        rand_r = RandomRestrictedGenerator(seed=seed * 13 + i).generate(
            profile, n_games)
        arms['random_restricted'].append({
            'concurso': test['concurso'],
            'dezenas_sorteadas': test['dezenas'],
            'games': rand_r,
            'hits': [len(set(g) & set(test['dezenas'])) for g in rand_r],
        })

        rand_u = generate_random_unrestricted(rng, n_games)
        arms['random_unrestricted'].append({
            'concurso': test['concurso'],
            'dezenas_sorteadas': test['dezenas'],
            'games': rand_u,
            'hits': [len(set(g) & set(test['dezenas'])) for g in rand_u],
        })

        line = f"   [{i+1:>2}/{n_test}] conc {test['concurso']:>5}: "
        if real_available and arms['generator_real']:
            line += f"gen={np.mean(arms['generator_real'][-1]['hits']):.2f}  "
        line += (f"restr={np.mean(arms['random_restricted'][-1]['hits']):.2f}  "
                 f"irrest={np.mean(arms['random_unrestricted'][-1]['hits']):.2f}")
        print(line)

    print(f"\n⏱️  Tempo: {time.time()-t0:.1f}s")

    print(f"\n{'='*100}")
    print("📊 RESUMO DO BACKTEST")
    print(f"{'='*100}")
    summary = {}
    for label, rows in arms.items():
        if not rows:
            summary[label] = None
            continue
        all_hits = []
        premio_total = 0.0
        custo_total = 0.0
        dist = defaultdict(int)
        draws_with_win = 0
        draws_sem = []
        for r in rows:
            for g, h in zip(r['games'], r['hits']):
                all_hits.append(h)
                dist[h] += 1
            try:
                prizes, custo = _prizes_for(r['concurso'],
                                            prize_mode, prizes_hist)
            except MissingPrizeError:
                draws_sem.append(r['concurso'])
                continue
            custo_total += len(r['games']) * custo
            any_win = False
            for h in r['hits']:
                if h >= 11:
                    p = prizes.get(h, 0.0)
                    premio_total += p
                    if p > 0:
                        any_win = True
            if any_win:
                draws_with_win += 1

        hits_arr = np.array(all_hits)
        roi = ((premio_total - custo_total) / custo_total * 100
               if custo_total > 0 else 0.0)
        summary[label] = {
            'n_bets': len(all_hits),
            'mean_hits': float(hits_arr.mean()),
            'std_hits': float(hits_arr.std(ddof=0)),
            'max_hits': int(hits_arr.max()),
            'premio_total': premio_total,
            'custo_total': custo_total,
            'roi': roi,
            'draws_with_win': draws_with_win,
            'draws_without_prize': draws_sem,
            'hit_distribution': dict(dist),
        }
        print(f"\n{label}:")
        print(f"   Apostas={len(all_hits)} | "
              f"μ={hits_arr.mean():.3f} σ={hits_arr.std(ddof=0):.3f} "
              f"máx={hits_arr.max()}")
        print(f"   Prêmios R$ {premio_total:,.2f} | "
              f"Custo R$ {custo_total:,.2f} | ROI {roi:+.2f}%  "
              f"[{prize_mode}]")
        print(f"   Concursos com prêmio: {draws_with_win}/{len(rows)}")
        if draws_sem:
            print(f"   ⚠️  {len(draws_sem)} concursos sem prêmio histórico")

    print(f"\n{'='*100}")
    print("🔬 COMPARAÇÕES PAREADAS POR CONCURSO (bilateral)")
    print(f"{'='*100}")

    def paired(label_a, label_b, display):
        ra = arms.get(label_a, [])
        rb = arms.get(label_b, [])
        by_a = {r['concurso']: np.mean(r['hits']) for r in ra}
        by_b = {r['concurso']: np.mean(r['hits']) for r in rb}
        common = sorted(set(by_a) & set(by_b))
        if len(common) < 3:
            print(f"   {display}: pares insuficientes")
            return None
        va = np.array([by_a[c] for c in common])
        vb = np.array([by_b[c] for c in common])
        diffs = va - vb
        wins = int(np.sum(diffs > 0))
        losses = int(np.sum(diffs < 0))
        ties = int(np.sum(diffs == 0))
        t, p = ttest_rel(va, vb, alternative='two-sided')
        lo, hi = _bootstrap_ci_diff(va, vb, seed=seed)
        sig = "🔍" if p < 0.05 else "  "
        winner = ("A>B" if np.mean(diffs) > 0 else
                  "B>A" if np.mean(diffs) < 0 else "=")
        print(f"   {display}:  n={len(common)}  {winner}  "
              f"diff={np.mean(diffs):+.4f}  "
              f"IC95=[{lo:+.4f}, {hi:+.4f}]  t={t:+.2f}  p={p:.4f} {sig}")
        print(f"      V={wins}  E={ties}  D={losses}")
        return {'n': len(common),
                'mean_diff': float(np.mean(diffs)),
                'wins': wins, 'ties': ties, 'losses': losses,
                'p_value': float(p), 'ci': (lo, hi),
                'test': 'two-sided'}

    pairs_out = {}
    if real_available:
        pairs_out['gen>restr'] = paired(
            'generator_real', 'random_restricted',
            'gerador_real > aleat_restrito')
        pairs_out['gen>irrest'] = paired(
            'generator_real', 'random_unrestricted',
            'gerador_real > aleat_irrestrito')
    pairs_out['restr>irrest'] = paired(
        'random_restricted', 'random_unrestricted',
        'restrito > irrestrito')

    print("\n⚠️  n≤30 é DIAGNÓSTICO, não validação estatística.")
    print("   Para conclusão robusta, repita em várias janelas walk-forward.")

    return {'arms': arms, 'summary': summary, 'pairs': pairs_out,
            'config': {'n_test': n_test, 'n_games': n_games,
                       'seed': seed, 'window_profile': window_profile,
                       'pct': pct, 'prize_mode': prize_mode,
                       'generator_real_available': real_available}}


# ============================================================
# 8b. BACKTEST ADAPTATIVO (novo v3.0)
# ============================================================
def _run_adaptive_backtest(contests, profile, n_test, n_games, seed,
                           prize_mode, prizes_hist):
    adapter = GeneratorAdapter(verbose=True)
    real_ok = adapter.available
    rng = random.Random(seed)

    arms = {'real_scored': [], 'real_unscored': [],
            'restricted': [], 'unrestricted': []}

    print(f"\n{'='*100}")
    print(f"🔬 BACKTEST ADAPTATIVO (n_test={n_test}, n_games={n_games})")
    print(f"{'='*100}")
    profile.print_summary()

    for i, t in enumerate(range(len(contests) - n_test, len(contests))):
        train = contests[:t]
        test = contests[t]

        # Recalcula o perfil no slice de treino (walk-forward estanque)
        try:
            local_profile = AdaptiveStructuralProfile(
                train, fixas=profile.fixas,
                semifixas=profile.semifixas,
                min_semifixas=profile.min_semifixas,
                max_semifixas=profile.max_semifixas,
                excluidas=profile.excluidas,
                ranges=(profile._manual_ranges or None),
                window_mode=profile.window_mode,
                janelas=profile.janelas, pct=profile.pct)
        except Exception as e:
            print(f"   [{i+1}/{n_test}] conc {test['concurso']}: "
                  f"profile falhou ({e})")
            continue

        # A) real + filtro + reranking
        if real_ok:
            cand = adapter.generate(train, local_profile, 30,
                                    seed=seed * 997 + i)
            if cand:
                valid = [g for g in cand if local_profile.passes(g)]
                if len(valid) >= n_games:
                    local_scorer = AdaptiveGameScorer(local_profile)
                    top = local_scorer.select_best(valid, n_games)
                    arms['real_scored'].append({
                        'concurso': test['concurso'],
                        'dezenas_sorteadas': test['dezenas'],
                        'games': top,
                        'hits': [len(set(g) & set(test['dezenas']))
                                 for g in top],
                    })

            # B) real sem reranking (mesmas faixas, sem filtro extra)
            cand2 = adapter.generate(train, local_profile, n_games,
                                     seed=seed * 997 + i + 1)
            if cand2:
                arms['real_unscored'].append({
                    'concurso': test['concurso'],
                    'dezenas_sorteadas': test['dezenas'],
                    'games': cand2,
                    'hits': [len(set(g) & set(test['dezenas']))
                             for g in cand2],
                })

        # C) restrito
        try:
            restricted = RandomRestrictedGenerator(
                seed=seed * 13 + i).generate(local_profile, n_games)
            arms['restricted'].append({
                'concurso': test['concurso'],
                'dezenas_sorteadas': test['dezenas'],
                'games': restricted,
                'hits': [len(set(g) & set(test['dezenas']))
                         for g in restricted],
            })
        except RuntimeError:
            pass

        # D) irrestrito
        unres = generate_random_unrestricted(rng, n_games)
        arms['unrestricted'].append({
            'concurso': test['concurso'],
            'dezenas_sorteadas': test['dezenas'],
            'games': unres,
            'hits': [len(set(g) & set(test['dezenas'])) for g in unres],
        })

        line = f"   [{i+1:>2}/{n_test}] conc {test['concurso']:>5}: "
        for label, key in [('A', 'real_scored'),
                           ('B', 'real_unscored'),
                           ('C', 'restricted'),
                           ('D', 'unrestricted')]:
            if arms[key] and arms[key][-1]['concurso'] == test['concurso']:
                line += f"{label}={np.mean(arms[key][-1]['hits']):.2f}  "
        print(line)

    print(f"\n{'='*100}")
    print("📊 RESUMO ADAPTATIVO")
    print(f"{'='*100}")
    summary = {}
    for label, rows in arms.items():
        if not rows:
            continue
        hits = []
        premio = 0.0
        custo = 0.0
        draws_sem = []
        for r in rows:
            hits.extend(r['hits'])
            try:
                prizes, custo_unit = _prizes_for(r['concurso'],
                                                 prize_mode, prizes_hist)
            except MissingPrizeError:
                draws_sem.append(r['concurso'])
                continue
            custo += len(r['games']) * custo_unit
            for h in r['hits']:
                if h >= 11:
                    premio += prizes.get(h, 0.0)
        arr = np.array(hits)
        summary[label] = {
            'n_bets': len(hits),
            'mean_hits': float(arr.mean()),
            'max_hits': int(arr.max()),
            'premio_total': premio,
            'custo_total': custo,
            'roi': (premio - custo) / custo * 100 if custo else 0.0,
            'draws_without_prize': draws_sem,
        }
        print(f"\n{label}:  apostas={len(hits)}  "
              f"μ={arr.mean():.3f}  máx={arr.max()}")
        print(f"   prêmios=R$ {premio:,.2f}  custo=R$ {custo:,.2f}  "
              f"ROI={summary[label]['roi']:+.2f}%  [{prize_mode}]")
        if draws_sem:
            print(f"   ⚠️  {len(draws_sem)} concursos sem prêmio histórico")

    def _paired(a, b, label):
        by_c = lambda rows: {r['concurso']: np.mean(r['hits']) for r in rows}
        ca, cb = by_c(arms[a]), by_c(arms[b])
        common = sorted(set(ca) & set(cb))
        if len(common) < 3:
            print(f"   {label}: pares insuficientes")
            return None
        va = np.array([ca[c] for c in common])
        vb = np.array([cb[c] for c in common])
        t, p = ttest_rel(va, vb, alternative='two-sided')
        lo, hi = _bootstrap_ci_diff(va, vb, seed=seed)
        d = np.mean(va - vb)
        print(f"   {label}:  n={len(common)}  diff={d:+.4f}  "
              f"IC95=[{lo:+.4f},{hi:+.4f}]  p={p:.4f}")
        return {'n': len(common), 'mean_diff': float(d),
                'p_value': float(p), 'ci': (lo, hi)}

    print(f"\n🔬 COMPARAÇÕES PAREADAS (bilateral)")
    pairs = {}
    if arms['real_scored']:
        pairs['A>B'] = _paired('real_scored', 'real_unscored',
                               'A(scored) vs B(unscored)')
        pairs['A>C'] = _paired('real_scored', 'restricted',
                               'A(scored) vs C(restrito)')
        pairs['A>D'] = _paired('real_scored', 'unrestricted',
                               'A(scored) vs D(irrestrito)')

    return {'arms': arms, 'summary': summary, 'pairs': pairs,
            'profile': profile.describe(),
            'config': {'n_test': n_test, 'n_games': n_games,
                       'seed': seed, 'prize_mode': prize_mode}}


# ============================================================
# 9. AVALIAR JOGOS DO USUÁRIO
# ============================================================
def _validate_game(g):
    if not isinstance(g, list) or len(g) != 15 or len(set(g)) != 15:
        return False
    return all(isinstance(x, int) and 1 <= x <= 25 for x in g)


def evaluate_user_games(contests, games, n_test=20,
                        prize_mode='simulated', prizes_hist=None):
    if n_test <= 0 or n_test > len(contests):
        print("❌ n_test inválido.")
        return None
    if not games:
        print("❌ Nenhum jogo fornecido.")
        return None
    bad = [i for i, g in enumerate(games) if not _validate_game(g)]
    if bad:
        print(f"❌ Jogos inválidos: {[i+1 for i in bad]}")
        return None

    test = contests[-n_test:]
    print(f"\n{'='*100}")
    print(f"📋 AVALIAÇÃO DE {len(games)} JOGOS NOS ÚLTIMOS {len(test)} CONCURSOS")
    print(f"{'='*100}")
    for i, g in enumerate(games, 1):
        print(f"   Jogo {i}: {g}")

    print(f"\n   {'Conc':>6} │", end='')
    for i in range(len(games)):
        print(f" J{i+1:>2} ", end='')
    print("│ Melhor")
    print("   " + "─" * (10 + 5 * len(games) + 8))

    for draw in test:
        hits = [len(set(g) & set(draw['dezenas'])) for g in games]
        print(f"   {draw['concurso']:>6} │", end='')
        for h in hits:
            mark = '*' if h >= 11 else ' '
            print(f" {h:>2}{mark} ", end='')
        print(f"│ {max(hits)}")

    agg = evaluate_portfolio(games, test, prize_mode=prize_mode,
                             prizes_hist=prizes_hist)
    print(f"\n📊 AGREGADO [{prize_mode}]")
    print(f"   Apostas={agg['n_bets']} | Custo R$ {agg['custo_total']:.2f}")
    print(f"   Acertos: μ={agg['mean_hits']:.3f} máx={agg['max_hits']} "
          f"mín={agg['min_hits']}")
    print(f"   Prêmios R$ {agg['premio_total']:.2f} | "
          f"ROI {agg['roi']:+.2f}%")
    print(f"   Concursos com prêmio: {agg['draws_with_win']}/{len(test)}")
    hd = agg['hit_distribution']
    print(f"   Distribuição ≥11: " +
          '  '.join(f"{h}:{hd.get(h,0)}" for h in range(11, 16)))
    return agg


def input_games():
    print("\n📥 Entrada de jogos")
    print("   [1] manual  [2] arquivo txt  [0] cancelar")
    op = input("   Escolha [1]: ").strip() or "1"

    if op == "1":
        games = []
        for i in range(15):
            s = input(f"   Jogo {i+1} (ENTER p/ terminar): ").strip()
            if not s:
                break
            try:
                g = sorted(int(x) for x in s.replace(',', ' ').split())
                if _validate_game(g):
                    games.append(g)
                else:
                    print("   ⚠️  Inválido (15 distintos em 1..25).")
            except Exception:
                print("   ⚠️  Inválido.")
        return games

    if op == "2":
        path = input("   Caminho: ").strip()
        if not os.path.exists(path):
            print("   ❌ Não encontrado.")
            return []
        games = []
        with open(path, 'r', encoding='utf-8') as f:
            for ln, line in enumerate(f, 1):
                try:
                    g = sorted(int(x) for x in line.replace(',', ' ').split())
                    if _validate_game(g):
                        games.append(g)
                    else:
                        print(f"   ⚠️  linha {ln}: inválida")
                except Exception:
                    print(f"   ⚠️  linha {ln}: parse falhou")
        return games

    return []


# ============================================================
# 10. RELATÓRIOS
# ============================================================
def export_delay_csv(contests, ks=(3, 4, 5, 6), method='z_score',
                     top_n=200, min_count=2, out_dir=None):
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    files = []
    for k in ks:
        an = get_analyzer(contests, k)
        rows = an.rank(method=method, top_n=top_n, min_count=min_count)
        if not rows:
            continue
        path = os.path.join(out_dir, f"atraso_k{k}_{method}.csv")
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['rank', 'k', 'combo', 'last_concurso',
                        'current_delay', 'mean_gap', 'std_gap', 'max_gap',
                        'count', 'z_score', 'percentile_normal',
                        'empirical_percentile', 'n_gaps_used',
                        'excess_ratio', 'method', 'version'])
            for i, r in enumerate(rows, 1):
                s = r['stats']
                combo_str = '-'.join(f"{x:02d}" for x in r['combo'])
                w.writerow([
                    i, k, combo_str, s['last_conc'],
                    an.current_delay(s),
                    round(s['mean_gap'], 4),
                    (round(an.std_gap(s), 4) if an.std_gap(s) else None),
                    s['max_gap'], s['count'],
                    (round(an.z_score(s), 4) if an.z_score(s) else None),
                    (round(an.percentile_normal_approx(s), 2)
                     if an.percentile_normal_approx(s) else None),
                    (round(r['empirical_percentile'], 2)
                     if r['empirical_percentile'] is not None else None),
                    r['n_gaps_used'],
                    round(an.excess_ratio(s), 4),
                    method, VERSION,
                ])
        files.append(path)
        print(f"   💾 {path}")
    return files


def export_structural_csv(contests, out_dir=None):
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(out_dir, "estrutural.csv")
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['concurso', 'data', 'pares', 'impares', 'primos',
                    'moldura', 'centro', 'fibo', 'soma', 'amplitude',
                    'G1', 'G2', 'G3', 'G4', 'G5', 'version'])
        for c in contests:
            feat = _struct_features(c['dezenas'])
            w.writerow([c['concurso'], c['data'],
                        feat['pares'], feat['impares'], feat['primos'],
                        feat['moldura'], feat['centro'], feat['fibo'],
                        feat['soma'], feat['amplitude'],
                        *feat['grupos_vec'], VERSION])
    print(f"   💾 {path}")
    return path


def export_backtest_csv(bt, out_dir=None):
    if bt is None:
        return None
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(out_dir, "backtest.csv")
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['concurso', 'braço', 'jogo_idx',
                    'd01', 'd02', 'd03', 'd04', 'd05',
                    'd06', 'd07', 'd08', 'd09', 'd10',
                    'd11', 'd12', 'd13', 'd14', 'd15',
                    'hits', 'version'])
        for label, rows in bt['arms'].items():
            for r in rows:
                for gi, (g, h) in enumerate(zip(r['games'], r['hits']), 1):
                    w.writerow([r['concurso'], label, gi, *g, h, VERSION])
    print(f"   💾 {path}")
    return path


def export_full_report_txt(contests, delays_all, bt_result=None, out_path=None):
    out_path = out_path or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "lab_report.txt")

    lines = []
    def w(s=''):
        lines.append(s)

    w("=" * 100)
    w("LOTOFÁCIL — LABORATÓRIO ESTATÍSTICO E DE BACKTEST")
    w("=" * 100)
    w(f"Versão: {VERSION}")
    w(f"Data:   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"Histórico: {len(contests)} concursos  "
      f"({contests[0]['concurso']}..{contests[-1]['concurso']})")

    v = validate_contests(contests)
    if v['blocking']:
        w(f"\n❌ {len(v['blocking'])} erros bloqueantes:")
        for e in v['blocking'][:10]:
            w(f"   - {e}")
    if v['warnings']:
        w(f"\n⚠️  {len(v['warnings'])} avisos:")
        for e in v['warnings'][:10]:
            w(f"   - {e}")

    w("\n" + "=" * 100)
    w("1. RANKING DE ATRASO")
    w("=" * 100)
    if delays_all:
        for k in (3, 4, 5, 6):
            rows_k = [r for r in delays_all if r['k'] == k]
            if not rows_k:
                continue
            an = get_analyzer(contests, k)
            summ = an.summary()
            w(f"\nk={k} ({CombinationDelayAnalyzer.NAMES[k]})  "
              f"universo={summ['total_possible']:,}  "
              f"P={summ['p_theoretical']*100:.3f}%")
            for r in rows_k[:10]:
                w(f"  {r['rank']:>2}. {r['combo']}  "
                  f"atraso={r['current_delay']}  μ={r['mean_gap']:.2f}  "
                  f"máx={r['max_gap']}  N={r['count']}  "
                  f"z={r['z_score']:.2f}  %ileEmp={r['empirical_percentile']}")

    w("\n" + "=" * 100)
    w("2. ANÁLISE ESTRUTURAL")
    w("=" * 100)
    sa = StructuralAnalyzer(contests)
    s = sa.summary(window=20)
    for key, name in [('pares', 'Pares'), ('primos', 'Primos'),
                      ('moldura', 'Moldura'), ('fibo', 'Fibonacci'),
                      ('soma', 'Soma'), ('amplitude', 'Amplitude')]:
        d = s[key]
        w(f"\n{name}: μ={d['hist_mean']:.2f} σ={d['hist_std']:.2f} "
          f"P25={d['hist_p25']} P50={d['hist_p50']} P75={d['hist_p75']} "
          f"P95={d['hist_p95']}")
        for cfg, (cnt, frac) in sorted(d['config_freq'].items(),
                                        key=lambda kv: kv[1][0],
                                        reverse=True)[:5]:
            w(f"  {cfg:>3}: {cnt:>5} ({frac*100:.2f}%)")

    w("\n" + "=" * 100)
    w("3. CICLOS E GRUPOS")
    w("=" * 100)
    ca = CycleAnalyzer(contests)
    for g, d in ca.group_coverage_cycles().items():
        w(f"\n{g}: estado={d['state']}  completos={d['n_cycles']}  "
          f"μ={d['mean']}  máx={d['max']}  parcial={d['current_partial']}  "
          f"desde_última={d['concursos_desde_ultima_completa']}  "
          f"faltam={d['missing']}")

    if bt_result is not None:
        w("\n" + "=" * 100)
        w("4. BACKTEST WALK-FORWARD")
        w("=" * 100)
        w(f"config: {bt_result['config']}")
        for label, s in bt_result['summary'].items():
            if s is None:
                w(f"\n{label}: NÃO EXECUTADO")
                continue
            w(f"\n{label}:")
            w(f"  apostas={s['n_bets']}  μ={s['mean_hits']:.3f}  "
              f"σ={s['std_hits']:.3f}  máx={s['max_hits']}")
            w(f"  prêmios=R$ {s['premio_total']:.2f}  "
              f"custo=R$ {s['custo_total']:.2f}  ROI={s['roi']:+.2f}%")
            w(f"  distribuição≥11: " + "  ".join(
                f"{h}:{s['hit_distribution'].get(h,0)}"
                for h in range(11, 16)))
            if s.get('draws_without_prize'):
                w(f"  ⚠️  {len(s['draws_without_prize'])} concursos sem prêmio")

        for pair_name, pr in bt_result.get('pairs', {}).items():
            if pr is None:
                w(f"\n{pair_name}: pares insuficientes")
            else:
                w(f"\n{pair_name}: diff={pr['mean_diff']:+.4f}  "
                  f"IC95={pr['ci']}  p(bilateral)={pr['p_value']:.4f}  "
                  f"V={pr['wins']} E={pr['ties']} D={pr['losses']}")

    w("\n" + "=" * 100)
    w("5. NOTA METODOLÓGICA")
    w("=" * 100)
    w("Atraso NÃO é previsão. P(k-comb) = C(25-k,15-k)/C(25,15).")
    w("Atraso atual é intervalo EM ANDAMENTO — não entra em μ/σ.")
    w("Backtest de n≤30 é DIAGNÓSTICO, não prova estatística.")
    w("ROI 'simulated' usa tabela fixa — NÃO é rentabilidade histórica.")
    w("Para ROI real, fornecer premios_lotofacil.csv completo.")
    w("Comparações usam teste bilateral + IC95 bootstrap.")

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"   💾 {out_path}")
    return out_path


def export_html_report(contests, delays_all, bt_result=None, out_path=None):
    out_path = out_path or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "lab_report.html")

    def fmt(x, p=2):
        if x is None:
            return '—'
        try:
            if isinstance(x, float) and math.isnan(x):
                return '—'
        except Exception:
            pass
        return f"{x:.{p}f}"

    parts = [f"""<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">
<title>Lotofácil — Lab v{VERSION}</title>
<style>
 body {{ font-family: -apple-system, Segoe UI, sans-serif; margin: 2em;
        background: #fafafa; color: #222; }}
 h1 {{ color:#0a3d62; border-bottom:3px solid #0a3d62; padding-bottom:.3em; }}
 h2 {{ color:#0a3d62; margin-top:2em; }}
 h3 {{ color:#2c5282; }}
 table {{ border-collapse:collapse; margin:1em 0; width:100%;
         background:white; box-shadow:0 1px 3px rgba(0,0,0,.1); }}
 th, td {{ padding:6px 10px; text-align:left; border-bottom:1px solid #eee; }}
 th {{ background:#0a3d62; color:white; }}
 tr:nth-child(even) td {{ background:#f6f8fa; }}
 .warn {{ background:#fff3cd; border-left:4px solid #ffc107;
          padding:.8em; margin:1em 0; border-radius:4px; }}
 .ok {{ background:#d4edda; border-left:4px solid #28a745;
        padding:.8em; margin:1em 0; border-radius:4px; }}
 .num {{ text-align:right; font-variant-numeric: tabular-nums; }}
 .small {{ font-size:.85em; color:#666; }}
 code {{ background:#eef; padding:2px 4px; border-radius:3px; }}
</style></head><body>
"""]
    parts.append(f"<h1>Lotofácil — Laboratório v{VERSION}</h1>")
    parts.append(f"<p><strong>Data:</strong> {time.strftime('%Y-%m-%d %H:%M')}<br>"
                 f"<strong>Histórico:</strong> {len(contests)} concursos "
                 f"({contests[0]['concurso']}..{contests[-1]['concurso']})</p>")
    parts.append(
        '<div class="warn">⚠️ Atraso NÃO é previsão. '
        'P<sub>k</sub> = C(25-k,15-k)/C(25,15) constante em sorteio justo. '
        'Atraso atual é intervalo <em>em andamento</em> e não entra em μ/σ.</div>')

    v = validate_contests(contests)
    if v['blocking']:
        parts.append(
            f'<div class="warn"><strong>{len(v["blocking"])} erros bloqueantes</strong>'
            f'<ul>' + ''.join(f'<li>{e}</li>' for e in v['blocking'][:10])
            + '</ul></div>')
    elif not v['warnings']:
        parts.append('<div class="ok">✓ Integridade do histórico: OK</div>')

    if delays_all:
        parts.append("<h2>Ranking de Atraso</h2>")
        by_k = defaultdict(list)
        for r in delays_all:
            by_k[r['k']].append(r)
        for k in sorted(by_k):
            parts.append(f"<h3>k={k} "
                         f"({CombinationDelayAnalyzer.NAMES.get(k,'')})</h3>")
            parts.append("<table><thead><tr>"
                         "<th>#</th><th>Combinação</th><th>Últ.Conc</th>"
                         "<th>Atraso*</th><th>μ(gap)</th><th>σ</th><th>Máx</th>"
                         "<th>N</th><th>z</th><th>%ileN</th><th>%ileEmp</th>"
                         "<th>nGaps</th></tr></thead><tbody>")
            for r in by_k[k][:30]:
                parts.append(
                    f"<tr><td>{r['rank']}</td>"
                    f"<td><code>{r['combo']}</code></td>"
                    f"<td>{r['last_concurso']}</td>"
                    f"<td class='num'>{r['current_delay']}</td>"
                    f"<td class='num'>{fmt(r['mean_gap'])}</td>"
                    f"<td class='num'>{fmt(r['std_gap'])}</td>"
                    f"<td class='num'>{r['max_gap']}</td>"
                    f"<td class='num'>{r['count']}</td>"
                    f"<td class='num'>{fmt(r['z_score'])}</td>"
                    f"<td class='num'>{fmt(r['percentile_normal'],0)}</td>"
                    f"<td class='num'>{fmt(r['empirical_percentile'],0)}</td>"
                    f"<td class='num'>{r['n_gaps_used']}</td></tr>")
            parts.append("</tbody></table>")
        parts.append('<p class="small">* atraso atual (intervalo em andamento).</p>')

    if bt_result is not None:
        parts.append("<h2>Backtest Walk-Forward</h2>")
        parts.append(f'<p class="small">config: {bt_result["config"]}</p>')
        parts.append("<table><thead><tr>"
                     "<th>Estratégia</th><th>Apostas</th><th>μ hits</th>"
                     "<th>σ</th><th>Máx</th><th>Prêmios (R$)</th>"
                     "<th>Custo (R$)</th><th>ROI</th></tr></thead><tbody>")
        for label, s in bt_result['summary'].items():
            if s is None:
                parts.append(f"<tr><td>{label}</td><td colspan='7' "
                             f"style='text-align:center;color:#999'>"
                             f"NÃO EXECUTADO</td></tr>")
                continue
            parts.append(
                f"<tr><td>{label}</td>"
                f"<td class='num'>{s['n_bets']}</td>"
                f"<td class='num'>{fmt(s['mean_hits'],3)}</td>"
                f"<td class='num'>{fmt(s['std_hits'],3)}</td>"
                f"<td class='num'>{s['max_hits']}</td>"
                f"<td class='num'>{s['premio_total']:,.2f}</td>"
                f"<td class='num'>{s['custo_total']:,.2f}</td>"
                f"<td class='num'>{s['roi']:+.2f}%</td></tr>")
        parts.append("</tbody></table>")

        pairs = bt_result.get('pairs', {})
        if pairs:
            parts.append("<h3>Comparações pareadas (bilateral)</h3>")
            parts.append("<table><thead><tr>"
                         "<th>Par</th><th>n</th><th>diff</th>"
                         "<th>IC95</th><th>p</th><th>V/E/D</th>"
                         "</tr></thead><tbody>")
            for name, pr in pairs.items():
                if pr is None:
                    parts.append(f"<tr><td>{name}</td><td colspan='5'>"
                                 f"amostra insuficiente</td></tr>")
                    continue
                ci = pr['ci']
                ci_str = (f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
                          if ci[0] is not None else '—')
                parts.append(
                    f"<tr><td>{name}</td>"
                    f"<td class='num'>{pr['n']}</td>"
                    f"<td class='num'>{pr['mean_diff']:+.4f}</td>"
                    f"<td class='num'>{ci_str}</td>"
                    f"<td class='num'>{pr['p_value']:.4f}</td>"
                    f"<td class='num'>{pr['wins']}/{pr['ties']}/{pr['losses']}</td>"
                    f"</tr>")
            parts.append("</tbody></table>")

    parts.append(f"<hr><p class='small'>Lab v{VERSION}</p></body></html>")

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(''.join(parts))
    print(f"   💾 {out_path}")
    return out_path


# ============================================================
# 11. MENU
# ============================================================
def _ask_adaptive_profile(contests):
    print("\n🧭 PERFIL ESTRUTURAL ADAPTATIVO")
    fx = input("   Fixas (ENTER = nenhuma): ").strip()
    fixas = [int(x) for x in fx.split()] if fx else []
    sx = input("   Semifixas (ENTER = nenhuma): ").strip()
    semifixas = [int(x) for x in sx.split()] if sx else []
    if semifixas:
        try:
            mn = int(input(f"   Mín semi [0]: ").strip() or "0")
            mx = int(input(f"   Máx semi [{len(semifixas)}]: ").strip()
                     or str(len(semifixas)))
        except Exception:
            mn, mx = 0, len(semifixas)
    else:
        mn, mx = 0, None
    ex = input("   Excluídas (ENTER = nenhuma): ").strip()
    excluidas = [int(x) for x in ex.split()] if ex else []

    print("\n   Modo de janelas:")
    print("     [1] recent (últimos 100)")
    print("     [2] weighted (30/100/300 com pesos 0.5/0.3/0.2)")
    print("     [3] full (todo o histórico)")
    print("     [4] manual (você define as faixas)")
    m = input("   Escolha [2]: ").strip() or "2"
    window_mode = {'1': 'recent', '2': 'weighted',
                   '3': 'full', '4': 'manual'}.get(m, 'weighted')

    ranges = None
    if window_mode == 'manual':
        print("\n   Definir faixas manualmente (ENTER = calcular do histórico):")
        ranges = {}
        for key, label in [('pares', 'Pares'), ('moldura', 'Moldura'),
                           ('primos', 'Primos'), ('soma', 'Soma'),
                           ('amplitude', 'Amplitude'), ('fibo', 'Fibonacci')]:
            v = input(f"   {label} min,max: ").strip()
            if v:
                try:
                    lo, hi = (int(x) for x in v.split(','))
                    ranges[key] = (lo, hi)
                except Exception:
                    print(f"   ⚠️  {label}: inválido, ignorado")

    return AdaptiveStructuralProfile(
        contests, fixas=fixas, semifixas=semifixas,
        min_semifixas=mn, max_semifixas=mx, excluidas=excluidas,
        ranges=ranges, window_mode=window_mode)


def _full_report(contests, prizes_hist):
    prize_mode = 'historical' if prizes_hist else 'simulated'
    print(f"\n📑 RELATÓRIO COMPLETO  (prize_mode={prize_mode})")

    print("\n⏳ [1/4] Ranking de atraso (k=3..6)...")
    delays = combinatorial_analysis(contests, ks=(3, 4, 5, 6),
                                    method='z_score', top_n=15, min_count=2)

    print("\n⏳ [2/4] Análise estrutural...")
    StructuralAnalyzer(contests).print_report(window=20)

    print("\n⏳ [3/4] Ciclos e grupos...")
    CycleAnalyzer(contests).print_report()

    print("\n⏳ [4/4] Backtest walk-forward...")
    bt = walk_forward_backtest(contests, n_test=20, n_games=5,
                               use_real_generator=True, seed=42,
                               prize_mode=prize_mode,
                               prizes_hist=prizes_hist)

    print("\n💾 Exportando relatórios...")
    export_full_report_txt(contests, delays, bt_result=bt)
    export_html_report(contests, delays, bt_result=bt)
    export_delay_csv(contests)
    export_structural_csv(contests)
    if bt is not None:
        export_backtest_csv(bt)


def main():
    print("=" * 100)
    print(f"🔬 LOTOFÁCIL — LABORATÓRIO ESTATÍSTICO E DE BACKTEST  v{VERSION}")
    print("=" * 100)

    contests = load_all_contests(CSV_RESULTS)
    if not contests:
        print("\n❌ Coloque 'resultados_lotofacil.csv' no mesmo diretório.")
        print("   Formato: concurso;data;d1;...;d15")
        return

    try:
        contests = dedupe_contests(contests)
        print(f"✅ Após deduplicação: {len(contests)} concursos")
    except ValueError as e:
        print(f"\n❌ {e}")
        print("   Corrija o CSV antes de continuar.")
        return

    v = validate_contests(contests)
    if v['blocking']:
        print(f"\n❌ {len(v['blocking'])} erros bloqueantes — corrija antes:")
        for e in v['blocking'][:10]:
            print(f"   - {e}")
        print("\n   Backtest desabilitado até os dados serem corrigidos.")
    elif v['warnings']:
        print(f"\n⚠️  {len(v['warnings'])} avisos (não bloqueantes):")
        for e in v['warnings'][:5]:
            print(f"   - {e}")
        if len(v['warnings']) > 5:
            print(f"   ... e mais {len(v['warnings'])-5}")

    prizes_hist = load_historical_prizes()
    prize_mode = 'historical' if prizes_hist else 'simulated'
    print(f"💰 Modo de premiação: {prize_mode}"
          + (" (tabela FIXA — não é ROI histórico real)"
             if prize_mode == 'simulated' else ""))

    if len(contests) < 200:
        print(f"\n⚠️  Apenas {len(contests)} concursos. Recomendado ≥ 500.")

    can_run_bt = not v['blocking']

    while True:
        print("\n" + "=" * 60)
        print(f"LOTOFÁCIL STATISTICAL LAB  v{VERSION}")
        print("=" * 60)
        print("[1]  Análise completa do histórico")
        print("[2]  Ranking de atrasos (k=3..6)")
        print("[3]  Análise estrutural")
        print("[4]  Análise de ciclos e grupos")
        print("[5]  Backtest walk-forward clássico")
        print("[6]  Avaliar jogos do usuário")
        print("[7]  Relatório completo (com export)")
        print("[8]  Exportar CSVs")
        print("[9]  Perfil estrutural adaptativo + backtest (v3.0)")
        print("[10] Analisar fixas vs estrutura histórica")
        print("[11] Analisar padrões pequenos")
        print("[0]  Sair")
        op = input("Escolha: ").strip()

        if op == '1':
            combinatorial_analysis(contests, ks=(3, 4, 5, 6),
                                   method='z_score', top_n=10, min_count=2)
            StructuralAnalyzer(contests).print_report(window=20)

        elif op == '2':
            print("\n   [1] Trincas  [2] Quadras  [3] Quinas  [4] Senas  "
                  "[5] Todas")
            c = input("   Escolha [5]: ").strip() or "5"
            ks = {'1': (3,), '2': (4,), '3': (5,), '4': (6,),
                  '5': (3, 4, 5, 6)}.get(c, (3, 4, 5, 6))
            print("\n   Método: [1] z_score  [2] delay  "
                  "[3] excess  [4] mean_ratio")
            mc = input("   Escolha [1]: ").strip() or "1"
            method = {'1': 'z_score', '2': 'delay',
                      '3': 'excess', '4': 'mean_ratio'}.get(mc, 'z_score')
            try:
                top_n = int(input("   Top N [15]: ").strip() or "15")
            except Exception:
                top_n = 15
            combinatorial_analysis(contests, ks=ks, method=method,
                                   top_n=top_n, min_count=2)

        elif op == '3':
            try:
                window = int(input("\n   Janela recente [20]: ").strip()
                             or "20")
            except Exception:
                window = 20
            StructuralAnalyzer(contests).print_report(window=window)

        elif op == '4':
            CycleAnalyzer(contests).print_report()

        elif op == '5':
            if not can_run_bt:
                print("❌ Backtest desabilitado (histórico inválido).")
                continue
            try:
                n_test = int(input("\n   Concursos a testar [20]: ").strip()
                             or "20")
                n_games = int(input("   Jogos por concurso [5]: ").strip()
                              or "5")
                window = int(input("   Janela do perfil [100]: ").strip()
                             or "100")
            except Exception:
                n_test, n_games, window = 20, 5, 100
            use_real = (input("   Tentar importar v49.5? (s/n) [s]: ")
                        .strip().lower() != 'n')
            walk_forward_backtest(contests, n_test=n_test, n_games=n_games,
                                  use_real_generator=use_real,
                                  seed=42, window_profile=window,
                                  prize_mode=prize_mode,
                                  prizes_hist=prizes_hist)

        elif op == '6':
            games = input_games()
            if not games:
                continue
            try:
                n_test = int(input(f"   Contra quantos concursos? "
                                   f"[20]: ").strip() or "20")
            except Exception:
                n_test = 20
            evaluate_user_games(contests, games, n_test=n_test,
                                prize_mode=prize_mode,
                                prizes_hist=prizes_hist)

        elif op == '7':
            if not can_run_bt:
                print("❌ Relatório completo desabilitado (histórico inválido).")
                continue
            _full_report(contests, prizes_hist)

        elif op == '8':
            print("\n💾 Exportando CSVs...")
            export_delay_csv(contests)
            export_structural_csv(contests)

        elif op == '9':
            if not can_run_bt:
                print("❌ Backtest adaptativo desabilitado.")
                continue
            prof = _ask_adaptive_profile(contests)
            try:
                n_test = int(input("\n   Concursos a testar [20]: ").strip()
                             or "20")
                n_games = int(input("   Jogos por concurso [5]: ").strip()
                              or "5")
            except Exception:
                n_test, n_games = 20, 5
            _run_adaptive_backtest(contests, prof, n_test, n_games,
                                   seed=42, prize_mode=prize_mode,
                                   prizes_hist=prizes_hist)

        elif op == '10':
            fx = input("\n   Fixas (ex: 1 14): ").strip()
            if not fx:
                continue
            try:
                fixas = [int(x) for x in fx.split()]
            except Exception:
                print("   ⚠️  inválido")
                continue
            if any(not (1 <= x <= 25) for x in fixas):
                print("   ⚠️  dezenas devem estar em 1..25")
                continue
            FixedNumberAnalyzer(contests, fixas).print_report()

        elif op == '11':
            StructuralPatternAnalyzer(contests).print_report()

        elif op == '0':
            print("\nAté logo.")
            break
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    main()

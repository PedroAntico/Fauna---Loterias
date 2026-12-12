#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — LABORATÓRIO ESTATÍSTICO E DE BACKTEST  v3.4.0

EVOLUÇÃO v3.3.0 → v3.4.0:
  ✅ NOVO AbsentGroupAnalyzer + opção [12] no menu:
     Analisa grupos totalmente ausentes (ternos k=3, quadras k=4, quinas k=5,
     senas k=6) via indexação combinatória vetorizada em NumPy.
     Reporta explicitamente as faixas de amostra (N=0, N=1, N=2, N>=3, N>=5)
     sem descartar combinações silenciosamente, e oferece z_theo / delay_ratio
     para evitar explosão do Z-score amostral em N pequeno (ex: k=6).
  ✅ SIMULATED_PRIZE_TABLE atualizado para valores fixos atuais CAIXA:
     11=7.0, 12=14.0, 13=35.0 (14/15 permanecem apenas referência simulada).
  ✅ load_historical_prizes: suporta moeda BRL ('R$ 1.850,25') e delimitador ',' ou ';'.
  ✅ Proteção contra None em export_full_report_txt (z_score/mean_gap/emp_pct)
     e FixedNumberAnalyzer.print_report (ratio is None).
  ✅ CycleAnalyzer.print_report / export_full_report_txt: μ formatado com :.2f.
  ✅ GeneratorAdapter._try_import(): inclui lotofacil_lab_v50_1_4 e variantes v50.

AVISO MATEMÁTICO:
  Atraso NÃO é previsão. P(k-comb) e P(posição) são referências
  combinatórias. Frequência histórica é descritiva, não preditiva.
"""

import os
import re
import sys
import csv
import time
import math
import random
import warnings
import importlib
import inspect
from collections import defaultdict, Counter
from itertools import combinations
from math import comb, factorial
from datetime import datetime

import numpy as np
from scipy.stats import norm as _norm, ttest_rel

warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')

# ============================================================
# CONSTANTES
# ============================================================
VERSION = "3.4.0"

PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23}
MOLDURA = {1, 2, 3, 4, 5, 6, 10, 11, 15, 16, 20, 21, 22, 23, 24, 25}
CENTRO = {7, 8, 9, 12, 13, 14, 17, 18, 19}
FIBONACCI = {1, 2, 3, 5, 8, 13, 21}

LINHAS = {
    'L1': {1, 2, 3, 4, 5},
    'L2': {6, 7, 8, 9, 10},
    'L3': {11, 12, 13, 14, 15},
    'L4': {16, 17, 18, 19, 20},
    'L5': {21, 22, 23, 24, 25},
}
COLUNAS = {
    'C1': {1, 6, 11, 16, 21},
    'C2': {2, 7, 12, 17, 22},
    'C3': {3, 8, 13, 18, 23},
    'C4': {4, 9, 14, 19, 24},
    'C5': {5, 10, 15, 20, 25},
}
GRUPOS = LINHAS

# Valores fixos oficiais CAIXA (11, 12, 13); 14 e 15 são apenas referência simulada
SIMULATED_PRIZE_TABLE = {11: 7.0, 12: 14.0, 13: 35.0, 14: 1500.0, 15: 1800000.0}
SIMULATED_CUSTO = 3.5

CSV_RESULTS = 'resultados_lotofacil.csv'
CSV_PRIZES = 'premios_lotofacil.csv'

_ANALYZER_CACHE = {}
_ABSENT_CACHE = {}
_JOINT_COUNT_CACHE = {}


class MissingPrizeError(Exception):
    pass


def _parse_brl_currency(val_str):
    """Converte strings como 'R$ 1.850,25', '1850.25' ou '1.200.000,00' em float."""
    if val_str is None:
        return None
    s = str(val_str).strip()
    if not s or s in ('-', '--', 'N/A', 'NA', 'None', 'null'):
        return None
    s = re.sub(r'[R$\s]', '', s)
    if ',' in s and '.' in s:
        if s.rfind(',') > s.rfind('.'):
            s = s.replace('.', '').replace(',', '.')
        else:
            s = s.replace(',', '')
    elif ',' in s:
        s = s.replace(',', '.')
    try:
        v = float(s)
        return v if v >= 0.0 else None
    except ValueError:
        return None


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
    path = csv_file if os.path.isabs(csv_file) else os.path.join(base_dir, csv_file)
    if not os.path.exists(path):
        print(f"❌ Arquivo não encontrado: {path}")
        return None

    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    delim = ';'
    first_line = text.split('\n')[0] if text else ''
    for d in (';', ',', '\t'):
        if d in first_line:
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
    path = csv_file if os.path.isabs(csv_file) else os.path.join(base_dir, csv_file)
    if not os.path.exists(path):
        return None
    table = {}
    with open(path, 'r', encoding='utf-8') as f:
        sample = f.read(2048)
        f.seek(0)
        delim = ';' if ';' in sample else ','
        rows = list(csv.reader(f, delimiter=delim))
    if rows and not rows[0][0].strip().isdigit():
        rows = rows[1:]
    for row in rows:
        if len(row) < 6:
            continue
        try:
            conc = int(row[0].strip())
        except Exception:
            continue
        p11 = _parse_brl_currency(row[1])
        p12 = _parse_brl_currency(row[2])
        p13 = _parse_brl_currency(row[3])
        p14 = _parse_brl_currency(row[4])
        p15 = _parse_brl_currency(row[5])
        if None in (p11, p12, p13, p14, p15):
            continue
        prizes = {11: p11, 12: p12, 13: p13, 14: p14, 15: p15}
        custo = (_parse_brl_currency(row[6]) if len(row) > 6 else None)
        if custo is None:
            custo = SIMULATED_CUSTO
        table[conc] = {'prizes': prizes, 'custo': custo}
    if verbose:
        print(f"💵 Prêmios históricos carregados: {len(table)} concursos")
    return table if table else None


def holm_correction(p_values):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (n - rank))
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


# ============================================================
# 1. ATRASO DE k-COMBINAÇÕES (SORTEADAS)
# ============================================================
class CombinationDelayAnalyzer:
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
                        'count': 1, 'first_conc': conc, 'last_conc': conc,
                        'max_gap': 0, 'gap_count': 0,
                        'mean_gap': 0.0, 'M2': 0.0,
                    }
                else:
                    gap = conc - s['last_conc']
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
        gaps = [appearances[i + 1] - appearances[i]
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
# 1b. GRUPOS AUSENTES (k=3..6 sobre as 10 dezenas ausentes)
# ============================================================
def _build_comb_rank_table(max_n=25, max_k=6):
    tbl = [[0] * (max_k + 1) for _ in range(max_n + 1)]
    for a in range(1, max_n + 1):
        for i in range(1, max_k + 1):
            if a - 1 >= i:
                tbl[a][i] = comb(a - 1, i)
    return tbl


_ABSENT_RANK_TBL = _build_comb_rank_table(25, 6)


def _rank_k(combo):
    r = 0
    for i, a in enumerate(combo, start=1):
        r += _ABSENT_RANK_TBL[a][i]
    return r


def _unrank_k(r, k):
    res = []
    rem = r
    for i in range(k, 0, -1):
        a = i
        while a <= 25 and _ABSENT_RANK_TBL[a][i] <= rem:
            a += 1
        a -= 1
        res.append(a)
        rem -= _ABSENT_RANK_TBL[a][i]
    return tuple(reversed(res))


class AbsentGroupAnalyzer:
    """
    Analisa todos os grupos de tamanho k (k=3..6) formados pelas 10 dezenas
    ausentes em cada concurso.

    Principais cuidados estatísticos:
      - Média (μ) e desvio-padrão (σ) usam SOMENTE intervalos concluídos.
      - Reporta explicitamente as faixas de amostra (N=0, N=1, N=2, N>=3, N>=5)
        para não ocultar combinações raras ou tratar estimativas instáveis como
        conclusões.
      - Oferece `z_theo` (padronizado por μ_teo=1/P(k) e σ_teo=sqrt(1-P)/P)
        e `delay_ratio` (atraso/E(T)), imunes ao colapso de σ amostral em N pequeno.
    """
    NAMES = {3: 'TERNOS AUSENTES', 4: 'QUADRAS AUSENTES',
             5: 'QUINAS AUSENTES', 6: 'SENAS AUSENTES'}

    def __init__(self, contests, k=4):
        assert 3 <= k <= 6
        assert contests, "histórico vazio"
        self.k = k
        self.contests = contests
        self.n_contests = len(contests)
        self.last_concurso = contests[-1]['concurso']
        self.total_combos = comb(25, k)
        self.p_theoretical = comb(25 - k, 10 - k) / comb(25, 10)
        self.expected_gap = 1.0 / self.p_theoretical
        self.sigma_theoretical = math.sqrt(1.0 - self.p_theoretical) / self.p_theoretical
        self.expected_count = self.n_contests * self.p_theoretical

        t0 = time.time()
        self._fit()
        self.fit_time = time.time() - t0

    def _fit(self):
        total = self.total_combos
        k = self.k
        n_occ = np.zeros(total, dtype=np.int32)
        last_occ = np.zeros(total, dtype=np.int32)
        sum_gap = np.zeros(total, dtype=np.float64)
        sum_gap2 = np.zeros(total, dtype=np.float64)
        max_gap = np.zeros(total, dtype=np.int32)

        all_25 = set(range(1, 26))
        tbl = _ABSENT_RANK_TBL
        self._absent_lists = []

        for c in self.contests:
            conc = c['concurso']
            absent = sorted(all_25 - set(c['dezenas']))
            self._absent_lists.append((conc, absent))
            for comb_t in combinations(absent, k):
                r = 0
                for pos, a in enumerate(comb_t, start=1):
                    r += tbl[a][pos]
                prev = last_occ[r]
                if prev > 0:
                    g = conc - prev
                    sum_gap[r] += g
                    sum_gap2[r] += g * g
                    if g > max_gap[r]:
                        max_gap[r] = g
                last_occ[r] = conc
                n_occ[r] += 1

        self.n_occ = n_occ
        self.last_occ = last_occ
        self.max_gap = max_gap
        self.delay = np.where(n_occ > 0, self.last_concurso - last_occ, self.n_contests)
        self.n_gaps = np.maximum(0, n_occ - 1)

        with np.errstate(divide='ignore', invalid='ignore'):
            self.mean_gap = np.where(self.n_gaps >= 1, sum_gap / self.n_gaps, np.nan)
            var_gap = np.where(
                self.n_gaps >= 2,
                (sum_gap2 - (sum_gap ** 2) / self.n_gaps) / (self.n_gaps - 1),
                np.nan,
            )
            self.std_gap = np.sqrt(np.maximum(var_gap, 0.0))
            self.z_sample = np.where(
                (self.n_gaps >= 2) & (self.std_gap > 0),
                (self.delay - self.mean_gap) / self.std_gap,
                np.nan,
            )
        self.delay_ratio = self.delay / self.expected_gap
        self.z_theo = (self.delay - self.expected_gap) / self.sigma_theoretical

    def sample_buckets(self):
        return {
            'N=0': int(np.sum(self.n_occ == 0)),
            'N=1': int(np.sum(self.n_occ == 1)),
            'N=2': int(np.sum(self.n_occ == 2)),
            'N>=3': int(np.sum(self.n_occ >= 3)),
            'N>=5': int(np.sum(self.n_occ >= 5)),
            'N>=10': int(np.sum(self.n_occ >= 10)),
        }

    def empirical_percentile(self, combo):
        cs = set(combo)
        occ = [conc for conc, absent in self._absent_lists if cs.issubset(absent)]
        if len(occ) < 2:
            return None, 0
        gaps = [occ[i + 1] - occ[i] for i in range(len(occ) - 1)]
        if len(gaps) < 5:
            return None, len(gaps)
        cur = self.last_concurso - occ[-1]
        return sum(1 for g in gaps if g <= cur) / len(gaps) * 100.0, len(gaps)

    def inspect_group(self, combo):
        c_sorted = tuple(sorted(set(combo)))
        if len(c_sorted) != self.k:
            raise ValueError(f"Esperado grupo de {self.k} dezenas")
        r = _rank_k(c_sorted)
        emp, n_gaps_emp = self.empirical_percentile(c_sorted)
        return {
            'combo': c_sorted,
            'k': self.k,
            'count': int(self.n_occ[r]),
            'n_gaps': int(self.n_gaps[r]),
            'last_concurso': int(self.last_occ[r]),
            'current_delay': int(self.delay[r]),
            'mean_gap': float(self.mean_gap[r]) if np.isfinite(self.mean_gap[r]) else None,
            'std_gap': float(self.std_gap[r]) if np.isfinite(self.std_gap[r]) else None,
            'max_gap': int(self.max_gap[r]) if self.n_gaps[r] >= 1 else None,
            'z_sample': float(self.z_sample[r]) if np.isfinite(self.z_sample[r]) else None,
            'z_theo': float(self.z_theo[r]),
            'delay_ratio': float(self.delay_ratio[r]),
            'empirical_percentile': emp,
            'n_gaps_emp': n_gaps_emp,
        }

    def rank(self, method='delay_ratio', top_n=15, min_count=1):
        if method == 'delay':
            scores = self.delay.astype(np.float64)
        elif method == 'delay_ratio':
            scores = self.delay_ratio
        elif method == 'z_theo':
            scores = self.z_theo
        elif method == 'z_score':
            scores = self.z_sample
        else:
            raise ValueError(f"method inválido: {method}")

        mask = (self.n_occ >= min_count) & np.isfinite(scores)
        eligible_idx = np.where(mask)[0]
        n_excluded = self.total_combos - len(eligible_idx)
        if len(eligible_idx) == 0:
            return [], {'eligible': 0, 'excluded': n_excluded}

        order = eligible_idx[np.argsort(-scores[eligible_idx])[:top_n]]
        rows = []
        for r in order:
            combo = _unrank_k(int(r), self.k)
            info = self.inspect_group(combo)
            info['score'] = float(scores[r])
            rows.append(info)
        return rows, {'eligible': len(eligible_idx), 'excluded': n_excluded}

    def summary(self):
        return {
            'k': self.k,
            'total_possible': self.total_combos,
            'p_theoretical': self.p_theoretical,
            'expected_gap': self.expected_gap,
            'sigma_theoretical': self.sigma_theoretical,
            'expected_count': self.expected_count,
            'obs_mean_count': float(np.mean(self.n_occ)),
            'buckets': self.sample_buckets(),
            'n_contests': self.n_contests,
            'last_concurso': self.last_concurso,
            'fit_time': self.fit_time,
        }


def get_absent_analyzer(contests, k):
    key = (k, len(contests), contests[-1]['concurso'] if contests else None)
    if key not in _ABSENT_CACHE:
        _ABSENT_CACHE[key] = AbsentGroupAnalyzer(contests, k=k)
    return _ABSENT_CACHE[key]


def absent_dezena_stats(contests):
    """Estatísticas de ausência individual para as 25 dezenas."""
    n = len(contests)
    last_conc = contests[-1]['concurso']
    occ = [[] for _ in range(26)]
    for c in contests:
        present = set(c['dezenas'])
        for d in range(1, 26):
            if d not in present:
                occ[d].append(c['concurso'])
    out = []
    for d in range(1, 26):
        oc = occ[d]
        n_occ = len(oc)
        delay = (last_conc - oc[-1]) if n_occ else n
        gaps = [oc[i + 1] - oc[i] for i in range(n_occ - 1)]
        out.append({
            'dezena': d, 'count': n_occ, 'freq': n_occ / n if n else 0.0,
            'last_concurso': oc[-1] if n_occ else 0,
            'current_delay': delay,
            'mean_gap': float(np.mean(gaps)) if gaps else None,
            'max_gap': int(max(gaps)) if gaps else None,
            'f10': sum(1 for x in oc if x > last_conc - 10),
            'f25': sum(1 for x in oc if x > last_conc - 25),
            'f50': sum(1 for x in oc if x > last_conc - 50),
            'f100': sum(1 for x in oc if x > last_conc - 100),
        })
    return out


def print_absent_delay_ranking(analyzer, method='delay_ratio', top_n=15, min_count=1):
    summ = analyzer.summary()
    b = summ['buckets']
    tot = summ['total_possible']
    print(f"\n{'='*112}")
    print(f"🕳️  {AbsentGroupAnalyzer.NAMES[analyzer.k]} (k={analyzer.k}) | ranking={method} | min_count={min_count}")
    print(f"{'='*112}")
    print(f"   Universo C(25,{analyzer.k})={tot:,} | P_teo={summ['p_theoretical']*100:.4f}% | "
          f"E(T)={summ['expected_gap']:.2f} | E(N)={summ['expected_count']:.2f} | obs_μ(N)={summ['obs_mean_count']:.2f}")
    print(f"   Faixas de amostra: N=0: {b['N=0']:,} ({b['N=0']/tot*100:.2f}%) | "
          f"N=1: {b['N=1']:,} ({b['N=1']/tot*100:.2f}%) | "
          f"N=2: {b['N=2']:,} ({b['N=2']/tot*100:.2f}%) | "
          f"N>=3: {b['N>=3']:,} ({b['N>=3']/tot*100:.2f}%) | "
          f"N>=5: {b['N>=5']:,} ({b['N>=5']/tot*100:.2f}%)")

    rows, meta = analyzer.rank(method=method, top_n=top_n, min_count=min_count)
    print(f"   Elegíveis no ranking: {meta['eligible']:,} | Omitidos pelo filtro/critério: {meta['excluded']:,}")
    if not rows:
        print("   ⚠️  Nenhum grupo elegível.")
        return []

    print(f"\n   {'#':>3} │ {'Grupo':<18} │ {'N':>4} │ {'Últ':>5} │ {'Atraso*':>7} │ "
          f"{'A/E(T)':>6} │ {'μ(gap)':>7} │ {'σ':>6} │ {'Máx':>5} │ "
          f"{'z_am':>7} │ {'z_teo':>6} │ {'%ileEmp':>7} │ Nota")
    print("   " + "─" * 110)

    for i, r in enumerate(rows, 1):
        combo_s = '-'.join(f"{x:02d}" for x in r['combo'])
        mu_s = f"{r['mean_gap']:.2f}" if r['mean_gap'] is not None else '—'
        sd_s = f"{r['std_gap']:.2f}" if r['std_gap'] is not None else '—'
        mx_s = f"{r['max_gap']}" if r['max_gap'] is not None else '—'
        za_s = f"{r['z_sample']:.2f}" if r['z_sample'] is not None else '—'
        pe_s = f"{r['empirical_percentile']:.0f}%" if r['empirical_percentile'] is not None else '—'
        nota = "amostra<3" if r['count'] < 3 else ("amostra curta" if r['count'] < 10 else "")
        print(f"   {i:>3} │ {combo_s:<18} │ {r['count']:>4} │ {r['last_concurso']:>5} │ "
              f"{r['current_delay']:>7} │ {r['delay_ratio']:>6.2f} │ {mu_s:>7} │ "
              f"{sd_s:>6} │ {mx_s:>5} │ {za_s:>7} │ {r['z_theo']:>6.2f} │ {pe_s:>7} │ {nota}")

    print("\n   * Atraso atual é intervalo EM ANDAMENTO — NÃO entra em μ/σ.")
    print("   * z_teo usa μ_teo=E(T) e σ_teo geométrico (não explode em N pequeno).")
    return rows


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
                  for g in ('L1', 'L2', 'L3', 'L4', 'L5')]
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
# 3. CICLOS — concurso real
# ============================================================
class CycleAnalyzer:
    def __init__(self, contests):
        self.contests = contests

    def group_coverage_cycles(self):
        concursos = [c['concurso'] for c in self.contests]
        out = {}
        for gname, gset in GRUPOS.items():
            cycles = []
            seen = set()
            partial_start_idx = None
            last_complete_idx = None

            for idx, c in enumerate(self.contests):
                present = gset & set(c['dezenas'])
                if present:
                    if partial_start_idx is None:
                        partial_start_idx = idx
                    seen |= present
                    if seen >= gset:
                        dur = concursos[idx] - concursos[partial_start_idx] + 1
                        cycles.append(dur)
                        seen = set()
                        partial_start_idx = None
                        last_complete_idx = idx

            if partial_start_idx is not None:
                state = 'in_progress'
                current_partial = (concursos[-1]
                                   - concursos[partial_start_idx] + 1)
                current_seen = sorted(seen)
                missing = sorted(gset - seen)
            else:
                state = ('not_started' if last_complete_idx is None
                         else 'completed')
                current_partial = 0
                current_seen = []
                missing = sorted(gset)

            concursos_desde_ultima = (
                concursos[-1] - concursos[last_complete_idx]
                if last_complete_idx is not None else None)

            out[gname] = {
                'state': state, 'cycles': cycles,
                'n_cycles': len(cycles),
                'mean': float(np.mean(cycles)) if cycles else None,
                'median': float(np.median(cycles)) if cycles else None,
                'max': int(max(cycles)) if cycles else None,
                'min': int(min(cycles)) if cycles else None,
                'last_complete_concurso': (
                    concursos[last_complete_idx]
                    if last_complete_idx is not None else None),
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
            gaps = [appearances[i + 1] - appearances[i]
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

        print("\n   Ciclos de cobertura por grupo (concursos REAIS):")
        for g, d in self.group_coverage_cycles().items():
            mu_s = f"{d['mean']:.2f}" if d['mean'] is not None else '—'
            print(f"     {g}: estado={d['state']}  "
                  f"completos={d['n_cycles']}  μ={mu_s}  máx={d['max']}  "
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
# 4. PERFIL SIMPLES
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
# 5b. ADAPTIVE STRUCTURAL PROFILE
# ============================================================
class AdaptiveStructuralProfile:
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
            n_total = len(self.contests)
            slices = []
            prev = 0
            for n, w in self.janelas:
                cur = min(n, n_total)
                if cur <= prev:
                    continue
                block = self.contests[n_total - cur: n_total - prev]
                slices.append((block, w))
                prev = cur
            if not slices:
                raise ValueError("janelas inválidas em window_mode='weighted'")

            per_contest = []
            for block, w in slices:
                if not block:
                    continue
                wc = w / len(block)
                for c in block:
                    per_contest.append((_struct_features(c['dezenas']), wc))

            w_sum = sum(wc for _, wc in per_contest)
            if w_sum == 0:
                raise ValueError("pesos nulos em window_mode='weighted'")

            for key in self.FEATURE_KEYS:
                vals = np.array([feat[key] for feat, _ in per_contest],
                                dtype=float)
                wts = np.array([wc for _, wc in per_contest], dtype=float)
                wts = wts / wts.sum()
                mu = float(np.sum(vals * wts))
                var = float(np.sum(wts * (vals - mu) ** 2))
                sd = max(1e-9, var ** 0.5)

                order = np.argsort(vals)
                v_sorted = vals[order]
                w_sorted = wts[order]
                cum = np.cumsum(w_sorted)

                def _wquantile(q):
                    idx = int(np.searchsorted(cum, q))
                    idx = min(idx, len(v_sorted) - 1)
                    return float(v_sorted[idx])

                lo = int(round(_wquantile(self.pct[0] / 100.0)))
                hi = int(round(_wquantile(self.pct[1] / 100.0)))

                ranges[key] = (lo, hi)
                center[key] = mu
                scale[key] = sd
                blocks_sizes = [len(b) for b, _ in slices]
                source[key] = f"weighted_no_overlap:{blocks_sizes}"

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
# 5c. FIXED NUMBER ANALYZER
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
        if len(self.fixas) > 15:
            p_exp = 0.0
        else:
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
        ratio_str = f"{j['ratio']:.2f}" if j['ratio'] is not None else "—"
        print(f"\n🎯 FIXAS = {self.fixas}")
        print(f"   Aparecem juntas em {j['n_hits']}/{j['n_total']} concursos  "
              f"({j['p_observed']*100:.2f}%)")
        print(f"   Esperado se uniforme: {j['p_expected']*100:.2f}%  "
              f"(razão obs/exp = {ratio_str})")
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
# 5c.5. CUSTOM NUMBER SET ANALYZER
# ============================================================
class CustomNumberSetAnalyzer:
    """
    Analisa quantas dezenas de um conjunto informado pelo usuário
    aparecem em cada concurso do histórico.
    """

    def __init__(self, contests, dezenas):
        self.contests = contests
        self.dezenas = sorted(set(dezenas))
        self.dezenas_set = set(self.dezenas)

        if not self.dezenas:
            raise ValueError("Informe pelo menos uma dezena.")
        if len(self.dezenas) > 25:
            raise ValueError("Máximo de 25 dezenas.")
        if any(d < 1 or d > 25 for d in self.dezenas):
            raise ValueError("As dezenas devem estar entre 1 e 25.")
        if not contests:
            raise ValueError("Histórico vazio.")

        self.last_concurso = contests[-1]['concurso']
        self.first_concurso = contests[0]['concurso']
        self.n_contests = len(contests)

        self.stats = self._calculate()

    @staticmethod
    def _theoretical_prob(k, hits):
        if hits < max(0, k - 10) or hits > min(k, 15):
            return 0.0
        numerador = comb(k, hits) * comb(25 - k, 15 - hits)
        denominador = comb(25, 15)
        return numerador / denominador

    def _calculate(self):
        k = len(self.dezenas)
        occurrences = {n: [] for n in range(k + 1)}

        for contest in self.contests:
            hits = len(self.dezenas_set & set(contest['dezenas']))
            occurrences[hits].append(contest['concurso'])

        result = {}
        for hits, appearances in occurrences.items():
            count = len(appearances)
            p_teo = self._theoretical_prob(k, hits)
            expected = p_teo * self.n_contests

            if count:
                last = appearances[-1]
                delay = self.last_concurso - last

                gaps = [appearances[0] - self.first_concurso]
                gaps.extend(appearances[i] - appearances[i - 1] - 1
                            for i in range(1, len(appearances)))
                gaps.append(delay)

                max_gap = max(gaps)
                mean_interval = self.n_contests / count
            else:
                last = None
                delay = None
                max_gap = None
                mean_interval = None

            result[hits] = {
                'count': count,
                'frequency': count / self.n_contests,
                'last_concurso': last,
                'current_delay': delay,
                'mean_interval': mean_interval,
                'max_gap': max_gap,
                'appearances': appearances,
                'p_teo': p_teo,
                'expected': expected,
                'obs_vs_exp': (count / expected) if expected > 0 else None,
            }

        return result

    def print_report(self):
        print("\n" + "=" * 120)
        print("🎯 ANÁLISE PERSONALIZADA DE DEZENAS")
        print("=" * 120)
        print("Dezenas analisadas: "
              + " ".join(f"{d:02d}" for d in self.dezenas))
        print(f"Quantidade selecionada: {len(self.dezenas)}")
        print(f"Histórico: {self.n_contests} concursos "
              f"({self.first_concurso} até {self.last_concurso})")

        print("\nFrequência exata de dezenas selecionadas por concurso:")
        print(
            f"\n{'Qtde':>5} │ {'Frequência':>10} │ {'%':>7} │ {'% acum':>7} │ "
            f"{'Último':>8} │ {'Atraso':>8} │ {'Média':>13} │ "
            f"{'Maior':>6} │ {'Teórico':>8} │ {'exp':>7} │ {'obs/exp':>8}"
        )
        print("-" * 120)

        cum_up = {}
        acc = 0.0
        for hits in sorted(self.stats.keys(), reverse=True):
            acc += self.stats[hits]['frequency']
            cum_up[hits] = acc

        for hits, s in sorted(self.stats.items(), reverse=True):
            last = (str(s['last_concurso'])
                    if s['last_concurso'] is not None else "—")
            delay = (str(s['current_delay'])
                     if s['current_delay'] is not None else "—")
            mean = (f"1 em {s['mean_interval']:.0f}"
                    if s['mean_interval'] is not None else "—")
            maximum = (str(s['max_gap'])
                       if s['max_gap'] is not None else "—")
            p_teo = f"{s['p_teo'] * 100:>7.3f}%"
            exp = f"{s['expected']:>7.2f}"
            oe = (f"{s['obs_vs_exp']:>8.2f}"
                  if s['obs_vs_exp'] is not None else "       —")
            print(
                f"{hits:>3} dez │ "
                f"{s['count']:>10} │ "
                f"{s['frequency'] * 100:>6.2f}% │ "
                f"{cum_up[hits] * 100:>6.2f}% │ "
                f"{last:>8} │ "
                f"{delay:>8} │ "
                f"{mean:>13} │ "
                f"{maximum:>6} │ "
                f"{p_teo} │ "
                f"{exp} │ "
                f"{oe}"
            )

        print("\nObservações:")
        print("  • Frequência = nº de concursos com exatamente aquela quantidade.")
        print("  • % acum = fração de concursos com ≥ `Qtde` dezenas.")
        print("  • Atraso = concursos desde a última ocorrência.")
        print("  • Média = total de concursos / frequência absoluta.")
        print("  • Maior = máximo intervalo observado (inclui inicial/atual).")
        print("  • Teórico = P(hipergeométrica) se o sorteio fosse uniforme.")
        print("  • obs/exp ≈ 1 → conforme esperado por acaso.")
        print("  • Atraso e frequência NÃO são previsões.")

        total = sum(s['count'] for s in self.stats.values())
        print(f"\nConferência: soma das frequências = {total} concursos.")


def run_custom_number_analysis(contests):
    print("\n" + "=" * 70)
    print("🎯 ANÁLISE PERSONALIZADA DE DEZENAS")
    print("=" * 70)
    print("Informe as dezenas que deseja analisar.")
    print("Exemplo: 01 02 08 11 14 16 17 19 20 25")
    print("Digite de 1 a 25 dezenas. Digite 0 para cancelar.\n")

    raw = input("Dezenas: ").strip()
    if not raw:
        print("Nenhuma dezena informada.")
        return

    try:
        dezenas = [int(x) for x in raw.replace(",", " ").replace(";", " ").split()]
    except ValueError:
        print("❌ Entrada inválida. Use somente números.")
        return

    if dezenas == [0]:
        print("Análise cancelada.")
        return
    if len(dezenas) != len(set(dezenas)):
        print("❌ Existem dezenas repetidas.")
        return
    if len(dezenas) > 25 or any(d < 1 or d > 25 for d in dezenas):
        print("❌ Informe de 1 a 25 dezenas distintas, entre 1 e 25.")
        return

    analyzer = CustomNumberSetAnalyzer(contests, dezenas)
    analyzer.print_report()


# ============================================================
# 5d. STRUCTURAL PATTERN ANALYZER
# ============================================================
class StructuralPatternAnalyzer:
    def __init__(self, contests):
        self.contests = contests

    def consecutive_runs(self):
        if not self.contests:
            return {'max_run': {'mean': None, 'std': None, 'p50': None,
                                'max': None, 'distribution': {}},
                    'n_pares_cons': {'mean': None, 'std': None, 'p50': None,
                                     'max': None, 'distribution': {}}}
        max_runs = []
        n_pairs_cons = []
        for c in self.contests:
            d = sorted(c['dezenas'])
            run = 1
            mx = 1
            for i in range(1, len(d)):
                if d[i] - d[i - 1] == 1:
                    run += 1
                    mx = max(mx, run)
                else:
                    run = 1
            max_runs.append(mx)
            n_pairs_cons.append(sum(1 for i in range(len(d) - 1)
                                    if d[i + 1] - d[i] == 1))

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
                'freq': (counts / total).tolist() if total else [0] * 10}

    def adjacent_distances(self):
        all_dist = []
        for c in self.contests:
            d = sorted(c['dezenas'])
            for i in range(len(d) - 1):
                all_dist.append(d[i + 1] - d[i])
        if not all_dist:
            return {'n': 0, 'mean': None, 'p50': None, 'max': None,
                    'distribution': {}}
        arr = np.array(all_dist, dtype=float)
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
            prev = set(self.contests[i - 1]['dezenas'])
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
        if cons['max_run']['mean'] is not None:
            print(f"\n   Runs consecutivos:")
            print(f"     max_run      : μ={cons['max_run']['mean']:.2f} "
                  f"P50={cons['max_run']['p50']:.0f} "
                  f"máx={cons['max_run']['max']}")
            print(f"     n_pares_cons : μ={cons['n_pares_cons']['mean']:.2f} "
                  f"P50={cons['n_pares_cons']['p50']:.0f} "
                  f"máx={cons['n_pares_cons']['max']}")

        finais = self.final_digits()
        print(f"\n   Terminações (0..9):")
        for d, f in enumerate(finais['freq']):
            print(f"     final {d}: {f*100:>5.2f}%")

        adj = self.adjacent_distances()
        if adj['n'] > 0:
            print(f"\n   Distâncias adjacentes: μ={adj['mean']:.2f} "
                  f"P50={adj['p50']:.0f} máx={adj['max']:.0f}  (n={adj['n']})")
        else:
            print(f"\n   Distâncias adjacentes: (amostra vazia)")

        rep = self.repeated_from_previous()
        if rep.get('mean') is not None:
            print(f"\n   Repetidas do concurso anterior: μ={rep['mean']:.2f} "
                  f"σ={rep['std']:.2f} P50={rep['p50']:.0f}")


# ============================================================
# 5e. ADAPTIVE GAME SCORER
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
        ranked = self.rank(games)
        return [g for _, g in ranked[:n_select]] if ranked else []

    def filter_valid(self, games):
        return [g for g in games if self.profile.passes(g)]


# ============================================================
# 5f-pre. DP para contar matrizes 5×5 0-1 com somas fixadas
# ============================================================
def _count_joint_matrices_cached(row_sums, col_sums):
    key = (tuple(row_sums), tuple(col_sums))
    if key in _JOINT_COUNT_CACHE:
        return _JOINT_COUNT_CACHE[key]

    from functools import lru_cache

    target_r = tuple(int(x) for x in row_sums)
    target_c = tuple(int(x) for x in col_sums)

    if (sum(target_r) != sum(target_c) or sum(target_r) != 15
            or any(x < 0 or x > 5 for x in target_r)
            or any(x < 0 or x > 5 for x in target_c)):
        _JOINT_COUNT_CACHE[key] = 0
        return 0

    @lru_cache(maxsize=None)
    def dp(row_idx, col_idx, col_state, row_count):
        if row_idx == 5:
            return 1 if col_state == target_c else 0

        target_row = target_r[row_idx]

        if row_count > target_row:
            return 0
        if row_count + (5 - col_idx) < target_row:
            return 0
        for j in range(5):
            rem = (5 - row_idx) if j >= col_idx else (4 - row_idx)
            if col_state[j] + rem < target_c[j]:
                return 0

        ways = 0

        if col_idx < 4:
            ways += dp(row_idx, col_idx + 1, col_state, row_count)
        else:
            if row_count == target_row:
                ways += dp(row_idx + 1, 0, col_state, 0)

        if col_state[col_idx] < target_c[col_idx]:
            new_col = list(col_state)
            new_col[col_idx] += 1
            new_col = tuple(new_col)
            new_rc = row_count + 1
            if col_idx < 4:
                ways += dp(row_idx, col_idx + 1, new_col, new_rc)
            else:
                if new_rc == target_row:
                    ways += dp(row_idx + 1, 0, new_col, 0)

        return ways

    result = dp(0, 0, (0,) * 5, 0)
    _JOINT_COUNT_CACHE[key] = result
    return result


# ============================================================
# 5f. LINE / COLUMN ANALYZER
# ============================================================
class LineColumnAnalyzer:
    def __init__(self, contests):
        self.contests = contests
        self.feats = [self._per_concurso(c) for c in contests]

    def _per_concurso(self, c):
        dz = set(c['dezenas'])
        linhas = tuple(len(dz & LINHAS[k])
                       for k in ('L1', 'L2', 'L3', 'L4', 'L5'))
        colunas = tuple(len(dz & COLUNAS[k])
                        for k in ('C1', 'C2', 'C3', 'C4', 'C5'))
        return {
            'concurso': c['concurso'],
            'linhas': linhas, 'colunas': colunas,
            'linhas_sorted': tuple(sorted(linhas, reverse=True)),
            'colunas_sorted': tuple(sorted(colunas, reverse=True)),
            'linhas_vazias': sum(1 for x in linhas if x == 0),
            'colunas_vazias': sum(1 for x in colunas if x == 0),
            'linhas_completas': sum(1 for x in linhas if x == 5),
            'colunas_completas': sum(1 for x in colunas if x == 5),
            'max_linha': max(linhas),
            'max_coluna': max(colunas),
        }

    @staticmethod
    def theoretical_prob(pattern):
        if sum(pattern) != 15:
            return 0.0
        if any(r < 0 or r > 5 for r in pattern):
            return 0.0
        num = 1
        for r in pattern:
            num *= comb(5, r)
        return num / comb(25, 15)

    @staticmethod
    def theoretical_prob_sorted(pattern):
        if sum(pattern) != 15:
            return 0.0
        if any(r < 0 or r > 5 for r in pattern):
            return 0.0
        counter = Counter(pattern)
        perms = factorial(5)
        for v in counter.values():
            perms //= factorial(v)
        num = 1
        for r in pattern:
            num *= comb(5, r)
        return perms * num / comb(25, 15)

    @staticmethod
    def theoretical_prob_joint(linhas, colunas):
        count = _count_joint_matrices_cached(linhas, colunas)
        return count / comb(25, 15)

    @staticmethod
    def _category(count, n_total):
        if n_total <= 0:
            return 'raro'
        freq = count / n_total
        if freq >= 0.005:
            return 'frequente'
        elif freq >= 0.001:
            return 'intermediario'
        else:
            return 'raro'

    @staticmethod
    def _empirical_percentile(gaps, current_delay):
        if len(gaps) < 5:
            return None
        count_le = sum(1 for g in gaps if g <= current_delay)
        return count_le / len(gaps) * 100.0

    def pattern_stats(self, which='linhas'):
        concursos = [c['concurso'] for c in self.contests]
        stats = {}
        for idx, f in enumerate(self.feats):
            pat = f[which]
            s = stats.get(pat)
            if s is None:
                stats[pat] = {
                    'count': 1, 'first_conc': concursos[idx],
                    'last_conc': concursos[idx],
                    'gaps': [], 'max_gap': 0,
                }
            else:
                gap = concursos[idx] - s['last_conc']
                s['count'] += 1
                s['gaps'].append(gap)
                if gap > s['max_gap']:
                    s['max_gap'] = gap
                s['last_conc'] = concursos[idx]
        return stats, concursos

    def ranking(self, which='linhas', min_count=3, method='delay'):
        stats, concursos = self.pattern_stats(which)
        if not concursos:
            return []
        last_conc = concursos[-1]
        n_total = len(concursos)
        rows = []

        for pat, s in stats.items():
            if s['count'] < min_count:
                continue
            delay = last_conc - s['last_conc']
            gaps = s['gaps']
            mu = float(np.mean(gaps)) if gaps else None
            sd = float(np.std(gaps, ddof=1)) if len(gaps) > 1 else None

            if method == 'delay':
                score = delay
            elif method == 'z_score':
                score = ((delay - mu) / sd
                         if (mu is not None and sd and sd > 0) else None)
            elif method == 'ratio':
                score = (delay / mu) if (mu and mu > 0) else None
            else:
                raise ValueError(f"method inválido: {method}")
            if score is None:
                continue

            if which in ('linhas', 'colunas'):
                p_teo = self.theoretical_prob(pat)
            else:
                p_teo = self.theoretical_prob_sorted(pat)

            exp_count = p_teo * n_total if p_teo is not None else None
            emp = self._empirical_percentile(gaps, delay)

            rows.append({
                'pattern': pat, 'count': s['count'],
                'freq': s['count'] / n_total,
                'category': self._category(s['count'], n_total),
                'last_conc': s['last_conc'], 'current_delay': delay,
                'mean_gap': mu, 'std_gap': sd, 'max_gap': s['max_gap'],
                'n_gaps': len(gaps),
                'p_teo': p_teo, 'exp_count': exp_count,
                'obs_vs_exp': (s['count'] / exp_count
                               if exp_count and exp_count > 0 else None),
                'empirical_percentile': emp,
                'score': float(score), 'method': method,
            })
        rows.sort(key=lambda r: r['score'], reverse=True)
        return rows

    def joint_stats(self):
        concursos = [c['concurso'] for c in self.contests]
        joint = defaultdict(lambda: {'count': 0, 'last_conc': None,
                                     'gaps': [], 'max_gap': 0})
        last_seen = {}
        for idx, f in enumerate(self.feats):
            key = (f['linhas'], f['colunas'])
            conc = concursos[idx]
            s = joint[key]
            s['count'] += 1
            if key in last_seen:
                gap = conc - last_seen[key]
                s['gaps'].append(gap)
                if gap > s['max_gap']:
                    s['max_gap'] = gap
            s['last_conc'] = conc
            last_seen[key] = conc
        return joint, concursos

    def joint_ranking(self, top_n=20, min_count=3,
                      compute_theoretical=True, sort_by='delay'):
        joint, concursos = self.joint_stats()
        if not concursos:
            return []
        last_conc = concursos[-1]
        n_total = len(concursos)
        rows = []

        for key, s in joint.items():
            if s['count'] < min_count:
                continue
            delay = last_conc - s['last_conc']
            gaps = s['gaps']
            mu = float(np.mean(gaps)) if gaps else None
            sd = float(np.std(gaps, ddof=1)) if len(gaps) > 1 else None
            rows.append({
                'linhas': key[0], 'colunas': key[1],
                'count': s['count'], 'freq': s['count'] / n_total,
                'category': self._category(s['count'], n_total),
                'last_conc': s['last_conc'], 'current_delay': delay,
                'mean_gap': mu, 'std_gap': sd, 'max_gap': s['max_gap'],
                'n_gaps': len(gaps),
                'empirical_percentile': self._empirical_percentile(gaps, delay),
            })

        if compute_theoretical and rows:
            for r in rows:
                cnt = _count_joint_matrices_cached(r['linhas'], r['colunas'])
                r['p_teo_joint'] = cnt / comb(25, 15)
                r['exp_count_joint'] = r['p_teo_joint'] * n_total
                r['obs_vs_exp_joint'] = (r['count'] / r['exp_count_joint']
                                          if r['exp_count_joint'] > 0 else None)

        if sort_by == 'delay':
            rows.sort(key=lambda r: r['current_delay'], reverse=True)
        elif sort_by == 'obs_vs_exp':
            rows.sort(key=lambda r: (r.get('obs_vs_exp_joint') or 0),
                      reverse=True)
        elif sort_by == 'expected_excess':
            rows.sort(
                key=lambda r: (r['current_delay']
                               / max(1, r.get('exp_count_joint') or 1)),
                reverse=True)
        else:
            rows.sort(key=lambda r: r['current_delay'], reverse=True)

        return rows[:top_n]

    def conditioning(self, condition_fn, description="condição"):
        hits = [f for f in self.feats if condition_fn(f)]
        n_total = len(self.feats)
        n_hits = len(hits)
        out = {'description': description, 'n_total': n_total,
               'n_hits': n_hits,
               'rate': n_hits / n_total if n_total else 0.0}
        if not hits:
            return out
        lin_agg = np.zeros(5)
        col_agg = np.zeros(5)
        for f in hits:
            for i, v in enumerate(f['linhas']):
                lin_agg[i] += v
            for i, v in enumerate(f['colunas']):
                col_agg[i] += v
        out['linhas_mean_per_concurso'] = (lin_agg / n_hits).tolist()
        out['colunas_mean_per_concurso'] = (col_agg / n_hits).tolist()
        return out

    def print_full_report(self, top_n=10):
        print(f"\n{'='*100}")
        print("🔲 LINHAS E COLUNAS (volante 5×5)")
        print(f"{'='*100}")

        n = len(self.feats)
        print(f"\n   Total de concursos: {n}")
        if n == 0:
            return

        print(f"\n   DISTRIBUIÇÃO POR LINHA (dezenas por concurso):")
        for i in range(5):
            vals = [f['linhas'][i] for f in self.feats]
            print(f"     L{i+1}: μ={np.mean(vals):.2f}  "
                  f"σ={np.std(vals):.2f}  máx={max(vals)}  "
                  f"vazias={sum(1 for v in vals if v==0)}  "
                  f"completas={sum(1 for v in vals if v==5)}")
        print(f"\n   DISTRIBUIÇÃO POR COLUNA:")
        for i in range(5):
            vals = [f['colunas'][i] for f in self.feats]
            print(f"     C{i+1}: μ={np.mean(vals):.2f}  "
                  f"σ={np.std(vals):.2f}  máx={max(vals)}  "
                  f"vazias={sum(1 for v in vals if v==0)}  "
                  f"completas={sum(1 for v in vals if v==5)}")

        for which in ('linhas', 'colunas'):
            rows = self.ranking(which=which, method='delay', min_count=3)
            print(f"\n   ⚠️  Padrões posicionais de {which.upper()} com "
                  f"MAIOR ATRASO ATUAL  (⚠️ atraso NÃO é previsão)")
            print(f"   μ(gap) = média dos gaps CONCLUÍDOS (intervalo em "
                  f"andamento NÃO entra)")
            hdr = (f"   {'padrão':<20} │ {'N':>4} │ {'freq%':>6} │ "
                   f"{'cat':<13} │ {'atraso':>7} │ {'μ(gap)':>6} │ "
                   f"{'σ':>5} │ {'nGap':>4} │ {'%ileEmp':>7} │ "
                   f"{'P_teo%':>7} │ {'exp':>6}")
            print(hdr)
            print("   " + "─" * len(hdr))
            for r in rows[:top_n]:
                pat = '-'.join(str(x) for x in r['pattern'])
                mu = f"{r['mean_gap']:.2f}" if r['mean_gap'] is not None else '—'
                sd = f"{r['std_gap']:.2f}" if r['std_gap'] is not None else '—'
                emp = (f"{r['empirical_percentile']:.0f}"
                       if r['empirical_percentile'] is not None else '—')
                pt = (f"{r['p_teo']*100:.2f}"
                      if r['p_teo'] is not None else '—')
                ex = (f"{r['exp_count']:.1f}"
                      if r['exp_count'] is not None else '—')
                print(f"   {pat:<20} │ {r['count']:>4} │ "
                      f"{r['freq']*100:>6.2f} │ {r['category']:<13} │ "
                      f"{r['current_delay']:>7} │ {mu:>6} │ {sd:>5} │ "
                      f"{r['n_gaps']:>4} │ {emp:>7} │ {pt:>7} │ {ex:>6}")

        for which in ('linhas_sorted', 'colunas_sorted'):
            rows = self.ranking(which=which, method='delay', min_count=3)
            label = ("LINHAS ordenado" if 'linhas' in which
                     else "COLUNAS ordenado")
            print(f"\n   ⚠️  Padrões {label} com MAIOR ATRASO ATUAL  "
                  f"(⚠️ NÃO preditivo)")
            hdr = (f"   {'padrão':<20} │ {'N':>4} │ {'freq%':>6} │ "
                   f"{'cat':<13} │ {'atraso':>7} │ {'μ(gap)':>6} │ "
                   f"{'nGap':>4} │ {'%ileEmp':>7} │ {'P_teo%':>7} │ "
                   f"{'exp':>6} │ {'obs/exp':>7}")
            print(hdr)
            print("   " + "─" * len(hdr))
            for r in rows[:top_n]:
                pat = '-'.join(str(x) for x in r['pattern'])
                mu = f"{r['mean_gap']:.2f}" if r['mean_gap'] is not None else '—'
                emp = (f"{r['empirical_percentile']:.0f}"
                       if r['empirical_percentile'] is not None else '—')
                pt = (f"{r['p_teo']*100:.2f}"
                      if r['p_teo'] is not None else '—')
                ex = (f"{r['exp_count']:.1f}"
                      if r['exp_count'] is not None else '—')
                oe = (f"{r['obs_vs_exp']:.2f}"
                      if r['obs_vs_exp'] is not None else '—')
                print(f"   {pat:<20} │ {r['count']:>4} │ "
                      f"{r['freq']*100:>6.2f} │ {r['category']:<13} │ "
                      f"{r['current_delay']:>7} │ {mu:>6} │ "
                      f"{r['n_gaps']:>4} │ {emp:>7} │ {pt:>7} │ "
                      f"{ex:>6} │ {oe:>7}")

        print(f"\n   ⚠️  Padrões CONJUNTOS (linhas × colunas) com "
              f"MAIOR ATRASO ATUAL  (⚠️ NÃO preditivo)")
        print(f"   min_count=3 — padrões raríssimos excluídos. "
              f"P_teo via matrizes 5×5.")
        rows = self.joint_ranking(top_n=top_n, min_count=3,
                                  compute_theoretical=True)
        hdr = (f"   {'linhas':<12} {'colunas':<12} │ {'N':>4} │ "
               f"{'freq%':>6} │ {'cat':<13} │ {'atraso':>7} │ "
               f"{'μ(gap)':>6} │ {'P_teo%':>10} │ {'obs/exp':>7}")
        print(hdr)
        print("   " + "─" * len(hdr))
        for r in rows:
            lin = '-'.join(str(x) for x in r['linhas'])
            col = '-'.join(str(x) for x in r['colunas'])
            mu = f"{r['mean_gap']:.2f}" if r['mean_gap'] is not None else '—'
            pt = (f"{r['p_teo_joint']*100:.4f}"
                  if r.get('p_teo_joint') is not None else '—')
            oe = (f"{r['obs_vs_exp_joint']:.2f}"
                  if r.get('obs_vs_exp_joint') is not None else '—')
            print(f"   {lin:<12} {col:<12} │ {r['count']:>4} │ "
                  f"{r['freq']*100:>6.2f} │ {r['category']:<13} │ "
                  f"{r['current_delay']:>7} │ {mu:>6} │ "
                  f"{pt:>10} │ {oe:>7}")

        print(f"\n   CONDIÇÕES (específicas ≠ agregadas):")
        examples = [
            ("L1 com 4 dezenas  [específica]", lambda f: f['linhas'][0] == 4),
            ("C1 com 4 dezenas  [específica]", lambda f: f['colunas'][0] == 4),
            ("ALGUMA linha completa  [agregada]",
             lambda f: f['linhas_completas'] >= 1),
            ("ALGUMA coluna completa  [agregada]",
             lambda f: f['colunas_completas'] >= 1),
            ("Linha vazia", lambda f: f['linhas_vazias'] >= 1),
            ("Coluna vazia", lambda f: f['colunas_vazias'] >= 1),
        ]
        for desc, fn in examples:
            c = self.conditioning(fn, desc)
            if c['n_hits'] == 0:
                print(f"     {desc}: 0 concursos")
                continue
            print(f"     {desc}: n={c['n_hits']} ({c['rate']*100:.2f}%)")
            print(f"       μ linhas : "
                  f"{[round(x, 2) for x in c['linhas_mean_per_concurso']]}")
            print(f"       μ colunas: "
                  f"{[round(x, 2) for x in c['colunas_mean_per_concurso']]}")

        print(f"\n   ⚠️  Atraso NÃO é previsão. %ileEmp = posição do atraso "
              f"atual entre gaps CONCLUÍDOS.")
        print(f"   ⚠️  P_teo é referência combinatória. obs/exp próximo de 1 "
              f"= conforme o esperado por acaso.")

    def per_concurso_rows(self):
        out = []
        for f in self.feats:
            out.append({
                'concurso': f['concurso'],
                'L1': f['linhas'][0], 'L2': f['linhas'][1],
                'L3': f['linhas'][2], 'L4': f['linhas'][3],
                'L5': f['linhas'][4],
                'C1': f['colunas'][0], 'C2': f['colunas'][1],
                'C3': f['colunas'][2], 'C4': f['colunas'][3],
                'C5': f['colunas'][4],
                'linhas_vazias': f['linhas_vazias'],
                'colunas_vazias': f['colunas_vazias'],
                'linhas_completas': f['linhas_completas'],
                'colunas_completas': f['colunas_completas'],
                'max_linha': f['max_linha'],
                'max_coluna': f['max_coluna'],
                'linhas_pattern': '-'.join(str(x) for x in f['linhas']),
                'colunas_pattern': '-'.join(str(x) for x in f['colunas']),
            })
        return out

    def export_csvs(self, out_dir=None):
        out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
        files = []

        p = os.path.join(out_dir, 'linhas_colunas_por_concurso.csv')
        rows = self.per_concurso_rows()
        if rows:
            with open(p, 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())
                                   + ['version'])
                w.writeheader()
                for r in rows:
                    w.writerow({**r, 'version': VERSION})
            files.append(p)
            print(f"   💾 {p}")

        for which in ('linhas', 'colunas', 'linhas_sorted', 'colunas_sorted'):
            rk = self.ranking(which=which, method='delay', min_count=3)
            p = os.path.join(out_dir, f'atrasos_{which}.csv')
            with open(p, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['pattern', 'count', 'freq', 'category',
                            'last_conc', 'current_delay',
                            'mean_gap', 'std_gap', 'max_gap', 'n_gaps',
                            'empirical_percentile',
                            'p_teo', 'exp_count', 'obs_vs_exp', 'version'])
                for r in rk:
                    pat = '-'.join(str(x) for x in r['pattern'])
                    w.writerow([
                        pat, r['count'], round(r['freq'], 6),
                        r['category'], r['last_conc'], r['current_delay'],
                        (round(r['mean_gap'], 4)
                         if r['mean_gap'] is not None else None),
                        (round(r['std_gap'], 4)
                         if r['std_gap'] is not None else None),
                        r['max_gap'], r['n_gaps'],
                        (round(r['empirical_percentile'], 2)
                         if r['empirical_percentile'] is not None else None),
                        (round(r['p_teo'], 8)
                         if r['p_teo'] is not None else None),
                        (round(r['exp_count'], 4)
                         if r['exp_count'] is not None else None),
                        (round(r['obs_vs_exp'], 4)
                         if r['obs_vs_exp'] is not None else None),
                        VERSION,
                    ])
            files.append(p)
            print(f"   💾 {p}")

        p = os.path.join(out_dir, 'padroes_conjuntos_linhas_colunas.csv')
        rows = self.joint_ranking(top_n=100000, min_count=1,
                                  compute_theoretical=False)
        with open(p, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['linhas', 'colunas', 'count', 'freq', 'category',
                        'last_conc', 'current_delay', 'mean_gap',
                        'std_gap', 'max_gap', 'n_gaps',
                        'empirical_percentile', 'version'])
            for r in rows:
                lin = '-'.join(str(x) for x in r['linhas'])
                col = '-'.join(str(x) for x in r['colunas'])
                w.writerow([
                    lin, col, r['count'], round(r['freq'], 6),
                    r['category'], r['last_conc'], r['current_delay'],
                    (round(r['mean_gap'], 4)
                     if r['mean_gap'] is not None else None),
                    (round(r['std_gap'], 4)
                     if r['std_gap'] is not None else None),
                    r['max_gap'], r['n_gaps'],
                    (round(r['empirical_percentile'], 2)
                     if r['empirical_percentile'] is not None else None),
                    VERSION,
                ])
        files.append(p)
        print(f"   💾 {p}")

        conditions = [
            ('L1_4', lambda f: f['linhas'][0] == 4),
            ('C1_4', lambda f: f['colunas'][0] == 4),
            ('linha_completa', lambda f: f['linhas_completas'] >= 1),
            ('coluna_completa', lambda f: f['colunas_completas'] >= 1),
            ('linha_vazia', lambda f: f['linhas_vazias'] >= 1),
            ('coluna_vazia', lambda f: f['colunas_vazias'] >= 1),
        ]
        p = os.path.join(out_dir, 'condicoes_linhas_colunas.csv')
        with open(p, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['condicao', 'n_hits', 'n_total', 'rate',
                        'mu_L1', 'mu_L2', 'mu_L3', 'mu_L4', 'mu_L5',
                        'mu_C1', 'mu_C2', 'mu_C3', 'mu_C4', 'mu_C5',
                        'version'])
            for name, fn in conditions:
                c = self.conditioning(fn, name)
                if c['n_hits'] == 0:
                    w.writerow([name, 0, c['n_total'], 0,
                                None, None, None, None, None,
                                None, None, None, None, None, VERSION])
                    continue
                w.writerow([name, c['n_hits'], c['n_total'],
                            round(c['rate'], 6),
                            *[round(x, 4)
                              for x in c['linhas_mean_per_concurso']],
                            *[round(x, 4)
                              for x in c['colunas_mean_per_concurso']],
                            VERSION])
        files.append(p)
        print(f"   💾 {p}")

        return files


# ============================================================
# 6. GERADORES
# ============================================================
class RandomRestrictedGenerator:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def _ok(self, game, profile):
        if hasattr(profile, 'passes'):
            return profile.passes(game)
        f = _struct_features(game)
        for key, (lo, hi) in profile.ranges.items():
            if not (lo <= f[key] <= hi):
                return False
        return True

    def generate(self, profile, n_games, max_attempts=3000):
        out = []
        for _ in range(n_games):
            for _try in range(max_attempts):
                g = sorted(self.rng.sample(range(1, 26), 15))
                if self._ok(g, profile):
                    out.append(g)
                    break
            else:
                raise RuntimeError(
                    "Rejeição uniforme falhou (perfil muito restrito)")
        return out


def generate_random_unrestricted(rng, n_games):
    return [sorted(rng.sample(range(1, 26), 15)) for _ in range(n_games)]


class GeneratorAdapter:
    CANDIDATE_MODULES = (
        'lotofacil_lab_v50_1_4',
        'lotofacil_v50_1_4',
        'lotofacil_v50',
        'lotofacil_v495',
        'lotofacil_v49_5',
        'lotofacil',
    )

    def __init__(self, verbose=True):
        self.verbose = verbose
        self.module_name = None
        self.module = self._try_import()
        self.signature_ok = self._check_signature()
        self.available = self.module is not None and self.signature_ok
        if verbose:
            if self.available:
                print(f"✅ Gerador '{self.module_name}' importado — PortfolioOptimizer disponível")
            else:
                print("⚠️  Gerador externo NÃO disponível — backtest com gerador real "
                      "NÃO será executado")

    def _try_import(self):
        for name in self.CANDIDATE_MODULES:
            try:
                mod = importlib.import_module(name)
                self.module_name = name
                return mod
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

    def generate(self, contests, profile, n_games, seed=None):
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
                                  n_candidates=10000,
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
# 7. FINANCEIRO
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
    n_com_premio = 0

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

        n_com_premio += 1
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
        'n_testados': len(draws),
        'n_com_premio': n_com_premio,
        'n_bets': len(hits_all),
        'n_apostas_financeiras': n_com_premio * len(portfolio),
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
# 8. BACKTEST CLÁSSICO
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
        print("   ⚠️  Gerador externo indisponível → braço 'generator_real' "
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
        n_com_premio = 0

        for r in rows:
            for h in r['hits']:
                all_hits.append(h)
                dist[h] += 1
            try:
                prizes, custo = _prizes_for(r['concurso'],
                                            prize_mode, prizes_hist)
            except MissingPrizeError:
                draws_sem.append(r['concurso'])
                continue
            n_com_premio += 1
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
            'n_testados': len(rows),
            'n_com_premio': n_com_premio,
            'n_apostas_total': len(all_hits),
            'n_apostas_financeiras': n_com_premio * n_games,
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
        print(f"   Concursos testados={len(rows)}  "
              f"com prêmio={n_com_premio}  sem prêmio={len(draws_sem)}")
        print(f"   Apostas totais={len(all_hits)}  "
              f"apostas c/ prêmio={n_com_premio * n_games}")
        print(f"   Média hits={hits_arr.mean():.3f}  "
              f"σ={hits_arr.std(ddof=0):.3f}  máx={hits_arr.max()}")
        print(f"   ROI: R$ {premio_total:,.2f} - R$ {custo_total:,.2f} = "
              f"{roi:+.2f}%  [{prize_mode}]")
        if draws_sem:
            print(f"   ⚠️  {len(draws_sem)} concursos sem prêmio histórico "
                  f"— EXCLUÍDOS do ROI")

    print(f"\n{'='*100}")
    print("🔬 COMPARAÇÕES PAREADAS POR CONCURSO (bilateral + Holm)")
    print(f"{'='*100}")

    pair_results = []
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
        result = {
            'label': display, 'n': len(common),
            'mean_diff': float(np.mean(diffs)),
            'wins': wins, 'ties': ties, 'losses': losses,
            'p_value': float(p), 'ci': (lo, hi),
            'test': 'two-sided',
        }
        pair_results.append(result)
        return result

    if real_available:
        paired('generator_real', 'random_restricted',
               'gerador_real > aleat_restrito')
        paired('generator_real', 'random_unrestricted',
               'gerador_real > aleat_irrestrito')
    paired('random_restricted', 'random_unrestricted',
           'restrito > irrestrito')

    if pair_results:
        raw_ps = [r['p_value'] for r in pair_results]
        adjusted = holm_correction(raw_ps)
        for r, p_adj in zip(pair_results, adjusted):
            r['p_holm'] = float(p_adj)
            sig = "🔍" if p_adj < 0.05 else "  "
            winner = ("A>B" if r['mean_diff'] > 0 else
                      "B>A" if r['mean_diff'] < 0 else "=")
            print(f"   {r['label']}:  n={r['n']}  {winner}  "
                  f"diff={r['mean_diff']:+.4f}  "
                  f"IC95=[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]  "
                  f"p={r['p_value']:.4f}  p_Holm={p_adj:.4f} {sig}")
            print(f"      V={r['wins']}  E={r['ties']}  D={r['losses']}")

    print("\n⚠️  n≤30 é DIAGNÓSTICO, não validação estatística.")
    print("   Para conclusão robusta, repita em várias janelas walk-forward.")

    pairs_out = {r['label']: r for r in pair_results}
    return {'arms': arms, 'summary': summary, 'pairs': pairs_out,
            'config': {'n_test': n_test, 'n_games': n_games,
                       'seed': seed, 'window_profile': window_profile,
                       'pct': pct, 'prize_mode': prize_mode,
                       'generator_real_available': real_available}}


# ============================================================
# 8b. BACKTEST ADAPTATIVO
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

        if real_ok:
            pool_size = max(30, n_games * 4)
            cand = adapter.generate(train, local_profile, pool_size,
                                    seed=seed * 997 + i)
            if cand and len(cand) >= n_games:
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
                rng_local = random.Random(seed * 997 + i + 1)
                pick = rng_local.sample(cand, n_games)
                arms['real_unscored'].append({
                    'concurso': test['concurso'],
                    'dezenas_sorteadas': test['dezenas'],
                    'games': pick,
                    'hits': [len(set(g) & set(test['dezenas']))
                             for g in pick],
                })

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
        n_com_premio = 0
        for r in rows:
            hits.extend(r['hits'])
            try:
                prizes, custo_unit = _prizes_for(r['concurso'],
                                                 prize_mode, prizes_hist)
            except MissingPrizeError:
                draws_sem.append(r['concurso'])
                continue
            n_com_premio += 1
            custo += len(r['games']) * custo_unit
            for h in r['hits']:
                if h >= 11:
                    premio += prizes.get(h, 0.0)
        arr = np.array(hits)
        summary[label] = {
            'n_testados': len(rows),
            'n_com_premio': n_com_premio,
            'n_bets': len(hits),
            'n_apostas_financeiras': n_com_premio * n_games,
            'mean_hits': float(arr.mean()),
            'max_hits': int(arr.max()),
            'premio_total': premio,
            'custo_total': custo,
            'roi': (premio - custo) / custo * 100 if custo else 0.0,
            'draws_without_prize': draws_sem,
        }
        print(f"\n{label}:  testados={len(rows)}  com prêmio={n_com_premio}")
        print(f"   Apostas totais={len(hits)}  "
              f"apostas c/ prêmio={n_com_premio * n_games}")
        print(f"   Média hits={arr.mean():.3f}  máx={arr.max()}")
        print(f"   ROI: R$ {premio:,.2f} - R$ {custo:,.2f} = "
              f"{summary[label]['roi']:+.2f}%  [{prize_mode}]")
        if draws_sem:
            print(f"   ⚠️  {len(draws_sem)} concursos sem prêmio histórico")

    pair_results = []
    def _paired(a, b, label):
        by_c = lambda rows: {r['concurso']: np.mean(r['hits']) for r in rows}
        ca, cb = by_c(arms[a]), by_c(arms[b])
        common = sorted(set(ca) & set(cb))
        if len(common) < 3:
            print(f"   {label}: pares insuficientes")
            return None
        va = np.array([ca[c] for c in common])
        vb = np.array([cb[c] for c in common])
        diffs = va - vb
        t, p = ttest_rel(va, vb, alternative='two-sided')
        lo, hi = _bootstrap_ci_diff(va, vb, seed=seed)
        r = {'label': label, 'n': len(common),
             'mean_diff': float(np.mean(diffs)),
             'wins': int(np.sum(diffs > 0)),
             'losses': int(np.sum(diffs < 0)),
             'ties': int(np.sum(diffs == 0)),
             'p_value': float(p), 'ci': (lo, hi)}
        pair_results.append(r)
        return r

    print(f"\n🔬 COMPARAÇÕES PAREADAS (bilateral + Holm)")
    if arms['real_scored']:
        _paired('real_scored', 'real_unscored', 'A(scored) vs B(unscored)')
        _paired('real_scored', 'restricted', 'A(scored) vs C(restrito)')
        _paired('real_scored', 'unrestricted', 'A(scored) vs D(irrestrito)')

    if pair_results:
        raw_ps = [r['p_value'] for r in pair_results]
        adjusted = holm_correction(raw_ps)
        for r, p_adj in zip(pair_results, adjusted):
            r['p_holm'] = float(p_adj)
            sig = "🔍" if p_adj < 0.05 else "  "
            print(f"   {r['label']}:  n={r['n']}  diff={r['mean_diff']:+.4f}  "
                  f"IC95=[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}]  "
                  f"p={r['p_value']:.4f}  p_Holm={p_adj:.4f} {sig}")
            print(f"      V={r['wins']} E={r['ties']} D={r['losses']}")

    pairs_out = {r['label']: r for r in pair_results}
    return {'arms': arms, 'summary': summary, 'pairs': pairs_out,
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
    print(f"   Testados={agg['n_testados']}  com prêmio={agg['n_com_premio']}")
    print(f"   Apostas totais={agg['n_bets']}  "
          f"apostas c/ prêmio={agg['n_apostas_financeiras']}")
    print(f"   Custo R$ {agg['custo_total']:.2f}")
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
# 10. EXPORTS CSV (mantidos como API; fora do menu)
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
                    'L1', 'L2', 'L3', 'L4', 'L5', 'version'])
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


# ============================================================
# 11. RELATÓRIOS TXT/HTML (mantidos como API; fora do menu)
# ============================================================
def export_full_report_txt(contests, delays_all, bt_result=None,
                           line_col_analyzer=None, out_path=None):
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
                mu_s = f"{r['mean_gap']:.2f}" if r.get('mean_gap') is not None else '—'
                z_s = f"{r['z_score']:.2f}" if r.get('z_score') is not None else '—'
                emp_s = (f"{r['empirical_percentile']:.0f}%"
                         if r.get('empirical_percentile') is not None else '—')
                w(f"  {r['rank']:>2}. {r['combo']}  "
                  f"atraso={r['current_delay']}  μ={mu_s}  "
                  f"máx={r['max_gap']}  N={r['count']}  "
                  f"z={z_s}  %ileEmp={emp_s}")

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
        mu_s = f"{d['mean']:.2f}" if d['mean'] is not None else '—'
        w(f"\n{g}: estado={d['state']}  completos={d['n_cycles']}  "
          f"μ={mu_s}  máx={d['max']}  parcial={d['current_partial']}  "
          f"desde_última={d['concursos_desde_ultima_completa']}  "
          f"faltam={d['missing']}")

    if line_col_analyzer is not None:
        w("\n" + "=" * 100)
        w("4. LINHAS E COLUNAS (5×5)")
        w("=" * 100)
        lc = line_col_analyzer
        w(f"\nTotal de concursos: {len(lc.feats)}")
        for i, key in enumerate(('L1', 'L2', 'L3', 'L4', 'L5')):
            vals = [f['linhas'][i] for f in lc.feats]
            w(f"{key}: μ={np.mean(vals):.2f} σ={np.std(vals):.2f} "
              f"máx={max(vals)} vazias={sum(1 for v in vals if v==0)} "
              f"completas={sum(1 for v in vals if v==5)}")
        for i, key in enumerate(('C1', 'C2', 'C3', 'C4', 'C5')):
            vals = [f['colunas'][i] for f in lc.feats]
            w(f"{key}: μ={np.mean(vals):.2f} σ={np.std(vals):.2f} "
              f"máx={max(vals)} vazias={sum(1 for v in vals if v==0)} "
              f"completas={sum(1 for v in vals if v==5)}")

        for which in ('linhas', 'colunas', 'linhas_sorted', 'colunas_sorted'):
            label = {'linhas': 'POSICIONAL DE LINHAS',
                     'colunas': 'POSICIONAL DE COLUNAS',
                     'linhas_sorted': 'ORDENADO DE LINHAS',
                     'colunas_sorted': 'ORDENADO DE COLUNAS'}[which]
            w(f"\nTop padrões {label} com MAIOR ATRASO ATUAL "
              f"(⚠️ NÃO preditivo):")
            for r in lc.ranking(which, method='delay', min_count=3)[:5]:
                pat = '-'.join(str(x) for x in r['pattern'])
                pt = f"{r['p_teo']*100:.2f}" if r['p_teo'] is not None else '—'
                emp = (f"{r['empirical_percentile']:.0f}"
                       if r['empirical_percentile'] is not None else '—')
                w(f"  {pat}  N={r['count']} cat={r['category']} "
                  f"atraso={r['current_delay']} nGap={r['n_gaps']} "
                  f"%ileEmp={emp} P_teo={pt}%")
        w("\nTop padrões CONJUNTOS com MAIOR ATRASO ATUAL (⚠️ NÃO preditivo):")
        for r in lc.joint_ranking(top_n=5, min_count=3)[:5]:
            lin = '-'.join(str(x) for x in r['linhas'])
            col = '-'.join(str(x) for x in r['colunas'])
            pt = (f"{r['p_teo_joint']*100:.4f}"
                  if r.get('p_teo_joint') is not None else '—')
            oe = (f"{r['obs_vs_exp_joint']:.2f}"
                  if r.get('obs_vs_exp_joint') is not None else '—')
            w(f"  lin={lin} col={col}  N={r['count']} "
              f"cat={r['category']} atraso={r['current_delay']} "
              f"P_teo={pt}% obs/exp={oe}")

    if bt_result is not None:
        w("\n" + "=" * 100)
        w("5. BACKTEST WALK-FORWARD")
        w("=" * 100)
        w(f"config: {bt_result['config']}")
        for label, s in bt_result['summary'].items():
            if s is None:
                w(f"\n{label}: NÃO EXECUTADO")
                continue
            w(f"\n{label}:")
            w(f"  testados={s['n_testados']}  com prêmio={s['n_com_premio']}")
            w(f"  apostas totais={s['n_apostas_total']}  "
              f"apostas c/ prêmio={s['n_apostas_financeiras']}")
            w(f"  μ={s['mean_hits']:.3f}  σ={s['std_hits']:.3f}  "
              f"máx={s['max_hits']}")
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
                  f"IC95={pr['ci']}  p={pr['p_value']:.4f}  "
                  f"p_Holm={pr.get('p_holm', float('nan')):.4f}  "
                  f"V={pr['wins']} E={pr['ties']} D={pr['losses']}")

    w("\n" + "=" * 100)
    w("6. NOTA METODOLÓGICA")
    w("=" * 100)
    w("Atraso NÃO é previsão. P(k-comb) e P(posição) são referências.")
    w("Atraso atual é intervalo EM ANDAMENTO — não entra em μ/σ.")
    w("Ciclos usam CONCURSOS REAIS, não índice da lista.")
    w("ROI 'simulated' usa tabela fixa (11=7, 12=14, 13=35) — NÃO é rentabilidade histórica.")
    w("ROI 'historical' exige premios_lotofacil.csv; concursos sem prêmio")
    w("  são EXCLUÍDOS do ROI (contados à parte).")
    w("Comparações usam teste bilateral + IC95 bootstrap + Holm.")
    w("n≤30 é DIAGNÓSTICO, não prova estatística.")

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"   💾 {out_path}")
    return out_path


def export_html_report(contests, delays_all, bt_result=None,
                       line_col_analyzer=None, out_path=None):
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
        'P<sub>k</sub> = C(25-k,15-k)/C(25,15) e P(posição) = ∏C(5,rᵢ)/C(25,15) '
        'são referências. Atraso atual é intervalo <em>em andamento</em>.</div>')

    v = validate_contests(contests)
    if v['blocking']:
        parts.append(
            f'<div class="warn"><strong>{len(v["blocking"])} erros bloqueantes</strong>'
            f'<ul>' + ''.join(f'<li>{e}</li>' for e in v['blocking'][:10])
            + '</ul></div>')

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
                         "<th>N</th><th>z</th><th>%ileEmp</th></tr></thead><tbody>")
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
                    f"<td class='num'>{fmt(r['empirical_percentile'],0)}</td>"
                    f"</tr>")
            parts.append("</tbody></table>")

    if line_col_analyzer is not None:
        parts.append("<h2>Linhas e Colunas (5×5)</h2>")
        parts.append(
            '<div class="warn">⚠️ Rankings mostram <strong>maior atraso atual'
            '</strong>, não probabilidade futura. P_teo é referência '
            'combinatória. Atraso atual é intervalo <em>em andamento</em>.</div>')
        lc = line_col_analyzer
        parts.append("<h3>Distribuição</h3>")
        parts.append("<table><thead><tr>"
                     "<th>Grupo</th><th>μ</th><th>σ</th><th>Máx</th>"
                     "<th>Vazias</th><th>Completas</th></tr></thead><tbody>")
        for i, key in enumerate(('L1', 'L2', 'L3', 'L4', 'L5')):
            vals = [f['linhas'][i] for f in lc.feats]
            parts.append(
                f"<tr><td>{key}</td>"
                f"<td class='num'>{np.mean(vals):.2f}</td>"
                f"<td class='num'>{np.std(vals):.2f}</td>"
                f"<td class='num'>{max(vals)}</td>"
                f"<td class='num'>{sum(1 for v in vals if v==0)}</td>"
                f"<td class='num'>{sum(1 for v in vals if v==5)}</td></tr>")
        for i, key in enumerate(('C1', 'C2', 'C3', 'C4', 'C5')):
            vals = [f['colunas'][i] for f in lc.feats]
            parts.append(
                f"<tr><td>{key}</td>"
                f"<td class='num'>{np.mean(vals):.2f}</td>"
                f"<td class='num'>{np.std(vals):.2f}</td>"
                f"<td class='num'>{max(vals)}</td>"
                f"<td class='num'>{sum(1 for v in vals if v==0)}</td>"
                f"<td class='num'>{sum(1 for v in vals if v==5)}</td></tr>")
        parts.append("</tbody></table>")

    if bt_result is not None:
        parts.append("<h2>Backtest Walk-Forward</h2>")
        parts.append(f'<p class="small">config: {bt_result["config"]}</p>')
        parts.append("<table><thead><tr>"
                     "<th>Estratégia</th><th>Testados</th><th>c/ prêmio</th>"
                     "<th>Apostas tot.</th><th>Apostas fin.</th>"
                     "<th>μ hits</th><th>Máx</th><th>ROI</th>"
                     "</tr></thead><tbody>")
        for label, s in bt_result['summary'].items():
            if s is None:
                parts.append(f"<tr><td>{label}</td><td colspan='7' "
                             f"style='text-align:center;color:#999'>"
                             f"NÃO EXECUTADO</td></tr>")
                continue
            parts.append(
                f"<tr><td>{label}</td>"
                f"<td class='num'>{s['n_testados']}</td>"
                f"<td class='num'>{s['n_com_premio']}</td>"
                f"<td class='num'>{s['n_apostas_total']}</td>"
                f"<td class='num'>{s['n_apostas_financeiras']}</td>"
                f"<td class='num'>{fmt(s['mean_hits'],3)}</td>"
                f"<td class='num'>{s['max_hits']}</td>"
                f"<td class='num'>{s['roi']:+.2f}%</td></tr>")
        parts.append("</tbody></table>")

        pairs = bt_result.get('pairs', {})
        if pairs:
            parts.append("<h3>Comparações pareadas (bilateral + Holm)</h3>")
            parts.append("<table><thead><tr>"
                         "<th>Par</th><th>n</th><th>diff</th>"
                         "<th>IC95</th><th>p</th><th>p_Holm</th>"
                         "<th>V/E/D</th></tr></thead><tbody>")
            for name, pr in pairs.items():
                if pr is None:
                    parts.append(f"<tr><td>{name}</td><td colspan='6'>"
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
                    f"<td class='num'>{pr.get('p_holm', float('nan')):.4f}</td>"
                    f"<td class='num'>{pr['wins']}/{pr['ties']}/{pr['losses']}</td>"
                    f"</tr>")
            parts.append("</tbody></table>")

    parts.append(f"<hr><p class='small'>Lab v{VERSION}</p></body></html>")

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(''.join(parts))
    print(f"   💾 {out_path}")
    return out_path


# ============================================================
# 12. HELPERS DE MENU
# ============================================================
def _validate_adaptive_inputs(fixas, semifixas, excluidas,
                              min_semifixas, max_semifixas):
    errors = []
    warnings = []
    fixas = list(fixas)
    semifixas = list(semifixas)
    excluidas = list(excluidas)

    all_dz = fixas + semifixas + excluidas
    if any(not (1 <= x <= 25) for x in all_dz):
        errors.append("dezenas fora de 1..25")
    if len(set(fixas)) != len(fixas):
        errors.append(f"fixas com duplicatas: {fixas}")
    if len(set(semifixas)) != len(semifixas):
        errors.append(f"semifixas com duplicatas: {semifixas}")
    if len(set(excluidas)) != len(excluidas):
        errors.append(f"excluídas com duplicatas: {excluidas}")

    fs, ss, es = set(fixas), set(semifixas), set(excluidas)
    if fs & ss:
        errors.append(f"fixa∩semifixa: {sorted(fs & ss)}")
    if fs & es:
        errors.append(f"fixa∩excluída: {sorted(fs & es)}")
    if ss & es:
        errors.append(f"semifixa∩excluída: {sorted(ss & es)}")

    if len(fixas) > 15:
        errors.append(f"{len(fixas)} fixas > 15")
    if min_semifixas < 0:
        errors.append(f"min_semifixas={min_semifixas} < 0")
    if max_semifixas is not None and max_semifixas < min_semifixas:
        errors.append(f"max_semifixas={max_semifixas} < "
                      f"min_semifixas={min_semifixas}")
    if max_semifixas is not None and max_semifixas > len(semifixas):
        warnings.append(
            f"max_semifixas={max_semifixas} > {len(semifixas)} semifixas")
    if len(fixas) + len(semifixas) > 15 and min_semifixas == 0:
        warnings.append(
            f"fixas+semifixas = {len(fixas)+len(semifixas)} > 15. "
            f"OK se min_semifixas permite.")

    return errors, warnings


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
    print("     [2] weighted (blocos NÃO sobrepostos 30/100/300)")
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

    errors, warns = _validate_adaptive_inputs(
        fixas, semifixas, excluidas, mn, mx)
    if warns:
        print("\n   ⚠️  Avisos:")
        for w in warns:
            print(f"      - {w}")
    if errors:
        print("\n   ❌ Configuração inválida — ABORTANDO:")
        for e in errors:
            print(f"      - {e}")
        return None

    return AdaptiveStructuralProfile(
        contests, fixas=fixas, semifixas=semifixas,
        min_semifixas=mn, max_semifixas=mx, excluidas=excluidas,
        ranges=ranges, window_mode=window_mode)


# ============================================================
# 13. RELATÓRIO COMPLETO (API, não no menu)
# ============================================================
def _full_report(contests, prizes_hist):
    prize_mode = 'historical' if prizes_hist else 'simulated'
    print(f"\n📑 RELATÓRIO COMPLETO  (prize_mode={prize_mode})")

    print("\n⏳ [1/6] Ranking de atraso (k=3..6)...")
    delays = combinatorial_analysis(contests, ks=(3, 4, 5, 6),
                                    method='z_score', top_n=15, min_count=2)

    print("\n⏳ [2/6] Análise estrutural...")
    StructuralAnalyzer(contests).print_report(window=20)

    print("\n⏳ [3/6] Ciclos e grupos...")
    CycleAnalyzer(contests).print_report()

    print("\n⏳ [4/6] Linhas e colunas (5×5)...")
    lc = LineColumnAnalyzer(contests)
    lc.print_full_report(top_n=10)

    print("\n⏳ [5/6] Backtest walk-forward...")
    bt = walk_forward_backtest(contests, n_test=20, n_games=5,
                               use_real_generator=True, seed=42,
                               prize_mode=prize_mode,
                               prizes_hist=prizes_hist)

    print("\n⏳ [6/6] Exportando relatórios...")
    export_full_report_txt(contests, delays, bt_result=bt,
                           line_col_analyzer=lc)
    export_html_report(contests, delays, bt_result=bt,
                       line_col_analyzer=lc)
    export_delay_csv(contests)
    export_structural_csv(contests)
    lc.export_csvs()
    if bt is not None:
        export_backtest_csv(bt)


# ============================================================
# 14. MENU
# ============================================================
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
        print("[7]  Análise personalizada de dezenas")
        print("[8]  Perfil estrutural adaptativo + backtest")
        print("[9]  Analisar fixas vs estrutura histórica")
        print("[10] Analisar padrões pequenos")
        print("[11] Linhas e colunas (volante 5×5)")
        print("[12] Análise de grupos ausentes (k=3..6)")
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
            use_real = (input("   Tentar importar gerador? (s/n) [s]: ")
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
            run_custom_number_analysis(contests)

        elif op == '8':
            if not can_run_bt:
                print("❌ Backtest adaptativo desabilitado.")
                continue
            prof = _ask_adaptive_profile(contests)
            if prof is None:
                continue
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

        elif op == '9':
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

        elif op == '10':
            StructuralPatternAnalyzer(contests).print_report()

        elif op == '11':
            print("\n🔲 LINHAS E COLUNAS (volante 5×5)")
            print("   ℹ️  min_count=3: padrões com < 3 ocorrências são omitidos.")
            print("   ℹ️  μ(gap) = média dos gaps CONCLUÍDOS (sem o atraso atual).")
            print("   ℹ️  P_teo: combinatória. obs/exp ≈ 1 = conforme esperado.\n")
            lc = LineColumnAnalyzer(contests)
            try:
                top_n = int(input("   Top N [10]: ").strip() or "10")
            except Exception:
                top_n = 10
            lc.print_full_report(top_n=top_n)
            save = (input("\n   Exportar CSVs? (s/n) [n]: ")
                    .strip().lower() == 's')
            if save:
                lc.export_csvs()

        elif op == '12':
            print("\n   [1] Ternos (k=3)  [2] Quadras (k=4)  [3] Quinas (k=5)  "
                  "[4] Senas (k=6)  [5] Todos")
            c = input("   Escolha [5]: ").strip() or "5"
            ks = {'1': (3,), '2': (4,), '3': (5,), '4': (6,),
                  '5': (3, 4, 5, 6)}.get(c, (3, 4, 5, 6))
            print("\n   Ranking: [1] delay_ratio (atraso/E(T))  [2] z_theo  "
                  "[3] delay  [4] z_score amostral")
            mc = input("   Escolha [1]: ").strip() or "1"
            method = {'1': 'delay_ratio', '2': 'z_theo',
                      '3': 'delay', '4': 'z_score'}.get(mc, 'delay_ratio')
            try:
                min_c = int(input("   min_count [1]: ").strip() or "1")
            except Exception:
                min_c = 1
            try:
                top_n = int(input("   Top N [15]: ").strip() or "15")
            except Exception:
                top_n = 15
            for k in ks:
                an = get_absent_analyzer(contests, k)
                print_absent_delay_ranking(an, method=method, top_n=top_n, min_count=min_c)

        elif op == '0':
            print("\nAté logo.")
            break
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    main()

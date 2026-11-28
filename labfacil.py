#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — LABORATÓRIO ESTATÍSTICO E DE BACKTEST  (v2.0.0)
Script independente — audita o histórico e valida o gerador v49.5
sem modificá-lo. Nenhuma conclusão de "tendência" é exibida sem janela,
tamanho da amostra e comparação com o esperado por acaso.

CORREÇÕES APLICADAS NESTA VERSÃO (sobre v1.0.0):
  ✓ Não modifica a classe importada do v49.5 (removido Opt.run = None)
  ✓ Adaptador explícito (GeneratorAdapter) com verificação de assinatura
  ✓ Fallback NUNCA é rotulado como "gerador" — só executa baselines
  ✓ Ciclos: máquina de 3 estados (not_started / in_progress / completed)
  ✓ ROI separado em 'historical' (se premios_lotofacil.csv existir)
    e 'simulated' (tabela fixa) — o modo é impresso em todo relatório
  ✓ anomaly_score rebaixado a métrica EXPERIMENTAL; default = z_score
  ✓ Percentil EMPÍRICO calculado on-demand a partir dos gaps históricos
  ✓ Atraso atual marcado como intervalo EM ANDAMENTO (não entra em μ/σ)
  ✓ Validação de CSV: header detectado, datas, duplicatas, monotonicidade
  ✓ n_test=0 e window=0 não quebram mais (-0 != 0 em slicing)
  ✓ Backtest armazena dezenas_sorteadas direto no resultado
  ✓ Backtest inclui vitórias/empates/derrotas por concurso + IC bootstrap
  ✓ CSV de backtest exporta por jogo (não só médias)
  ✓ binomtest removido (não utilizado)
  ✓ Caches simples para evitar reindexação em menu
  ✓ Metadados (versão, semente, parâmetros) em todos os relatórios

AVISO MATEMÁTICO:
  Atraso NÃO é previsão. P(k-comb aparecer) = C(25-k,15-k)/C(25,15)
  é constante em sorteio justo. Intervalos são geométricos com memória nula.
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

# Filtro conservador: NÃO silencia tudo.
warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')

# ============================================================
# CONSTANTES
# ============================================================
VERSION = "2.0.0"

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

# Tabela FIXA de simulação — NÃO é ROI histórico real.
SIMULATED_PRIZE_TABLE = {11: 6.0, 12: 12.0, 13: 30.0, 14: 1500.0, 15: 1800000.0}
SIMULATED_CUSTO = 3.5

CSV_RESULTS = 'resultados_lotofacil.csv'
CSV_PRIZES  = 'premios_lotofacil.csv'

# cache de analisadores por (k, n_contests, último_concurso)
_ANALYZER_CACHE = {}


# ============================================================
# 0. CARREGAMENTO E VALIDAÇÃO
# ============================================================
def _try_parse_date(s):
    for fmt in ('%d/%m/%Y', '%Y-%m-%d', '%d-%m-%Y', '%Y/%m/%d'):
        try:
            return datetime.strptime(s.strip(), fmt)
        except Exception:
            continue
    return None


def load_all_contests(csv_file=CSV_RESULTS, verbose=True):
    """
    Lê CSV de resultados. Formato esperado (separador detectado):
      concurso;data;d1;d2;...;d15
    Header é auto-detectado. Nunca descarta linha por ser a primeira.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, csv_file)
    if not os.path.exists(path):
        print(f"❌ Arquivo não encontrado: {path}")
        return None

    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    # detectar separador
    delim = ';'
    for d in (';', ',', '\t'):
        if d in text.split('\n')[0]:
            delim = d
            break

    rows = list(csv.reader(text.splitlines(), delimiter=delim))
    if not rows:
        return []

    # detectar header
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


def validate_contests(contests):
    """
    Retorna dict com 'blocking' (impede backtest) e 'warnings'.
    """
    res = {'blocking': [], 'warnings': []}
    if not contests:
        res['blocking'].append('Histórico vazio')
        return res

    # duplicatas
    seen = {}
    for c in contests:
        cc = c['concurso']
        if cc in seen:
            if seen[cc] != c['dezenas']:
                res['blocking'].append(
                    f"Concurso {cc} duplicado com dezenas diferentes")
            else:
                res['warnings'].append(f"Concurso {cc} duplicado idêntico")
        seen[cc] = c['dezenas']

    # ordem e gaps
    concursos = [c['concurso'] for c in contests]
    for a, b in zip(concursos[:-1], concursos[1:]):
        if b <= a:
            res['blocking'].append(f"Ordem não-crescente: {a} → {b}")
        elif b - a > 1:
            res['warnings'].append(f"Gap: {b - a - 1} concursos entre {a} e {b}")

    # datas
    dates = []
    bad_dates = 0
    for c in contests:
        d = _try_parse_date(c['data'])
        dates.append(d)
        if d is None:
            bad_dates += 1
    if bad_dates:
        res['warnings'].append(f"{bad_dates} datas inválidas/não reconhecidas")

    # monotonicidade de datas
    valid_dates = [(c['concurso'], d) for c, d in zip(contests, dates) if d is not None]
    inversions = 0
    for (_, d1), (_, d2) in zip(valid_dates[:-1], valid_dates[1:]):
        if d2 < d1:
            inversions += 1
    if inversions:
        res['warnings'].append(
            f"{inversions} inversões data↔concurso — suspeitar do CSV")

    return res


def load_historical_prizes(csv_file=CSV_PRIZES, verbose=True):
    """
    Carrega tabela de prêmios históricos. Formato esperado:
      concurso;premio_11;premio_12;premio_13;premio_14;premio_15;custo_aposta
    Se arquivo não existir, retorna None (força modo simulado).
    """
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
# 1. COMBINATÓRIA — ATRASO DE k-COMBINAÇÕES
# ============================================================
class CombinationDelayAnalyzer:
    """
    Para cada k-subconjunto de {1..25}:

      count, first_seen, last_seen
      mean_gap, std_gap, max_gap       (baseados em gaps CONCLUÍDOS)
      current_delay                    (intervalo EM ANDAMENTO — censurado)
      z_score                          (current_delay vs μ/σ históricos)
      percentile_normal_approx         (CDF normal — apenas aproximação)
      empirical_percentile             (calculado on-demand para top-N)
      excess_ratio                     (current_delay / max_gap concluído)

    ⚠️  O atraso atual NÃO entra no cálculo de μ/σ.
        É um intervalo censurado (em andamento).
    """
    NAMES = {3: 'TRINCAS', 4: 'QUADRAS', 5: 'QUINAS', 6: 'SENAS'}

    def __init__(self, contests, k=3):
        assert 3 <= k <= 6
        self.k = k
        self.contests = contests
        self.n_contests = len(contests)
        self.p_theoretical = comb(25 - k, 15 - k) / comb(25, 15)
        self.expected_gap = 1.0 / self.p_theoretical
        self.stats = {}
        t0 = time.time()
        self._fit()
        self.fit_time = time.time() - t0

    def _fit(self):
        stats = self.stats
        k = self.k
        for idx, c in enumerate(self.contests):
            dz = sorted(c['dezenas'])
            for combo in combinations(dz, k):
                s = stats.get(combo)
                if s is None:
                    stats[combo] = {
                        'count': 1,
                        'first_seen': idx,
                        'last_seen': idx,
                        'max_gap': 0,
                        'gap_count': 0,
                        'mean_gap': 0.0,
                        'M2': 0.0,
                    }
                else:
                    gap = idx - s['last_seen']
                    s['count'] += 1
                    s['gap_count'] += 1
                    gc = s['gap_count']
                    delta = gap - s['mean_gap']
                    s['mean_gap'] += delta / gc
                    s['M2'] += delta * (gap - s['mean_gap'])
                    if gap > s['max_gap']:
                        s['max_gap'] = gap
                    s['last_seen'] = idx

    def current_delay(self, s):
        return self.n_contests - 1 - s['last_seen']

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
        """
        Percentil empírico:
            #{gaps_concluídos ≤ current_delay} / n_gaps_concluídos × 100

        Verifica a posição do atraso ATUAL na distribuição dos intervalos
        CONCLUÍDOS. Se n_gaps < 5, retorna None (amostra insuficiente).
        """
        combo_set = set(combo)
        appearances = [i for i, c in enumerate(self.contests)
                       if combo_set <= set(c['dezenas'])]
        if len(appearances) < 2:
            return None, 0
        gaps = [appearances[i+1] - appearances[i]
                for i in range(len(appearances) - 1)]
        if len(gaps) < 5:
            return None, len(gaps)
        current = self.n_contests - 1 - appearances[-1]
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

        # enriquece top-N com percentil empírico
        out = []
        for score, combo, s in rows[:top_n]:
            emp, n_gaps = self.empirical_percentile(combo)
            out.append({
                'score': float(score),
                'combo': combo,
                'stats': s,
                'empirical_percentile': emp,
                'n_gaps_used': n_gaps,
            })
        return out

    def summary(self):
        total = comb(25, self.k)
        return {
            'k': self.k,
            'total_possible': total,
            'appeared_at_least_once': len(self.stats),
            'never_appeared': total - len(self.stats),
            'p_theoretical': self.p_theoretical,
            'expected_gap': self.expected_gap,
            'n_contests': self.n_contests,
            'fit_time': self.fit_time,
        }


def get_analyzer(contests, k):
    key = (k, len(contests), contests[-1]['concurso'] if contests else None)
    if key not in _ANALYZER_CACHE:
        _ANALYZER_CACHE[key] = CombinationDelayAnalyzer(contests, k=k)
    return _ANALYZER_CACHE[key]


def print_delay_ranking(analyzer, contests, method='z_score', top_n=15, min_count=2):
    print(f"\n{'='*100}")
    print(f"📊 {CombinationDelayAnalyzer.NAMES[analyzer.k]} (k={analyzer.k}) | ranking={method}")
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
        combo = r['combo']
        combo_str = '-'.join(f"{x:02d}" for x in combo)
        ult = contests[s['last_seen']]['concurso']
        sd = analyzer.std_gap(s)
        z = analyzer.z_score(s)
        pn = analyzer.percentile_normal_approx(s)
        pe = r['empirical_percentile']
        print(f"   {i:>3} │ {combo_str:<22} │ {ult:>8} │ "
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
            'last_concurso': ult,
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
    print(f"   * %ileEmp = fração de gaps CONCLUÍDOS ≤ atraso atual (amostra real).")
    print(f"   * %ileN   = aproximação normal (pode ser enganosa em caudas).")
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
    grupos_vec = [sum(1 for x in d if x in GRUPOS[g]) for g in ('G1','G2','G3','G4','G5')]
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
        n = len(self.contests)
        recent = self.feats[-window:]
        out = {'n_total': n, 'n_recent': len(recent), 'window': window}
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
        print(f"📐 ANÁLISE ESTRUTURAL (janela recente = {s['n_recent']} concursos)")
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
# 3. CICLOS (máquina de 3 estados)
# ============================================================
class CycleAnalyzer:
    def __init__(self, contests):
        self.contests = contests

    def group_coverage_cycles(self):
        """
        Para cada grupo, três estados bem definidos:
          not_started     — nenhuma dezena do grupo saiu desde o último reset
          in_progress     — parcial em andamento
          completed       — ciclo fechado em algum concurso

        'partial_start' é zerado APÓS completar.
        'current_partial' só conta concursos desde partial_start.
        """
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
                # se o grupo não saiu neste concurso e não há ciclo em
                # andamento, simplesmente continua "not_started".

            if partial_start is not None:
                state = 'in_progress'
                current_partial = len(self.contests) - partial_start
                current_seen = sorted(seen)
                missing = sorted(gset - seen)
            else:
                state = 'not_started' if last_complete_idx is None else 'completed'
                # se o último concurso completou, current_partial = 0
                current_partial = 0
                current_seen = []
                missing = sorted(gset)

            concursos_desde_ultima = (
                len(self.contests) - 1 - last_complete_idx
                if last_complete_idx is not None else None
            )

            out[gname] = {
                'state': state,
                'cycles': cycles,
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
            appearances = [i for i, c in enumerate(self.contests)
                           if d in c['dezenas']]
            gaps = [appearances[i+1] - appearances[i]
                    for i in range(len(appearances) - 1)]
            last = appearances[-1] if appearances else -1
            current_delay = (len(self.contests) - 1 - last) if last >= 0 else len(self.contests)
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

        print("\n   Ciclos de cobertura por grupo (tempo até todas as 5 dezenas saírem):")
        cyc = self.group_coverage_cycles()
        for g, d in cyc.items():
            print(f"     {g}: estado={d['state']}  |  ciclos completos={d['n_cycles']}  "
                  f"|  média={d['mean']}  máx={d['max']}  "
                  f"|  parcial atual={d['current_partial']}  "
                  f"|  desde última completa={d['concursos_desde_ultima_completa']}  "
                  f"|  faltam={d['missing']}")

        print("\n   Recorrência de configurações [n1..n5] (top 10):")
        rec = self.structural_config_recurrence()
        print(f"     {rec['n_configs']} configs distintas em {rec['total']} concursos")
        for cfg, cnt, frac in rec['top'][:10]:
            print(f"     {list(cfg)}: {cnt} ({frac*100:.2f}%)")

        print("\n   Top 10 dezenas por atraso atual:")
        gaps = self.dezena_gaps()
        for d, info in sorted(gaps.items(),
                              key=lambda kv: kv[1]['current_delay'],
                              reverse=True)[:10]:
            mg = info['mean_gap']
            print(f"     {d:02d}: atraso={info['current_delay']}  "
                  f"μ={mg:.2f}" if mg is not None else
                  f"     {d:02d}: atraso={info['current_delay']}  μ=—  "
                  f"máx={info['max_gap']}  N={info['count']}")


# ============================================================
# 4. PERFIL ESTRUTURAL CONFIGURÁVEL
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
# 5. ADAPTADOR DO GERADOR v49.5 (sem mutação)
# ============================================================
class GeneratorAdapter:
    """
    Importa opcionalmente o módulo v49.5 e chama PortfolioOptimizer.optimize()
    SEM modificar a classe. Se qualquer etapa falhar, retorna None — o
    backtest então NÃO roda o braço 'generator_real'.
    """
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.module = self._try_import()
        self.signature_ok = self._check_signature()
        self.available = self.module is not None and self.signature_ok
        if verbose:
            if self.available:
                print(f"✅ v49.5 importado — PortfolioOptimizer disponível")
            else:
                print(f"⚠️  v49.5 NÃO disponível — backtest gerador×baseline "
                      f"NÃO será executado")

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

    def generate(self, contests, profile, n_games, seed=None):
        """
        Retorna lista de n_games jogos, ou None se indisponível/erro.
        Nunca faz fallback silencioso.
        """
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
            result = opt.optimize(n_games=n_games, n_candidates=10000,
                                  method='pair_covering', seed=seed)
            if (not isinstance(result, list) or len(result) != n_games):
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
# 6. GERADOR INTERNO — BASELINE ALEATÓRIO RESTRITO
# ============================================================
class RandomRestrictedGenerator:
    """
    Baseline HONESTO: amostragem uniforme sobre o conjunto
    {jogos de 15 dezenas que respeitam o perfil estrutural}.
    """
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def _ok(self, game, profile):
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
                raise RuntimeError("Rejeição uniforme falhou (perfil muito restrito)")
        return out


def generate_random_unrestricted(rng, n_games):
    return [sorted(rng.sample(range(1, 26), 15)) for _ in range(n_games)]


# ============================================================
# 7. AVALIAÇÃO FINANCEIRA (histórico vs simulado)
# ============================================================
def _prizes_for(draw_concurso, prize_mode, prizes_hist):
    if prize_mode == 'historical' and prizes_hist:
        entry = prizes_hist.get(draw_concurso)
        if entry:
            return entry['prizes'], entry['custo']
    return SIMULATED_PRIZE_TABLE, SIMULATED_CUSTO


def evaluate_game(game, draw, prize_mode='simulated', prizes_hist=None):
    hits = len(set(game) & set(draw))
    table, _ = _prizes_for(draw, prize_mode, prizes_hist)  # placeholder
    return hits


def evaluate_portfolio(portfolio, draws, prize_mode='simulated', prizes_hist=None):
    hits_all = []
    premio_total = 0.0
    custo_total = 0.0
    dist = defaultdict(int)
    draws_with_win = 0
    for draw in draws:
        prizes, custo = _prizes_for(draw['concurso'], prize_mode, prizes_hist)
        custo_total += len(portfolio) * custo
        any_win = False
        for g in portfolio:
            h = len(set(g) & set(draw['dezenas']))
            hits_all.append(h)
            dist[h] += 1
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
        'hit_distribution': dict(dist),
        'prize_mode': prize_mode,
    }


# ============================================================
# 8. BACKTEST WALK-FORWARD (rigoroso)
# ============================================================
def _bootstrap_ci_diff(a, b, n_boot=2000, seed=42):
    """IC 95% bootstrap para média(a - b) pareada."""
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
                          use_real_generator=True, seed=42, window_profile=100,
                          pct=(25, 75), prize_mode='simulated', prizes_hist=None):
    if n_test <= 0:
        print("❌ n_test deve ser > 0.")
        return None
    if len(contests) <= n_test + window_profile:
        print(f"❌ Histórico insuficiente ({len(contests)} concursos).")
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
    print(f"   window_profile={window_profile} | pct={pct}")
    print(f"   prize_mode={prize_mode}")
    if not real_available:
        print(f"   ⚠️  v49.5 indisponível → braço 'generator_real' NÃO será testado")
    print(f"{'='*100}")
    t0 = time.time()

    for i, t in enumerate(range(len(contests) - n_test, len(contests))):
        train = contests[:t]
        test = contests[t]
        try:
            profile = StructuralProfile(train, window=window_profile, pct=pct)
        except Exception as e:
            print(f"   [{i+1}/{n_test}] conc {test['concurso']}: "
                  f"perfil falhou ({e})")
            continue

        row = {
            'concurso': test['concurso'],
            'dezenas_sorteadas': test['dezenas'],
        }

        if real_available:
            gen_real = adapter.generate(train, profile, n_games,
                                        seed=seed * 997 + i)
            if gen_real is not None:
                arms['generator_real'].append({
                    **row, 'games': gen_real,
                    'hits': [len(set(g) & set(test['dezenas'])) for g in gen_real],
                })

        rand_r = RandomRestrictedGenerator(seed=seed * 13 + i).generate(
            profile, n_games)
        arms['random_restricted'].append({
            **row, 'games': rand_r,
            'hits': [len(set(g) & set(test['dezenas'])) for g in rand_r],
        })

        rand_u = generate_random_unrestricted(rng, n_games)
        arms['random_unrestricted'].append({
            **row, 'games': rand_u,
            'hits': [len(set(g) & set(test['dezenas'])) for g in rand_u],
        })

        line = f"   [{i+1:>2}/{n_test}] conc {test['concurso']:>5}: "
        if real_available and arms['generator_real']:
            line += f"gen={np.mean(arms['generator_real'][-1]['hits']):.2f}  "
        line += (f"restr={np.mean(arms['random_restricted'][-1]['hits']):.2f}  "
                 f"irrest={np.mean(arms['random_unrestricted'][-1]['hits']):.2f}")
        print(line)

    print(f"\n⏱️  Tempo: {time.time()-t0:.1f}s")

    # Sumarização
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
        for r in rows:
            prizes, custo = _prizes_for(r['concurso'], prize_mode, prizes_hist)
            custo_total += len(r['games']) * custo
            any_win = False
            for g, h in zip(r['games'], r['hits']):
                all_hits.append(h)
                dist[h] += 1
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
            'hit_distribution': dict(dist),
        }
        print(f"\n{label}:")
        print(f"   Apostas={len(all_hits)} | "
              f"média={hits_arr.mean():.3f} σ={hits_arr.std(ddof=0):.3f} "
              f"máx={hits_arr.max()}")
        print(f"   Prêmios R$ {premio_total:,.2f} | Custo R$ {custo_total:,.2f} | "
              f"ROI {roi:+.2f}%  [{prize_mode}]")
        print(f"   Concursos com prêmio: {draws_with_win}/{len(rows)}")
        hd = summary[label]['hit_distribution']
        print(f"   Distribuição ≥11: " +
              '  '.join(f"{h}:{hd.get(h,0)}" for h in range(11, 16)))

    # Comparações pareadas (por concurso)
    print(f"\n{'='*100}")
    print("🔬 COMPARAÇÕES PAREADAS POR CONCURSO")
    print(f"{'='*100}")

    def paired(label_a, label_b, display):
        ra = arms.get(label_a, [])
        rb = arms.get(label_b, [])
        # pareamento por concurso
        by_conc_a = {r['concurso']: np.mean(r['hits']) for r in ra}
        by_conc_b = {r['concurso']: np.mean(r['hits']) for r in rb}
        common = sorted(set(by_conc_a) & set(by_conc_b))
        if len(common) < 3:
            print(f"   {display}: pares insuficientes")
            return None
        va = np.array([by_conc_a[c] for c in common])
        vb = np.array([by_conc_b[c] for c in common])
        diffs = va - vb
        wins = int(np.sum(diffs > 0))
        losses = int(np.sum(diffs < 0))
        ties = int(np.sum(diffs == 0))
        t, p = ttest_rel(va, vb, alternative='greater')
        lo, hi = _bootstrap_ci_diff(va, vb, seed=seed)
        sig = "🔍" if p < 0.05 else "  "
        print(f"   {display}:  n={len(common)}  "
              f"diff={np.mean(diffs):+.4f}  "
              f"IC95=[{lo:+.4f}, {hi:+.4f}]  t={t:+.2f}  p={p:.4f} {sig}")
        print(f"      V={wins}  E={ties}  D={losses}")
        return {'n': len(common), 'mean_diff': float(np.mean(diffs)),
                'wins': wins, 'ties': ties, 'losses': losses,
                'p_value': float(p), 'ci': (lo, hi)}

    pairs_out = {}
    if real_available:
        pairs_out['gen>restr'] = paired(
            'generator_real', 'random_restricted', 'gerador_real > aleat_restrito')
        pairs_out['gen>irrest'] = paired(
            'generator_real', 'random_unrestricted', 'gerador_real > aleat_irrestrito')
    pairs_out['restr>irrest'] = paired(
        'random_restricted', 'random_unrestricted', 'restrito > irrestrito')

    print(f"\n⚠️  n={n_test} é DIAGNÓSTICO, não validação estatística.")
    print(f"   Para conclusão robusta, repita em várias janelas walk-forward.")

    return {'arms': arms, 'summary': summary, 'pairs': pairs_out,
            'config': {'n_test': n_test, 'n_games': n_games,
                       'seed': seed, 'window_profile': window_profile,
                       'pct': pct, 'prize_mode': prize_mode,
                       'generator_real_available': real_available}}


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
    print(f"   Acertos: média={agg['mean_hits']:.3f} máx={agg['max_hits']} "
          f"mín={agg['min_hits']}")
    print(f"   Prêmios R$ {agg['premio_total']:.2f} | ROI {agg['roi']:+.2f}%")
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
                    print(f"   ⚠️  Inválido (precisa 15 distintos em 1..25).")
            except Exception:
                print(f"   ⚠️  Inválido.")
        return games

    if op == "2":
        path = input("   Caminho: ").strip()
        if not os.path.exists(path):
            print(f"   ❌ Não encontrado.")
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
def _metadata_line(contests, extra=None):
    parts = [
        f"versão={VERSION}",
        f"n_concursos={len(contests)}",
        f"último={contests[-1]['concurso']}",
        f"data_run={time.strftime('%Y-%m-%d %H:%M')}",
    ]
    if extra:
        parts.extend(f"{k}={v}" for k, v in extra.items())
    return "  ".join(parts)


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
                        'empirical_percentile', 'n_gaps_used', 'excess_ratio',
                        'method', 'version'])
            for i, r in enumerate(rows, 1):
                s = r['stats']
                combo_str = '-'.join(f"{x:02d}" for x in r['combo'])
                w.writerow([
                    i, k, combo_str,
                    contests[s['last_seen']]['concurso'],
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
        w.writerow(['concurso', 'braço', 'jogo_idx', 'dezena_1', 'dezena_2',
                    'dezena_3', 'dezena_4', 'dezena_5', 'dezena_6',
                    'dezena_7', 'dezena_8', 'dezena_9', 'dezena_10',
                    'dezena_11', 'dezena_12', 'dezena_13', 'dezena_14',
                    'dezena_15', 'hits', 'version'])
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
              f"universo={summ['total_possible']:,}  P={summ['p_theoretical']*100:.3f}%")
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
          f"desde_última_completa={d['concursos_desde_ultima_completa']}  "
          f"faltam={d['missing']}")

    if bt_result is not None:
        w("\n" + "=" * 100)
        w("4. BACKTEST WALK-FORWARD")
        w("=" * 100)
        cfg = bt_result['config']
        w(f"config: {cfg}")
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
                f"{h}:{s['hit_distribution'].get(h,0)}" for h in range(11, 16)))
        for pair_name, pr in bt_result.get('pairs', {}).items():
            if pr is None:
                w(f"\n{pair_name}: pares insuficientes")
            else:
                w(f"\n{pair_name}: diff={pr['mean_diff']:+.4f}  "
                  f"IC95={pr['ci']}  p={pr['p_value']:.4f}  "
                  f"V={pr['wins']} E={pr['ties']} D={pr['losses']}")

    w("\n" + "=" * 100)
    w("5. NOTA METODOLÓGICA")
    w("=" * 100)
    w("Atraso NÃO é previsão. P(k-comb aparecer) = C(25-k,15-k)/C(25,15).")
    w("Atraso atual é intervalo EM ANDAMENTO — não entra em μ/σ.")
    w("Backtest de n≤30 é DIAGNÓSTICO, não prova estatística.")
    w("ROI 'simulated' usa tabela fixa — NÃO é rentabilidade histórica real.")
    w("Para ROI real, fornecer premios_lotofacil.csv.")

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
        parts.append(f'<div class="warn"><strong>{len(v["blocking"])} erros bloqueantes</strong>'
                     f'<ul>' + ''.join(f'<li>{e}</li>' for e in v['blocking'][:10]) + '</ul></div>')
    elif not v['warnings']:
        parts.append('<div class="ok">✓ Integridade do histórico: OK</div>')

    if delays_all:
        parts.append("<h2>Ranking de Atraso</h2>")
        by_k = defaultdict(list)
        for r in delays_all:
            by_k[r['k']].append(r)
        for k in sorted(by_k):
            parts.append(f"<h3>k={k} ({CombinationDelayAnalyzer.NAMES.get(k,'')})</h3>")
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
        cfg = bt_result['config']
        parts.append(f'<p class="small">config: {cfg}</p>')
        parts.append("<table><thead><tr>"
                     "<th>Estratégia</th><th>Apostas</th><th>μ hits</th>"
                     "<th>σ</th><th>Máx</th><th>Prêmios (R$)</th>"
                     "<th>Custo (R$)</th><th>ROI</th></tr></thead><tbody>")
        for label, s in bt_result['summary'].items():
            if s is None:
                parts.append(f"<tr><td>{label}</td><td colspan='7' "
                             f"style='text-align:center;color:#999'>NÃO EXECUTADO</td></tr>")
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
            parts.append("<h3>Comparações pareadas</h3>")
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
                ci_str = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci[0] is not None else '—'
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
        print("[1] Análise completa do histórico")
        print("[2] Ranking de atrasos (k=3..6)")
        print("[3] Análise estrutural")
        print("[4] Análise de ciclos e grupos")
        print("[5] Backtest walk-forward")
        print("[6] Avaliar jogos do usuário")
        print("[7] Relatório completo (com export)")
        print("[8] Exportar CSVs")
        print("[0] Sair")
        op = input("Escolha: ").strip()

        if op == '1':
            combinatorial_analysis(contests, ks=(3, 4, 5, 6),
                                   method='z_score', top_n=10, min_count=2)
            StructuralAnalyzer(contests).print_report(window=20)

        elif op == '2':
            print("\n   [1] Trincas  [2] Quadras  [3] Quinas  [4] Senas  [5] Todas")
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
                window = int(input("\n   Janela recente [20]: ").strip() or "20")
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
                n_test = int(input("\n   Concursos a testar [20]: ").strip() or "20")
                n_games = int(input("   Jogos por concurso [5]: ").strip() or "5")
                window = int(input("   Janela do perfil [100]: ").strip() or "100")
            except Exception:
                n_test, n_games, window = 20, 5, 100
            use_real = input("   Tentar importar v49.5? (s/n) [s]: ").strip().lower() != 'n'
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

        elif op == '0':
            print("\nAté logo.")
            break
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    main()

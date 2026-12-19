#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — LAB MC 13+  (v1.3.1)
Correções sobre v1.3 (patches cirúrgicos):

  [1] Criteria.legacy_rules + summary()['legacy_rules']
  [2] _try_parse_legacy() — compatibilidade com jogos_criterios.txt
      do facilv30 (16/17/18 dezenas → limite 13; 19 → limite 14;
      linha de 20 dezenas → erro explícito até decisão manual)
  [3] parse_criteria_file() — legacy tem precedência (formato
      detectado = 'legacy')
  [4] generate_candidates() aplica legacy_rules de fato (não só lê)
  [5] baseline_unrestricted() — FIX: rng.choice(25) → np.arange(1, 26)
  [6] teste legacy_criteria_real_file (contra arquivo real)
  [7] evaluate_wallet() — guard para carteira vazia
  [8] local_search() — parâmetro target_size + callers propagam

DECISÃO PENDENTE (linha de 20 dezenas):
  O facilv30 ignorava essa linha. A v1.3.1 mantém o comportamento
  de lançar ValueError até que a regra seja definida manualmente.
  Opções:
    A) ignorar (igual facilv30)
    B) limit = 14 (mesma regra de 19 dezenas)
    C) limit = 15 (nenhuma restrição efetiva)
  Escolha em _try_parse_legacy(), seção `if len(nums) == 20:`.

Preserva v1.0, v1.1, v1.2 e v1.3 como histórico.
"""

import os
import sys
import json
import math
import time
import csv
import re
import argparse
import tracemalloc
from math import comb
from itertools import combinations
from datetime import datetime
from collections import Counter
from dataclasses import dataclass, field, asdict, replace

import numpy as np

VERSION = "1.3.1"

ALL_NUMS = tuple(range(1, 26))
N_NUMS = 25
N_GAME = 15
TOTAL_COMBOS = comb(25, 15)  # 3.268.760


def _hypergeom_pmf(h, N=25, K=15, n=15):
    if h < 0 or h > n or h > K or (n - h) > (N - K):
        return 0.0
    return comb(K, h) * comb(N - K, n - h) / comb(N, n)


P_HIT = {h: _hypergeom_pmf(h) for h in range(16)}
P_GE = {t: sum(P_HIT[h] for h in range(t, 16)) for t in range(16)}

_LUT_16 = np.array([bin(i).count('1') for i in range(65536)], dtype=np.uint8)
_LUT_9 = np.array([bin(i).count('1') for i in range(512)], dtype=np.uint8)


def popcount_25(arr):
    arr_u32 = np.asarray(arr, dtype=np.uint32)
    lo = arr_u32 & 0xFFFF
    hi = (arr_u32 >> 16) & 0x1FF
    return _LUT_16[lo] + _LUT_9[hi]


def numbers_to_mask(nums):
    m = 0
    for d in nums:
        m |= (1 << (int(d) - 1))
    return m


def mask_to_numbers(mask):
    return tuple(d + 1 for d in range(25) if (mask >> d) & 1)


def mask_popcount(mask):
    return bin(int(mask)).count('1')


# ============================================================
# MEMÓRIA
# ============================================================
def get_rss_peak_mb():
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == 'darwin':
            return usage.ru_maxrss / (1024 * 1024)
        return usage.ru_maxrss / 1024
    except Exception:
        return -1.0


def measure_memory_peak_mb(fn, *args, **kwargs):
    tracemalloc.start()
    try:
        result = fn(*args, **kwargs)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak / (1024 * 1024)


# ============================================================
# CONFIG
# ============================================================
@dataclass
class MCConfig:
    n_candidatos: int = 3000
    n_jogos: int = 10
    n_draws_treino: int = 100_000
    n_draws_validacao: int = 100_000
    n_draws_teste: int = 500_000
    block_size: int = 5_000
    n_iter_local: int = 500
    n_restarts_local: int = 3
    seed_master: int = 20261219
    thresholds: tuple = (11, 12, 13, 14, 15)
    hybrid_w12: float = 0.20
    hybrid_w13: float = 0.80
    max_memory_mb: int = 512

    def __post_init__(self):
        if self.n_candidatos < self.n_jogos:
            raise ValueError(
                f"n_candidatos ({self.n_candidatos}) < n_jogos ({self.n_jogos}).")
        if self.n_jogos < 1:
            raise ValueError("n_jogos deve ser >= 1.")
        if self.n_jogos > 100:
            raise ValueError("n_jogos > 100 é excessivo.")
        if any(x < 1 for x in (self.n_draws_treino, self.n_draws_validacao,
                               self.n_draws_teste)):
            raise ValueError("n_draws_* devem ser >= 1.")
        if self.block_size < 1:
            raise ValueError("block_size deve ser >= 1.")
        if self.n_iter_local < 0:
            raise ValueError("n_iter_local >= 0.")
        if self.n_restarts_local < 1:
            raise ValueError("n_restarts_local >= 1.")
        if self.hybrid_w12 < 0 or self.hybrid_w13 < 0:
            raise ValueError("Pesos do híbrido devem ser >= 0.")
        s = self.hybrid_w12 + self.hybrid_w13
        if s <= 0:
            raise ValueError("Pesos do híbrido não podem somar 0.")
        self.hybrid_w12 /= s
        self.hybrid_w13 /= s
        if self.max_memory_mb < 32:
            raise ValueError("max_memory_mb < 32 é impraticável.")
        if any(t < 11 or t > 15 for t in self.thresholds):
            raise ValueError("thresholds devem estar em [11, 15].")


def estimate_memory_peak_mb(config, n_cand_override=None):
    n_cand = n_cand_override if n_cand_override else config.n_candidatos
    n_draws_ref = max(config.n_draws_treino, config.n_draws_validacao,
                      config.n_draws_teste)
    block_bytes = n_cand * config.block_size * 18
    nnz_est = int(n_cand * n_draws_ref * 0.025)
    indices_bytes = nnz_est * 4
    indptr_bytes = n_cand * 8
    which_row_bytes = nnz_est * 4
    draw_cov_bytes = n_draws_ref * 2
    marginal_bytes = n_cand * 8
    total = (block_bytes + indices_bytes + indptr_bytes + which_row_bytes +
             draw_cov_bytes + marginal_bytes) * 1.3
    return total / (1024 * 1024)


def check_memory_budget(config, n_cand_override=None):
    n_cand = n_cand_override if n_cand_override else config.n_candidatos
    est_mb = estimate_memory_peak_mb(config, n_cand)
    if est_mb <= config.max_memory_mb:
        return est_mb

    n_draws_ref = max(config.n_draws_treino, config.n_draws_validacao,
                      config.n_draws_teste)
    fixed_mb = (
        int(n_cand * n_draws_ref * 0.025) * 4
        + n_cand * 8
        + int(n_cand * n_draws_ref * 0.025) * 4
        + n_draws_ref * 2
        + n_cand * 8
    ) * 1.3 / (1024 * 1024)

    if fixed_mb >= config.max_memory_mb:
        raise MemoryError(
            f"Estruturas não-bloco: ~{fixed_mb:.1f}MB ≥ "
            f"max_memory_mb={config.max_memory_mb}MB.")

    available_mb = config.max_memory_mb - fixed_mb
    new_block = max(100, int(available_mb * 1024 * 1024 / (n_cand * 18 * 1.3)))
    print(f"  [MEM] Est {est_mb:.1f}MB > {config.max_memory_mb}MB. "
          f"block_size {config.block_size} → {new_block}")
    config.block_size = new_block
    new_est = estimate_memory_peak_mb(config, n_cand)
    if new_est > config.max_memory_mb * 1.01:
        raise MemoryError(
            f"Mesmo block_size={new_block}, est={new_est:.1f}MB > "
            f"{config.max_memory_mb}MB.")
    return new_est


def probe_memory_actual(config):
    check_memory_budget(config)
    rng = np.random.default_rng(0)
    cands = rng.integers(0, 1 << 25, size=config.n_candidatos, dtype=np.uint32)
    draws = rng.integers(0, 1 << 25, size=config.block_size, dtype=np.uint32)
    rss_before = get_rss_peak_mb()

    def workload():
        hits = compute_hits_block(cands, draws)
        covered = hits >= 12
        _ = np.where(covered)
        return hits.sum()

    _, peak_mb = measure_memory_peak_mb(workload)
    rss_after = get_rss_peak_mb()

    est_mb = estimate_memory_peak_mb(config)
    return {
        'tracemalloc_peak_mb': peak_mb,
        'rss_peak_before_mb': rss_before,
        'rss_peak_after_mb': rss_after,
        'rss_delta_mb': rss_after - rss_before if rss_before > 0 and rss_after > 0 else -1,
        'estimate_mb': est_mb,
        'block_size': config.block_size,
        'n_cand': config.n_candidatos,
        'within_budget': peak_mb <= config.max_memory_mb,
    }


# ============================================================
# CRITÉRIOS — [1] legacy_rules + [2] _try_parse_legacy + [3] prioridade
# ============================================================
@dataclass(frozen=True)
class GroupRule:
    name: str
    numbers: frozenset
    min_int: int
    max_int: int


@dataclass
class Criteria:
    fixed: frozenset = frozenset()
    excluded: frozenset = frozenset()
    semifixed: frozenset = frozenset()
    group_rules: tuple = ()
    legacy_rules: tuple = ()       # [1] (mask, limit) pairs
    source: str = None
    format_detected: str = "none"

    def summary(self):
        return {
            'format': self.format_detected, 'source': self.source,
            'fixed': sorted(self.fixed),
            'excluded': sorted(self.excluded),
            'semifixed': sorted(self.semifixed),
            'n_group_rules': len(self.group_rules),
            'legacy_rules': len(self.legacy_rules),    # [1] contagem
            'group_rules': [
                {'name': r.name, 'n': len(r.numbers),
                 'min': r.min_int, 'max': r.max_int}
                for r in self.group_rules
            ],
        }


_NUM_RE = re.compile(r'\d{1,2}')


def _extract_nums(s):
    return [int(x) for x in _NUM_RE.findall(s) if 1 <= int(x) <= 25]


def _try_parse_fix_exc(lines):
    """Ordem corrigida em v1.3: SEMI antes de FIXA."""
    fixed, excluded, semifixed = set(), set(), set()
    found_any = False
    for line in lines:
        upper = line.upper()
        if 'SEMI' in upper:
            semifixed |= set(_extract_nums(line))
            found_any = True
        elif 'EXCLU' in upper:
            excluded |= set(_extract_nums(line))
            found_any = True
        elif 'FIXA' in upper:
            fixed |= set(_extract_nums(line))
            found_any = True
    if not found_any:
        return None
    return {'fixed': frozenset(fixed),
            'excluded': frozenset(excluded),
            'semifixed': frozenset(semifixed)}


def _try_parse_groups(lines):
    rules = []
    for line in lines:
        min_int = max_int = None
        m = re.search(r'min\s*[=:]?\s*(\d{1,2})', line, re.I)
        M = re.search(r'max\s*[=:]?\s*(\d{1,2})', line, re.I)
        if m and M:
            min_int, max_int = int(m.group(1)), int(M.group(1))
        else:
            m2 = re.search(r'entre\s+(\d{1,2})\s+e\s+(\d{1,2})', line, re.I)
            if m2:
                min_int, max_int = int(m2.group(1)), int(m2.group(2))
            else:
                m3 = re.search(r'(\d{1,2})\s*(?:\.\.|–|—|a)\s*(\d{1,2})', line)
                if m3:
                    min_int, max_int = int(m3.group(1)), int(m3.group(2))
        if min_int is None or max_int is None:
            continue
        if min_int < 0 or max_int < min_int or max_int > 15:
            continue

        clean = re.sub(r'min\s*[=:]?\s*\d{1,2}', '', line, flags=re.I)
        clean = re.sub(r'max\s*[=:]?\s*\d{1,2}', '', clean, flags=re.I)
        clean = re.sub(r'entre\s+\d{1,2}\s+e\s+\d{1,2}', '', clean, flags=re.I)
        clean = re.sub(r'\d{1,2}\s*(?:\.\.|–|—|a)\s*\d{1,2}', '', clean)
        if ':' in clean:
            clean = clean.split(':', 1)[1]
        else:
            toks = clean.split(None, 1)
            if len(toks) > 1 and not toks[0].strip().isdigit():
                clean = toks[1]
        clean = re.sub(r'[|;,\-]', ' ', clean)

        nums = _extract_nums(clean)
        if len(set(nums)) != len(nums):
            continue
        if len(nums) < 16 or len(nums) > 25:
            continue

        name = (line.split(':', 1)[0].strip()
                if ':' in line else f"grupo_{len(rules)+1}")
        if not name or name[0].isdigit():
            name = f"grupo_{len(rules)+1}"
        rules.append(GroupRule(
            name=name, numbers=frozenset(nums),
            min_int=min_int, max_int=max_int))
    if not rules:
        return None
    return {'group_rules': tuple(rules)}


def _try_parse_legacy(lines):
    """
    [2] Compatibilidade com jogos_criterios.txt do facilv30.

    16, 17, 18 dezenas → limite 13
    19 dezenas         → limite 14
    20 dezenas         → ERRO explícito (decisão pendente; ver docstring)

    DECISÃO PENDENTE — a linha de 20 dezenas era ignorada pelo facilv30.
    Para ativá-la no futuro, escolha uma das opções abaixo e substitua
    o `raise ValueError` correspondente:

      Opção A (ignorar, igual facilv30):
          if len(nums) == 20: continue
          → produz 79 regras, teste `legacy_criteria_real_file` passa.

      Opção B (limit = 14, igual a 19):
          if len(nums) == 20: limit = 14; ...
          → produz 80 regras, ajustar teste para `== 80`.

      Opção C (limit = 15, sem restrição efetiva):
          if len(nums) == 20: limit = 15; ...
          → produz 80 regras, ajustar teste para `== 80`.
    """
    rules = []
    for line_no, line in enumerate(lines, 1):
        parts = line.split()
        if not all(x.isdigit() for x in parts):
            continue

        nums = [int(x) for x in parts]
        if len(nums) not in (16, 17, 18, 19, 20):
            continue

        if len(set(nums)) != len(nums):
            raise ValueError(
                f"Linha {line_no}: dezenas duplicadas no critério legado.")
        if not all(1 <= x <= 25 for x in nums):
            raise ValueError(
                f"Linha {line_no}: dezena fora de 1..25.")

        if len(nums) == 20:
            raise ValueError(
                f"Linha {line_no}: critério com 20 dezenas. "
                f"O formato legado conhecido não define seu limite. "
                f"Defina a regra (ignorar / 14 / 15) em "
                f"_try_parse_legacy() antes de utilizá-lo. "
                f"Dezenas: {sorted(nums)}")

        limit = 14 if len(nums) == 19 else 13
        rules.append((numbers_to_mask(nums), limit))

    return tuple(rules) if rules else None


def parse_criteria_file(path):
    """
    [3] Precedência: legacy → mixed → fix_exc → groups.
    """
    if not path or not os.path.isfile(path):
        return Criteria()

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        lines = [ln.strip() for ln in f
                 if ln.strip() and not ln.strip().startswith('#')]

    legacy = _try_parse_legacy(lines)
    if legacy:
        return Criteria(
            legacy_rules=legacy,
            source=path,
            format_detected='legacy')

    v1 = _try_parse_fix_exc(lines)
    v2 = _try_parse_groups(lines)

    if v1 and v2:
        return Criteria(
            fixed=v1['fixed'], excluded=v1['excluded'],
            semifixed=v1['semifixed'],
            group_rules=v2['group_rules'],
            source=path, format_detected='mixed')
    if v1:
        return Criteria(
            fixed=v1['fixed'], excluded=v1['excluded'],
            semifixed=v1['semifixed'],
            source=path, format_detected='fix_exc')
    if v2:
        return Criteria(group_rules=v2['group_rules'],
                        source=path, format_detected='groups')

    raise ValueError(f"Formato de critérios não reconhecido em {path}.")


# ============================================================
# CANDIDATOS
# ============================================================
def _satisfies_group_rules(mask, rules):
    nums = set(mask_to_numbers(mask))
    for rule in rules:
        inter = len(nums & rule.numbers)
        if not (rule.min_int <= inter <= rule.max_int):
            return False
    return True


def _satisfies_legacy_rules(mask, rules):
    """[4] Aplica (mask, limit): intersecção ≤ limit."""
    for criterion_mask, limit in rules:
        inter = bin(int(mask) & int(criterion_mask)).count('1')
        if inter > limit:
            return False
    return True


def generate_candidates(config, criteria: Criteria, verbose=True):
    rng = np.random.default_rng(config.seed_master)
    n_cand = config.n_candidatos
    masks = set()
    attempts = 0
    max_attempts = n_cand * 500

    fixed = set(criteria.fixed)
    excluded = set(criteria.excluded)
    semifixed = set(criteria.semifixed)
    group_rules = criteria.group_rules
    legacy_rules = criteria.legacy_rules    # [4]

    if fixed & excluded:
        raise ValueError(f"FIXAS ∩ EXCLUIR = {sorted(fixed & excluded)}")

    pool = [d for d in range(1, 26) if d not in fixed and d not in excluded]
    n_fixed = len(fixed)
    n_to_pick = N_GAME - n_fixed
    if n_to_pick < 0:
        raise ValueError(f"Muitas fixas ({n_fixed}) para 15 dezenas.")
    if n_to_pick > len(pool):
        raise ValueError(
            f"Impossível: fixas={n_fixed}, pool={len(pool)}, "
            f"precisa={n_to_pick}.")

    while len(masks) < n_cand and attempts < max_attempts:
        attempts += 1
        picked = list(fixed)
        remaining = [d for d in pool if d not in picked]
        if n_to_pick > 0:
            idx = rng.choice(len(remaining), size=n_to_pick, replace=False)
            picked.extend([remaining[i] for i in idx])
        if len(picked) != N_GAME or len(set(picked)) != N_GAME:
            continue
        if semifixed and not (set(picked) & semifixed):
            continue
        m = numbers_to_mask(picked)
        if group_rules and not _satisfies_group_rules(m, group_rules):
            continue
        if legacy_rules and not _satisfies_legacy_rules(m, legacy_rules):
            continue
        masks.add(m)

    if len(masks) < n_cand:
        raise RuntimeError(
            f"Somente {len(masks)} candidatos de {n_cand} em "
            f"{attempts} tentativas. Relaxe critérios.")
    result = np.array(sorted(masks), dtype=np.uint32)
    if verbose:
        print(f"  [M2] {len(result)} candidatos "
              f"(format={criteria.format_detected}, fix={len(fixed)}, "
              f"exc={len(excluded)}, semi={len(semifixed)}, "
              f"rules={len(group_rules)}, legacy={len(legacy_rules)})")
    return result


# ============================================================
# DRAWS
# ============================================================
def generate_draws_block(n_draws, rng):
    raw = rng.random((n_draws, N_NUMS))
    order = np.argsort(raw, axis=1)
    chosen = order[:, :N_GAME].astype(np.uint32)
    masks = np.zeros(n_draws, dtype=np.uint32)
    for i in range(N_GAME):
        masks |= (np.uint32(1) << chosen[:, i])
    return masks


def iter_draws(n_draws, block_size, seed):
    rng = np.random.default_rng(seed)
    remaining = n_draws
    while remaining > 0:
        block = min(block_size, remaining)
        yield generate_draws_block(block, rng)
        remaining -= block


def compute_hits_block(cand_masks, draw_masks):
    and_result = np.bitwise_and(cand_masks[:, None], draw_masks[None, :])
    return popcount_25(and_result)


def compute_hits_single(cand_mask, draw_masks):
    and_result = np.bitwise_and(
        np.asarray(cand_mask, dtype=np.uint32),
        np.asarray(draw_masks, dtype=np.uint32))
    return popcount_25(and_result)


# ============================================================
# SPARSE COVERAGE
# ============================================================
class SparseCoverage:
    def __init__(self, indptr, indices, n_draws, n_cand):
        self.indptr = indptr.astype(np.int64)
        self.indices = indices.astype(np.int32)
        self.n_draws = n_draws
        self.n_cand = n_cand
        self._which_row = None

    @property
    def which_row(self):
        if self._which_row is None:
            counts = np.diff(self.indptr)
            self._which_row = np.repeat(
                np.arange(self.n_cand, dtype=np.int32), counts)
        return self._which_row

    def get_row(self, c):
        return self.indices[self.indptr[c]:self.indptr[c + 1]]

    def marginal_from_uncovered(self, uncovered):
        flat = uncovered[self.indices].astype(np.int64)
        return np.bincount(self.which_row, weights=flat,
                           minlength=self.n_cand).astype(np.int64)


def build_sparse_coverage(cand_masks, n_draws, threshold, block_size, seed,
                          verbose=False):
    n_cand = len(cand_masks)
    row_counts = np.zeros(n_cand, dtype=np.int64)
    for block in iter_draws(n_draws, block_size, seed):
        hits = compute_hits_block(cand_masks, block)
        row_counts += (hits >= threshold).sum(axis=1)
    indptr = np.concatenate([[0], np.cumsum(row_counts)])
    total_nnz = int(indptr[-1])
    indices = np.empty(total_nnz, dtype=np.int32)
    cursor = indptr[:-1].copy()
    draw_offset = 0
    for block in iter_draws(n_draws, block_size, seed):
        hits = compute_hits_block(cand_masks, block)
        covered = hits >= threshold
        for c in range(n_cand):
            cols = np.where(covered[c])[0]
            if len(cols):
                indices[cursor[c]:cursor[c] + len(cols)] = cols + draw_offset
                cursor[c] += len(cols)
        draw_offset += block.shape[0]
    if verbose:
        print(f"    [Cob ≥{threshold} MC] nnz={total_nnz:,} "
              f"({total_nnz / n_cand:.1f}/cand)")
    return SparseCoverage(indptr, indices, n_draws, n_cand)


def build_sparse_coverage_from_draws(cand_masks, draws_array, threshold,
                                     block_size=5000, verbose=False):
    draws = np.asarray(draws_array, dtype=np.uint32)
    n_draws = len(draws)
    n_cand = len(cand_masks)
    row_counts = np.zeros(n_cand, dtype=np.int64)
    for start in range(0, n_draws, block_size):
        end = min(start + block_size, n_draws)
        block = draws[start:end]
        hits = compute_hits_block(cand_masks, block)
        row_counts += (hits >= threshold).sum(axis=1)
    indptr = np.concatenate([[0], np.cumsum(row_counts)])
    total_nnz = int(indptr[-1])
    indices = np.empty(total_nnz, dtype=np.int32)
    cursor = indptr[:-1].copy()
    for start in range(0, n_draws, block_size):
        end = min(start + block_size, n_draws)
        block = draws[start:end]
        hits = compute_hits_block(cand_masks, block)
        covered = hits >= threshold
        for c in range(n_cand):
            cols = np.where(covered[c])[0]
            if len(cols):
                indices[cursor[c]:cursor[c] + len(cols)] = cols + start
                cursor[c] += len(cols)
    if verbose:
        print(f"    [Cob ≥{threshold} from_draws] nnz={total_nnz:,} "
              f"(n_draws={n_draws})")
    return SparseCoverage(indptr, indices, n_draws, n_cand)


# ============================================================
# GREEDY + LOCAL [8] target_size
# ============================================================
def greedy_select(cov, n_select, exclude=None):
    exclude = set(exclude or [])
    uncovered = np.ones(cov.n_draws, dtype=bool)
    selected = []
    for _ in range(n_select):
        marginals = cov.marginal_from_uncovered(uncovered)
        for s in selected:
            marginals[s] = -1
        for e in exclude:
            marginals[e] = -1
        if marginals.max() <= 0:
            break
        best = int(marginals.argmax())
        selected.append(best)
        uncovered[cov.get_row(best)] = False
    return selected


def _wallet_coverage_count(cov, wallet):
    if not wallet:
        return 0
    dc = np.zeros(cov.n_draws, dtype=np.int16)
    for c in wallet:
        dc[cov.get_row(c)] += 1
    return int((dc > 0).sum())


def _exact_count_check(selected, expected, context=""):
    if len(selected) != expected:
        raise RuntimeError(
            f"{context}: esperado {expected}, obtido {len(selected)}.")


def local_search(cov, initial, n_iter, rng, exclude=None, n_restarts=1,
                 allow_escape=True, verbose=False, target_size=None):
    """
    [8] target_size controla o tamanho quando initial está vazia.
    Se None, usa min(n_cand, 10) (compatível com v1.3).
    """
    exclude_set = set(exclude or [])
    n_draws = cov.n_draws
    n_cand = cov.n_cand
    k = len(initial)

    if k == 0:
        ts = target_size if target_size is not None else min(n_cand, 10)
        wallet_init = greedy_select(cov, ts, exclude=exclude_set)
        if not wallet_init:
            raise RuntimeError("local_search: carteira vazia e greedy falhou.")
        initial = wallet_init
        k = len(initial)

    best_wallet = list(initial)
    best_cov = _wallet_coverage_count(cov, best_wallet)

    for restart in range(n_restarts):
        if restart == 0:
            wallet = list(initial)
        else:
            perm = rng.permutation(n_cand)
            eligible = [c for c in perm if c not in exclude_set][:max(k * 5, 50)]
            wallet = (list(eligible[:k]) if len(eligible) >= k
                      else greedy_select(cov, k, exclude_set))
        if len(wallet) != k:
            extra = greedy_select(cov, k - len(wallet),
                                  exclude=exclude_set | set(wallet))
            wallet.extend(extra)
        if len(wallet) < k:
            wallet = greedy_select(cov, k, exclude=exclude_set)

        draw_cov = np.zeros(n_draws, dtype=np.int16)
        for c in wallet:
            draw_cov[cov.get_row(c)] += 1
        cur_cov = int((draw_cov > 0).sum())

        T0 = max(1.0, float(cur_cov) * 0.02) if allow_escape else 0.0
        T_final = 0.01
        for it in range(n_iter):
            T = (T0 * (T_final / T0) ** (it / (n_iter - 1))
                 if n_iter > 1 and allow_escape else 0.0)
            if not wallet:
                break
            pos = int(rng.integers(0, len(wallet)))
            removed = wallet[pos]
            idx_rem = cov.get_row(removed)
            was_cov = draw_cov[idx_rem] == 1
            draw_cov[idx_rem] -= 1
            n_rem = cur_cov - int(was_cov.sum())

            for _try in range(20):
                c = int(rng.integers(0, n_cand))
                if c in wallet or c in exclude_set:
                    continue
                break
            else:
                draw_cov[idx_rem] += 1
                continue

            idx_add = cov.get_row(c)
            was_unc = draw_cov[idx_add] == 0
            draw_cov[idx_add] += 1
            n_add = n_rem + int(was_unc.sum())

            delta = n_add - cur_cov
            accept = delta > 0
            if not accept and T > 0 and delta == 0:
                accept = True
            elif not accept and T > 0:
                accept = (rng.random() < math.exp(min(0.0, delta / T)))

            if accept:
                wallet[pos] = c
                cur_cov = n_add
            else:
                draw_cov[idx_add] -= 1
                draw_cov[idx_rem] += 1

        if cur_cov > best_cov:
            best_cov = cur_cov
            best_wallet = list(wallet)

    return best_wallet


def optimize_method(cand_masks, n_draws, config, threshold, verbose=True):
    t0 = time.time()
    cov = build_sparse_coverage(
        cand_masks, n_draws, threshold,
        block_size=config.block_size,
        seed=config.seed_master + 1000, verbose=verbose)
    greedy = greedy_select(cov, config.n_jogos)
    _exact_count_check(greedy, config.n_jogos, f"greedy k≥{threshold}")
    rng = np.random.default_rng(config.seed_master + 2000)
    wallet = local_search(
        cov, greedy, config.n_iter_local, rng,
        n_restarts=config.n_restarts_local,
        allow_escape=True,
        target_size=config.n_jogos)          # [8]
    _exact_count_check(wallet, config.n_jogos, f"local k≥{threshold}")
    if verbose:
        print(f"  → carteira ≥{threshold}: {len(wallet)} jogos "
              f"({time.time() - t0:.1f}s)")
    return {'wallet': wallet, 'greedy_initial': greedy,
            'coverage_obj': cov, 'runtime_s': time.time() - t0}


def optimize_hybrid(cand_masks, n_draws, config, verbose=True):
    t0 = time.time()
    p12 = P_GE[12]
    p13 = P_GE[13]
    if verbose:
        print(f"  Híbrido: w12={config.hybrid_w12:.2f}, "
              f"w13={config.hybrid_w13:.2f} | p12={p12:.5f} p13={p13:.5f}")
    cov12 = build_sparse_coverage(
        cand_masks, n_draws, 12, block_size=config.block_size,
        seed=config.seed_master + 1000, verbose=verbose)
    cov13 = build_sparse_coverage(
        cand_masks, n_draws, 13, block_size=config.block_size,
        seed=config.seed_master + 1000, verbose=verbose)

    def combined_marginal(u12, u13):
        m12 = cov12.marginal_from_uncovered(u12).astype(np.float64)
        m13 = cov13.marginal_from_uncovered(u13).astype(np.float64)
        return (config.hybrid_w12 * m12 / p12
                + config.hybrid_w13 * m13 / p13)

    u12 = np.ones(n_draws, dtype=bool)
    u13 = np.ones(n_draws, dtype=bool)
    wallet = []
    for _ in range(config.n_jogos):
        marg = combined_marginal(u12, u13)
        for s in wallet:
            marg[s] = -1e18
        best = int(marg.argmax())
        wallet.append(best)
        u12[cov12.get_row(best)] = False
        u13[cov13.get_row(best)] = False
    _exact_count_check(wallet, config.n_jogos, "hybrid greedy")

    rng = np.random.default_rng(config.seed_master + 3000)
    n_cand = len(cand_masks)

    def lift_score(n12, n13):
        return (config.hybrid_w12 * (n12 / n_draws) / p12
                + config.hybrid_w13 * (n13 / n_draws) / p13)

    best_wallet = list(wallet)
    best_cov12 = best_cov13 = None
    best_score = -1e18

    for restart in range(config.n_restarts_local):
        if restart == 0:
            w = list(wallet)
        else:
            perm = rng.permutation(n_cand)
            w = list(perm[:config.n_jogos])

        dc12 = np.zeros(n_draws, dtype=np.int16)
        dc13 = np.zeros(n_draws, dtype=np.int16)
        for c in w:
            dc12[cov12.get_row(c)] += 1
            dc13[cov13.get_row(c)] += 1
        n12 = int((dc12 > 0).sum())
        n13 = int((dc13 > 0).sum())
        score = lift_score(n12, n13)
        T0 = max(0.5, score * 0.02)
        T_final = 0.001
        n_iter = config.n_iter_local
        for it in range(n_iter):
            T = T0 * (T_final / T0) ** (it / max(1, n_iter - 1))
            pos = int(rng.integers(0, len(w)))
            removed = w[pos]
            idx_r12 = cov12.get_row(removed)
            idx_r13 = cov13.get_row(removed)
            wc12 = dc12[idx_r12] == 1
            wc13 = dc13[idx_r13] == 1
            dc12[idx_r12] -= 1
            dc13[idx_r13] -= 1
            nn12 = n12 - int(wc12.sum())
            nn13 = n13 - int(wc13.sum())

            for _try in range(20):
                c = int(rng.integers(0, n_cand))
                if c in w:
                    continue
                break
            else:
                dc12[idx_r12] += 1
                dc13[idx_r13] += 1
                continue

            idx_a12 = cov12.get_row(c)
            idx_a13 = cov13.get_row(c)
            wa12 = dc12[idx_a12] == 0
            wa13 = dc13[idx_a13] == 0
            dc12[idx_a12] += 1
            dc13[idx_a13] += 1
            nn12_a = nn12 + int(wa12.sum())
            nn13_a = nn13 + int(wa13.sum())
            new_score = lift_score(nn12_a, nn13_a)
            delta = new_score - score
            accept = delta > 0
            if not accept and delta <= 0 and T > 0:
                accept = (rng.random() < math.exp(min(0.0, delta / max(T, 1e-12))))
            if accept:
                w[pos] = c
                n12, n13 = nn12_a, nn13_a
                score = new_score
            else:
                dc12[idx_a12] -= 1
                dc13[idx_a13] -= 1
                dc12[idx_r12] += 1
                dc13[idx_r13] += 1

        if score > best_score:
            best_score = score
            best_wallet = list(w)
            best_cov12, best_cov13 = n12, n13

    _exact_count_check(best_wallet, config.n_jogos, "hybrid final")
    if verbose:
        print(f"  → híbrido: cov12={best_cov12}, cov13={best_cov13}, "
              f"lift={best_score:.3f} ({time.time() - t0:.1f}s)")
    return {
        'wallet': best_wallet, 'coverage_12': cov12, 'coverage_13': cov13,
        'n_cov12': best_cov12, 'n_cov13': best_cov13,
        'lift_score': best_score, 'runtime_s': time.time() - t0}


# ============================================================
# DIVERSIDADE
# ============================================================
def diversity_metrics(wallet_masks):
    n = len(wallet_masks)
    if n < 2:
        return {'n_games': n}
    masks = [int(m) for m in wallet_masks]
    pair_set = set(); trio_set = set()
    pair_reps = Counter(); trio_reps = Counter()
    for m in masks:
        nums = mask_to_numbers(m)
        for p in combinations(nums, 2):
            pair_set.add(p); pair_reps[p] += 1
        for t in combinations(nums, 3):
            trio_set.add(t); trio_reps[t] += 1
    overlaps = [mask_popcount(masks[i] & masks[j])
                for i in range(n) for j in range(i + 1, n)]
    exp = np.zeros(25, dtype=np.int64)
    for m in masks:
        for d in range(25):
            if (m >> d) & 1:
                exp[d] += 1
    return {
        'n_games': n, 'pairs_distinct': len(pair_set),
        'trios_distinct': len(trio_set),
        'pair_repeat_mean': float(np.mean(list(pair_reps.values()))) if pair_reps else 0.0,
        'trio_repeat_mean': float(np.mean(list(trio_reps.values()))) if trio_reps else 0.0,
        'overlap_mean': float(np.mean(overlaps)) if overlaps else 0.0,
        'overlap_max': int(max(overlaps)) if overlaps else 0,
        'exposure_mean': float(exp.mean()), 'exposure_std': float(exp.std()),
        'exposure_min': int(exp.min()), 'exposure_max': int(exp.max()),
    }


# ============================================================
# AVALIAÇÃO [7] guard carteira vazia
# ============================================================
def evaluate_wallet(wallet_masks, n_draws, block_size, seed,
                    thresholds=(11, 12, 13, 14, 15), verbose=False):
    w = np.asarray(wallet_masks, dtype=np.uint32)
    # [7] guard
    if len(w) == 0:
        return {
            'n_draws': n_draws,
            'counts_ge': {t: 0 for t in thresholds},
            'coverage_ge': {t: 0.0 for t in thresholds},
            'max_hit_hist': {},
        }
    counts_ge = {t: 0 for t in thresholds}
    max_hit_hist = Counter()
    for block in iter_draws(n_draws, block_size, seed):
        hits = compute_hits_block(w, block)
        max_hits = hits.max(axis=0)
        for t in thresholds:
            counts_ge[t] += int((max_hits >= t).sum())
        for h in range(15, 10, -1):
            c = int((max_hits == h).sum())
            if c:
                max_hit_hist[h] += c
    return {
        'n_draws': n_draws, 'counts_ge': counts_ge,
        'coverage_ge': {t: counts_ge[t] / n_draws for t in thresholds},
        'max_hit_hist': dict(max_hit_hist),
    }


# ============================================================
# BASELINES [5] fix baseline_unrestricted
# ============================================================
def baseline_universe(cand_masks, n_jogos, n_draws, block_size,
                      seed_eval, seed_pick, thresholds, n_reps=3):
    results = []
    for rep in range(n_reps):
        rng = np.random.default_rng(seed_pick + rep)
        idx = rng.choice(len(cand_masks), size=n_jogos, replace=False)
        wallet = cand_masks[idx]
        results.append(evaluate_wallet(wallet, n_draws, block_size,
                                       seed_eval, thresholds))
    return {
        'per_rep': results,
        'mean_coverage_ge': {t: float(np.mean([r['coverage_ge'][t] for r in results]))
                             for t in thresholds},
    }


def baseline_unrestricted(n_jogos, n_draws, block_size, seed_eval, seed_pick,
                          thresholds, n_reps=3):
    """[5] FIX: rng.choice(25) → np.arange(1, 26)."""
    results = []
    for rep in range(n_reps):
        rng = np.random.default_rng(seed_pick + rep)
        wallet_masks = [
            numbers_to_mask(
                rng.choice(np.arange(1, 26), size=15, replace=False))
            for _ in range(n_jogos)
        ]
        wallet = np.array(wallet_masks, dtype=np.uint32)
        results.append(evaluate_wallet(wallet, n_draws, block_size,
                                       seed_eval, thresholds))
    return {
        'per_rep': results,
        'mean_coverage_ge': {t: float(np.mean([r['coverage_ge'][t] for r in results]))
                             for t in thresholds},
    }


def baseline_conditioned_independent(criteria, n_jogos, n_draws, block_size,
                                     seed_eval, seed_pick, thresholds,
                                     n_reps=3):
    results = []
    for rep in range(n_reps):
        cfg_tmp = MCConfig(
            n_candidatos=n_jogos, n_jogos=n_jogos,
            n_draws_treino=1, n_draws_validacao=1, n_draws_teste=1,
            block_size=1, n_iter_local=0, n_restarts_local=1,
            seed_master=seed_pick + rep, max_memory_mb=64)
        try:
            wallet = generate_candidates(cfg_tmp, criteria, verbose=False)
        except RuntimeError:
            continue
        results.append(evaluate_wallet(wallet, n_draws, block_size,
                                       seed_eval, thresholds))
    if not results:
        return {'per_rep': [], 'mean_coverage_ge': {t: 0.0 for t in thresholds},
                'error': 'criteria too restrictive'}
    return {
        'per_rep': results,
        'mean_coverage_ge': {t: float(np.mean([r['coverage_ge'][t] for r in results]))
                             for t in thresholds},
    }


def test_baseline_uniformity(criteria, n_jogos, n_trials=100, seed=12345):
    wallets = []
    fails = 0
    for i in range(n_trials):
        cfg = MCConfig(
            n_candidatos=n_jogos, n_jogos=n_jogos,
            n_draws_treino=1, n_draws_validacao=1, n_draws_teste=1,
            block_size=1, n_iter_local=0, n_restarts_local=1,
            seed_master=seed + i * 13, max_memory_mb=64)
        try:
            wallet = generate_candidates(cfg, criteria, verbose=False)
            wallets.append(wallet)
        except RuntimeError:
            fails += 1
    if not wallets:
        return {'success_rate': 0.0, 'n_ok': 0, 'n_fail': fails}

    all_masks = np.concatenate(wallets)
    exp = np.zeros(25, dtype=np.int64)
    for m in all_masks:
        for d in range(25):
            if (int(m) >> d) & 1:
                exp[d] += 1

    overlaps = []
    for i in range(min(len(wallets), 30)):
        for j in range(i + 1, min(len(wallets), 30)):
            inter = len(set(int(x) for x in wallets[i]) &
                        set(int(x) for x in wallets[j]))
            overlaps.append(inter)

    return {
        'n_trials': n_trials, 'n_ok': len(wallets), 'n_fail': fails,
        'success_rate': len(wallets) / n_trials,
        'exposure_mean': float(exp.mean()),
        'exposure_std': float(exp.std()),
        'exposure_min': int(exp.min()), 'exposure_max': int(exp.max()),
        'overlap_mean': float(np.mean(overlaps)) if overlaps else 0.0,
    }


# ============================================================
# EXAUSTIVA + CACHE
# ============================================================
def _validate_exhaustive_cache(arr):
    if arr.shape != (TOTAL_COMBOS,):
        return False
    if arr.dtype != np.uint32:
        return False
    idx_sample = np.linspace(0, TOTAL_COMBOS - 1, 1000).astype(int)
    if not np.all(popcount_25(arr[idx_sample]) == 15):
        return False
    if mask_to_numbers(int(arr[0])) != tuple(range(1, 16)):
        return False
    if mask_to_numbers(int(arr[-1])) != tuple(range(11, 26)):
        return False
    return True


def get_all_draws_cache(cache_path="resultados_mc13/all_draws_15of25.npy",
                        verbose=True):
    if os.path.isfile(cache_path):
        if verbose:
            print(f"  [cache] carregando {cache_path}")
        try:
            arr = np.load(cache_path)
            if _validate_exhaustive_cache(arr):
                return arr
            if verbose:
                print("  [cache] INVÁLIDO — regenerando.")
        except Exception as e:
            if verbose:
                print(f"  [cache] erro {e} — regenerando.")
    if verbose:
        print("  Gerando universo exaustivo (uma vez)...")
    t0 = time.time()
    arr = np.empty(TOTAL_COMBOS, dtype=np.uint32)
    i = 0
    for combo in combinations(range(25), 15):
        m = 0
        for d in combo:
            m |= (1 << d)
        arr[i] = m
        i += 1
    assert i == TOTAL_COMBOS
    directory = os.path.dirname(cache_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    np.save(cache_path, arr)
    if verbose:
        print(f"  [cache] salvo ({time.time() - t0:.1f}s)")
    return arr


def exhaustive_eval_wallet(wallet_masks, all_draws,
                           thresholds=(11, 12, 13, 14, 15),
                           block_size=500_000):
    w = np.asarray(wallet_masks, dtype=np.uint32)
    if len(w) == 0:
        return {
            'n_draws_total': len(all_draws),
            'counts_ge': {t: 0 for t in thresholds},
            'coverage_ge': {t: 0.0 for t in thresholds},
        }
    counts_ge = {t: 0 for t in thresholds}
    n_total = len(all_draws)
    for start in range(0, n_total, block_size):
        end = min(start + block_size, n_total)
        block = all_draws[start:end]
        hits = compute_hits_block(w, block)
        max_hits = hits.max(axis=0)
        for t in thresholds:
            counts_ge[t] += int((max_hits >= t).sum())
    return {
        'n_draws_total': n_total, 'counts_ge': counts_ge,
        'coverage_ge': {t: counts_ge[t] / n_total for t in thresholds},
    }


# ============================================================
# CSV ROBUSTO
# ============================================================
def _detect_schema(header_row):
    norm = [c.strip().lower() for c in header_row]
    conc_idx = data_idx = None
    dezena_idxs = []
    for i, h in enumerate(norm):
        if conc_idx is None and any(k in h for k in ('concurso', 'conc', 'sorteio')):
            conc_idx = i
        elif data_idx is None and any(k in h for k in ('data', 'date', 'dt')):
            data_idx = i
        elif (any(h.startswith(p) for p in ('bola', 'dez', 'b', 'n', 'd'))
              and any(c.isdigit() for c in h)):
            dezena_idxs.append(i)
    if conc_idx is not None and len(dezena_idxs) == 15:
        return {'has_header': True, 'conc_idx': conc_idx,
                'data_idx': data_idx, 'dezena_idxs': dezena_idxs}
    has_header = any(
        not c.strip().isdigit() and '/' not in c and '-' not in c
        for c in header_row[:3])
    return {'has_header': has_header, 'conc_idx': None,
            'data_idx': None, 'dezena_idxs': None}


def _parse_row_strict(row, schema):
    if schema['dezena_idxs'] is not None:
        max_req = max([schema['conc_idx']] + schema['dezena_idxs'])
        if len(row) <= max_req:
            raise ValueError("colunas insuficientes")
        if not row[schema['conc_idx']].strip().isdigit():
            raise ValueError("concurso não numérico")
        conc = int(row[schema['conc_idx']].strip())
        data = (row[schema['data_idx']].strip()
                if schema['data_idx'] is not None and schema['data_idx'] < len(row)
                else "")
        raw = [row[i].strip() for i in schema['dezena_idxs']]
    else:
        if len(row) < 16 or not row[0].strip().isdigit():
            raise ValueError("linha inválida")
        conc = int(row[0].strip())
        if len(row) >= 17 and ('/' in row[1] or '-' in row[1]):
            data = row[1].strip(); raw = row[2:17]
        else:
            data = ""; raw = row[1:16]
        if len(raw) != 15:
            raise ValueError(f"esperado 15 dezenas, obtido {len(raw)}")
        for s in raw:
            if not s.strip().isdigit():
                raise ValueError(f"dezena não numérica: {s!r}")
    nums = []
    for s in raw:
        s = s.strip()
        if not s.isdigit():
            raise ValueError(f"dezena não numérica: {s!r}")
        v = int(s)
        if not (1 <= v <= 25):
            raise ValueError(f"dezena fora de [1,25]: {v}")
        nums.append(v)
    if len(set(nums)) != 15:
        raise ValueError("dezenas duplicadas")
    return conc, data, numbers_to_mask(nums)


def load_historical_csv(path="resultados_lotofacil.csv", verbose=True):
    if not os.path.isfile(path):
        if verbose:
            print(f"  [CSV] {path} não encontrado.")
        return [], 0
    with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
        sample = f.read(4096)
    delim = ';' if sample.count(';') > sample.count(',') else ','
    contests = []
    seen = set()
    rejected = 0
    schema = None
    with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
        reader = csv.reader(f, delimiter=delim)
        for row in reader:
            if not row or all(not c.strip() for c in row):
                continue
            if schema is None:
                schema = _detect_schema(row)
                if schema['has_header']:
                    continue
            try:
                conc, data, mask = _parse_row_strict(row, schema)
            except ValueError:
                rejected += 1
                continue
            if conc in seen:
                rejected += 1
                continue
            seen.add(conc)
            contests.append((conc, data, mask))
    contests.sort(key=lambda x: x[0])
    if verbose:
        print(f"  [CSV] {len(contests)} concursos, {rejected} ignorados")
    return contests, rejected


# ============================================================
# BACKTEST
# ============================================================
def historical_eval(wallet_masks, contests, thresholds=(11, 12, 13, 14, 15)):
    w = np.asarray(wallet_masks, dtype=np.uint32)
    counts_ge = {t: 0 for t in thresholds}
    max_hits_list = []
    per_contest = []
    if len(w) == 0:
        for conc, data, mask in contests:
            max_hits_list.append(0)
            per_contest.append({'concurso': conc, 'max_hits': 0})
        n = len(contests)
        return {
            'n_contests': n,
            'counts_ge': {t: 0 for t in thresholds},
            'coverage_ge': {t: 0.0 for t in thresholds},
            'max_hits_distribution': {0: n} if n else {},
            'per_contest_max_hits': per_contest,
        }
    for conc, data, mask in contests:
        hits = compute_hits_single(mask, w)
        mx = int(hits.max())
        max_hits_list.append(mx)
        per_contest.append({'concurso': conc, 'max_hits': mx})
        for t in thresholds:
            if mx >= t:
                counts_ge[t] += 1
    n = len(contests)
    return {
        'n_contests': n, 'counts_ge': counts_ge,
        'coverage_ge': {t: counts_ge[t] / n if n else 0.0 for t in thresholds},
        'max_hits_distribution': dict(Counter(max_hits_list)),
        'per_contest_max_hits': per_contest,
    }


def walk_forward_backtest(config, criteria, contests, wf_step=20,
                          wf_min_train=200, wf_n_cand=500,
                          n_random_baselines=3, verbose=True):
    n_contests = len(contests)
    if n_contests < wf_min_train + wf_step:
        if verbose:
            print(f"  [WF] Histórico curto ({n_contests}); "
                  f"mínimo {wf_min_train + wf_step}.")
        return None

    if verbose:
        print(f"  [WF] {n_contests} concursos, min_train={wf_min_train}, "
              f"step={wf_step}, n_cand={wf_n_cand}, "
              f"n_baselines={n_random_baselines}")

    light_cfg = replace(
        config, n_candidatos=wf_n_cand, n_restarts_local=1,
        n_iter_local=200, max_memory_mb=256)
    check_memory_budget(light_cfg, wf_n_cand)

    rounds = []
    baseline_per_contest = {b: [] for b in range(n_random_baselines)}
    method_per_contest = []

    for t in range(wf_min_train, n_contests, wf_step):
        train_draws = np.array([m for _, _, m in contests[:t]], dtype=np.uint32)
        cands = generate_candidates(light_cfg, criteria, verbose=False)

        cov = build_sparse_coverage_from_draws(
            cands, train_draws, threshold=13,
            block_size=light_cfg.block_size, verbose=False)
        greedy = greedy_select(cov, light_cfg.n_jogos)
        rng = np.random.default_rng(light_cfg.seed_master + t + 1)
        wallet_idx = local_search(
            cov, greedy, light_cfg.n_iter_local, rng,
            n_restarts=1, allow_escape=False,
            target_size=light_cfg.n_jogos)   # [8]
        wallet_masks = cands[wallet_idx]

        eval_end = min(t + wf_step, n_contests)
        eval_contests = contests[t:eval_end]
        res = historical_eval(wallet_masks, eval_contests)
        method_per_contest.extend(res['per_contest_max_hits'])

        rounds.append({
            'round_t': t, 'n_train': t, 'n_eval': len(eval_contests),
            'coverage_13': res['coverage_ge'][13],
            'coverage_12': res['coverage_ge'][12],
            'mean_max_hit': (sum(h * c for h, c in
                                 res['max_hits_distribution'].items()) /
                             max(1, len(eval_contests))),
        })

        for b_idx in range(n_random_baselines):
            rng_b = np.random.default_rng(
                light_cfg.seed_master + 100_000 * (b_idx + 1) + t)
            rand_idx = rng_b.choice(len(cands), size=light_cfg.n_jogos,
                                    replace=False)
            rand_wallet = cands[rand_idx]
            rand_res = historical_eval(rand_wallet, eval_contests)
            baseline_per_contest[b_idx].extend(rand_res['per_contest_max_hits'])

        if verbose and (t % (wf_step * 5) == 0 or t + wf_step >= n_contests):
            print(f"    [WF] t={t}: cov13={100 * res['coverage_ge'][13]:.2f}%")

    n_rounds = len(rounds)
    cov13_arr = np.array([r['coverage_13'] for r in rounds])
    cov12_arr = np.array([r['coverage_12'] for r in rounds])
    total_eval = sum(r['n_eval'] for r in rounds)

    method_hits_13 = [1 if c['max_hits'] >= 13 else 0 for c in method_per_contest]
    method_hits_12 = [1 if c['max_hits'] >= 12 else 0 for c in method_per_contest]
    method_rate_13 = float(np.mean(method_hits_13)) if method_hits_13 else 0.0
    method_rate_12 = float(np.mean(method_hits_12)) if method_hits_12 else 0.0
    method_mean_max_hit = float(np.mean([c['max_hits']
                                          for c in method_per_contest])) if method_per_contest else 0.0

    baseline_stats = []
    for b_idx in range(n_random_baselines):
        b_hits = baseline_per_contest[b_idx]
        b_rate_13 = float(np.mean([1 if c['max_hits'] >= 13 else 0
                                    for c in b_hits])) if b_hits else 0.0
        b_rate_12 = float(np.mean([1 if c['max_hits'] >= 12 else 0
                                    for c in b_hits])) if b_hits else 0.0
        b_mean_max = float(np.mean([c['max_hits'] for c in b_hits])) if b_hits else 0.0
        baseline_stats.append({
            'rate_13': b_rate_13, 'rate_12': b_rate_12,
            'mean_max_hit': b_mean_max,
        })

    baseline_rate_13 = float(np.mean([b['rate_13'] for b in baseline_stats])) if baseline_stats else 0.0
    baseline_rate_12 = float(np.mean([b['rate_12'] for b in baseline_stats])) if baseline_stats else 0.0
    baseline_mean_max_hit = float(np.mean([b['mean_max_hit'] for b in baseline_stats])) if baseline_stats else 0.0

    return {
        'n_rounds': n_rounds, 'total_contests_eval': total_eval,
        'wf_step': wf_step, 'wf_min_train': wf_min_train,
        'avg_coverage_13': float(np.mean(cov13_arr)),
        'std_coverage_13': float(np.std(cov13_arr)),
        'avg_coverage_12': float(np.mean(cov12_arr)),
        'std_coverage_12': float(np.std(cov12_arr)),
        'method_rate_13': method_rate_13, 'method_rate_12': method_rate_12,
        'method_mean_max_hit': method_mean_max_hit,
        'baseline_rate_13': baseline_rate_13, 'baseline_rate_12': baseline_rate_12,
        'baseline_mean_max_hit': baseline_mean_max_hit,
        'baseline_stats': baseline_stats,
        'delta_rate_13': method_rate_13 - baseline_rate_13,
        'delta_rate_12': method_rate_12 - baseline_rate_12,
        'delta_mean_max_hit': method_mean_max_hit - baseline_mean_max_hit,
        'theoretical_13_single_game': P_GE[13],
        'rounds': rounds,
    }


# ============================================================
# MULTISEED
# ============================================================
def run_multiseed_mc13(config, criteria, n_seeds, verbose=True):
    if n_seeds < 2:
        raise ValueError("n_seeds >= 2.")
    results = []
    wallets = []
    for i in range(n_seeds):
        cfg_i = replace(config, seed_master=config.seed_master + i * 100_000)
        if verbose:
            print(f"\n  [MULTISEED] #{i + 1}/{n_seeds} "
                  f"(master={cfg_i.seed_master})")
        check_memory_budget(cfg_i)
        cands = generate_candidates(cfg_i, criteria, verbose=False)
        r = optimize_method(cands, cfg_i.n_draws_treino, cfg_i,
                            threshold=13, verbose=verbose)
        wallet_masks = cands[r['wallet']]
        cov13_train = (_wallet_coverage_count(r['coverage_obj'], r['wallet'])
                       / r['coverage_obj'].n_draws)
        ev_val = evaluate_wallet(wallet_masks, cfg_i.n_draws_validacao,
                                 cfg_i.block_size,
                                 cfg_i.seed_master + 5000,
                                 thresholds=(12, 13, 14))
        ev_test = evaluate_wallet(wallet_masks, cfg_i.n_draws_teste,
                                  cfg_i.block_size,
                                  cfg_i.seed_master + 9000,
                                  thresholds=(12, 13, 14))
        results.append({
            'seed': cfg_i.seed_master,
            'wallet_idx': r['wallet'],
            'wallet_masks': [int(m) for m in wallet_masks],
            'cov13_train': float(cov13_train),
            'cov13_val': ev_val['coverage_ge'][13],
            'cov12_val': ev_val['coverage_ge'][12],
            'cov13_test': ev_test['coverage_ge'][13],
            'cov12_test': ev_test['coverage_ge'][12],
        })
        wallets.append(frozenset(int(m) for m in wallet_masks))

    cov13_val = [r['cov13_val'] for r in results]
    cov13_test = [r['cov13_test'] for r in results]
    jaccards = []
    for i in range(len(wallets)):
        for j in range(i + 1, len(wallets)):
            inter = len(wallets[i] & wallets[j])
            union = len(wallets[i] | wallets[j])
            jaccards.append(inter / union if union else 0.0)
    return {
        'n_seeds': n_seeds, 'results': results,
        'cov13_val_mean': float(np.mean(cov13_val)),
        'cov13_val_std': float(np.std(cov13_val)),
        'cov13_test_mean': float(np.mean(cov13_test)),
        'cov13_test_std': float(np.std(cov13_test)),
        'wallet_jaccard_mean': float(np.mean(jaccards)) if jaccards else 0.0,
        'theoretical_13': P_GE[13],
    }


# ============================================================
# RELATÓRIO
# ============================================================
def serialize_state(state, candidates_np):
    out = {
        'version': VERSION, 'timestamp': datetime.now().isoformat(),
        'config': state.get('config'),
        'criteria': state.get('criteria', {}),
        'n_candidatos_reais': state.get('n_candidatos_reais', 0),
        'candidates_dezenas': (
            [list(mask_to_numbers(int(m))) for m in candidates_np]
            if candidates_np is not None and len(candidates_np) <= 5000
            else None),
        'methods': {},
    }
    for name, m in state.get('methods', {}).items():
        entry = {
            'wallet_idx': m.get('wallet', []),
            'runtime_s': m.get('runtime_s'),
            'eval': m.get('eval'), 'exhaustive': m.get('exhaustive'),
            'diversity': m.get('diversity'), 'baseline': m.get('baseline'),
            'historical_eval': m.get('historical_eval'),
        }
        if candidates_np is not None:
            entry['wallet_dezenas'] = [
                list(mask_to_numbers(int(candidates_np[i])))
                for i in m.get('wallet', [])
                if 0 <= i < len(candidates_np)
            ]
        if name == 'hybrid':
            entry.update({'n_cov12': m.get('n_cov12'),
                          'n_cov13': m.get('n_cov13'),
                          'lift_score': m.get('lift_score')})
        out['methods'][name] = entry
    if 'walk_forward' in state:
        out['walk_forward'] = state['walk_forward']
    if 'multiseed_mc13' in state:
        ms = state['multiseed_mc13']
        out['multiseed_mc13'] = {
            'n_seeds': ms['n_seeds'],
            'cov13_val_mean': ms['cov13_val_mean'],
            'cov13_val_std': ms['cov13_val_std'],
            'cov13_test_mean': ms['cov13_test_mean'],
            'cov13_test_std': ms['cov13_test_std'],
            'wallet_jaccard_mean': ms['wallet_jaccard_mean'],
            'theoretical_13': ms['theoretical_13'],
            'results': [{k: v for k, v in r.items() if k != 'wallet_masks'}
                        for r in ms['results']],
        }
    return out


def save_report(state, candidates_np, out_dir="resultados_mc13"):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"relatorio_mc13_{ts}.json")
    serial = serialize_state(state, candidates_np)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(serial, f, ensure_ascii=False, indent=2)
    print(f"\n  [JSON] {path} ({os.path.getsize(path)/1024:.1f}KB)")
    return path


def format_report(state):
    lines = ["=" * 90,
             f"  LOTOFÁCIL — LAB MC 13+ :: RELATÓRIO (v{VERSION})",
             "=" * 90]
    lines.append(f"  Config: {state.get('config', {})}")
    lines.append(f"  Critério: {state.get('criteria', {}).get('format', 'nenhum')}")
    lines.append(f"  Candidatos: {state.get('n_candidatos_reais', '?')}")
    for name in ['mc12', 'mc13', 'hybrid']:
        m = state.get('methods', {}).get(name)
        if not m:
            continue
        lines.append(f"\n── {name.upper()} ──")
        cands = state.get('candidates')
        if cands is not None:
            for i, idx in enumerate(m.get('wallet', [])):
                if 0 <= idx < len(cands):
                    nums = sorted(mask_to_numbers(int(cands[idx])))
                    lines.append(f"  {i + 1:2d}. "
                                 + " ".join(f"{n:02d}" for n in nums))
        if 'runtime_s' in m:
            lines.append(f"  Runtime: {m['runtime_s']:.1f}s")
        for split in ['treino', 'validacao', 'teste']:
            e = m.get('eval', {}).get(split)
            if e:
                parts = [f"{t}+:{100 * e['coverage_ge'][t]:.3f}%"
                         for t in [12, 13, 14, 15] if t in e['coverage_ge']]
                lines.append(f"  {split:10s}: " + " | ".join(parts))
        ex = m.get('exhaustive')
        if ex:
            parts = [f"{t}+:{100 * ex['coverage_ge'][t]:.4f}%"
                     for t in [12, 13, 14, 15] if t in ex['coverage_ge']]
            lines.append("  EXAUSTIVA : " + " | ".join(parts))
    if 'walk_forward' in state:
        wf = state['walk_forward']
        lines.append(f"\n── WALK-FORWARD (método vs baseline aleatório) ──")
        lines.append(f"  concursos avaliados: {wf['total_contests_eval']} "
                     f"({wf['n_rounds']} janelas)")
        lines.append(f"  método   rate13={100 * wf['method_rate_13']:.3f}%  "
                     f"rate12={100 * wf['method_rate_12']:.3f}%  "
                     f"mean_max={wf['method_mean_max_hit']:.2f}")
        lines.append(f"  baseline rate13={100 * wf['baseline_rate_13']:.3f}%  "
                     f"rate12={100 * wf['baseline_rate_12']:.3f}%  "
                     f"mean_max={wf['baseline_mean_max_hit']:.2f}")
        lines.append(f"  DELTA    rate13={100 * wf['delta_rate_13']:+.3f}%  "
                     f"rate12={100 * wf['delta_rate_12']:+.3f}%  "
                     f"mean_max={wf['delta_mean_max_hit']:+.2f}")
    if 'multiseed_mc13' in state:
        ms = state['multiseed_mc13']
        lines.append(f"\n── MULTISEED MC-13 ({ms['n_seeds']} seeds) ──")
        lines.append(f"  cov13_val : {ms['cov13_val_mean']:.4f} "
                     f"± {ms['cov13_val_std']:.4f}")
        lines.append(f"  cov13_test: {ms['cov13_test_mean']:.4f} "
                     f"± {ms['cov13_test_std']:.4f}")
        lines.append(f"  wallet Jaccard: {ms['wallet_jaccard_mean']:.3f}")
    lines.append("\n" + "=" * 90)
    return "\n".join(lines)


# ============================================================
# TESTES (expandido: 26)
# ============================================================
def run_tests(verbose=True):
    results = []

    def _record(name, ok, msg=""):
        results.append({'name': name, 'ok': bool(ok), 'msg': msg})
        if verbose:
            print(f"  {'✔' if ok else '✘'} {name}" + (f" — {msg}" if msg else ""))

    # 1. Config
    try:
        try:
            MCConfig(n_jogos=0); ok1 = False
        except ValueError:
            ok1 = True
        try:
            MCConfig(hybrid_w12=0, hybrid_w13=0); ok2 = False
        except ValueError:
            ok2 = True
        _record('config_validation', ok1 and ok2)
    except Exception as e:
        _record('config_validation', False, str(e))

    # 2. Memória
    try:
        cfg = MCConfig(n_candidatos=100000, block_size=50000, max_memory_mb=64)
        try:
            check_memory_budget(cfg)
            ok = cfg.block_size < 50000
        except MemoryError:
            ok = True
        _record('memory_budget_applied', ok, f"block={cfg.block_size}")
    except Exception as e:
        _record('memory_budget_applied', False, str(e))

    # 3. Critérios v1: SEMI antes de FIXA
    try:
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write("FIXAS: 05 10\nEXCLUIR: 01 02\nSEMIFIXAS: 20 22\n")
            p = f.name
        c = parse_criteria_file(p)
        os.unlink(p)
        ok = (c.format_detected == 'fix_exc' and
              c.fixed == frozenset({5, 10}) and
              c.excluded == frozenset({1, 2}) and
              c.semifixed == frozenset({20, 22}))
        _record('P1_criteria_fix_exc_semifixed_separate', ok)
    except Exception as e:
        _record('P1_criteria_fix_exc_semifixed_separate', False, str(e))

    # 3b. Só SEMIFIXAS
    try:
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write("SEMIFIXAS: 20 22\n")
            p = f.name
        c = parse_criteria_file(p)
        os.unlink(p)
        ok = (c.fixed == frozenset() and
              c.semifixed == frozenset({20, 22}))
        _record('P1_criteria_semifixed_only', ok)
    except Exception as e:
        _record('P1_criteria_semifixed_only', False, str(e))

    # 4. Grupos: 8 e 12 ausentes
    try:
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write("G1: 01 02 03 04 05 06 07 09 10 11 13 14 15 16 17 18 "
                    "| min=8 max=12\n")
            p = f.name
        c = parse_criteria_file(p)
        os.unlink(p)
        ok = (c.format_detected == 'groups' and
              len(c.group_rules) == 1 and
              c.group_rules[0].min_int == 8 and
              c.group_rules[0].max_int == 12 and
              len(c.group_rules[0].numbers) == 16 and
              8 not in c.group_rules[0].numbers and
              12 not in c.group_rules[0].numbers and
              1 in c.group_rules[0].numbers and
              18 in c.group_rules[0].numbers)
        _record('P2_criteria_groups_8_12_absent', ok)
    except Exception as e:
        _record('P2_criteria_groups_8_12_absent', False, str(e))

    # 5. Candidatos respeitam critério (fix/exc)
    try:
        cfg = MCConfig(n_candidatos=50, n_jogos=5,
                       n_draws_treino=500, n_draws_validacao=500,
                       n_draws_teste=500, block_size=200,
                       n_iter_local=10, seed_master=1)
        crit = Criteria(fixed=frozenset({5}), excluded=frozenset({1, 2}))
        cands = generate_candidates(cfg, crit, verbose=False)
        ok = (len(cands) == 50 and
              all(mask_popcount(int(m)) == 15 for m in cands) and
              all(5 in mask_to_numbers(int(m)) for m in cands) and
              all(1 not in mask_to_numbers(int(m)) for m in cands))
        _record('candidates_respect_criteria', ok)
    except Exception as e:
        _record('candidates_respect_criteria', False, str(e))

    # 5b. Candidatos respeitam legacy_rules
    try:
        cfg = MCConfig(n_candidatos=50, n_jogos=5,
                       n_draws_treino=100, n_draws_validacao=100,
                       n_draws_teste=100, block_size=50,
                       n_iter_local=0, seed_master=1)
        # Regra: grupo {1..19} com limite 13 (intersecção ≤ 13)
        crit = Criteria(legacy_rules=(
            (numbers_to_mask(range(1, 20)), 13),
        ))
        cands = generate_candidates(cfg, crit, verbose=False)
        ok = (len(cands) == 50 and
              all(bin(int(m) & numbers_to_mask(range(1, 20))).count('1') <= 13
                  for m in cands))
        _record('candidates_respect_legacy_rules', ok)
    except Exception as e:
        _record('candidates_respect_legacy_rules', False, str(e))

    # 6. Draws vetorizados
    try:
        rng = np.random.default_rng(1)
        block = generate_draws_block(1000, rng)
        ok = len(block) == 1000 and all(popcount_25(block) == 15)
        _record('draws_vectorized', ok)
    except Exception as e:
        _record('draws_vectorized', False, str(e))

    # 7. Popcount LUT
    try:
        rng = np.random.default_rng(1)
        vals = rng.integers(0, 1 << 25, size=2000, dtype=np.uint32)
        pc_lut = popcount_25(vals)
        pc_ref = np.array([bin(int(v)).count('1') for v in vals], dtype=np.uint8)
        _record('popcount_lut_matches', np.array_equal(pc_lut, pc_ref))
    except Exception as e:
        _record('popcount_lut_matches', False, str(e))

    # 8. Greedy monotônico
    try:
        cfg = MCConfig(n_candidatos=100, n_jogos=5, n_draws_treino=1000,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=200, n_iter_local=0, seed_master=42)
        cands = generate_candidates(cfg, Criteria(), verbose=False)
        cov = build_sparse_coverage(cands, 1000, 12, 200,
                                    cfg.seed_master + 1000)
        w1 = greedy_select(cov, 1); w2 = greedy_select(cov, 2)
        u1 = np.ones(1000, dtype=bool); u2 = np.ones(1000, dtype=bool)
        for c in w1: u1[cov.get_row(c)] = False
        for c in w2: u2[cov.get_row(c)] = False
        _record('greedy_monotonic', int((~u2).sum()) >= int((~u1).sum()))
    except Exception as e:
        _record('greedy_monotonic', False, str(e))

    # 9. Local search vazia (sem target_size)
    try:
        cfg = MCConfig(n_candidatos=50, n_jogos=5, n_draws_treino=500,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=200, n_iter_local=50, seed_master=7)
        cands = generate_candidates(cfg, Criteria(), verbose=False)
        cov = build_sparse_coverage(cands, 500, 12, 200,
                                    cfg.seed_master + 1000)
        rng = np.random.default_rng(1)
        w = local_search(cov, [], 50, rng, n_restarts=1, allow_escape=False)
        _record('local_search_empty_ok', len(w) >= 1, f"len={len(w)}")
    except Exception as e:
        _record('local_search_empty_ok', False, str(e))

    # 9b. [8] local_search respeita target_size
    try:
        cfg = MCConfig(n_candidatos=100, n_jogos=7, n_draws_treino=500,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=200, n_iter_local=50, seed_master=13)
        cands = generate_candidates(cfg, Criteria(), verbose=False)
        cov = build_sparse_coverage(cands, 500, 12, 200,
                                    cfg.seed_master + 1000)
        rng = np.random.default_rng(2)
        w = local_search(cov, [], 50, rng, n_restarts=1, allow_escape=False,
                         target_size=7)
        _record('P8_local_search_respects_target_size', len(w) == 7,
                f"len={len(w)}")
    except Exception as e:
        _record('P8_local_search_respects_target_size', False, str(e))

    # 10. Local search exata
    try:
        cfg = MCConfig(n_candidatos=100, n_jogos=5, n_draws_treino=1000,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=200, n_iter_local=100,
                       n_restarts_local=3, seed_master=11)
        cands = generate_candidates(cfg, Criteria(), verbose=False)
        cov = build_sparse_coverage(cands, 1000, 12, 200,
                                    cfg.seed_master + 1000)
        greedy = greedy_select(cov, 5)
        rng = np.random.default_rng(2)
        w = local_search(cov, greedy, 100, rng, n_restarts=3, allow_escape=True)
        _record('local_search_exact_count', len(w) == 5, f"len={len(w)}")
    except Exception as e:
        _record('local_search_exact_count', False, str(e))

    # 11. Híbrido
    try:
        cfg = MCConfig(n_candidatos=50, n_jogos=5, n_draws_treino=1000,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=200, n_iter_local=20, seed_master=17)
        cands = generate_candidates(cfg, Criteria(), verbose=False)
        h = optimize_hybrid(cands, cfg.n_draws_treino, cfg, verbose=False)
        ok = (len(h['wallet']) == 5 and
              h['n_cov12'] is not None and h['n_cov13'] is not None and
              h['lift_score'] >= 0)
        _record('hybrid_lift_score', ok)
    except Exception as e:
        _record('hybrid_lift_score', False, str(e))

    # 12. Disjunção treino/val
    try:
        cfg = MCConfig(n_draws_treino=500, n_draws_validacao=500,
                       n_draws_teste=500, block_size=250, seed_master=1)
        t_set = set()
        for b in iter_draws(500, 250, cfg.seed_master + 1000):
            t_set |= set(int(x) for x in b)
        v_set = set()
        for b in iter_draws(500, 250, cfg.seed_master + 5000):
            v_set |= set(int(x) for x in b)
        overlap = len(t_set & v_set)
        _record('train_val_disjoint_real_draws', overlap < 5,
                f"overlap={overlap}")
    except Exception as e:
        _record('train_val_disjoint_real_draws', False, str(e))

    # 13. Determinismo
    try:
        def once(s):
            cfg = MCConfig(n_candidatos=80, n_jogos=4, n_draws_treino=500,
                           n_draws_validacao=50, n_draws_teste=50,
                           block_size=100, n_iter_local=0, seed_master=s)
            cands = generate_candidates(cfg, Criteria(), verbose=False)
            cov = build_sparse_coverage(cands, 500, 12, 100,
                                        cfg.seed_master + 1000)
            return tuple(greedy_select(cov, 4))
        _record('same_seed_same_wallet', once(99) == once(99))
    except Exception as e:
        _record('same_seed_same_wallet', False, str(e))

    # 14. MC vs exaustivo
    try:
        cfg = MCConfig(n_candidatos=20, n_jogos=5, n_draws_treino=100,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=100, n_iter_local=0, seed_master=77)
        cands = generate_candidates(cfg, Criteria(), verbose=False)
        wallet = cands[:5]
        mc = evaluate_wallet(wallet, 30_000, 5_000, cfg.seed_master + 9999,
                             thresholds=(12, 13))
        all_draws = get_all_draws_cache(verbose=False)
        ex = exhaustive_eval_wallet(wallet, all_draws, thresholds=(12, 13))
        d12 = abs(mc['coverage_ge'][12] - ex['coverage_ge'][12])
        d13 = abs(mc['coverage_ge'][13] - ex['coverage_ge'][13])
        _record('mc_vs_exhaustive_converge', d12 < 0.01 and d13 < 0.005,
                f"Δ12={d12:.4f}, Δ13={d13:.4f}")
    except Exception as e:
        _record('mc_vs_exhaustive_converge', False, str(e))

    # 15. CSV robusto
    try:
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as f:
            f.write("concurso,data,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15\n")
            f.write("1,01/01/2000,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n")
            f.write("2,02/01/2000,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16\n")
            p = f.name
        contests, rej = load_historical_csv(p, verbose=False)
        os.unlink(p)
        _record('csv_robust_named_header', len(contests) == 2 and rej == 0)
    except Exception as e:
        _record('csv_robust_named_header', False, str(e))

    # 16. build_from_draws
    try:
        cfg = MCConfig(n_candidatos=30, n_jogos=5, n_draws_treino=100,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=50, n_iter_local=0, seed_master=55)
        cands = generate_candidates(cfg, Criteria(), verbose=False)
        explicit = np.array([
            numbers_to_mask(np.random.default_rng(i).choice(
                range(1, 26), size=15, replace=False))
            for i in range(200)], dtype=np.uint32)
        cov_exp = build_sparse_coverage_from_draws(
            cands, explicit, threshold=11, block_size=50)
        ok = cov_exp.n_draws == 200 and cov_exp.n_cand == 30 and \
            cov_exp.indptr[-1] > 0
        _record('build_from_draws_works', ok, f"nnz={cov_exp.indptr[-1]}")
    except Exception as e:
        _record('build_from_draws_works', False, str(e))

    # 17. WF usa histórico + baseline
    try:
        rng = np.random.default_rng(2024)
        hist = [(i + 1, "",
                 int(numbers_to_mask(rng.choice(range(1, 26), size=15,
                                                replace=False))))
                for i in range(300)]
        cfg = MCConfig(n_candidatos=100, n_jogos=5, n_draws_treino=100,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=50, n_iter_local=20, n_restarts_local=1,
                       seed_master=88, max_memory_mb=256)
        wf = walk_forward_backtest(
            cfg, Criteria(), hist, wf_step=20, wf_min_train=100,
            wf_n_cand=100, n_random_baselines=3, verbose=False)
        ok = (wf is not None and wf['n_rounds'] > 0 and
              'baseline_rate_13' in wf and 'delta_rate_13' in wf and
              'total_contests_eval' in wf and
              wf['total_contests_eval'] > 0)
        _record('P4_walk_forward_with_baseline', ok,
                f"rounds={wf['n_rounds'] if wf else 0}")
    except Exception as e:
        _record('P4_walk_forward_with_baseline', False, str(e))

    # 18. historical_eval per_contest
    try:
        rng = np.random.default_rng(11)
        hist = [(i + 1, "",
                 int(numbers_to_mask(rng.choice(range(1, 26), size=15,
                                                replace=False))))
                for i in range(50)]
        wallet = [hist[0][2], hist[1][2], hist[2][2]]
        res = historical_eval(wallet, hist)
        ok = ('per_contest_max_hits' in res and
              len(res['per_contest_max_hits']) == 50 and
              all('max_hits' in x for x in res['per_contest_max_hits']))
        _record('P4_historical_eval_per_contest', ok)
    except Exception as e:
        _record('P4_historical_eval_per_contest', False, str(e))

    # 19. uniformidade do baseline condicionado
    try:
        crit = Criteria(fixed=frozenset({5}))
        u = test_baseline_uniformity(crit, n_jogos=5, n_trials=30, seed=1)
        ok = (u['success_rate'] > 0.9 and
              u['exposure_std'] < u['exposure_mean'] * 0.5)
        _record('P5_baseline_conditioned_uniform', ok)
    except Exception as e:
        _record('P5_baseline_conditioned_uniform', False, str(e))

    # 20. probe memória
    try:
        cfg = MCConfig(n_candidatos=500, n_jogos=5, n_draws_treino=1000,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=200, seed_master=1, max_memory_mb=256)
        probe = probe_memory_actual(cfg)
        ok = (probe['tracemalloc_peak_mb'] >= 0 and
              'estimate_mb' in probe and 'within_budget' in probe)
        _record('P3_probe_memory_actual', ok,
                f"peak={probe['tracemalloc_peak_mb']:.2f}MB")
    except Exception as e:
        _record('P3_probe_memory_actual', False, str(e))

    # 21. multiseed
    try:
        cfg = MCConfig(n_candidatos=50, n_jogos=3, n_draws_treino=200,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=100, n_iter_local=20,
                       n_restarts_local=1, seed_master=333, max_memory_mb=256)
        ms = run_multiseed_mc13(cfg, Criteria(), n_seeds=2, verbose=False)
        ok = (ms['n_seeds'] == 2 and
              all(0 <= r['cov13_train'] <= 1.0 for r in ms['results']))
        _record('multiseed_no_crash', ok,
                f"cov13_val_mean={ms['cov13_val_mean']:.4f}")
    except Exception as e:
        _record('multiseed_no_crash', False, str(e))

    # 22. cache bare filename
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            old = os.getcwd(); os.chdir(d)
            try:
                arr = get_all_draws_cache(cache_path="test_cache.npy",
                                          verbose=False)
                ok = (arr.shape == (TOTAL_COMBOS,) and
                      os.path.isfile("test_cache.npy"))
            finally:
                os.chdir(old)
        _record('cache_bare_filename_ok', ok)
    except Exception as e:
        _record('cache_bare_filename_ok', False, str(e))

    # 23. baseline conditioned independent
    try:
        crit = Criteria(fixed=frozenset({5}))
        b = baseline_conditioned_independent(
            crit, n_jogos=5, n_draws=1000, block_size=500,
            seed_eval=1, seed_pick=2, thresholds=(12, 13), n_reps=2)
        ok = ('mean_coverage_ge' in b and 'error' not in b and
              all(0 <= b['mean_coverage_ge'][t] <= 1.0 for t in (12, 13)))
        _record('baseline_conditioned_independent', ok)
    except Exception as e:
        _record('baseline_conditioned_independent', False, str(e))

    # 24. MC vs exaustivo multi carteiras
    try:
        cfg = MCConfig(n_candidatos=30, n_jogos=5, n_draws_treino=100,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=100, n_iter_local=0, seed_master=101)
        cands = generate_candidates(cfg, Criteria(), verbose=False)
        all_draws = get_all_draws_cache(verbose=False)
        diffs = []
        for trial in range(3):
            wallet = cands[trial * 5:trial * 5 + 5]
            mc = evaluate_wallet(wallet, 20_000, 5_000,
                                 cfg.seed_master + 500 + trial,
                                 thresholds=(12, 13))
            ex = exhaustive_eval_wallet(wallet, all_draws,
                                        thresholds=(12, 13))
            diffs.append((abs(mc['coverage_ge'][12] - ex['coverage_ge'][12]),
                          abs(mc['coverage_ge'][13] - ex['coverage_ge'][13])))
        max_d12 = max(d[0] for d in diffs)
        max_d13 = max(d[1] for d in diffs)
        _record('mc_vs_exhaustive_multi_wallet',
                max_d12 < 0.015 and max_d13 < 0.005)
    except Exception as e:
        _record('mc_vs_exhaustive_multi_wallet', False, str(e))

    # 25. Semifixas critério aplicado
    try:
        cfg = MCConfig(n_candidatos=50, n_jogos=5, n_draws_treino=100,
                       n_draws_validacao=100, n_draws_teste=100,
                       block_size=100, n_iter_local=0, seed_master=3)
        crit = Criteria(semifixed=frozenset({20, 22}))
        cands = generate_candidates(cfg, crit, verbose=False)
        ok = (len(cands) == 50 and
              all(set(mask_to_numbers(int(m))) & {20, 22} for m in cands))
        _record('semifixed_criteria_applied', ok)
    except Exception as e:
        _record('semifixed_criteria_applied', False, str(e))

    # 26. [6] Compatibilidade com arquivo legacy real
    #      (só passa depois de decidir a linha de 20 dezenas)
    try:
        c = parse_criteria_file("jogos_criterios.txt")
        ok = (
            c.format_detected == 'legacy'
            and len(c.legacy_rules) == 79
            and all(limit in (13, 14) for _, limit in c.legacy_rules)
        )
        _record('legacy_criteria_real_file', ok,
                f"rules={len(c.legacy_rules)}, format={c.format_detected}")
    except Exception as e:
        _record('legacy_criteria_real_file', False, str(e))

    # 27. [5] baseline_unrestricted não crasha (bug do choice(25))
    try:
        b = baseline_unrestricted(
            n_jogos=10, n_draws=500, block_size=250,
            seed_eval=1, seed_pick=2, thresholds=(12, 13), n_reps=1)
        ok = ('mean_coverage_ge' in b and
              all(0 <= b['mean_coverage_ge'][t] <= 1.0 for t in (12, 13)))
        _record('P5_baseline_unrestricted_fixed', ok)
    except Exception as e:
        _record('P5_baseline_unrestricted_fixed', False, str(e))

    # 28. [7] evaluate_wallet com carteira vazia
    try:
        ev = evaluate_wallet([], 500, 250, seed=1, thresholds=(12, 13))
        ok = (ev['n_draws'] == 500 and
              all(ev['coverage_ge'][t] == 0.0 for t in (12, 13)) and
              ev['max_hit_hist'] == {})
        _record('P7_evaluate_wallet_empty_safe', ok)
    except Exception as e:
        _record('P7_evaluate_wallet_empty_safe', False, str(e))

    all_ok = all(r['ok'] for r in results)
    if verbose:
        print(f"\n  {'✔ Todos os testes passaram' if all_ok else '✘ FALHAS DETECTADAS'}")
    return results


# ============================================================
# MENU
# ============================================================
def run_menu(state, config, candidates_holder):
    while True:
        print("\n" + "=" * 60)
        print(f"     LOTOFÁCIL — LAB MC 13+ (v{VERSION})")
        print("=" * 60)
        print("1. Gerar universo de candidatos")
        print("2. Executar MC-12")
        print("3. Executar MC-13")
        print("4. Executar MC HÍBRIDO")
        print("5. Validar métodos (mesmo seed)")
        print("6. Avaliação exaustiva")
        print("7. Backtest WF com baseline aleatório")
        print("8. Comparar com baselines")
        print("9. Diversidade")
        print("10. Multiseed MC-13")
        print("11. Relatório")
        print("12. Testes automatizados")
        print("P. Probe memória real")
        print("0. Sair")
        print("=" * 60)
        ch = input("Escolha: ").strip().upper()

        if ch == '0':
            break
        elif ch == '1':
            cpath = input("Critérios [jogos_criterios.txt]: ").strip() or \
                "jogos_criterios.txt"
            criteria = parse_criteria_file(cpath)
            state['criteria'] = criteria.summary()
            check_memory_budget(config)
            cands = generate_candidates(config, criteria)
            candidates_holder['np'] = cands
            state['candidates'] = cands
            state['n_candidatos_reais'] = len(cands)
        elif ch == '2':
            if 'candidates' not in state: print("Execute [1]."); continue
            state.setdefault('methods', {})['mc12'] = optimize_method(
                state['candidates'], config.n_draws_treino, config, 12)
        elif ch == '3':
            if 'candidates' not in state: print("Execute [1]."); continue
            state.setdefault('methods', {})['mc13'] = optimize_method(
                state['candidates'], config.n_draws_treino, config, 13)
        elif ch == '4':
            if 'candidates' not in state: print("Execute [1]."); continue
            state.setdefault('methods', {})['hybrid'] = optimize_hybrid(
                state['candidates'], config.n_draws_treino, config)
        elif ch == '5':
            if 'methods' not in state: continue
            eval_seed = config.seed_master + 5000
            for name, m in state['methods'].items():
                wm = state['candidates'][m['wallet']]
                ev = evaluate_wallet(wm, config.n_draws_validacao,
                                     config.block_size, eval_seed)
                m.setdefault('eval', {})['validacao'] = ev
                parts = [f"{t}+:{100 * ev['coverage_ge'][t]:.3f}%"
                         for t in [12, 13, 14, 15]]
                print(f"  {name.upper()}: " + " | ".join(parts))
        elif ch == '6':
            if 'methods' not in state: continue
            all_draws = get_all_draws_cache()
            for name, m in state['methods'].items():
                wm = state['candidates'][m['wallet']]
                m['exhaustive'] = exhaustive_eval_wallet(wm, all_draws)
                parts = [f"{t}+:{100 * m['exhaustive']['coverage_ge'][t]:.4f}%"
                         for t in [12, 13, 14, 15]]
                print(f"  {name.upper()}: " + " | ".join(parts))
        elif ch == '7':
            contests, _ = load_historical_csv()
            if not contests: continue
            criteria = parse_criteria_file("jogos_criterios.txt")
            wf = walk_forward_backtest(config, criteria, contests)
            if wf:
                print(f"\n  concursos avaliados: {wf['total_contests_eval']} "
                      f"({wf['n_rounds']} janelas)")
                print(f"  método   rate13={100 * wf['method_rate_13']:.3f}%  "
                      f"rate12={100 * wf['method_rate_12']:.3f}%  "
                      f"mean_max={wf['method_mean_max_hit']:.2f}")
                print(f"  baseline rate13={100 * wf['baseline_rate_13']:.3f}%  "
                      f"rate12={100 * wf['baseline_rate_12']:.3f}%  "
                      f"mean_max={wf['baseline_mean_max_hit']:.2f}")
                print(f"  DELTA    rate13={100 * wf['delta_rate_13']:+.3f}%  "
                      f"rate12={100 * wf['delta_rate_12']:+.3f}%  "
                      f"mean_max={wf['delta_mean_max_hit']:+.2f}")
                state['walk_forward'] = wf
        elif ch == '8':
            if 'methods' not in state: continue
            eval_seed = config.seed_master + 5000
            criteria = parse_criteria_file("jogos_criterios.txt")
            for name, m in state['methods'].items():
                b_uni = baseline_universe(
                    state['candidates'], config.n_jogos,
                    config.n_draws_validacao, config.block_size,
                    eval_seed, config.seed_master + 7000, (12, 13, 14))
                b_unr = baseline_unrestricted(
                    config.n_jogos, config.n_draws_validacao,
                    config.block_size, eval_seed, config.seed_master + 8000,
                    (12, 13, 14))
                b_cond = baseline_conditioned_independent(
                    criteria, config.n_jogos, config.n_draws_validacao,
                    config.block_size, eval_seed, config.seed_master + 9000,
                    (12, 13, 14))
                m['baseline'] = {'universe': b_uni, 'unrestricted': b_unr,
                                 'conditioned_independent': b_cond}
                print(f"  {name.upper()}:")
                for tag, b in [('universe', b_uni), ('unrestricted', b_unr),
                               ('cond_indep', b_cond)]:
                    parts = [f"{t}+:{100 * b['mean_coverage_ge'][t]:.3f}%"
                             for t in [12, 13, 14]
                             if t in b['mean_coverage_ge']]
                    print(f"    {tag:12s}: " + " | ".join(parts))
        elif ch == '9':
            if 'methods' not in state: continue
            for name, m in state['methods'].items():
                wm = state['candidates'][m['wallet']]
                m['diversity'] = diversity_metrics(wm)
                d = m['diversity']
                print(f"  {name.upper()}: pairs={d['pairs_distinct']}, "
                      f"trios={d['trios_distinct']}, "
                      f"ovl_mean={d['overlap_mean']:.2f}, "
                      f"ovl_max={d['overlap_max']}")
        elif ch == '10':
            ns_in = input("Seeds [5]: ").strip() or "5"
            ns = int(ns_in) if ns_in.isdigit() else 5
            criteria = parse_criteria_file("jogos_criterios.txt")
            state['multiseed_mc13'] = run_multiseed_mc13(config, criteria, ns)
        elif ch == '11':
            print(format_report(state))
        elif ch == '12':
            res = run_tests()
            for r in res:
                print(f"  {'✔' if r['ok'] else '✘'} {r['name']}"
                      + (f" — {r['msg']}" if r['msg'] else ""))
        elif ch == 'P':
            probe = probe_memory_actual(config)
            print(f"\n  [PROBE-MEM] n_cand={probe['n_cand']}, "
                  f"block={probe['block_size']}")
            print(f"  tracemalloc peak: {probe['tracemalloc_peak_mb']:.2f} MB")
            print(f"  estimativa:       {probe['estimate_mb']:.2f} MB")
            print(f"  RSS delta:        {probe['rss_delta_mb']:.2f} MB")
            print(f"  dentro do budget: "
                  f"{'✔' if probe['within_budget'] else '✘'}")
        else:
            print("Opção inválida.")
        input("\nENTER...")


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description=f"Lab MC 13+ v{VERSION}")
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--auto', action='store_true')
    parser.add_argument('--probe-memory', action='store_true')
    parser.add_argument('--n-candidatos', type=int, default=3000)
    parser.add_argument('--n-jogos', type=int, default=10)
    parser.add_argument('--n-treino', type=int, default=100_000)
    parser.add_argument('--n-val', type=int, default=100_000)
    parser.add_argument('--n-teste', type=int, default=500_000)
    parser.add_argument('--seed', type=int, default=20261219)
    parser.add_argument('--w12', type=float, default=0.20)
    parser.add_argument('--w13', type=float, default=0.80)
    parser.add_argument('--n-iter-local', type=int, default=500)
    parser.add_argument('--n-restarts', type=int, default=3)
    parser.add_argument('--block-size', type=int, default=5000)
    parser.add_argument('--max-memory-mb', type=int, default=512)
    parser.add_argument('--criteria', type=str, default="jogos_criterios.txt")
    parser.add_argument('--multiseed', type=int, default=0)
    parser.add_argument('--out-dir', type=str, default="resultados_mc13")
    args = parser.parse_args()

    config = MCConfig(
        n_candidatos=args.n_candidatos, n_jogos=args.n_jogos,
        n_draws_treino=args.n_treino, n_draws_validacao=args.n_val,
        n_draws_teste=args.n_teste, block_size=args.block_size,
        n_iter_local=args.n_iter_local, n_restarts_local=args.n_restarts,
        seed_master=args.seed, hybrid_w12=args.w12, hybrid_w13=args.w13,
        max_memory_mb=args.max_memory_mb,
    )

    if args.test:
        print("[TESTES AUTOMATIZADOS]")
        res = run_tests()
        sys.exit(0 if all(r['ok'] for r in res) else 1)

    if args.probe_memory:
        probe = probe_memory_actual(config)
        print(f"[PROBE-MEM] n_cand={probe['n_cand']}, "
              f"block={probe['block_size']}")
        print(f"  tracemalloc peak: {probe['tracemalloc_peak_mb']:.2f} MB")
        print(f"  estimativa:       {probe['estimate_mb']:.2f} MB")
        print(f"  RSS delta:        {probe['rss_delta_mb']:.2f} MB")
        print(f"  budget {config.max_memory_mb}MB: "
              f"{'✔ OK' if probe['within_budget'] else '✘ EXCEDE'}")
        sys.exit(0 if probe['within_budget'] else 1)

    state = {'config': asdict(config)}
    candidates_holder = {}

    if args.multiseed > 0:
        criteria = parse_criteria_file(args.criteria)
        state['criteria'] = criteria.summary()
        check_memory_budget(config)
        state['multiseed_mc13'] = run_multiseed_mc13(
            config, criteria, args.multiseed)
        print(format_report(state))
        save_report(state, None, out_dir=args.out_dir)
        return

    if args.auto:
        print(f"[AUTO] Pipeline completo (v{VERSION})")
        criteria = parse_criteria_file(args.criteria)
        state['criteria'] = criteria.summary()
        check_memory_budget(config)
        cands = generate_candidates(config, criteria)
        candidates_holder['np'] = cands
        state['candidates'] = cands
        state['n_candidatos_reais'] = len(cands)
        state['methods'] = {}

        print("\n[MC-12]")
        state['methods']['mc12'] = optimize_method(
            cands, config.n_draws_treino, config, 12)
        print("\n[MC-13]")
        state['methods']['mc13'] = optimize_method(
            cands, config.n_draws_treino, config, 13)
        print("\n[HÍBRIDO]")
        state['methods']['hybrid'] = optimize_hybrid(
            cands, config.n_draws_treino, config)

        print("\n[AVALIAÇÃO]")
        for name, m in state['methods'].items():
            wm = cands[m['wallet']]
            m['eval'] = {
                'treino': evaluate_wallet(wm, config.n_draws_treino,
                                          config.block_size,
                                          config.seed_master + 1000),
                'validacao': evaluate_wallet(wm, config.n_draws_validacao,
                                             config.block_size,
                                             config.seed_master + 5000),
                'teste': evaluate_wallet(wm, config.n_draws_teste,
                                         config.block_size,
                                         config.seed_master + 9000),
            }
        print("\n[EXAUSTIVA]")
        all_draws = get_all_draws_cache()
        for name, m in state['methods'].items():
            wm = cands[m['wallet']]
            m['exhaustive'] = exhaustive_eval_wallet(wm, all_draws)
        print("\n[DIVERSIDADE]")
        for name, m in state['methods'].items():
            wm = cands[m['wallet']]
            m['diversity'] = diversity_metrics(wm)
        print("\n[BASELINES]")
        eval_seed = config.seed_master + 5000
        for name, m in state['methods'].items():
            m['baseline'] = {
                'universe': baseline_universe(
                    cands, config.n_jogos, config.n_draws_validacao,
                    config.block_size, eval_seed,
                    config.seed_master + 7000, (12, 13, 14)),
                'unrestricted': baseline_unrestricted(
                    config.n_jogos, config.n_draws_validacao,
                    config.block_size, eval_seed,
                    config.seed_master + 8000, (12, 13, 14)),
                'conditioned_independent': baseline_conditioned_independent(
                    criteria, config.n_jogos, config.n_draws_validacao,
                    config.block_size, eval_seed,
                    config.seed_master + 9000, (12, 13, 14)),
            }
        print("\n[RELATÓRIO]")
        print(format_report(state))
        save_report(state, cands, out_dir=args.out_dir)
    else:
        run_menu(state, config, candidates_holder)


if __name__ == '__main__':
    main()

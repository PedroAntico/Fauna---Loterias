#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LABORATÓRIO DE ANÁLISE ESTRUTURAL DA LOTOFÁCIL – v50.2.3

EVOLUÇÃO v50.2.2 → v50.2.3:
✅ #18 freeze_portfolio: grava carteira + meta em JSON imutável
       (seed, jogos, hash, método, parâmetros, timestamp).
✅ #19 load_frozen_portfolio: recarrega carteira congelada.
✅ #20 validate_frozen_seed: validação independente —
       backtest completo (hits 11–15) + null same-pool com
       p-valor empírico, distribuição de nulos e janelas
       temporais opcionais. NÃO usa o conjunto que elegeu a seed.
✅ #21 print_validation_report: relatório legível da validação.
✅ #22 Aviso explícito: p-valores do seed search NÃO substituem
       validação out-of-sample com nulo do mesmo pool.

EVOLUÇÃO v50.2.1 → v50.2.2:
✅ #13 Seed Search real: seed externa controla mc_master_seed.
✅ #14 Auditoria de carteiras (hash + únicas).
✅ #15 Métricas 13/14/15 no backtest e ranking.
✅ #16 p-valor: não zerar quando n_seeds=1.
✅ #17 Versionamento e avisos atualizados.

EVOLUÇÃO v50.2.0 → v50.2.1:
✅ #12 search_best_seeds.

EVOLUÇÃO v50.1.4 → v50.2.0:
✅ #7–#11 split holdout, LS, multiseed, null same-pool, warn MC.

AVISO MATEMÁTICO:
  Cobertura NÃO aumenta a probabilidade de um sorteio individual.
  3 jogos em sorteio justo → P(algum ≥ 12) ≈ 5% por concurso.
  Valide SEMPRE com backtest temporal em concursos reais +
  nulo condicionado ao mesmo pool (braço 0).
  Seed search com métrica mean_hits ≈ 9,0 (esperado teórico) NÃO
  demonstra vantagem; use hits_14 / draws_with_14plus / hits_15.
  O p-valor do seed search mede outlier ENTRE as seeds testadas;
  NÃO prova superioridade ao acaso. Use validate_frozen_seed().
"""

import numpy as np
from collections import defaultdict, OrderedDict, Counter
from itertools import combinations, permutations
import os
import random
import re
import time
import warnings
import csv
import py_compile
import tempfile
import json
import hashlib
from datetime import datetime, timezone
from math import comb, erf

warnings.filterwarnings('ignore', category=RuntimeWarning)

try:
    import labfacil as _lab
    _HAS_LAB = True
except ImportError:
    _lab = None
    _HAS_LAB = False


def _lab_available():
    return _HAS_LAB


# ============================================================
# CONSTANTES
# ============================================================
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23}
MOLDURA = {1, 2, 3, 4, 5, 6, 10, 11, 15, 16, 20, 21, 22, 23, 24, 25}
PREMIO_VALORES = {11: 7.0, 12: 14.0, 13: 35.0, 14: None, 15: None}
CUSTO_APOSTA = 3.5
LOG2 = np.log(2.0)

TOTAL_COMBOS = comb(25, 15)
BITSET_SIZE = (TOTAL_COMBOS + 7) // 8

EVEN_MASK = sum(1 << (d - 1) for d in range(1, 26) if d % 2 == 0)
MOLDURA_MASK = sum(1 << (d - 1) for d in MOLDURA)
PRIMES_MASK = sum(1 << (d - 1) for d in PRIMES)

HARD_CAP_CANDIDATES = 100_000
HARD_CAP_MEMORY = 2_000_000
HARD_CAP_MC_DRAWS = 100_000
HARD_CAP_MC_MATRIX_BYTES = 256 * 1024 * 1024

DEFAULT_MAX_CANDIDATES = 100_000
DEFAULT_MAX_MEMORY = 500_000
DEFAULT_MC_N_DRAWS = 50_000
DEFAULT_DIVERSE_RANDOM_FRAC = 0.10
DEFAULT_CAND_BLOCK = 2_000
DEFAULT_MC_TRAIN_FRAC = 0.80
DEFAULT_MULTISEED_MASTER = 20260101

_COMB_RANK_TABLE = [[0] * 16 for _ in range(26)]
for _a in range(1, 26):
    for _i in range(1, 16):
        if _a - 1 >= _i:
            _COMB_RANK_TABLE[_a][_i] = comb(_a - 1, _i)

_NUMPY_HAS_BITWISE_COUNT = hasattr(np, 'bitwise_count')
_WARNED_SLOW_BITWISE = [False]
_BITCOUNT_LUT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
_ALL_COMBOS_CACHE = {}


def _warn_if_slow_bitwise():
    if not _NUMPY_HAS_BITWISE_COUNT and not _WARNED_SLOW_BITWISE[0]:
        print("   ⚠️  numpy<2.0: bitwise_count ausente — usando LUT.")
        _WARNED_SLOW_BITWISE[0] = True


def _bitcount_uint32_array(arr):
    if arr.dtype != np.uint32:
        arr = arr.astype(np.uint32)
    b = arr.view(np.uint8).reshape(arr.shape + (4,))
    return _BITCOUNT_LUT[b].sum(axis=-1).astype(np.int32)


def _bitcount_inline(arr):
    if _NUMPY_HAS_BITWISE_COUNT:
        return np.bitwise_count(arr)
    return _bitcount_uint32_array(arr)


def _rank_15(game):
    r = 0
    row = _COMB_RANK_TABLE
    for i, a in enumerate(game, start=1):
        r += row[a][i]
    return r


def _set_bit(arr, pos):
    arr[pos >> 3] |= (1 << (pos & 7))


def _test_bit(arr, pos):
    return (arr[pos >> 3] >> (pos & 7)) & 1


def _detect_delimiter(sample):
    hc, hs = ',' in sample, ';' in sample
    if hc and not hs:
        return ','
    if hs and not hc:
        return ';'
    return ','


def _validate_game_15(game):
    if len(game) != 15:
        raise ValueError(f"Jogo deve ter 15 dezenas, recebeu {len(game)}")
    seen = set()
    out = []
    for x in game:
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
            raise ValueError(f"Dezena inválida: {x!r}")
        xi = int(x)
        if xi < 1 or xi > 25:
            raise ValueError(f"Dezena fora de [1, 25]: {xi}")
        if xi in seen:
            raise ValueError(f"Dezena duplicada no jogo: {xi}")
        seen.add(xi)
        out.append(xi)
    out.sort()
    return out


def _game_to_mask(game):
    mask = 0
    for d in game:
        mask |= (1 << (int(d) - 1))
    return mask


def _parse_brl_currency(val_str):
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


def _sample_without_replacement(seq, k, rng):
    seq_list = list(seq)
    if isinstance(rng, np.random.Generator):
        return sorted(int(x) for x in rng.choice(seq_list, size=k, replace=False))
    if isinstance(rng, random.Random):
        return sorted(int(x) for x in rng.sample(seq_list, k))
    raise TypeError(
        f"rng deve ser numpy.random.Generator ou random.Random, recebeu {type(rng).__name__}"
    )


def _derive_seeds(master_seed, n_seeds):
    """Deriva n_seeds inteiros determinísticos de master_seed via SeedSequence."""
    from numpy.random import SeedSequence
    if n_seeds < 1:
        raise ValueError(f"n_seeds={n_seeds} deve ser >= 1")
    ss = SeedSequence(int(master_seed))
    out = []
    for child in ss.spawn(n_seeds):
        out.append(int(child.generate_state(1)[0]))
    return out


def warn_mc_coverage_semantics():
    print("\n" + "=" * 64)
    print("⚠️  AVISO: 'cobertura MC' NÃO É desempenho futuro")
    print("   - Cobertura MC = fração de sorteios SIMULADOS onde ao")
    print("     menos um jogo faria ≥ threshold acertos.")
    print("   - Em sorteio justo, P(3 jogos com ≥12) ≈ 5% por concurso.")
    print("   - Valide com backtest temporal (concursos reais) e com")
    print("     o nulo condicionado ao MESMO pool (braço 0).")
    print("=" * 64)


# ============================================================
# BITMASK CACHE
# ============================================================
class BitmaskCache:
    def __init__(self, max_size=200_000):
        self._cache = OrderedDict()
        self._max_size = max_size

    def get_mask(self, game):
        key = tuple(int(x) for x in game)
        val = self._cache.get(key)
        if val is not None:
            return val
        mask = _game_to_mask(key)
        if len(self._cache) >= self._max_size:
            self._cache.popitem(last=False)
        self._cache[key] = mask
        return mask

    def clear(self):
        self._cache.clear()


BITMASK_CACHE = BitmaskCache()


def mask_intersection(m1, m2):
    return (m1 & m2).bit_count()


# ============================================================
# PRÉ-COMPUTAÇÃO DE PARES E TRINCAS
# ============================================================
PAIR_BIT = [[0] * 25 for _ in range(25)]
_idx = 0
for i in range(25):
    for j in range(i + 1, 25):
        bit = 1 << _idx
        PAIR_BIT[i][j] = bit
        PAIR_BIT[j][i] = bit
        _idx += 1

TRIPLE_BIT = [[[0] * 25 for _ in range(25)] for _ in range(25)]
_idx = 0
for i in range(25):
    for j in range(i + 1, 25):
        for k in range(j + 1, 25):
            bit = 1 << _idx
            TRIPLE_BIT[i][j][k] = TRIPLE_BIT[i][k][j] = bit
            TRIPLE_BIT[j][i][k] = TRIPLE_BIT[j][k][i] = bit
            TRIPLE_BIT[k][i][j] = TRIPLE_BIT[k][j][i] = bit
            _idx += 1

PAIR_DICT = {}
_idx = 0
for i in range(25):
    for j in range(i + 1, 25):
        PAIR_DICT[(i, j)] = _idx
        PAIR_DICT[(j, i)] = _idx
        _idx += 1
N_PAIRS = _idx

TRIPLE_DICT = {}
_idx = 0
for i, j, k in combinations(range(25), 3):
    for perm in permutations((i, j, k)):
        TRIPLE_DICT[perm] = _idx
    _idx += 1
N_TRIPLES = _idx

PAIR_UTIL_MAX_PER_GAME = 105 * LOG2
TRIPLE_UTIL_MAX_PER_GAME = 455 * LOG2
STRUCTURE_SCALE = 105 * 0.1


def _pairs_mask(game):
    numbers = [x - 1 for x in game]
    mask = 0
    for i in range(len(numbers)):
        bi = PAIR_BIT[numbers[i]]
        for j in range(i + 1, len(numbers)):
            mask |= bi[numbers[j]]
    return mask


def _triples_mask(game):
    numbers = sorted(x - 1 for x in game)
    mask = 0
    for i in range(len(numbers)):
        bi = TRIPLE_BIT[numbers[i]]
        for j in range(i + 1, len(numbers)):
            bij = bi[numbers[j]]
            for k in range(j + 1, len(numbers)):
                mask |= bij[numbers[k]]
    return mask


def _precompute_cand_indices(pool):
    n_cand = len(pool)
    cp = np.zeros((n_cand, 105), dtype=np.int16)
    ct = np.zeros((n_cand, 455), dtype=np.int16)
    cz = np.zeros((n_cand, 15), dtype=np.int8)
    for i, g in enumerate(pool):
        gs = sorted(x - 1 for x in g)
        p = 0
        for a in range(15):
            for b in range(a + 1, 15):
                cp[i, p] = PAIR_DICT[(gs[a], gs[b])]
                p += 1
        t = 0
        for a in range(15):
            for b in range(a + 1, 15):
                for c in range(b + 1, 15):
                    ct[i, t] = TRIPLE_DICT[(gs[a], gs[b], gs[c])]
                    t += 1
        cz[i] = gs
    return cp, ct, cz


def _compute_target_counts(pool, n_games):
    counts = np.zeros(25)
    for g in pool:
        for d in g:
            counts[d - 1] += 1
    return counts / len(pool) * n_games


# ============================================================
# CRITÉRIOS
# ============================================================
CRITERIA_GAMES = []
CRITERIA_MASKS = []


def load_criteria_games(filename='jogos_criterios.txt'):
    global CRITERIA_GAMES, CRITERIA_MASKS
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    games = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                nums = [int(x) for x in line.split()]
            except ValueError:
                continue
            if (len(nums) in (16, 17, 18, 19) and len(set(nums)) == len(nums)
                    and all(1 <= x <= 25 for x in nums)):
                games.append(sorted(nums))
    if not games:
        raise ValueError("Nenhum critério válido.")
    CRITERIA_GAMES = games
    CRITERIA_MASKS = []
    for g in games:
        CRITERIA_MASKS.append((_game_to_mask(g), 14 if len(g) == 19 else 13))
    print(f"\n📋 CRITÉRIOS | total={len(games)}")
    return games


def passes_criteria(game):
    if not CRITERIA_MASKS:
        raise RuntimeError("Critérios não carregados.")
    gm = BITMASK_CACHE.get_mask(game)
    for cmask, limit in CRITERIA_MASKS:
        if (gm & cmask).bit_count() > limit:
            return False
    return True


def passes_groups(game, groups):
    if not groups:
        return True
    gs = set(game)
    for g in groups:
        if not g["min"] <= len(gs & g["dezenas_set"]) <= g["max"]:
            return False
    return True


def validate_groups(groups, fixed, excluded):
    warns = []
    fixed_set = set(fixed or [])
    excl_set = set(excluded or [])
    normalized = [{"idx": i, "dezenas_set": set(g.get("dezenas_set") or g.get("dezenas", [])),
                   "min": g["min"], "max": g["max"]} for i, g in enumerate(groups)]
    for g in normalized:
        n_fx = len(fixed_set & g["dezenas_set"])
        if n_fx > g["max"]:
            warns.append(f"Grupo {g['idx']+1}: {n_fx} fixas>máx")
        disp = len(g["dezenas_set"] - excl_set - fixed_set)
        if disp + n_fx < g["min"]:
            warns.append(f"Grupo {g['idx']+1}: mín>disp")
    n = len(normalized)
    for i in range(n):
        for j in range(i + 1, n):
            g1, g2 = normalized[i], normalized[j]
            overlap = g1["dezenas_set"] & g2["dezenas_set"]
            if not overlap:
                continue
            min_f = max(0, g1["min"] + g2["min"] - (15 - len(overlap)))
            if min_f > len(overlap):
                warns.append(f"Grupos {g1['idx']+1},{g2['idx']+1}: conflito")
    return warns


def audit_portfolio(portfolio, groups=None, applied_criteria=True):
    all_valid = True
    if CRITERIA_MASKS:
        header = "APLICADOS" if applied_criteria else "SÓ VERIFICAÇÃO"
        print(f"\n🔎 AUDITORIA (CRITÉRIOS {header})")
        for i, game in enumerate(portfolio, 1):
            gmask = BITMASK_CACHE.get_mask(game)
            violations = []
            best = (0, None, None)
            for cmask, limit in CRITERIA_MASKS:
                hits = mask_intersection(gmask, cmask)
                sz = cmask.bit_count()
                if hits > limit:
                    violations.append(f"C{sz}d:{hits}/{limit}")
                if hits > best[0]:
                    best = (hits, sz, limit)
            if violations:
                all_valid = False
                print(f"Jogo {i}: ❌ {'|'.join(violations)}")
            else:
                print(f"Jogo {i}: ✅ maior={best[0]}/{best[2]}")
        print("✅ OK" if all_valid else "❌ VIOLAÇÕES")
    if groups:
        print("\n🔎 AUDITORIA (GRUPOS)")
        gv = True
        for i, game in enumerate(portfolio, 1):
            gs = set(game)
            parts = []
            for gi, g in enumerate(groups, 1):
                qty = len(gs & g["dezenas_set"])
                ok = g["min"] <= qty <= g["max"]
                if not ok:
                    gv = False
                parts.append(f"G{gi}:{qty}{'✓' if ok else '✗'}")
            print(f"Jogo {i}: " + " ".join(parts))
        print("✅ OK" if gv else "❌ VIOLAÇÕES")
        if not gv:
            all_valid = False
    return all_valid


# ============================================================
# MÉTRICAS
# ============================================================
def portfolio_metrics(portfolio):
    if not portfolio:
        return {}
    pair_counts = defaultdict(int)
    triple_counts = defaultdict(int)
    dezena_counts = np.zeros(25)
    for g in portfolio:
        gs = sorted(g)
        for x in gs:
            dezena_counts[x - 1] += 1
        for a, b in combinations(gs, 2):
            pair_counts[(a, b)] += 1
        for t in combinations(gs, 3):
            triple_counts[t] += 1
    ndp = len(pair_counts)
    ndt = len(triple_counts)
    tpi = sum(pair_counts.values())
    tti = sum(triple_counts.values())
    overlaps = []
    for i in range(len(portfolio)):
        for j in range(i + 1, len(portfolio)):
            overlaps.append(len(set(portfolio[i]) & set(portfolio[j])))
    return {'n_distinct_pairs': ndp, 'n_distinct_triples': ndt,
            'avg_pair_repetition': tpi / max(1, ndp),
            'avg_triple_repetition': tti / max(1, ndt),
            'avg_game_overlap': float(np.mean(overlaps)) if overlaps else 0.0,
            'max_game_overlap': int(max(overlaps)) if overlaps else 0,
            'dezena_counts': dezena_counts.tolist(),
            'dezena_std': float(dezena_counts.std())}


def print_portfolio_metrics(portfolio, label=""):
    m = portfolio_metrics(portfolio)
    if not m:
        return
    print(f"\n📊 CARTEIRA{' ('+label+')' if label else ''}")
    print(f"   Pares={m['n_distinct_pairs']}/300 | Trincas={m['n_distinct_triples']}/2300")
    print(f"   Repetição: pares={m['avg_pair_repetition']:.2f} trincas={m['avg_triple_repetition']:.2f}")
    print(f"   Sobreposição: μ={m['avg_game_overlap']:.2f} máx={m['max_game_overlap']}")
    print(f"   Desvio exposição: {m['dezena_std']:.2f}")


# ============================================================
# CARREGAMENTO E BACKTEST
# ============================================================
def _detect_prize_columns(header_cols):
    idx_14 = idx_15 = None
    for idx, col in enumerate(header_cols):
        if idx < 17:
            continue
        low = col.strip().lower()
        has_prize_kw = any(k in low for k in ('rateio', 'premio', 'prêmio', 'valor', 'faixa'))
        if not has_prize_kw:
            continue
        if '15' in low and idx_15 is None:
            idx_15 = idx
        elif '14' in low and idx_14 is None:
            idx_14 = idx
    return idx_14, idx_15


def load_prize_table(premios_csv='premios_lotofacil.csv'):
    path = premios_csv if os.path.isabs(premios_csv) else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), premios_csv)
    if not os.path.exists(path):
        return {}
    table = {}
    with open(path, 'r', encoding='utf-8') as f:
        sample = f.read(2048)
        f.seek(0)
        delim = ';' if ';' in sample else ','
        reader = csv.reader(f, delimiter=delim)
        next(reader, None)
        for parts in reader:
            if len(parts) < 3:
                continue
            try:
                conc = int(parts[0].strip())
            except ValueError:
                continue
            p14 = _parse_brl_currency(parts[1])
            p15 = _parse_brl_currency(parts[2])
            pr = {}
            if p14 is not None:
                pr[14] = p14
            if p15 is not None:
                pr[15] = p15
            if pr:
                table[conc] = pr
    return table


def load_all_contests(csv_file='resultados_lotofacil.csv', premios_csv='premios_lotofacil.csv'):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = csv_file if os.path.isabs(csv_file) else os.path.join(base_dir, csv_file)
    if not os.path.exists(path):
        return None
    ext_prizes = load_prize_table(premios_csv) if premios_csv else {}
    contests = []
    n_with_prizes = 0
    with open(path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    if not lines:
        return []
    header_cols = lines[0].strip().split(';')
    idx_14, idx_15 = _detect_prize_columns(header_cols)
    for line in lines[1:]:
        parts = line.strip().split(';')
        if len(parts) < 17:
            continue
        try:
            conc = int(parts[0].strip())
            dz = [int(x.strip()) for x in parts[2:17] if x.strip()]
            if len(dz) != 15 or len(set(dz)) != 15:
                continue
            if any(x < 1 or x > 25 for x in dz):
                continue
            premios = {}
            if idx_14 is not None and idx_14 < len(parts):
                p14 = _parse_brl_currency(parts[idx_14])
                if p14 is not None:
                    premios[14] = p14
            if idx_15 is not None and idx_15 < len(parts):
                p15 = _parse_brl_currency(parts[idx_15])
                if p15 is not None:
                    premios[15] = p15
            if conc in ext_prizes:
                premios.update(ext_prizes[conc])
            entry = {'concurso': conc, 'data': parts[1], 'dezenas': sorted(dz)}
            if premios:
                entry['premios'] = premios
                n_with_prizes += 1
            contests.append(entry)
        except ValueError:
            continue
    contests.sort(key=lambda x: x['concurso'])
    print(f"✅ {len(contests)} concursos ({n_with_prizes} com rateio 14/15)")
    return contests


def random_portfolio_unrestricted(n_games, rng):
    pool_25 = list(range(1, 26))
    return [_sample_without_replacement(pool_25, 15, rng) for _ in range(n_games)]


def random_portfolio_conditioned(n_games, fixed, excluded, rng):
    fs = set(fixed or [])
    es = set(excluded or [])
    avail = [x for x in range(1, 26) if x not in fs and x not in es]
    n_free = 15 - len(fs)
    if n_free < 0:
        raise ValueError("Fixas > 15")
    if n_free > len(avail):
        raise ValueError("Disponíveis insuf.")
    out = []
    for _ in range(n_games):
        if n_free == 0:
            out.append(sorted(fs))
        else:
            picks = _sample_without_replacement(avail, n_free, rng)
            out.append(sorted(fs | set(picks)))
    return out


def backtest_portfolio(portfolio, test_draws):
    if not portfolio or not test_draws:
        return {'draws_with_win_rate': 0.0, 'n_test': 0, 'mean_hits': 0.0,
                'roi': 0.0, 'roi_parcial': False, 'hits_14_15_excluidos': 0,
                'premio_total': 0.0, 'custo_total': 0.0,
                'hit_distribution': {}, 'draws_with_win': 0, 'n_success': 0,
                'hits_13': 0, 'hits_14': 0, 'hits_15': 0,
                'draws_with_14plus': 0, 'draws_with_15': 0}
    n_success = draws_with_win = 0
    draws_with_14plus = draws_with_15 = 0
    total_premio = 0.0
    roi_parcial = False
    hits_14_15_excluidos = 0
    total_custo = len(portfolio) * len(test_draws) * CUSTO_APOSTA
    portfolio_masks = [BITMASK_CACHE.get_mask(g) for g in portfolio]
    hit_counts = {k: 0 for k in range(11, 16)}
    all_hits = []
    for draw in test_draws:
        dm = BITMASK_CACHE.get_mask(draw['dezenas'])
        draw_premios = draw.get('premios') or {}
        hit_this = False
        best_hits = 0
        for pm in portfolio_masks:
            hits = mask_intersection(pm, dm)
            all_hits.append(hits)
            if hits > best_hits:
                best_hits = hits
            if hits >= 11:
                n_success += 1
                hit_counts[hits] += 1
                hit_this = True
                if hits in draw_premios and draw_premios[hits] is not None:
                    total_premio += float(draw_premios[hits])
                else:
                    val = PREMIO_VALORES.get(hits)
                    if val is not None:
                        total_premio += float(val)
                    else:
                        roi_parcial = True
                        hits_14_15_excluidos += 1
        if hit_this:
            draws_with_win += 1
        if best_hits >= 14:
            draws_with_14plus += 1
        if best_hits >= 15:
            draws_with_15 += 1
    rate = draws_with_win / len(test_draws)
    return {'draws_with_win_rate': rate, 'draws_with_win': draws_with_win,
            'n_test': len(test_draws), 'n_success': n_success,
            'premio_total': total_premio, 'custo_total': total_custo,
            'roi': (total_premio - total_custo) / total_custo * 100 if total_custo > 0 else 0.0,
            'roi_parcial': roi_parcial,
            'hits_14_15_excluidos': hits_14_15_excluidos,
            'hit_distribution': hit_counts,
            'mean_hits': float(np.mean(all_hits)) if all_hits else 0.0,
            'hits_13': hit_counts.get(13, 0),
            'hits_14': hit_counts.get(14, 0),
            'hits_15': hit_counts.get(15, 0),
            'draws_with_14plus': draws_with_14plus,
            'draws_with_15': draws_with_15}


# ============================================================
# GERADOR BRUTO
# ============================================================
class LooseGenerator:
    def generate_one(self, fixed=None, semifixed=None, min_semifixed=0,
                     max_semifixed=None, excluded=None, allowed_pares=None,
                     allowed_moldura=None, allowed_primos=None,
                     range_pares=None, range_moldura=None, range_primos=None,
                     range_soma=None, range_amplitude=None, range_consecutivos=None,
                     rng=None):
        rng_local = rng if rng is not None else random
        for _ in range(500):
            g = self._generate_raw(fixed, semifixed, min_semifixed, max_semifixed,
                                   excluded, allowed_pares, allowed_moldura,
                                   allowed_primos, range_pares, range_moldura,
                                   range_primos, range_soma, range_amplitude,
                                   range_consecutivos, rng_local)
            if g is not None:
                return g
        raise RuntimeError("Geração falhou.")

    def _generate_raw(self, fixed, semifixed, min_semifixed, max_semifixed,
                      excluded, allowed_pares, allowed_moldura, allowed_primos,
                      range_pares, range_moldura, range_primos, range_soma,
                      range_amplitude, range_consecutivos, rng_local):
        fixed = fixed or []
        semifixed = semifixed or []
        excluded = excluded or []
        excl_set = set(excluded)
        fixed_set = set(fixed) - excl_set
        semi_set = set(semifixed) - fixed_set - excl_set
        rest = sorted(set(range(1, 26)) - fixed_set - semi_set - excl_set)
        semi_sorted = sorted(semi_set)
        n_fix = len(fixed_set)
        n_free = 15 - n_fix
        if n_free < 0:
            return None
        max_semi = len(semi_sorted) if max_semifixed is None else min(max_semifixed, len(semi_sorted))
        min_semi = max(min_semifixed, 0)
        if min_semi > max_semi:
            return None
        s = len(semi_sorted)
        f = len(rest)
        ks_list = list(range(min_semi, max_semi + 1))
        weights = [comb(s, k) * comb(f, n_free - k)
                   if 0 <= k <= s and 0 <= n_free - k <= f else 0 for k in ks_list]
        if sum(weights) == 0:
            return None
        for _ in range(200):
            n_semi = rng_local.choices(ks_list, weights=weights, k=1)[0]
            n_rest = n_free - n_semi
            semi_pick = set(rng_local.sample(semi_sorted, n_semi)) if n_semi > 0 else set()
            rest_pick = set(rng_local.sample(rest, n_rest)) if n_rest > 0 else set()
            game = sorted(fixed_set | semi_pick | rest_pick)
            if len(game) != 15:
                continue
            pares = sum(1 for x in game if x % 2 == 0)
            mol = sum(1 for x in game if x in MOLDURA)
            prim = sum(1 for x in game if x in PRIMES)
            if allowed_pares is not None and pares not in allowed_pares:
                continue
            if allowed_moldura is not None and mol not in allowed_moldura:
                continue
            if allowed_primos is not None and prim not in allowed_primos:
                continue
            soma = sum(game)
            amp = max(game) - min(game)
            cons = sum(1 for i in range(len(game) - 1) if game[i + 1] - game[i] == 1)
            if range_pares is not None and not (range_pares[0] <= pares <= range_pares[1]):
                continue
            if range_moldura is not None and not (range_moldura[0] <= mol <= range_moldura[1]):
                continue
            if range_primos is not None and not (range_primos[0] <= prim <= range_primos[1]):
                continue
            if range_soma is not None and not (range_soma[0] <= soma <= range_soma[1]):
                continue
            if range_amplitude is not None and not (range_amplitude[0] <= amp <= range_amplitude[1]):
                continue
            if range_consecutivos is not None and not (range_consecutivos[0] <= cons <= range_consecutivos[1]):
                continue
            return game
        return None


# ============================================================
# PERFIL HISTÓRICO
# ============================================================
class HistoricalProfile:
    WINDOWS = (30, 100, 300)
    WEIGHTS = (0.5, 0.3, 0.2)
    DEZENA_THEORETICAL = 15 / 25
    PAIR_THEORETICAL = (15 / 25) * (14 / 24)

    def __init__(self, contests, alpha=50.0):
        self.alpha = float(alpha)
        self.n_contests = len(contests)
        self.dezena_freq = np.full(25, self.DEZENA_THEORETICAL)
        self.pair_freq = np.full((25, 25), self.PAIR_THEORETICAL)
        np.fill_diagonal(self.pair_freq, 0.0)
        self._fit(contests)

    def _fit(self, contests):
        n = len(contests)
        if n == 0:
            return
        dez_sum = np.zeros(25)
        pair_sum = np.zeros((25, 25))
        weight_sum = 0.0
        a = self.alpha
        for w, weight in zip(self.WINDOWS, self.WEIGHTS):
            n_w = min(w, n)
            if n_w == 0:
                continue
            recent = contests[-n_w:]
            counts = np.zeros(25)
            pair_counts = np.zeros((25, 25))
            for c in recent:
                dz = sorted(x - 1 for x in c['dezenas'])
                for x in dz:
                    counts[x] += 1
                for i in range(len(dz)):
                    for j in range(i + 1, len(dz)):
                        pair_counts[dz[i], dz[j]] += 1
                        pair_counts[dz[j], dz[i]] += 1
            dez_sum += weight * (counts + a * self.DEZENA_THEORETICAL) / (n_w + a)
            pair_sum += weight * (pair_counts + a * self.PAIR_THEORETICAL) / (n_w + a)
            weight_sum += weight
        if weight_sum > 0:
            self.dezena_freq = dez_sum / weight_sum
            self.pair_freq = pair_sum / weight_sum
            self.pair_freq = (self.pair_freq + self.pair_freq.T) / 2
            np.fill_diagonal(self.pair_freq, 0.0)


# ============================================================
# SCORERS
# ============================================================
class AdaptivePairScorer:
    def __init__(self, lambda_conc=0.05, c_max=None):
        self.lambda_conc = lambda_conc
        self.c_max = c_max

    def total_gain(self, pair_idx, pair_counts):
        vals = pair_counts[pair_idx]
        lg = np.log((vals + 2) / (vals + 1)).sum()
        if self.c_max is not None:
            after = np.maximum(0, vals + 1 - self.c_max) ** 2
            before = np.maximum(0, vals - self.c_max) ** 2
            lg -= self.lambda_conc * (after - before).sum()
        return lg


class AdaptiveTripleScorer:
    def __init__(self, lambda_conc=0.01, c_max=None):
        self.lambda_conc = lambda_conc
        self.c_max = c_max

    def total_gain(self, triple_idx, triple_counts):
        vals = triple_counts[triple_idx]
        lg = np.log((vals + 2) / (vals + 1)).sum()
        if self.c_max is not None:
            after = np.maximum(0, vals + 1 - self.c_max) ** 2
            before = np.maximum(0, vals - self.c_max) ** 2
            lg -= self.lambda_conc * (after - before).sum()
        return lg


class ExposureScorer:
    def __init__(self, target_counts, n_games):
        self.target = target_counts
        self.scale = 18.0 * n_games

    def marginal_gain(self, dezena_idx, dezena_counts):
        return float(-2.0 * (dezena_counts[dezena_idx] - self.target[dezena_idx]).sum() / self.scale)


class StructureScorer:
    def __init__(self, profile, n_games):
        self.scale = STRUCTURE_SCALE * n_games
        if profile is not None:
            self.bonus = profile.pair_freq - profile.PAIR_THEORETICAL
            np.fill_diagonal(self.bonus, 0.0)
        else:
            self.bonus = None

    def static_gain(self, game):
        if self.bonus is None:
            return 0.0
        gs = [x - 1 for x in game]
        s = 0.0
        for a in range(15):
            for b in range(a + 1, 15):
                s += self.bonus[gs[a], gs[b]]
        return s / self.scale


# ============================================================
# JOINT PORTFOLIO OPTIMIZER
# ============================================================
class JointPortfolioOptimizer:
    def __init__(self, pool, n_games, profile=None, precomputed_base=None,
                 seed=None, lambda_pair_conc=0.05, lambda_triple_conc=0.01,
                 c_max_pair=None, c_max_triple=None):
        self.pool = pool
        self.n_games = n_games
        self.n_cand = len(pool)
        self.rng = random.Random(seed)
        if precomputed_base is not None:
            self.cand_pair_idx = precomputed_base['cand_pair_idx']
            self.cand_triple_idx = precomputed_base['cand_triple_idx']
            self.cand_dezena_idx = precomputed_base['cand_dezena_idx']
            self.target_counts = precomputed_base['target_counts']
        else:
            (self.cand_pair_idx, self.cand_triple_idx,
             self.cand_dezena_idx) = _precompute_cand_indices(pool)
            self.target_counts = _compute_target_counts(pool, n_games)
        self.c_max_pair = c_max_pair if c_max_pair is not None else self._calib_cmax_pair()
        self.c_max_triple = c_max_triple if c_max_triple is not None else self._calib_cmax_triple()
        self.pair_scorer = AdaptivePairScorer(lambda_pair_conc, self.c_max_pair)
        self.triple_scorer = AdaptiveTripleScorer(lambda_triple_conc, self.c_max_triple)
        self.exposure_scorer = ExposureScorer(self.target_counts, n_games)
        self.structure_scorer = StructureScorer(profile, n_games)
        self.structure_gains = np.array([self.structure_scorer.static_gain(g) for g in pool])

    def _calib_cmax_pair(self):
        n_s = min(100, self.n_cand)
        maxs = []
        for _ in range(n_s):
            sample = self.rng.sample(self.pool, self.n_games)
            pc = np.zeros(N_PAIRS, dtype=int)
            for g in sample:
                gs = sorted(x - 1 for x in g)
                for a, b in combinations(gs, 2):
                    pc[PAIR_DICT[(a, b)]] += 1
            maxs.append(pc.max())
        return int(np.percentile(maxs, 95))

    def _calib_cmax_triple(self):
        n_s = min(50, self.n_cand)
        maxs = []
        for _ in range(n_s):
            sample = self.rng.sample(self.pool, self.n_games)
            tc = np.zeros(N_TRIPLES, dtype=int)
            for g in sample:
                gs = sorted(x - 1 for x in g)
                for a, b, c in combinations(gs, 3):
                    tc[TRIPLE_DICT[(a, b, c)]] += 1
            maxs.append(tc.max())
        return int(np.percentile(maxs, 95))

    def _gain(self, i, pc, tc, dc, weights):
        pg = self.pair_scorer.total_gain(self.cand_pair_idx[i], pc) / (PAIR_UTIL_MAX_PER_GAME * self.n_games)
        tg = self.triple_scorer.total_gain(self.cand_triple_idx[i], tc) / (TRIPLE_UTIL_MAX_PER_GAME * self.n_games)
        eg = self.exposure_scorer.marginal_gain(self.cand_dezena_idx[i], dc)
        sg = self.structure_gains[i]
        return (weights.get('pair', 0.0) * pg + weights.get('triple', 0.0) * tg
                + weights.get('exposure', 0.0) * eg + weights.get('structure', 0.0) * sg)

    def select(self, weights):
        pc = np.zeros(N_PAIRS, dtype=int)
        tc = np.zeros(N_TRIPLES, dtype=int)
        dc = np.zeros(25)
        selected = []
        remaining = set(range(self.n_cand))
        for _ in range(self.n_games):
            if not remaining:
                break
            best_i, best = -1, -np.inf
            for i in remaining:
                s = self._gain(i, pc, tc, dc, weights)
                if s > best:
                    best, best_i = s, i
            if best_i == -1:
                break
            selected.append(self.pool[best_i])
            pc[self.cand_pair_idx[best_i]] += 1
            tc[self.cand_triple_idx[best_i]] += 1
            dc[self.cand_dezena_idx[best_i]] += 1
            remaining.discard(best_i)
        return selected

    def score_portfolio(self, portfolio, weights):
        pc = np.zeros(N_PAIRS, dtype=int)
        tc = np.zeros(N_TRIPLES, dtype=int)
        dc = np.zeros(25)
        for g in portfolio:
            gs = sorted(x - 1 for x in g)
            for a, b in combinations(gs, 2):
                pc[PAIR_DICT[(a, b)]] += 1
            for a, b, c in combinations(gs, 3):
                tc[TRIPLE_DICT[(a, b, c)]] += 1
            for d in gs:
                dc[d] += 1
        pu = np.log(1.0 + pc).sum()
        if self.c_max_pair is not None:
            pu -= self.pair_scorer.lambda_conc * (np.maximum(0, pc - self.c_max_pair).astype(float) ** 2).sum()
        pu /= PAIR_UTIL_MAX_PER_GAME * self.n_games
        tu = np.log(1.0 + tc).sum()
        if self.c_max_triple is not None:
            tu -= self.triple_scorer.lambda_conc * (np.maximum(0, tc - self.c_max_triple).astype(float) ** 2).sum()
        tu /= TRIPLE_UTIL_MAX_PER_GAME * self.n_games
        eu = -np.sum((dc - self.target_counts) ** 2) / (2.0 * 15.0 * 0.6 * self.n_games)
        su = sum(self.structure_scorer.static_gain(g) for g in portfolio)
        return (weights.get('pair', 0.0) * pu + weights.get('triple', 0.0) * tu
                + weights.get('exposure', 0.0) * eu + weights.get('structure', 0.0) * su)

    def local_search(self, portfolio, weights, n_iter=2, max_candidates=50):
        if self.n_cand <= self.n_games:
            return portfolio
        sample_size = min(1500, self.n_cand)
        sample_idx = self.rng.sample(range(self.n_cand), sample_size)
        best = list(portfolio)
        best_q = self.score_portfolio(best, weights)
        for _ in range(n_iter):
            improved = False
            for pos in range(self.n_games):
                trial_pos = self.rng.sample(sample_idx, min(max_candidates, len(sample_idx)))
                best_ri, best_q_t = -1, best_q
                for ri in trial_pos:
                    cand = self.pool[ri]
                    if any(cand == best[j] for j in range(self.n_games) if j != pos):
                        continue
                    trial = best.copy()
                    trial[pos] = cand
                    q = self.score_portfolio(trial, weights)
                    if q > best_q_t:
                        best_q_t = q
                        best_ri = ri
                if best_ri >= 0:
                    best[pos] = self.pool[best_ri]
                    best_q = best_q_t
                    improved = True
            if not improved:
                break
        return best


# ============================================================
# COBERTURA MONTE CARLO
# ============================================================
def _estimate_mc_matrix_bytes(n_cand, n_draws):
    return int(n_cand) * ((int(n_draws) + 7) // 8)


def _compute_coverage_matrix(candidate_masks, draw_masks, threshold,
                             cand_block=DEFAULT_CAND_BLOCK, progress=False,
                             max_matrix_bytes=HARD_CAP_MC_MATRIX_BYTES):
    if threshold < 1 or threshold > 15:
        raise ValueError(f"threshold={threshold} fora de [1,15]")
    if cand_block <= 0:
        raise ValueError(f"cand_block={cand_block} deve ser > 0")
    if max_matrix_bytes <= 0:
        raise ValueError(f"max_matrix_bytes={max_matrix_bytes} deve ser > 0")
    n_cand = len(candidate_masks)
    n_draws = len(draw_masks)
    if n_cand < 1 or n_draws < 1:
        raise ValueError("masks vazias")
    if n_draws > HARD_CAP_MC_DRAWS:
        raise ValueError(f"n_draws={n_draws} > HARD_CAP_MC_DRAWS={HARD_CAP_MC_DRAWS}")
    est_bytes = _estimate_mc_matrix_bytes(n_cand, n_draws)
    if est_bytes > max_matrix_bytes:
        raise MemoryError(
            f"Matriz de cobertura MC ({est_bytes / (1024*1024):.1f} MiB) excede "
            f"limite ({max_matrix_bytes / (1024*1024):.1f} MiB; não inclui draws, "
            f"máscaras ou temporários). Reduza mc_max_candidates ({n_cand}) ou mc_n_draws ({n_draws})."
        )
    _warn_if_slow_bitwise()
    n_bytes = (n_draws + 7) // 8
    cov_bytes = np.zeros((n_cand, n_bytes), dtype=np.uint8)
    for c_start in range(0, n_cand, cand_block):
        c_end = min(c_start + cand_block, n_cand)
        block = candidate_masks[c_start:c_end]
        for byte_idx in range(n_bytes):
            d_start = byte_idx * 8
            d_end = min(d_start + 8, n_draws)
            bitwise = block[:, None] & draw_masks[d_start:d_end][None, :]
            hits = _bitcount_inline(bitwise)
            covered = hits >= threshold
            for k in range(d_end - d_start):
                cov_bytes[c_start:c_end, byte_idx] |= (covered[:, k].astype(np.uint8) << k)
        if progress and c_end % (cand_block * 2) == 0:
            print(f"   [cov] cand {c_end}/{n_cand}", flush=True)
    return cov_bytes


def _count_bits_bytes(byte_arr):
    return int(_BITCOUNT_LUT[byte_arr].sum())


def _greedy_coverage_select(cov_bytes, n_select):
    n_cand = len(cov_bytes)
    covered = np.zeros(cov_bytes.shape[1], dtype=np.uint8)
    selected = []
    selected_set = set()
    remaining = np.arange(n_cand, dtype=np.int64)
    zero_gain = 0
    for _ in range(n_select):
        if len(remaining) == 0:
            break
        uncovered = ~covered
        gains = _BITCOUNT_LUT[cov_bytes[remaining] & uncovered].sum(axis=1)
        pos_best = int(np.argmax(gains))
        best_gain = int(gains[pos_best])
        best_i = int(remaining[pos_best])
        selected.append(best_i)
        selected_set.add(best_i)
        if best_gain == 0:
            zero_gain += 1
        covered |= cov_bytes[best_i]
        remaining = np.delete(remaining, pos_best)
    audit = {'requested': n_select, 'selected': len(selected),
             'unique': len(selected_set), 'zero_gain_picks': zero_gain,
             'coverage_total': _count_bits_bytes(covered),
             'terminated': 'filled' if len(selected) == n_select else 'exhausted'}
    return selected, covered, audit


def _local_search_coverage(cov_bytes, selected, covered, shortlist_size=500,
                           n_passes=2, seed=None):
    rng = random.Random(seed)
    selected = list(selected)
    selected_set = set(selected)
    n_cand = len(cov_bytes)
    cur = _count_bits_bytes(covered)
    before = cur
    remaining = [i for i in range(n_cand) if i not in selected_set]
    shortlist = rng.sample(remaining, shortlist_size) if len(remaining) > shortlist_size else remaining
    eval_n = acc_n = iters = 0
    if not shortlist:
        return selected, covered, {'coverage_before': before, 'coverage_after': before,
                                   'improvement_abs': 0, 'improvement_pct': 0.0,
                                   'subs_evaluated': 0, 'subs_accepted': 0,
                                   'iterations': 0, 'termination_reason': 'shortlist_empty'}
    for _ in range(n_passes):
        iters += 1
        improved = False
        for pos in range(len(selected)):
            or_except = np.zeros_like(covered)
            for j, idx in enumerate(selected):
                if j != pos:
                    or_except |= cov_bytes[idx]
            best_new = -1
            best_total = cur
            best_cov = covered
            for ci in shortlist:
                if ci in selected_set:
                    continue
                eval_n += 1
                trial = or_except | cov_bytes[ci]
                tot = _count_bits_bytes(trial)
                if tot > best_total:
                    best_total = tot
                    best_cov = trial
                    best_new = ci
            if best_new >= 0:
                selected_set.discard(selected[pos])
                selected[pos] = best_new
                selected_set.add(best_new)
                covered = best_cov
                cur = best_total
                acc_n += 1
                improved = True
        if not improved:
            break
    after = cur
    imp = after - before
    pct = (imp / before * 100) if before > 0 else 0.0
    return selected, covered, {'coverage_before': before, 'coverage_after': after,
                               'improvement_abs': imp, 'improvement_pct': pct,
                               'subs_evaluated': eval_n, 'subs_accepted': acc_n,
                               'iterations': iters,
                               'termination_reason': 'no_improvement' if acc_n == 0 else 'converged'}


def _local_search_coverage_2for2(cov_bytes, selected, covered, shortlist_size=50,
                                 max_pairs=20, seed=None):
    rng = random.Random(seed)
    selected = list(selected)
    selected_set = set(selected)
    n_cand = len(cov_bytes)
    n_sel = len(selected)
    if n_sel < 2 or n_cand - n_sel < 2:
        return selected, covered, {'accepted': 0, 'evaluated': 0, 'improvement_abs': 0}
    remaining = [i for i in range(n_cand) if i not in selected_set]
    shortlist = rng.sample(remaining, shortlist_size) if len(remaining) > shortlist_size else remaining
    cur = _count_bits_bytes(covered)
    before = cur
    acc_n = eval_n = 0
    all_pairs = list(combinations(range(n_sel), 2))
    rng.shuffle(all_pairs)
    for pi, pj in all_pairs[:max_pairs]:
        or_except = np.zeros_like(covered)
        for k, idx in enumerate(selected):
            if k != pi and k != pj:
                or_except |= cov_bytes[idx]
        best_total = cur
        best_cov = covered
        best_ci = best_cj = -1
        trial_short = shortlist if len(shortlist) <= 30 else rng.sample(shortlist, 30)
        for ci_idx, ci in enumerate(trial_short):
            if ci in selected_set:
                continue
            for cj in trial_short[ci_idx + 1:]:
                if cj in selected_set:
                    continue
                eval_n += 1
                trial = or_except | cov_bytes[ci] | cov_bytes[cj]
                tot = _count_bits_bytes(trial)
                if tot > best_total:
                    best_total = tot
                    best_cov = trial
                    best_ci, best_cj = ci, cj
        if best_ci >= 0:
            selected_set.discard(selected[pi])
            selected_set.discard(selected[pj])
            selected[pi] = best_ci
            selected[pj] = best_cj
            selected_set.add(best_ci)
            selected_set.add(best_cj)
            covered = best_cov
            cur = best_total
            acc_n += 1
    return selected, covered, {'accepted': acc_n, 'evaluated': eval_n,
                               'improvement_abs': cur - before}


# ============================================================
# DIVERSIDADE
# ============================================================
def _feature_counts_array(masks):
    pares = _bitcount_inline(masks & np.uint32(EVEN_MASK))
    moldura = _bitcount_inline(masks & np.uint32(MOLDURA_MASK))
    primos = _bitcount_inline(masks & np.uint32(PRIMES_MASK))
    return pares, moldura, primos


def diverse_sample_numpy(games, masks, n_select, rng,
                         random_frac=DEFAULT_DIVERSE_RANDOM_FRAC, verbose=True):
    if not (0.0 <= random_frac <= 1.0):
        raise ValueError(f"random_frac={random_frac} deve estar em [0, 1]")
    if n_select < 0:
        raise ValueError(f"n_select={n_select} deve ser >= 0")
    n_total = len(games)
    if n_select == 0:
        return games[:0].copy(), masks[:0].copy(), {
            'method': 'empty_select', 'n_total': n_total, 'n_select': 0,
            'n_diverse': 0, 'n_random': 0, 'n_buckets': 0, 'quota_sum': 0}
    if n_total <= n_select:
        return games.copy(), masks.copy(), {
            'method': 'all_kept', 'n_total': n_total, 'n_select': n_total,
            'n_diverse': n_total, 'n_random': 0, 'n_buckets': 0,
            'quota_sum': n_total}
    n_random = int(n_select * random_frac)
    n_diverse = n_select - n_random
    pares, mol, pr = _feature_counts_array(masks)
    keys = pares.astype(np.int64) * 10000 + mol.astype(np.int64) * 100 + pr.astype(np.int64)
    unique_keys, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_buckets = len(unique_keys)
    ideal = counts.astype(np.float64) * n_diverse / n_total
    quotas = np.floor(ideal).astype(np.int64)
    remainder = n_diverse - int(quotas.sum())
    if remainder > 0:
        frac = ideal - quotas
        order = np.argsort(-frac)
        for i in range(remainder):
            quotas[order[i % n_buckets]] += 1
    bucket_items = [[] for _ in range(n_buckets)]
    for idx in range(n_total):
        bucket_items[int(inverse[idx])].append(idx)
    selected_idx = []
    for b in range(n_buckets):
        items = bucket_items[b]
        q = min(int(quotas[b]), len(items))
        if q >= len(items):
            selected_idx.extend(items)
        else:
            selected_idx.extend(rng.sample(items, q))
    if len(selected_idx) < n_diverse:
        already = set(selected_idx)
        for i in range(n_total):
            if len(selected_idx) >= n_diverse:
                break
            if i not in already:
                selected_idx.append(i)
                already.add(i)
    selected_idx = selected_idx[:n_diverse]
    already = set(selected_idx)
    remaining = [i for i in range(n_total) if i not in already]
    if n_random > 0 and remaining:
        selected_idx.extend(rng.sample(remaining, min(n_random, len(remaining))))
    sel_arr = np.array(selected_idx[:n_select], dtype=np.int64)
    audit = {'method': 'stratified_proportional+random', 'n_total': n_total,
             'n_select': len(sel_arr), 'n_diverse': n_diverse,
             'n_random': n_random, 'n_buckets': n_buckets,
             'quota_sum': int(quotas.sum())}
    if verbose:
        print(f"   [stratified] {n_total:,} → {len(sel_arr):,} "
              f"(estr={n_diverse:,} rand={n_random:,} buckets={n_buckets}, "
              f"quota_sum={int(quotas.sum()):,})")
    return games[sel_arr], masks[sel_arr], audit


# ============================================================
# LEITURA DOS UNIVERSOS
# ============================================================
def read_multiple_universes_numpy(csv_paths, filters_dict, max_memory=DEFAULT_MAX_MEMORY,
                                  seed=42, verbose=True):
    if max_memory <= 0:
        raise ValueError(f"max_memory={max_memory} deve ser > 0")
    if max_memory > HARD_CAP_MEMORY:
        raise ValueError(f"max_memory={max_memory} > HARD_CAP_MEMORY={HARD_CAP_MEMORY}")
    for p in csv_paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Universo não encontrado: {p}")
    names = "+".join(os.path.basename(p) for p in csv_paths)
    if verbose:
        print(f"\n📂 Lendo {names} (integral, reservoir uniforme)")
    rng = random.Random(seed)
    games = np.zeros((max_memory, 15), dtype=np.uint8)
    masks = np.zeros(max_memory, dtype=np.uint32)
    n_kept = 0
    n_valid = 0
    n_read = 0
    seen_bitset = bytearray(BITSET_SIZE)
    rejected = {k: 0 for k in
                ("invalid", "duplicate", "fixed", "semi", "excluded",
                 "structure", "criteria", "groups")}
    fixed = filters_dict['fixed']
    excluded = filters_dict['excluded']
    semi = filters_dict['semi']
    min_semifixed = filters_dict['min_semifixed']
    max_semifixed = filters_dict['max_semifixed']
    allowed_pares = filters_dict['allowed_pares']
    allowed_moldura = filters_dict['allowed_moldura']
    allowed_primos = filters_dict['allowed_primos']
    range_pares = filters_dict['range_pares']
    range_moldura = filters_dict['range_moldura']
    range_primos = filters_dict['range_primos']
    range_soma = filters_dict['range_soma']
    range_amplitude = filters_dict['range_amplitude']
    range_consecutivos = filters_dict['range_consecutivos']
    groups = filters_dict['groups']
    use_criteria = filters_dict['use_criteria']
    t0 = time.time()
    for csv_path in csv_paths:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            sample = f.read(2048)
        delim = _detect_delimiter(sample)
        if verbose:
            print(f"   {os.path.basename(csv_path)} delimiter='{delim}'")
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter=delim)
            next(reader, None)
            for row in reader:
                n_read += 1
                if len(row) < 16:
                    rejected['invalid'] += 1
                    continue
                try:
                    g = tuple(int(x) for x in row[1:16])
                except ValueError:
                    rejected['invalid'] += 1
                    continue
                if len(set(g)) != 15 or any(not (1 <= x <= 25) for x in g):
                    rejected['invalid'] += 1
                    continue
                g_sorted = tuple(sorted(g))
                rank = _rank_15(g_sorted)
                if _test_bit(seen_bitset, rank):
                    rejected['duplicate'] += 1
                    continue
                _set_bit(seen_bitset, rank)
                gs = set(g_sorted)
                if not fixed.issubset(gs):
                    rejected['fixed'] += 1
                    continue
                if gs & excluded:
                    rejected['excluded'] += 1
                    continue
                n_semi = len(gs & semi)
                max_semi = len(semi) if max_semifixed is None else max_semifixed
                if not min_semifixed <= n_semi <= max_semi:
                    rejected['semi'] += 1
                    continue
                pares = sum(d % 2 == 0 for d in g_sorted)
                moldura = sum(d in MOLDURA for d in g_sorted)
                primos = sum(d in PRIMES for d in g_sorted)
                soma = sum(g_sorted)
                amplitude = g_sorted[-1] - g_sorted[0]
                cons = sum(g_sorted[i + 1] - g_sorted[i] == 1 for i in range(14))
                ok = True
                if allowed_pares is not None and pares not in allowed_pares:
                    ok = False
                if ok and allowed_moldura is not None and moldura not in allowed_moldura:
                    ok = False
                if ok and allowed_primos is not None and primos not in allowed_primos:
                    ok = False
                if ok and range_pares is not None and not (range_pares[0] <= pares <= range_pares[1]):
                    ok = False
                if ok and range_moldura is not None and not (range_moldura[0] <= moldura <= range_moldura[1]):
                    ok = False
                if ok and range_primos is not None and not (range_primos[0] <= primos <= range_primos[1]):
                    ok = False
                if ok and range_soma is not None and not (range_soma[0] <= soma <= range_soma[1]):
                    ok = False
                if ok and range_amplitude is not None and not (range_amplitude[0] <= amplitude <= range_amplitude[1]):
                    ok = False
                if ok and range_consecutivos is not None and not (range_consecutivos[0] <= cons <= range_consecutivos[1]):
                    ok = False
                if not ok:
                    rejected['structure'] += 1
                    continue
                if use_criteria and not passes_criteria(g_sorted):
                    rejected['criteria'] += 1
                    continue
                if not passes_groups(g_sorted, groups):
                    rejected['groups'] += 1
                    continue
                n_valid += 1
                m = _game_to_mask(g_sorted)
                if n_kept < max_memory:
                    games[n_kept] = g_sorted
                    masks[n_kept] = m
                    n_kept += 1
                else:
                    j = rng.randrange(n_valid)
                    if j < max_memory:
                        games[j] = g_sorted
                        masks[j] = m
                if verbose and n_read % 200_000 == 0:
                    print(f"   read={n_read:,} valid={n_valid:,} kept={n_kept:,}", flush=True)
    elapsed = time.time() - t0
    stats = {'file': names, 'read': n_read,
             'n_valid': n_valid, 'n_kept': n_kept,
             'used_reservoir': n_valid > max_memory,
             'rejected': rejected, 'time_s': elapsed}
    if verbose:
        print(f"\n   📊 {names}: lidos={n_read:,} "
              f"válidos={n_valid:,} guardados={n_kept:,} "
              f"reservoir={'sim' if n_valid > max_memory else 'não'} "
              f"[{elapsed:.1f}s]")
        print("      rejeições: " + ", ".join(f"{k}={v:,}" for k, v in rejected.items() if v > 0))
    return games[:n_kept], masks[:n_kept], stats


def read_universe_numpy(csv_path, filters_dict, max_memory=DEFAULT_MAX_MEMORY,
                        seed=42, verbose=True):
    return read_multiple_universes_numpy(
        [csv_path], filters_dict, max_memory=max_memory, seed=seed, verbose=verbose)


# ============================================================
# AVALIAÇÃO EXAUSTIVA
# ============================================================
def _all_combos_masks(verbose=True):
    if 'masks' not in _ALL_COMBOS_CACHE:
        if verbose:
            print(f"   [exhaustive] gerando {TOTAL_COMBOS:,} máscaras in-place...")
        t0 = time.time()
        masks = np.empty(TOTAL_COMBOS, dtype=np.uint32)
        for i, combo in enumerate(combinations(range(1, 26), 15)):
            m = 0
            for d in combo:
                m |= (1 << (d - 1))
            masks[i] = m
        _ALL_COMBOS_CACHE['masks'] = masks
        if verbose:
            print(f"   [exhaustive] pronto em {time.time()-t0:.1f}s "
                  f"({masks.nbytes/1024/1024:.1f} MB)")
    return _ALL_COMBOS_CACHE['masks']


def evaluate_coverage_exhaustive(portfolio, threshold, block_size=500_000, verbose=True):
    if threshold < 1 or threshold > 15:
        raise ValueError(f"threshold={threshold}")
    masks = _all_combos_masks(verbose=verbose)
    n = len(masks)
    portfolio_masks = [BITMASK_CACHE.get_mask(_validate_game_15(g)) for g in portfolio]
    covered = 0
    t0 = time.time()
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block = masks[start:end]
        any_cov = np.zeros(len(block), dtype=bool)
        for pm in portfolio_masks:
            hits = _bitcount_inline(block & np.uint32(pm))
            any_cov |= (hits >= threshold)
        covered += int(any_cov.sum())
        if verbose and end % (block_size * 2) == 0:
            print(f"   [exhaustive] {end:,}/{n:,}", flush=True)
    pct = covered / n * 100
    elapsed = time.time() - t0
    if verbose:
        print(f"   ✅ EXAUSTIVO (t≥{threshold}): {covered:,}/{n:,} "
              f"({pct:.3f}%) em {elapsed:.1f}s")
    return {'covered': covered, 'total': n, 'pct': pct,
            'threshold': threshold, 'time_s': elapsed}


# ============================================================
# FILTRO HISTÓRICO
# ============================================================
def filter_historical_duplicates(candidates, historical, verbose=True):
    if not candidates:
        return [], {'evaluated': 0, 'rejected_historical': 0, 'accepted': 0,
                    'historical_draws': len(historical) if historical else 0,
                    'max_intersection_accepted': 0, 'duplicates_input': 0}
    if not historical:
        seen = set()
        dedup = []
        dup_in = 0
        for game in candidates:
            g = tuple(sorted(game))
            if g in seen:
                dup_in += 1
                continue
            seen.add(g)
            dedup.append(list(g))
        return dedup, {'evaluated': len(candidates),
                       'rejected_historical': 0,
                       'accepted': len(dedup), 'historical_draws': 0,
                       'max_intersection_accepted': 0,
                       'duplicates_input': dup_in}
    hist_ranks = set()
    hist_masks_list = []
    for h in historical:
        dezenas = h['dezenas'] if isinstance(h, dict) else h
        hs = tuple(sorted(int(x) for x in dezenas))
        if len(hs) != 15 or len(set(hs)) != 15:
            continue
        if any(x < 1 or x > 25 for x in hs):
            continue
        hist_ranks.add(_rank_15(hs))
        hist_masks_list.append(_game_to_mask(hs))
    hist_masks = np.array(hist_masks_list, dtype=np.uint32)
    accepted = []
    seen = set()
    rejected = dup_in = max_int = 0
    for game in candidates:
        g = tuple(sorted(game))
        if g in seen:
            dup_in += 1
            continue
        if _rank_15(g) in hist_ranks:
            rejected += 1
            continue
        seen.add(g)
        accepted.append(list(g))
        if len(hist_masks) > 0:
            gm = np.uint32(_game_to_mask(g))
            hits = _bitcount_inline(hist_masks & gm)
            mi = int(hits.max())
            if mi > max_int:
                max_int = mi
    audit = {'evaluated': len(candidates), 'rejected_historical': rejected,
             'accepted': len(accepted), 'historical_draws': len(historical),
             'max_intersection_accepted': max_int, 'duplicates_input': dup_in}
    if verbose:
        print(f"\n🧹 FILTRO HISTÓRICO | avaliados={audit['evaluated']:,} "
              f"hist={audit['historical_draws']:,} "
              f"rej={audit['rejected_historical']:,} dup={audit['duplicates_input']:,} "
              f"aceitos={audit['accepted']:,} max_int={audit['max_intersection_accepted']}/15")
    return accepted, audit


# ============================================================
# PORTFOLIO OPTIMIZER
# ============================================================
class PortfolioOptimizer:
    def __init__(self, contests, fixed=None, semifixed=None,
                 min_semifixed=0, max_semifixed=None, excluded=None,
                 allowed_pares=None, allowed_moldura=None, allowed_primos=None,
                 range_pares=None, range_moldura=None, range_primos=None,
                 range_soma=None, range_amplitude=None, range_consecutivos=None,
                 groups=None, use_criteria=True, filter_history=True):
        self.contests = contests
        self.generator = LooseGenerator()
        self.use_criteria = use_criteria
        self.filter_history = filter_history
        self.excluded = excluded or []
        excl_set = set(self.excluded)
        self.fixed = fixed or []
        if excl_set & set(self.fixed):
            self.fixed = [d for d in self.fixed if d not in excl_set]
        self.semifixed = semifixed or []
        if excl_set & set(self.semifixed):
            self.semifixed = [d for d in self.semifixed if d not in excl_set]
        self.min_semifixed = min_semifixed
        self.max_semifixed = max_semifixed
        self.allowed_pares = allowed_pares
        self.allowed_moldura = allowed_moldura
        self.allowed_primos = allowed_primos
        self.range_pares = range_pares
        self.range_moldura = range_moldura
        self.range_primos = range_primos
        self.range_soma = range_soma
        self.range_amplitude = range_amplitude
        self.range_consecutivos = range_consecutivos
        self.groups = [{"dezenas": g["dezenas"], "dezenas_set": set(g["dezenas"]),
                        "min": g["min"], "max": g["max"]} for g in (groups or [])]

    def _filters_dict(self):
        fs = set(self.fixed)
        es = set(self.excluded)
        semi = set(self.semifixed) - fs - es
        return {'fixed': fs, 'excluded': es, 'semi': semi,
                'min_semifixed': self.min_semifixed,
                'max_semifixed': self.max_semifixed,
                'allowed_pares': self.allowed_pares,
                'allowed_moldura': self.allowed_moldura,
                'allowed_primos': self.allowed_primos,
                'range_pares': self.range_pares, 'range_moldura': self.range_moldura,
                'range_primos': self.range_primos, 'range_soma': self.range_soma,
                'range_amplitude': self.range_amplitude,
                'range_consecutivos': self.range_consecutivos,
                'groups': self.groups, 'use_criteria': self.use_criteria}

    def generate_pool(self, n_candidates, seed=None):
        rng = random.Random(seed)
        pool, seen = [], set()
        max_attempts = n_candidates * 20
        attempts = 0
        while len(pool) < n_candidates and attempts < max_attempts:
            attempts += 1
            try:
                g = self.generator.generate_one(
                    fixed=self.fixed, semifixed=self.semifixed,
                    min_semifixed=self.min_semifixed, max_semifixed=self.max_semifixed,
                    excluded=self.excluded, allowed_pares=self.allowed_pares,
                    allowed_moldura=self.allowed_moldura,
                    allowed_primos=self.allowed_primos,
                    range_pares=self.range_pares, range_moldura=self.range_moldura,
                    range_primos=self.range_primos, range_soma=self.range_soma,
                    range_amplitude=self.range_amplitude,
                    range_consecutivos=self.range_consecutivos,
                    rng=rng)
            except RuntimeError:
                continue
            if self.use_criteria and not passes_criteria(g):
                continue
            if not passes_groups(g, self.groups):
                continue
            key = tuple(g)
            if key in seen:
                continue
            seen.add(key)
            pool.append(g)
        print(f"\n📊 POOL gerado | sol={n_candidates:,} obt={len(pool):,}")
        return pool

    def read_universe_pools(self, universes=("A", "B"),
                            max_memory=DEFAULT_MAX_MEMORY,
                            max_candidates=DEFAULT_MAX_CANDIDATES,
                            seed=42, random_frac=DEFAULT_DIVERSE_RANDOM_FRAC,
                            verbose=True, universe_paths=None):
        if max_candidates <= 0:
            raise ValueError(f"max_candidates={max_candidates} deve ser > 0")
        if max_candidates > HARD_CAP_CANDIDATES:
            raise ValueError(f"max_candidates={max_candidates} > HARD_CAP={HARD_CAP_CANDIDATES}")
        if max_memory <= 0:
            raise ValueError(f"max_memory={max_memory} deve ser > 0")
        if max_memory > HARD_CAP_MEMORY:
            raise ValueError(f"max_memory={max_memory} > HARD_CAP={HARD_CAP_MEMORY}")
        if not (0.0 <= random_frac <= 1.0):
            raise ValueError(f"random_frac={random_frac} deve estar em [0, 1]")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        filters = self._filters_dict()
        rng = random.Random(seed)
        pools = {}
        audits = {}
        valid_paths = []
        for u in universes:
            if u not in ("A", "B"):
                continue
            path = (universe_paths[u] if universe_paths and u in universe_paths
                    else os.path.join(base_dir, f"universo{u}.csv"))
            try:
                games, masks, stats = read_universe_numpy(
                    path, filters, max_memory, seed, verbose=verbose)
                valid_paths.append(path)
            except FileNotFoundError as e:
                print(f"   ⚠️ {e}")
                pools[u] = []
                audits[u] = {'error': 'not_found'}
                continue
            if len(games) == 0:
                pools[u] = []
                audits[u] = {**stats, 'pool_size': 0}
                print(f"   ⚠️ {u}: nenhum válido")
                continue
            games_d, _, div_audit = diverse_sample_numpy(
                games, masks, max_candidates, rng, random_frac, verbose=verbose)
            pools[u] = [list(g.tolist()) for g in games_d]
            audits[u] = {**stats, **div_audit, 'pool_size': len(pools[u])}
        if len(valid_paths) == 2 and 'A' in pools and 'B' in pools:
            games_ab_raw, masks_ab_raw, stats_ab = read_multiple_universes_numpy(
                valid_paths, filters, max_memory=max_memory, seed=seed, verbose=verbose)
            if len(games_ab_raw) == 0:
                pools['AB'] = []
                audits['AB'] = {**stats_ab, 'pool_size': 0}
            else:
                games_ab, _, ab_audit = diverse_sample_numpy(
                    games_ab_raw, masks_ab_raw, max_candidates, rng, random_frac, verbose=verbose)
                pools['AB'] = [list(g.tolist()) for g in games_ab]
                audits['AB'] = {**stats_ab, **ab_audit, 'pool_size': len(pools['AB']),
                                'union_integral': True}
        if verbose:
            print("\n   📦 POOLS: " + " | ".join(f"{k}={len(v):,}"
                                                   for k, v in pools.items()))
        return pools, audits

    def select_covering(self, candidates, n_select, level='pair', max_cover=None, seed=None):
        if len(candidates) < n_select:
            raise ValueError("Pool insuficiente")
        if max_cover is None:
            max_cover = 50000 if level == 'pair' else 20000
        rng = random.Random(seed)
        working = rng.sample(candidates, max_cover) if len(candidates) > max_cover else list(candidates)
        masks = [_pairs_mask(c) if level == 'pair' else _triples_mask(c) for c in working]
        covered = 0
        selected = []
        remaining = set(range(len(masks)))
        for _ in range(n_select):
            if not remaining:
                break
            best_i, best_gain = -1, -1
            for i in remaining:
                gain = (masks[i] & ~covered).bit_count()
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
            if best_i == -1:
                break
            selected.append(best_i)
            covered |= masks[best_i]
            remaining.discard(best_i)
        return [working[i] for i in selected]

    def select_covering_adaptive(self, candidates, n_select, profile, level='pair',
                                 w_gain=1.0, w_hist=0.05, w_balance=0.15,
                                 w_overlap=0.10, max_cover=None, seed=None):
        if len(candidates) < n_select:
            raise ValueError("Pool insuficiente")
        if max_cover is None:
            max_cover = 50000 if level == 'pair' else 20000
        rng = random.Random(seed)
        working = rng.sample(candidates, max_cover) if len(candidates) > max_cover else list(candidates)
        n_cand = len(working)
        target_counts = np.zeros(25)
        for g in working:
            for d in g:
                target_counts[d - 1] += 1
        target_counts = target_counts / n_cand * n_select
        if w_hist == 0.0 or profile is None:
            hist_bonus = np.zeros(n_cand)
        else:
            bonus_mat = profile.pair_freq - profile.PAIR_THEORETICAL
            np.fill_diagonal(bonus_mat, 0.0)
            hist_bonus = np.zeros(n_cand)
            for idx, g in enumerate(working):
                hb = 0.0
                for a_idx in range(15):
                    a = g[a_idx] - 1
                    row = bonus_mat[a]
                    for b_idx in range(a_idx + 1, 15):
                        hb += row[g[b_idx] - 1]
                hist_bonus[idx] = hb
        if level == 'pair':
            masks = None
            cand_pairs = [[(a - 1, b - 1) for a, b in combinations(sorted(g), 2)] for g in working]
            pair_counts_sel = defaultdict(int)
        else:
            masks = [_triples_mask(c) for c in working]
            cand_pairs = None
        covered = 0
        selected_idx = []
        selected_sets = []
        dezena_counts = np.zeros(25)
        remaining = set(range(n_cand))
        PAIR_MAX_GAIN = 105 * LOG2
        TRIPLE_MAX_GAIN = 455.0
        for _ in range(n_select):
            if not remaining:
                break
            best_i, best_score = -1, -np.inf
            n_sel = len(selected_sets)
            for i in remaining:
                game = working[i]
                if level == 'pair':
                    lg = 0.0
                    for p in cand_pairs[i]:
                        c = pair_counts_sel[p]
                        lg += np.log((2 + c) / (1 + c))
                    gain_norm = lg / PAIR_MAX_GAIN
                else:
                    gain_norm = (masks[i] & ~covered).bit_count() / TRIPLE_MAX_GAIN
                hist_norm = hist_bonus[i] / 10.5
                delta_cost = 15.0
                for x in game:
                    delta_cost += 2.0 * (dezena_counts[x - 1] - target_counts[x - 1])
                balance_norm = delta_cost / 15.0
                gs = set(game)
                overlap_pen = 0.0
                for sg in selected_sets:
                    ov = len(gs & sg)
                    if ov > 8:
                        overlap_pen += (ov - 8) ** 2
                overlap_norm = overlap_pen / max(1, n_sel)
                score = (w_gain * gain_norm + w_hist * hist_norm
                         - w_balance * balance_norm - w_overlap * overlap_norm)
                if score > best_score:
                    best_score, best_i = score, i
            if best_i == -1:
                break
            selected_idx.append(best_i)
            selected_sets.append(set(working[best_i]))
            for x in working[best_i]:
                dezena_counts[x - 1] += 1
            if level == 'pair':
                for p in cand_pairs[best_i]:
                    pair_counts_sel[p] += 1
            else:
                covered |= masks[best_i]
            remaining.discard(best_i)
        return [working[i] for i in selected_idx]

    def select_mc_coverage(self, candidates, n_select, threshold=12,
                           seed=None, n_draws=DEFAULT_MC_N_DRAWS,
                           max_candidates=5000, use_local_search=False,
                           local_passes=2, shortlist_size=500,
                           use_2for2=False, verbose=True,
                           max_matrix_bytes=HARD_CAP_MC_MATRIX_BYTES,
                           split_holdout=True,
                           train_frac=DEFAULT_MC_TRAIN_FRAC):
        if threshold not in (11, 12, 13):
            raise ValueError(f"threshold∈{{11,12,13}}, {threshold}")
        if n_select < 1:
            raise ValueError("n_select >= 1")
        if n_draws < 1:
            raise ValueError("n_draws >= 1")
        if n_draws > HARD_CAP_MC_DRAWS:
            raise ValueError(f"n_draws={n_draws} > HARD_CAP_MC_DRAWS={HARD_CAP_MC_DRAWS}")
        if max_candidates < n_select:
            raise ValueError("max_cand < n_select")
        if max_candidates > HARD_CAP_CANDIDATES:
            raise ValueError(f"max_cand > HARD_CAP={HARD_CAP_CANDIDATES}")
        if max_matrix_bytes <= 0:
            raise ValueError(f"max_matrix_bytes={max_matrix_bytes} deve ser > 0")
        if not (0.0 < train_frac < 1.0):
            raise ValueError(f"train_frac={train_frac} deve estar em (0, 1)")

        seen_c = set()
        unique_cands = []
        for c in candidates:
            validated = _validate_game_15(c)
            key = tuple(validated)
            if key not in seen_c:
                seen_c.add(key)
                unique_cands.append(validated)
        if len(unique_cands) < n_select:
            raise ValueError(f"Pool único insuf: {len(unique_cands)}<{n_select}")

        rng = np.random.default_rng(seed)
        rng_py = random.Random(seed)
        working = ([unique_cands[i] for i in rng_py.sample(range(len(unique_cands)), max_candidates)]
                   if len(unique_cands) > max_candidates else unique_cands)
        n_cand = len(working)

        est_bytes = _estimate_mc_matrix_bytes(n_cand, n_draws)
        if est_bytes > max_matrix_bytes:
            raise MemoryError(
                f"Matriz de cobertura MC ({est_bytes / (1024*1024):.1f} MiB) excede "
                f"limite ({max_matrix_bytes / (1024*1024):.1f} MiB; não inclui draws, "
                f"máscaras ou temporários).")

        n_train = max(1, int(n_draws * train_frac)) if split_holdout else n_draws
        n_holdout = n_draws - n_train

        if verbose:
            print(f"   [mc-{threshold}] cand={len(unique_cands):,}→{n_cand:,} "
                  f"draws={n_draws:,} (train={n_train:,} hold={n_holdout:,}) "
                  f"mat={est_bytes/(1024*1024):.1f} MiB")
        t0 = time.time()
        all_draws = [sorted((rng.choice(25, 15, replace=False) + 1).tolist())
                     for _ in range(n_draws)]
        draws_train = all_draws[:n_train]
        draws_holdout = all_draws[n_train:]
        if verbose:
            print(f"   [mc-{threshold}] draws em {time.time()-t0:.2f}s")

        cand_masks = np.array([_game_to_mask(g) for g in working], dtype=np.uint32)
        draw_masks_train = np.array([_game_to_mask(d) for d in draws_train], dtype=np.uint32)

        t0 = time.time()
        cov_bytes = _compute_coverage_matrix(
            cand_masks, draw_masks_train, threshold, max_matrix_bytes=max_matrix_bytes)
        if verbose:
            print(f"   [mc-{threshold}] cov_train em {time.time()-t0:.2f}s")

        selected_idx, covered_bytes, ga = _greedy_coverage_select(cov_bytes, n_select)
        if verbose:
            print(f"   [mc-{threshold}] greedy: {len(selected_idx)} "
                  f"(zero={ga['zero_gain_picks']}) "
                  f"cov_train={ga['coverage_total']:,}/{n_train:,} "
                  f"({ga['coverage_total']/max(1,n_train)*100:.2f}%)")

        if use_local_search and len(selected_idx) == n_select:
            selected_idx, covered_bytes, ls1 = _local_search_coverage(
                cov_bytes, selected_idx, covered_bytes,
                shortlist_size=shortlist_size, n_passes=local_passes, seed=seed)
            if verbose:
                print(f"   [mc-{threshold}] LS1x1: {ls1['coverage_before']}→"
                      f"{ls1['coverage_after']} (+{ls1['improvement_abs']}) "
                      f"subs={ls1['subs_accepted']}/{ls1['subs_evaluated']}")
            if use_2for2:
                selected_idx, covered_bytes, ls2 = _local_search_coverage_2for2(
                    cov_bytes, selected_idx, covered_bytes,
                    shortlist_size=shortlist_size, max_pairs=20, seed=seed)
                if verbose:
                    print(f"   [mc-{threshold}] LS2x2: +{ls2['improvement_abs']} "
                          f"subs={ls2['accepted']}/{ls2['evaluated']}")

        coverage_train = ga['coverage_total']
        if use_local_search and len(selected_idx) == n_select:
            coverage_train = _count_bits_bytes(covered_bytes)
        coverage_holdout = None
        holdout_ratio = None
        if split_holdout and n_holdout > 0:
            sel_masks = cand_masks[selected_idx]
            draw_masks_hold = np.array([_game_to_mask(d) for d in draws_holdout], dtype=np.uint32)
            cov_holdout = _compute_coverage_matrix(
                sel_masks, draw_masks_hold, threshold, max_matrix_bytes=max_matrix_bytes)
            union_hold = np.zeros(cov_holdout.shape[1], dtype=np.uint8)
            for i in range(len(selected_idx)):
                union_hold |= cov_holdout[i]
            coverage_holdout = _count_bits_bytes(union_hold)
            holdout_ratio = coverage_holdout / max(1, n_holdout) * 100
            train_pct = coverage_train / max(1, n_train) * 100
            if verbose:
                print(f"   [mc-{threshold}] HOLDOUT: {coverage_holdout:,}/{n_holdout:,} "
                      f"({holdout_ratio:.2f}%) | train={train_pct:.2f}% "
                      f"| Δ={holdout_ratio - train_pct:+.2f} p.p.")
                if abs(holdout_ratio - train_pct) > 2.0:
                    print(f"   ⚠️  |Δ| > 2 p.p. — carteira possivelmente sobreajustada à amostra MC")

        out = [working[i] for i in selected_idx]
        assert len(selected_idx) == len(set(selected_idx)), "índices duplicados"
        assert len({tuple(g) for g in out}) == len(out), "jogos duplicados"
        self._last_mc_audit = {
            'threshold': threshold, 'n_train': n_train, 'n_holdout': n_holdout,
            'coverage_train': coverage_train,
            'train_pct': coverage_train / max(1, n_train) * 100,
            'coverage_holdout': coverage_holdout,
            'holdout_pct': holdout_ratio,
        }
        return out

    def select_mc_coverage_multiseed(self, candidates, n_select, threshold=12,
                                     master_seed=DEFAULT_MULTISEED_MASTER,
                                     n_seeds=10, n_draws=DEFAULT_MC_N_DRAWS,
                                     max_candidates=5000,
                                     holdout_mult=1.0,
                                     use_local_search=True, use_2for2=True,
                                     verbose=True,
                                     max_matrix_bytes=HARD_CAP_MC_MATRIX_BYTES):
        if n_seeds < 1:
            raise ValueError(f"n_seeds={n_seeds} >= 1")
        seeds = _derive_seeds(master_seed, n_seeds)
        if verbose:
            print(f"\n   [multiseed] master={master_seed} n_seeds={n_seeds}")
            print(f"   [multiseed] seeds={seeds}")

        seen_c = set()
        unique_cands = []
        for c in candidates:
            v = _validate_game_15(c)
            k = tuple(v)
            if k not in seen_c:
                seen_c.add(k)
                unique_cands.append(v)
        if len(unique_cands) < n_select:
            raise ValueError(f"Pool único insuf: {len(unique_cands)}<{n_select}")

        appeared_counter = Counter()
        per_seed_audits = []
        for s in seeds:
            if verbose:
                print(f"   [multiseed] seed={s}")
            try:
                p = self.select_mc_coverage(
                    unique_cands, n_select, threshold=threshold,
                    seed=s, n_draws=n_draws, max_candidates=max_candidates,
                    use_local_search=use_local_search,
                    use_2for2=use_2for2, verbose=False,
                    max_matrix_bytes=max_matrix_bytes)
            except Exception as e:
                if verbose:
                    print(f"   [multiseed] seed={s} falhou: {e}")
                continue
            for g in p:
                appeared_counter[tuple(sorted(g))] += 1
            per_seed_audits.append(getattr(self, '_last_mc_audit', {}))

        if not appeared_counter:
            raise RuntimeError("Nenhum seed produziu carteira")

        appeared = [list(k) for k in appeared_counter.keys()]
        if verbose:
            n_unique_app = len(appeared)
            freq_top = appeared_counter.most_common(3)
            print(f"   [multiseed] candidatos que apareceram: {n_unique_app} "
                  f"(top freq={[f'{f}/{n_seeds}' for _, f in freq_top]})")

        rng_hold = np.random.default_rng(int(master_seed) ^ 0x5A5A5A5A)
        n_holdout = max(1000, int(n_draws * 0.2 * holdout_mult))
        holdout_draws = [sorted((rng_hold.choice(25, 15, replace=False) + 1).tolist())
                         for _ in range(n_holdout)]
        if verbose:
            print(f"   [multiseed] hold-out compartilhado: {n_holdout:,} draws")

        cand_masks_app = np.array([_game_to_mask(g) for g in appeared], dtype=np.uint32)
        draw_masks_hold = np.array([_game_to_mask(d) for d in holdout_draws], dtype=np.uint32)
        cov_hold = _compute_coverage_matrix(
            cand_masks_app, draw_masks_hold, threshold, max_matrix_bytes=max_matrix_bytes)
        sel_idx, covered_hold, ga_hold = _greedy_coverage_select(cov_hold, n_select)
        if verbose:
            print(f"   [multiseed] consolidação: {len(sel_idx)}/{n_select} "
                  f"cov={ga_hold['coverage_total']:,}/{n_holdout:,} "
                  f"({ga_hold['coverage_total']/max(1,n_holdout)*100:.2f}%)")

        final = [appeared[i] for i in sel_idx]
        assert len({tuple(sorted(g)) for g in final}) == len(final), "duplicatas após consolidação"
        self._last_multiseed_audit = {
            'master_seed': master_seed, 'seeds': seeds,
            'n_unique_appeared': len(appeared),
            'coverage_holdout': ga_hold['coverage_total'],
            'holdout_pct': ga_hold['coverage_total'] / max(1, n_holdout) * 100,
            'per_seed': per_seed_audits,
        }
        return final

    def null_same_pool_baseline(self, portfolio, candidate_pool, test_draws,
                                n_null=1000, seed=42,
                                metric='draws_with_win_rate'):
        """Braço 0: nulo condicionado ao MESMO pool elegível."""
        return self.backtest_vs_null(
            portfolio, test_draws, n_null=n_null, seed=seed,
            metric=metric, candidate_pool=candidate_pool)

    def optimize(self, n_games=5, n_candidates=600000,
                 method='pair_covering_adaptive', exact_universe=False,
                 seed=None, use_local_search=True, ls_iter=3,
                 ls_max_candidates=80, joint_weights=None, candidate_pool=None,
                 mc_n_draws=DEFAULT_MC_N_DRAWS, mc_max_candidates=5000,
                 mc_shortlist_size=500, mc_local_passes=2, mc_use_2for2=True,
                 apply_history_filter=None,
                 mc_split_holdout=True,
                 mc_master_seed=DEFAULT_MULTISEED_MASTER,
                 mc_n_seeds=10):
        _aliases = {'exact_coverage_12': 'mc_coverage_12',
                    'exact_local_search_11': 'mc_local_search_11',
                    'mc_coverage_12_semls': 'mc_coverage_12_semls'}
        method = _aliases.get(method, method)
        if n_games < 1:
            raise ValueError("n_games >= 1")
        print(f"\n🧩 CARTEIRA: {n_games} | {method}")
        if candidate_pool is not None:
            pool = candidate_pool
            print(f"📂 pool fornecido | cand={len(pool):,}")
        else:
            print(f"   pool={n_candidates:,}")
            if exact_universe:
                raise NotImplementedError
            pool = self.generate_pool(n_candidates, seed=seed)
        do_filter = (apply_history_filter if apply_history_filter is not None
                     else self.filter_history)
        if do_filter and self.contests:
            pool, _ = filter_historical_duplicates(pool, self.contests, verbose=True)
        if len(pool) < n_games:
            raise RuntimeError(f"Pool insuf: {len(pool)}<{n_games}")
        print(f"   [seed] {seed}")

        if method == 'pair_covering':
            return self._guard(
                self.select_covering(pool, n_games, level='pair', seed=seed), n_games)
        elif method == 'pair_covering_adaptive':
            profile = HistoricalProfile(self.contests)
            return self._guard(
                self.select_covering_adaptive(pool, n_games, profile,
                                              level='pair', seed=seed), n_games)
        elif method == 'triple_covering':
            return self._guard(
                self.select_covering(pool, n_games, level='triple', seed=seed), n_games)
        elif method == 'joint':
            weights = joint_weights or {'pair': 0.40, 'triple': 0.35,
                                        'exposure': 0.15, 'structure': 0.10}
            profile = HistoricalProfile(self.contests) if weights.get('structure', 0) > 0 else None
            joint = JointPortfolioOptimizer(pool, n_games, profile=profile, seed=seed)
            portfolio = joint.select(weights)
            if use_local_search:
                portfolio = joint.local_search(portfolio, weights, n_iter=ls_iter,
                                               max_candidates=ls_max_candidates)
            return self._guard(portfolio, n_games)
        elif method == 'mc_coverage_12':
            return self.select_mc_coverage(pool, n_games, threshold=12, seed=seed,
                                           n_draws=mc_n_draws,
                                           max_candidates=mc_max_candidates,
                                           use_local_search=True,
                                           shortlist_size=mc_shortlist_size,
                                           local_passes=mc_local_passes,
                                           use_2for2=mc_use_2for2,
                                           split_holdout=mc_split_holdout)
        elif method == 'mc_coverage_12_semls':
            return self.select_mc_coverage(pool, n_games, threshold=12, seed=seed,
                                           n_draws=mc_n_draws,
                                           max_candidates=mc_max_candidates,
                                           use_local_search=False,
                                           use_2for2=False,
                                           split_holdout=mc_split_holdout)
        elif method == 'mc_local_search_11':
            return self.select_mc_coverage(pool, n_games, threshold=11, seed=seed,
                                           n_draws=mc_n_draws,
                                           max_candidates=mc_max_candidates,
                                           use_local_search=True,
                                           shortlist_size=mc_shortlist_size,
                                           local_passes=mc_local_passes,
                                           use_2for2=mc_use_2for2,
                                           split_holdout=mc_split_holdout)
        elif method == 'mc_multiseed_12':
            # v50.2.2 #13: seed externa (se fornecida) controla o master_seed.
            # Antes o parâmetro seed era ignorado e todas as execuções
            # colapsavam no DEFAULT_MULTISEED_MASTER=20260101.
            effective_master = int(seed) if seed is not None else mc_master_seed
            return self.select_mc_coverage_multiseed(
                pool, n_games, threshold=12,
                master_seed=effective_master, n_seeds=mc_n_seeds,
                n_draws=mc_n_draws, max_candidates=mc_max_candidates,
                use_local_search=use_local_search,
                use_2for2=mc_use_2for2)
        else:
            raise ValueError(f"method inválido: {method}")

    @staticmethod
    def _guard(portfolio, n_games):
        assert len(portfolio) == n_games, f"{len(portfolio)}!={n_games}"
        assert len({tuple(sorted(g)) for g in portfolio}) == n_games, "duplicatas"
        return portfolio

    def backtest(self, portfolio, test_draws):
        return backtest_portfolio(portfolio, test_draws)

    def backtest_vs_null(self, portfolio, test_draws, n_null=1000, seed=42,
                         metric='draws_with_win_rate', fixed=None, excluded=None,
                         candidate_pool=None):
        rng = np.random.default_rng(seed)
        rng_py = random.Random(seed)
        real_bt = self.backtest(portfolio, test_draws)
        real_val = real_bt[metric]
        conditioned = (candidate_pool is not None or (fixed is not None) or (excluded is not None))
        null_vals = []
        for _ in range(n_null):
            try:
                if candidate_pool is not None:
                    if len(candidate_pool) < len(portfolio):
                        continue
                    null_port = rng_py.sample(candidate_pool, len(portfolio))
                elif (fixed is not None) or (excluded is not None):
                    null_port = random_portfolio_conditioned(len(portfolio), fixed, excluded, rng)
                else:
                    null_port = random_portfolio_unrestricted(len(portfolio), rng)
                null_vals.append(self.backtest(null_port, test_draws)[metric])
            except Exception:
                continue
        if not null_vals:
            print("⚠️ nulos falharam")
            return None
        null_arr = np.array(null_vals)
        p = (1.0 + float(np.sum(null_arr >= real_val))) / (len(null_arr) + 1.0)
        pct = float(np.mean(null_arr < real_val) * 100.0)
        return {'real': real_bt, 'real_metric': real_val,
                'null_mean': float(null_arr.mean()), 'null_std': float(null_arr.std()),
                'null_p95': float(np.percentile(null_arr, 95)),
                'p_value': p, 'percentile': pct, 'n_null': len(null_arr),
                'metric': metric, 'conditioned': conditioned,
                'from_pool': candidate_pool is not None}

    # ============================================================
    # SEED SEARCH BY BACKTEST (v50.2.1 #12, corrigido v50.2.2 #13–#16)
    # ============================================================
    def search_best_seeds(self, n_games=5, n_seeds=20,
                          master_seed=DEFAULT_MULTISEED_MASTER,
                          seeds=None,
                          method='mc_coverage_12',
                          test_draws=None, test_frac=0.2,
                          metric='mean_hits',
                          optimize_kwargs=None,
                          top_k=5, verbose=True):
        """
        Pesquisa de seeds por backtest temporal. v50.2.2.

        Para cada seed determinística (via SeedSequence a partir de
        master_seed, ou lista explícita), gera uma carteira com
        self.optimize(method=method, seed=seed) e avalia sobre:
          - test_draws fornecidos, ou
          - últimos test_frac × len(contests) concursos (hold-out temporal).

        Ordena por `metric`. Métricas aceitas:
          'mean_hits', 'draws_with_win_rate', 'roi', 'n_success',
          'hits_13', 'hits_14', 'hits_15',
          'draws_with_14plus', 'draws_with_15'.

        Retorna (top_k_results, audit). Cada result contém:
            seed, portfolio, portfolio_hash, backtest, metric_value,
            mean_hits, draws_with_win_rate, roi, n_success,
            hits_13, hits_14, hits_15, draws_with_14plus, draws_with_15.

        ⚠️ MÚLTIPLAS COMPARAÇÕES:
          Testar N seeds e escolher a melhor infla o desempenho
          aparente. O audit reporta p_nominal e p_bonferroni.
          Se p_bonferroni ≥ 0.05, o "melhor seed" não é
          estatisticamente distinguível do acaso.

        ⚠️ DATA LEAKAGE:
          Se test_draws sobrepuser self.contests, o backtest será
          otimista. Forneça test_draws fora de self.contests.

        ⚠️ v50.2.2: quando method='mc_multiseed_12', a seed externa
          agora controla o master_seed interno (correção #13).
        """
        import hashlib as _hashlib
        if optimize_kwargs is None:
            optimize_kwargs = {}
        _VALID_METRICS = (
            'mean_hits', 'draws_with_win_rate', 'roi', 'n_success',
            'hits_13', 'hits_14', 'hits_15',
            'draws_with_14plus', 'draws_with_15',
        )
        if metric not in _VALID_METRICS:
            raise ValueError(f"metric inválida: {metric}. Use uma de {_VALID_METRICS}")
        if seeds is None:
            seeds = _derive_seeds(master_seed, n_seeds)
        seeds = [int(s) for s in seeds]
        if not seeds:
            raise ValueError("Lista de seeds vazia")

        if test_draws is None:
            if not self.contests:
                raise ValueError("Sem contests para backtest; forneça test_draws")
            n_test = max(1, min(len(self.contests),
                                int(len(self.contests) * test_frac)))
            test_draws = self.contests[-n_test:]
            if verbose:
                print(f"\n🔎 SEED SEARCH | test_draws = últimos "
                      f"{len(test_draws)}/{len(self.contests)} concursos")
        else:
            if verbose:
                print(f"\n🔎 SEED SEARCH | test_draws fornecidos = "
                      f"{len(test_draws)}")

        if verbose:
            print(f"   método={method} n_games={n_games} "
                  f"n_seeds={len(seeds)} metric={metric}")

        import io as _io
        import contextlib as _ctx

        def _portfolio_hash(port):
            key = tuple(tuple(sorted(g)) for g in sorted(tuple(sorted(g)) for g in port))
            return _hashlib.sha1(repr(key).encode()).hexdigest()[:12]

        results = []
        seen_hashes = {}
        t0 = time.time()
        for si, seed in enumerate(seeds, 1):
            if verbose:
                print(f"\n   [{si}/{len(seeds)}] seed={seed}")
            kwargs = dict(optimize_kwargs)
            kwargs.pop('seed', None)
            try:
                if verbose:
                    portfolio = self.optimize(
                        n_games=n_games, method=method,
                        seed=seed, **kwargs)
                else:
                    _buf = _io.StringIO()
                    with _ctx.redirect_stdout(_buf):
                        portfolio = self.optimize(
                            n_games=n_games, method=method,
                            seed=seed, **kwargs)
            except Exception as e:
                if verbose:
                    print(f"      ⚠️ falhou: {e}")
                results.append({'seed': seed, 'error': str(e)})
                continue

            ph = _portfolio_hash(portfolio)
            seen_hashes[ph] = seen_hashes.get(ph, 0) + 1
            bt = self.backtest(portfolio, test_draws)
            results.append({
                'seed': seed,
                'portfolio': portfolio,
                'portfolio_hash': ph,
                'backtest': bt,
                'metric_value': float(bt[metric]),
                'mean_hits': bt['mean_hits'],
                'draws_with_win_rate': bt['draws_with_win_rate'],
                'roi': bt['roi'],
                'n_success': bt['n_success'],
                'hits_13': bt.get('hits_13', 0),
                'hits_14': bt.get('hits_14', 0),
                'hits_15': bt.get('hits_15', 0),
                'draws_with_14plus': bt.get('draws_with_14plus', 0),
                'draws_with_15': bt.get('draws_with_15', 0),
            })

        valid = [r for r in results if 'error' not in r]
        if not valid:
            raise RuntimeError("Nenhuma seed produziu carteira válida")

        n_unique_portfolios = len(seen_hashes)
        if verbose and n_unique_portfolios < len(valid):
            print(f"\n   ⚠️  COLAPSO DETECTADO: {n_unique_portfolios} carteiras "
                  f"únicas em {len(valid)} seeds válidas "
                  f"(hashes={dict(list(seen_hashes.items())[:5])}...)")

        valid.sort(key=lambda r: r['metric_value'], reverse=True)

        mv = np.array([r['metric_value'] for r in valid], dtype=np.float64)
        if len(mv) > 1:
            mu = float(mv.mean())
            sigma = float(mv.std())
            best = float(mv.max())
            z = (best - mu) / sigma if sigma > 0 else 0.0
            if sigma > 0:
                p_nom = 1.0 - 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
            else:
                p_nom = 1.0
            p_bonf = min(1.0, p_nom * len(mv))
        else:
            # v50.2.2 #16: com 1 seed não há comparação → p=1.0 (não 0.0)
            mu = sigma = best = float(mv[0])
            z = 0.0
            p_nom = 1.0
            p_bonf = 1.0

        elapsed = time.time() - t0
        audit = {
            'master_seed': master_seed,
            'seeds': seeds,
            'seeds_tested': len(seeds),
            'seeds_valid': len(valid),
            'seeds_failed': len(seeds) - len(valid),
            'n_unique_portfolios': n_unique_portfolios,
            'portfolio_hashes': dict(seen_hashes),
            'method': method,
            'metric': metric,
            'test_draws': len(test_draws),
            'metric_mean': mu,
            'metric_std': sigma,
            'metric_best': best,
            'best_zscore': z,
            'p_nominal': p_nom,
            'p_bonferroni': p_bonf,
            'time_s': elapsed,
        }

        if verbose:
            print(f"\n   📊 [seed-search] {len(valid)}/{len(seeds)} válidas "
                  f"| carteiras únicas={n_unique_portfolios} "
                  f"em {elapsed:.1f}s")
            print(f"      métrica={metric} | μ={mu:.4f} σ={sigma:.4f} "
                  f"melhor={best:.4f} z={z:.2f}")
            sig = "🔍" if p_bonf < 0.05 else "⚠️"
            print(f"      p_nom={p_nom:.4f} p_bonf={p_bonf:.4f} {sig}")
            print(f"      TOP-{min(top_k, len(valid))}:")
            for i, r in enumerate(valid[:top_k], 1):
                print(f"         {i}. seed={r['seed']} "
                      f"{metric}={r['metric_value']:.4f} "
                      f"h13={r['hits_13']} h14={r['hits_14']} h15={r['hits_15']} "
                      f"d14+={r['draws_with_14plus']} "
                      f"wins={r['draws_with_win_rate']:.4f} "
                      f"hash={r['portfolio_hash']}")

        self._last_seed_search = audit
        return valid[:top_k], audit


def print_null_comparison(r, label="Carteira"):
    if r is None:
        return
    tag = "NULO MESMO POOL" if r.get('from_pool') else ("COND" if r['conditioned'] else "IRRESTRITO")
    print(f"\n🔬 NULO ({tag}) — {label}")
    print(f"   real={r['real_metric']:.4f} | nulo μ={r['null_mean']:.4f} "
          f"σ={r['null_std']:.4f} P95={r['null_p95']:.4f}")
    sig = "🔍" if r['p_value'] < 0.05 else "  "
    print(f"   pct={r['percentile']:.1f}% | p={r['p_value']:.4f} {sig}")


def print_seed_search_results(top, audit, label="Seed Search"):
    """Formata e imprime o resultado de search_best_seeds(). v50.2.3"""
    if not top:
        print(f"\n⚠️ {label}: sem resultados")
        return
    print(f"\n🏆 SEED SEARCH — {label}")
    print(f"   válidas={audit['seeds_valid']}/{audit['seeds_tested']} "
          f"únicas={audit.get('n_unique_portfolios', '?')} "
          f"método={audit.get('method','?')} métrica={audit['metric']} "
          f"test_draws={audit['test_draws']}")
    print(f"   μ={audit['metric_mean']:.4f} σ={audit['metric_std']:.4f} "
          f"melhor={audit['metric_best']:.4f} z={audit['best_zscore']:.2f}")
    sig = "🔍" if audit['p_bonferroni'] < 0.05 else "⚠️"
    print(f"   p_nom={audit['p_nominal']:.4f} "
          f"p_bonf={audit['p_bonferroni']:.4f} {sig}")
    print(f"   ⚠️  p-valores medem outlier ENTRE as seeds testadas, "
          f"NÃO superioridade ao acaso.")
    print(f"   → Congele a melhor e use validate_frozen_seed() "
          f"em test_draws independentes.")
    if audit.get('n_unique_portfolios', 999) < audit.get('seeds_valid', 0):
        print(f"   ⚠️  COLAPSO: só {audit['n_unique_portfolios']} carteiras "
              f"distintas em {audit['seeds_valid']} seeds")
    print(f"   TOP-{len(top)}:")
    for i, r in enumerate(top, 1):
        print(f"   {i:2d}. seed={r['seed']:>10d} "
              f"{audit['metric']}={r['metric_value']:.4f} "
              f"h13={r.get('hits_13',0)} h14={r.get('hits_14',0)} "
              f"h15={r.get('hits_15',0)} d14+={r.get('draws_with_14plus',0)} "
              f"wins={r['draws_with_win_rate']:.4f} "
              f"roi={r['roi']:+.2f}% hash={r.get('portfolio_hash','?')}")


# ============================================================
# FREEZE / VALIDATE (v50.2.3 #18–#21)
# ============================================================
def _portfolio_canonical_key(portfolio):
    """Tupla canônica ordenada para hash estável."""
    return tuple(tuple(sorted(int(x) for x in g)) for g in
                 sorted(tuple(sorted(int(x) for x in g)) for g in portfolio))


def portfolio_hash(portfolio):
    """SHA1 curto (12 chars) da carteira canônica."""
    key = _portfolio_canonical_key(portfolio)
    return hashlib.sha1(repr(key).encode('utf-8')).hexdigest()[:12]


def freeze_portfolio(portfolio, seed=None, method=None, meta=None,
                     out_path=None, label=None, verbose=True):
    """
    Grava carteira + metadados em JSON imutável (v50.2.3 #18).

    O arquivo contém: jogos, seed, método, hash, timestamp UTC,
    e quaisquer campos extras em `meta`. Após gravar, a carteira
    NÃO deve ser alterada — use validate_frozen_seed() para testá-la.

    Retorna o dict congelado (e grava em out_path se fornecido).
    """
    games = [list(sorted(int(x) for x in g)) for g in portfolio]
    for g in games:
        if len(g) != 15 or len(set(g)) != 15:
            raise ValueError(f"Jogo inválido na carteira: {g}")
        if any(x < 1 or x > 25 for x in g):
            raise ValueError(f"Dezena fora de [1,25]: {g}")

    ph = portfolio_hash(games)
    record = {
        'version': '50.2.3',
        'label': label or f'seed_{seed}' if seed is not None else 'carteira',
        'seed': int(seed) if seed is not None else None,
        'method': method,
        'n_games': len(games),
        'portfolio': games,
        'portfolio_hash': ph,
        'frozen_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'meta': dict(meta) if meta else {},
    }
    if out_path is None:
        out_path = f"frozen_{ph}_{record['label']}.json"
    abs_path = os.path.abspath(out_path)
    with open(abs_path, 'w', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"\n❄️  CARTEIRA CONGELADA → {abs_path}")
        print(f"   hash={ph} seed={seed} method={method} n={len(games)}")
        for i, g in enumerate(games, 1):
            print(f"   J{i}: {' '.join(f'{x:02d}' for x in g)}")
    return record


def load_frozen_portfolio(path, verbose=True):
    """
    Recarrega carteira congelada (v50.2.3 #19).
    Verifica integridade do hash.
    """
    with open(path, 'r', encoding='utf-8') as f:
        record = json.load(f)
    games = record.get('portfolio') or []
    if not games:
        raise ValueError(f"Arquivo sem portfolio: {path}")
    expected = record.get('portfolio_hash')
    actual = portfolio_hash(games)
    if expected and expected != actual:
        raise ValueError(
            f"Hash divergente: arquivo={expected} recalculado={actual}. "
            f"A carteira pode ter sido alterada.")
    if verbose:
        print(f"\n🔓 CARTEIRA CARREGADA ← {path}")
        print(f"   hash={actual} seed={record.get('seed')} "
              f"method={record.get('method')} n={len(games)}")
        print(f"   frozen_at={record.get('frozen_at_utc')}")
    return record


def validate_frozen_seed(portfolio, test_draws, candidate_pool=None,
                         n_null=1000, seed=42,
                         metrics=None, window_size=None,
                         verbose=True):
    """
    Validação independente de carteira congelada (v50.2.3 #20).

    1. Backtest completo nos test_draws (hits 11–15, draws_with_14plus, etc.).
    2. Null same-pool: n_null carteiras aleatórias do candidate_pool
       (ou unrestricted se pool=None), avaliadas nos MESMOS test_draws.
    3. p-valor empírico para cada métrica:
         p = (1 + #{null >= real}) / (n_null + 1)
    4. Opcional: janelas temporais de window_size concursos.

    ⚠️ Os test_draws NÃO devem ser os mesmos usados para ELEGER a seed
       no seed search. Use um hold-out posterior ou período separado.

    Retorna dict com 'real', 'null', 'p_values', 'windows' (se houver).
    """
    if metrics is None:
        metrics = [
            'draws_with_win_rate', 'mean_hits', 'n_success',
            'hits_11', 'hits_12', 'hits_13', 'hits_14', 'hits_15',
            'draws_with_14plus', 'draws_with_15',
        ]
    if not portfolio:
        raise ValueError("portfolio vazio")
    if not test_draws:
        raise ValueError("test_draws vazio")

    # --- real ---
    real_bt = backtest_portfolio(portfolio, test_draws)
    # expand hit_distribution into hits_11..hits_15 for convenience
    hd = real_bt.get('hit_distribution') or {}
    for k in range(11, 16):
        real_bt.setdefault(f'hits_{k}', hd.get(k, 0))

    # --- nulls ---
    rng_py = random.Random(seed)
    n_games = len(portfolio)
    null_results = {m: [] for m in metrics}
    n_ok = 0
    t0 = time.time()
    for i in range(n_null):
        try:
            if candidate_pool is not None:
                if len(candidate_pool) < n_games:
                    continue
                null_port = rng_py.sample(list(candidate_pool), n_games)
            else:
                null_port = random_portfolio_unrestricted(
                    n_games, np.random.default_rng(rng_py.randint(0, 2**31 - 1)))
            bt = backtest_portfolio(null_port, test_draws)
            hd_n = bt.get('hit_distribution') or {}
            for k in range(11, 16):
                bt.setdefault(f'hits_{k}', hd_n.get(k, 0))
            for m in metrics:
                null_results[m].append(float(bt.get(m, 0)))
            n_ok += 1
        except Exception:
            continue
        if verbose and (i + 1) % max(1, n_null // 10) == 0:
            print(f"   [null] {i+1}/{n_null}", flush=True)

    if n_ok < 10:
        raise RuntimeError(f"Poucos nulos válidos: {n_ok}")

    p_values = {}
    null_summary = {}
    for m in metrics:
        arr = np.array(null_results[m], dtype=np.float64)
        real_val = float(real_bt.get(m, 0))
        # one-sided: P(null >= real)
        p = (1.0 + float(np.sum(arr >= real_val))) / (len(arr) + 1.0)
        p_values[m] = p
        null_summary[m] = {
            'mean': float(arr.mean()),
            'std': float(arr.std()),
            'p05': float(np.percentile(arr, 5)),
            'p50': float(np.percentile(arr, 50)),
            'p95': float(np.percentile(arr, 95)),
            'p99': float(np.percentile(arr, 99)),
            'max': float(arr.max()),
            'real': real_val,
            'p_value': p,
        }

    # --- temporal windows (optional) ---
    windows = []
    if window_size is not None and window_size > 0:
        n_d = len(test_draws)
        min_window = max(1, min(window_size // 4, 5))
        for start in range(0, n_d, window_size):
            end = min(start + window_size, n_d)
            if end - start < min_window:
                break
            w_draws = test_draws[start:end]
            w_bt = backtest_portfolio(portfolio, w_draws)
            hd_w = w_bt.get('hit_distribution') or {}
            for k in range(11, 16):
                w_bt.setdefault(f'hits_{k}', hd_w.get(k, 0))
            # label by concurso range if available
            c0 = w_draws[0].get('concurso', start)
            c1 = w_draws[-1].get('concurso', end - 1)
            windows.append({
                'start_idx': start, 'end_idx': end,
                'concurso_from': c0, 'concurso_to': c1,
                'n_draws': end - start,
                'hits_13': w_bt.get('hits_13', 0),
                'hits_14': w_bt.get('hits_14', 0),
                'hits_15': w_bt.get('hits_15', 0),
                'draws_with_14plus': w_bt.get('draws_with_14plus', 0),
                'draws_with_15': w_bt.get('draws_with_15', 0),
                'draws_with_win_rate': w_bt.get('draws_with_win_rate', 0),
                'mean_hits': w_bt.get('mean_hits', 0),
            })

    elapsed = time.time() - t0
    result = {
        'portfolio_hash': portfolio_hash(portfolio),
        'n_games': n_games,
        'n_test': len(test_draws),
        'n_null': n_ok,
        'null_seed': seed,
        'from_pool': candidate_pool is not None,
        'real': real_bt,
        'null_summary': null_summary,
        'p_values': p_values,
        'windows': windows,
        'time_s': elapsed,
    }
    if verbose:
        print_validation_report(result)
    return result


def print_validation_report(r, label="Validação"):
    """Relatório legível de validate_frozen_seed() (v50.2.3 #21)."""
    if r is None:
        return
    print(f"\n{'=' * 64}")
    print(f"🔬 VALIDAÇÃO INDEPENDENTE — {label}")
    print(f"{'=' * 64}")
    print(f"   hash={r['portfolio_hash']} n_games={r['n_games']} "
          f"n_test={r['n_test']} n_null={r['n_null']} "
          f"pool={'sim' if r['from_pool'] else 'irrestrito'}")
    real = r['real']
    print(f"\n   📊 BACKTEST REAL")
    print(f"      wins={real.get('draws_with_win', 0)}/{real.get('n_test', 0)} "
          f"({real.get('draws_with_win_rate', 0)*100:.1f}%) "
          f"hits_médio={real.get('mean_hits', 0):.3f}")
    print(f"      hits: 11={real.get('hits_11', 0)} 12={real.get('hits_12', 0)} "
          f"13={real.get('hits_13', 0)} 14={real.get('hits_14', 0)} "
          f"15={real.get('hits_15', 0)}")
    print(f"      draws_with_14plus={real.get('draws_with_14plus', 0)} "
          f"draws_with_15={real.get('draws_with_15', 0)}")
    print(f"      ROI={real.get('roi', 0):+.2f}% "
          f"{'(parcial)' if real.get('roi_parcial') else ''}")

    print(f"\n   🎲 NULO (mesmo pool={r['from_pool']})")
    key_metrics = [
        'draws_with_win_rate', 'hits_13', 'hits_14', 'hits_15',
        'draws_with_14plus', 'draws_with_15', 'mean_hits',
    ]
    print(f"      {'métrica':<22} {'real':>8} {'μ_nulo':>8} {'P95':>8} "
          f"{'p-val':>8}  sig")
    for m in key_metrics:
        ns = r['null_summary'].get(m)
        if ns is None:
            continue
        sig = "🔍" if ns['p_value'] < 0.05 else "  "
        print(f"      {m:<22} {ns['real']:8.4f} {ns['mean']:8.4f} "
              f"{ns['p95']:8.4f} {ns['p_value']:8.4f}  {sig}")

    if r.get('windows'):
        print(f"\n   📅 JANELAS TEMPORAIS ({len(r['windows'])})")
        for w in r['windows']:
            print(f"      conc {w['concurso_from']}–{w['concurso_to']} "
                  f"(n={w['n_draws']}): "
                  f"h13={w['hits_13']} h14={w['hits_14']} h15={w['hits_15']} "
                  f"d14+={w['draws_with_14plus']} "
                  f"wins={w['draws_with_win_rate']*100:.1f}% "
                  f"μ={w['mean_hits']:.2f}")

    # expected hits_14 under fair model
    n_g = r['n_games']
    n_t = r['n_test']
    p14 = 15 * 10 / TOTAL_COMBOS  # exactly 14
    exp14 = n_g * n_t * p14
    print(f"\n   📐 EXPECTATIVA TEÓRICA (sorteio justo)")
    print(f"      E[hits_14] ≈ {exp14:.3f}  "
          f"(P(14)={p14*100:.5f}% × {n_g} jogos × {n_t} concursos)")
    print(f"      observado hits_14={real.get('hits_14', 0)}")
    print(f"   tempo={r['time_s']:.1f}s")
    print(f"{'=' * 64}")


# ============================================================
# INPUT HELPERS
# ============================================================
def input_groups(fixed=None, semifixed=None, excluded=None):
    s = input("\n   Qtd grupos (ENTER=0): ").strip()
    if not s:
        return []
    try:
        n = int(s)
        if n <= 0:
            return []
    except ValueError:
        return []
    fixed_set = set(fixed or [])
    excl_set = set(excluded or [])
    groups = []
    for i in range(n):
        print(f"\n   GRUPO {i+1}")
        dz_s = input("   Dezenas: ").strip()
        try:
            dz = [int(x) for x in dz_s.split()]
            if not dz or any(x < 1 or x > 25 for x in dz):
                continue
        except ValueError:
            continue
        dset = set(dz)
        n_grp = len(dset)
        try:
            mn = int(input("   Mín: ").strip())
            mx = int(input("   Máx: ").strip())
        except ValueError:
            continue
        if not 0 <= mn <= mx <= 15 or mx > n_grp:
            continue
        n_fx = len(fixed_set & dset)
        if n_fx > mx:
            continue
        if n_fx > mn:
            mn = n_fx
        n_ex = len(excl_set & dset)
        disp = n_grp - n_ex
        if mn > disp:
            continue
        if mx > disp:
            mx = disp
        groups.append({"dezenas": sorted(dset), "dezenas_set": set(dset),
                       "min": mn, "max": mx})
    warns = validate_groups(groups, fixed or [], excluded or [])
    if warns:
        print("\n   ⚠️ CONFLITOS:")
        for w in warns:
            print(f"      • {w}")
        if input("   Continuar? (s/n) [s]: ").strip().lower() == 'n':
            return []
    return groups


def _ask_structural_ranges():
    r = {}
    print("   Faixas (ENTER=pula)")
    for key, label in [('range_pares', 'Pares'), ('range_moldura', 'Moldura'),
                       ('range_primos', 'Primos'), ('range_soma', 'Soma'),
                       ('range_amplitude', 'Amplitude'),
                       ('range_consecutivos', 'Consecutivos')]:
        try:
            v = input(f"   {label} min,max: ").strip()
            r[key] = tuple(int(x) for x in v.split(',')) if v else None
        except ValueError:
            r[key] = None
    return r


def _ask_covering_method():
    print("\n   Método:")
    print("     [1] Pair Covering ADAPTATIVO")
    print("     [2] Triple Covering clássico")
    print("     [3] JOINT (pair+triple+exposure+structure)")
    print("     [4] MC COVERAGE 12+ (LS 1x1+2x2 habilitada)   ← v50.2.0")
    print("     [5] MC LOCAL SEARCH 11+ (+2for2)")
    print("     [6] MC MULTISEED 12+ (SeedSequence)            ← v50.2.0")
    s = input("   Escolha [6]: ").strip() or "6"
    return {'1': 'pair_covering_adaptive', '2': 'triple_covering',
            '3': 'joint', '4': 'mc_coverage_12',
            '5': 'mc_local_search_11',
            '6': 'mc_multiseed_12'}.get(s, 'mc_multiseed_12')


def _ask_joint_weights():
    print("\n   Pesos joint (ENTER=0.40/0.35/0.15/0.10):")
    s = input("   pair,triple,exposure,structure: ").strip()
    if not s:
        return {'pair': 0.40, 'triple': 0.35, 'exposure': 0.15, 'structure': 0.10}
    try:
        p, t, e, st = (float(x) for x in s.split(','))
        return {'pair': p, 'triple': t, 'exposure': e, 'structure': st}
    except ValueError:
        return {'pair': 0.40, 'triple': 0.35, 'exposure': 0.15, 'structure': 0.10}


def _ask_optional_int_list(prompt):
    s = input(prompt).strip()
    if not s:
        return []
    try:
        return sorted(set(int(x) for x in s.split()))
    except ValueError:
        return []


# ============================================================
# PRE-PUBLICATION TESTS (32 em v50.2.3; 30 em v50.2.2; 29 em v50.2.1)
# ============================================================
def run_pre_publication_tests(contests):
    print("\n" + "=" * 70)
    print("🧪 PRE-PUBLICATION TESTS v50.2.3")
    print("=" * 70)
    results = []

    try:
        py_compile.compile(__file__, doraise=True)
        results.append(("sintaxe_pycompile", True, "OK"))
    except Exception as e:
        results.append(("sintaxe_pycompile", False, str(e)[:80]))

    try:
        ok_25 = all(BITMASK_CACHE.get_mask([d]) == (1 << (d - 1)) for d in range(1, 26))
        results.append(("all_25_bits_individual", ok_25, "bits 0..24 OK" if ok_25 else "falha"))
    except Exception as e:
        results.append(("all_25_bits_individual", False, str(e)[:60]))

    try:
        rng_m = random.Random(10)
        ok_int = True
        for _ in range(50):
            g1 = sorted(rng_m.sample(range(1, 26), 15))
            g2 = sorted(rng_m.sample(range(1, 26), 15))
            if mask_intersection(BITMASK_CACHE.get_mask(g1), BITMASK_CACHE.get_mask(g2)) != len(set(g1) & set(g2)):
                ok_int = False
                break
        results.append(("mask_vs_set_intersection", ok_int, "50 pares OK" if ok_int else "divergência"))
    except Exception as e:
        results.append(("mask_vs_set_intersection", False, str(e)[:60]))

    try:
        g_even = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 1, 3, 25)
        m_cache = BITMASK_CACHE.get_mask(g_even)
        m_arr = np.array([m_cache], dtype=np.uint32)
        p_c, m_c, pr_c = _feature_counts_array(m_arr)
        exp_p = sum(1 for x in g_even if x % 2 == 0)
        exp_m = sum(1 for x in g_even if x in MOLDURA)
        exp_pr = sum(1 for x in g_even if x in PRIMES)
        ok_bits = (int(p_c[0]) == exp_p and int(m_c[0]) == exp_m and
                   int(pr_c[0]) == exp_pr and (m_cache & (1 << 24)) != 0 and
                   (m_cache >> 25) == 0)
        results.append(("mask_bit_alignment", ok_bits,
                        f"P={int(p_c[0])}/{exp_p} M={int(m_c[0])}/{exp_m} Pr={int(pr_c[0])}/{exp_pr}"))
    except Exception as e:
        results.append(("mask_bit_alignment", False, str(e)[:60]))

    try:
        n_total = 5000
        n_sel = 1000
        games = np.zeros((n_total, 15), dtype=np.uint8)
        masks = np.zeros(n_total, dtype=np.uint32)
        rng_gen = random.Random(1)
        for i in range(n_total):
            g = sorted(rng_gen.sample(range(1, 26), 15))
            games[i] = g
            masks[i] = _game_to_mask(g)
        g_sel, _, audit = diverse_sample_numpy(
            games, masks, n_sel, random.Random(42), 0.10, verbose=False)
        bad_rf = bad_ns = False
        try:
            diverse_sample_numpy(games, masks, n_sel, random.Random(42), 1.5, verbose=False)
        except ValueError:
            bad_rf = True
        try:
            diverse_sample_numpy(games, masks, -1, random.Random(42), 0.10, verbose=False)
        except ValueError:
            bad_ns = True
        ok = (len(g_sel) == n_sel and audit['n_diverse'] + audit['n_random'] == n_sel and
              audit['quota_sum'] == audit['n_diverse'] and bad_rf and bad_ns)
        results.append(("diverse_exact_and_bounds", ok, f"{len(g_sel)}/{n_sel} rf={bad_rf} ns={bad_ns}"))
    except Exception as e:
        results.append(("diverse_exact_and_bounds", False, str(e)[:60]))

    try:
        c1 = c2 = c3 = c4 = False
        try:
            PortfolioOptimizer(contests, use_criteria=False).read_universe_pools(
                max_candidates=HARD_CAP_CANDIDATES + 1, verbose=False)
        except ValueError:
            c1 = True
        try:
            PortfolioOptimizer(contests, use_criteria=False).read_universe_pools(
                max_memory=0, verbose=False)
        except ValueError:
            c2 = True
        try:
            _compute_coverage_matrix(np.ones(2, dtype=np.uint32), np.ones(2, dtype=np.uint32), 12, cand_block=0)
        except ValueError:
            c3 = True
        try:
            _compute_coverage_matrix(np.ones(2, dtype=np.uint32), np.ones(2, dtype=np.uint32), 12, max_matrix_bytes=0)
        except ValueError:
            c4 = True
        results.append(("caps_and_positive_bounds", c1 and c2 and c3 and c4,
                        f"cap={c1} mem={c2} blk={c3} mat={c4}"))
    except Exception as e:
        results.append(("caps_and_positive_bounds", False, str(e)[:60]))

    try:
        tmp_a = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8')
        tmp_b = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8')
        tmp_a.write("ID," + ",".join(f"D{i:02d}" for i in range(1, 16)) + "\n")
        tmp_b.write("ID," + ",".join(f"D{i:02d}" for i in range(1, 16)) + "\n")
        rng_ab = random.Random(17)
        pool_u = []
        seen_u = set()
        while len(pool_u) < 40:
            g = tuple(sorted(rng_ab.sample(range(1, 26), 15)))
            if g not in seen_u:
                seen_u.add(g)
                pool_u.append(g)
        for idx, g in enumerate(pool_u[:25]):
            tmp_a.write(f"{idx}," + ",".join(str(x) for x in g) + "\n")
        for idx, g in enumerate(pool_u[15:]):
            tmp_b.write(f"{idx}," + ",".join(str(x) for x in g) + "\n")
        tmp_a.close()
        tmp_b.close()
        opt_ab = PortfolioOptimizer(contests, use_criteria=False)
        f_empty = opt_ab._filters_dict()
        g_m1, _, _ = read_multiple_universes_numpy([tmp_a.name, tmp_b.name], f_empty, max_memory=20, seed=42, verbose=False)
        g_m2, _, _ = read_multiple_universes_numpy([tmp_a.name, tmp_b.name], f_empty, max_memory=20, seed=42, verbose=False)
        pools_1, audits_1 = opt_ab.read_universe_pools(
            universes=("A", "B"), max_memory=100, max_candidates=20,
            seed=42, verbose=False, universe_paths={'A': tmp_a.name, 'B': tmp_b.name})
        pools_2, _ = opt_ab.read_universe_pools(
            universes=("A", "B"), max_memory=100, max_candidates=20,
            seed=42, verbose=False, universe_paths={'A': tmp_a.name, 'B': tmp_b.name})
        pools_full, _ = opt_ab.read_universe_pools(
            universes=("A", "B"), max_memory=100, max_candidates=100,
            seed=42, verbose=False, universe_paths={'A': tmp_a.name, 'B': tmp_b.name})
        os.unlink(tmp_a.name)
        os.unlink(tmp_b.name)
        ok_ab = (np.array_equal(g_m1, g_m2) and pools_1 == pools_2 and
                 len(pools_full['AB']) == 40 and audits_1['AB'].get('union_integral') is True)
        results.append(("ab_union_and_repro_io", ok_ab,
                        f"AB_full={len(pools_full['AB'])} io_repro={np.array_equal(g_m1, g_m2)}"))
    except Exception as e:
        results.append(("ab_union_and_repro_io", False, str(e)[:60]))

    try:
        g_d1, _, _ = diverse_sample_numpy(games, masks, 300, random.Random(77), 0.15, verbose=False)
        g_d2, _, _ = diverse_sample_numpy(games, masks, 300, random.Random(77), 0.15, verbose=False)
        ok_div_rep = np.array_equal(g_d1, g_d2)
        results.append(("diverse_reproducible", ok_div_rep, "OK" if ok_div_rep else "difere"))
    except Exception as e:
        results.append(("diverse_reproducible", False, str(e)[:60]))

    try:
        cand_games = [(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                      (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 2, 4)]
        cand_masks = np.array([BITMASK_CACHE.get_mask(g) for g in cand_games], dtype=np.uint32)
        draw_games = [(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16),
                      (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 2, 6)]
        draw_masks = np.array([BITMASK_CACHE.get_mask(g) for g in draw_games], dtype=np.uint32)
        cov = _compute_coverage_matrix(cand_masks, draw_masks, 12)
        ok = all(
            (len(set(cand_games[i]) & set(draw_games[j])) >= 12) == bool((cov[i, 0] >> j) & 1)
            for i in range(2) for j in range(2)
        )
        results.append(("coverage_vs_bruteforce", ok, "OK" if ok else "divergência"))
    except Exception as e:
        results.append(("coverage_vs_bruteforce", False, str(e)[:60]))

    try:
        try:
            _compute_coverage_matrix(
                np.ones(1000, dtype=np.uint32),
                np.ones(8000, dtype=np.uint32),
                12, max_matrix_bytes=100_000)
            results.append(("mc_matrix_memory_cap", False, "não rejeitou"))
        except MemoryError:
            results.append(("mc_matrix_memory_cap", True, "rejeitou >limite"))
    except Exception as e:
        results.append(("mc_matrix_memory_cap", False, str(e)[:60]))

    try:
        pool_masks = np.array([_game_to_mask(g) for g in
                               [(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)] * 10 +
                               [(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16)] * 10], dtype=np.uint32)
        draws = [tuple(sorted(random.Random(i).sample(range(1, 26), 15))) for i in range(20)]
        draw_masks = np.array([_game_to_mask(d) for d in draws], dtype=np.uint32)
        cov = _compute_coverage_matrix(pool_masks, draw_masks, 11)
        sel, _, _ = _greedy_coverage_select(cov, 20)
        ok = len(sel) == 20 and len(set(sel)) == 20
        results.append(("greedy_fill", ok, f"{len(sel)}/20"))
    except Exception as e:
        results.append(("greedy_fill", False, str(e)[:60]))

    try:
        try:
            opt = PortfolioOptimizer(contests, use_criteria=False, filter_history=False)
            opt.select_mc_coverage([(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)], 1,
                                   n_draws=HARD_CAP_MC_DRAWS + 1, verbose=False)
            results.append(("mc_draws_cap", False, "não rejeitou"))
        except ValueError:
            results.append(("mc_draws_cap", True, "rejeitou >100k draws"))
    except Exception as e:
        results.append(("mc_draws_cap", False, str(e)[:60]))

    try:
        opt = PortfolioOptimizer(contests, use_criteria=False, filter_history=False)
        dup_pool = [(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)] * 10
        bad_pool = [(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 26)]
        rej_dup = rej_bad = False
        try:
            opt.select_mc_coverage(dup_pool, 3, n_draws=50, verbose=False)
        except ValueError:
            rej_dup = True
        try:
            opt.select_mc_coverage(bad_pool, 1, n_draws=50, verbose=False)
        except ValueError:
            rej_bad = True
        results.append(("mc_dedup_and_validate", rej_dup and rej_bad,
                        f"dup={rej_dup} bad={rej_bad}"))
    except Exception as e:
        results.append(("mc_dedup_and_validate", False, str(e)[:60]))

    try:
        r1 = evaluate_coverage_exhaustive([list(range(1, 16))], 15, block_size=TOTAL_COMBOS + 1, verbose=False)
        r2 = evaluate_coverage_exhaustive([list(range(6, 21))], 15, block_size=TOTAL_COMBOS + 1, verbose=False)
        r3 = evaluate_coverage_exhaustive([list(range(11, 26))], 15, block_size=TOTAL_COMBOS + 1, verbose=False)
        ok = (r1['covered'] == 1 and r2['covered'] == 1 and r3['covered'] == 1 and r1['total'] == TOTAL_COMBOS)
        results.append(("exhaustive_eval_3pos", ok,
                        f"{r1['covered']}/{r2['covered']}/{r3['covered']}"))
    except Exception as e:
        results.append(("exhaustive_eval_3pos", False, str(e)[:60]))

    try:
        opt_r = PortfolioOptimizer(contests, use_criteria=False, filter_history=False)
        pool_a = opt_r.generate_pool(60, seed=77)
        pool_b = opt_r.generate_pool(60, seed=77)
        ok_rep = (pool_a == pool_b) and len(pool_a) == 60
        methods_ok = []
        for mth in ('pair_covering', 'pair_covering_adaptive', 'triple_covering',
                    'joint', 'mc_coverage_12', 'mc_local_search_11'):
            p1 = opt_r.optimize(5, method=mth, candidate_pool=pool_a, seed=99,
                                mc_n_draws=200, mc_max_candidates=50,
                                apply_history_filter=False, ls_iter=1, ls_max_candidates=20)
            p2 = opt_r.optimize(5, method=mth, candidate_pool=pool_a, seed=99,
                                mc_n_draws=200, mc_max_candidates=50,
                                apply_history_filter=False, ls_iter=1, ls_max_candidates=20)
            same = [sorted(g) for g in p1] == [sorted(g) for g in p2]
            methods_ok.append(same)
            if not same:
                ok_rep = False
        results.append(("seed_repro_all_methods", ok_rep,
                        f"pool={pool_a == pool_b} m={sum(methods_ok)}/{len(methods_ok)}"))
    except Exception as e:
        results.append(("seed_repro_all_methods", False, str(e)[:60]))

    try:
        tmp_c = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8')
        tmp_c.write("Concurso;Data;B1;B2;B3;B4;B5;B6;B7;B8;B9;B10;B11;B12;B13;B14;B15;Rateio 15 acertos;Rateio 14 acertos\n")
        tmp_c.write("3000;01/01/2025;1;2;3;4;5;6;7;8;9;10;11;12;13;14;15;R$ 1.500.000,50;R$ 1.850,25\n")
        tmp_c.write("3001;02/01/2025;1;2;3;4;5;6;7;8;9;10;11;12;13;14;16;;\n")
        tmp_c.close()
        loaded_c = load_all_contests(tmp_c.name, premios_csv=None)
        os.unlink(tmp_c.name)
        bt_loaded = backtest_portfolio([list(range(1, 16))], [loaded_c[0]])
        ok_lc = (len(loaded_c) == 2 and
                 loaded_c[0]['premios'][15] == 1500000.50 and
                 loaded_c[0]['premios'][14] == 1850.25 and
                 'premios' not in loaded_c[1] and
                 bt_loaded['premio_total'] == 1500000.50 and
                 bt_loaded['roi_parcial'] is False)
        results.append(("load_contests_with_prizes", ok_lc,
                        f"n={len(loaded_c)} p15={loaded_c[0]['premios'][15]}"))
    except Exception as e:
        results.append(("load_contests_with_prizes", False, str(e)[:60]))

    try:
        g_test = list(range(1, 16))
        draws_p = [
            {'dezenas': list(range(1, 12)) + [20, 21, 22, 23]},
            {'dezenas': list(range(1, 15)) + [25]},
        ]
        bt_p = backtest_portfolio([g_test], draws_p)
        ok_p = (bt_p['premio_total'] == 7.0 and bt_p['roi_parcial'] is True and
                bt_p['hits_14_15_excluidos'] == 1)
        results.append(("roi_parcial_caixa", ok_p,
                        f"premio={bt_p['premio_total']} parcial={bt_p['roi_parcial']}"))
    except Exception as e:
        results.append(("roi_parcial_caixa", False, str(e)[:60]))

    try:
        u_np = random_portfolio_unrestricted(3, np.random.default_rng(5))
        u_py = random_portfolio_unrestricted(3, random.Random(5))
        c_np = random_portfolio_conditioned(3, [1, 2], [25], np.random.default_rng(5))
        c_py = random_portfolio_conditioned(3, [1, 2], [25], random.Random(5))
        ok_rng = (len(u_np) == 3 and len(u_py) == 3 and
                  all(len(g) == 15 and len(set(g)) == 15 for g in u_np + u_py + c_np + c_py) and
                  all(1 in g and 2 in g and 25 not in g for g in c_np + c_py))
        results.append(("null_dual_rng_compat", ok_rng, "np+py OK" if ok_rng else "falha"))
    except Exception as e:
        results.append(("null_dual_rng_compat", False, str(e)[:60]))

    try:
        opt_n = PortfolioOptimizer(contests, fixed=[1, 2], excluded=[25],
                                   use_criteria=False, filter_history=False)
        pool_n = opt_n.generate_pool(30, seed=11)
        port_n = opt_n.optimize(5, method='pair_covering', candidate_pool=pool_n,
                                seed=11, apply_history_filter=False)
        nr = opt_n.backtest_vs_null(port_n, contests[-10:], n_null=20, seed=11,
                                    candidate_pool=pool_n)
        ok_n = (nr is not None and nr['from_pool'] is True and nr['conditioned'] is True)
        results.append(("null_same_pool", ok_n,
                        f"p={nr['p_value']:.3f}" if nr else "None"))
    except Exception as e:
        results.append(("null_same_pool", False, str(e)[:60]))

    try:
        if len(contests) >= 20:
            bt = opt_n.backtest(port_n, contests[-20:])
            ok = bt.get('n_test') == 20 and 'roi' in bt and 'roi_parcial' in bt
            results.append(("backtest", ok, f"n={bt.get('n_test')}"))
        else:
            results.append(("backtest", False, "sem concursos"))
    except Exception as e:
        results.append(("backtest", False, str(e)[:60]))

    # 21. Reservoir uniformity
    try:
        tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8')
        rng_t = random.Random(7)
        tmp.write("ID,D01,D02,D03,D04,D05,D06,D07,D08,D09,D10,D11,D12,D13,D14,D15\n")
        rank_to_bucket = {}
        n_items = 2000
        n_bins = 4
        n_rep = 10
        for i in range(n_items):
            while True:
                g = tuple(sorted(rng_t.sample(range(1, 26), 15)))
                rk = _rank_15(g)
                if rk not in rank_to_bucket:
                    rank_to_bucket[rk] = i // (n_items // n_bins)
                    tmp.write(f"{i}," + ",".join(str(x) for x in g) + "\n")
                    break
        tmp.close()
        filters_empty = {'fixed': set(), 'excluded': set(), 'semi': set(),
                         'min_semifixed': 0, 'max_semifixed': None,
                         'allowed_pares': None, 'allowed_moldura': None, 'allowed_primos': None,
                         'range_pares': None, 'range_moldura': None, 'range_primos': None,
                         'range_soma': None, 'range_amplitude': None, 'range_consecutivos': None,
                         'groups': [], 'use_criteria': False}
        kept_per_bin = np.zeros(n_bins, dtype=np.int64)
        for _ in range(n_rep):
            games_r, _, _ = read_universe_numpy(tmp.name, filters_empty, max_memory=500,
                                                seed=random.randint(1, 1_000_000), verbose=False)
            for g in games_r:
                rank = _rank_15(tuple(sorted(int(x) for x in g)))
                if rank in rank_to_bucket:
                    kept_per_bin[rank_to_bucket[rank]] += 1
        os.unlink(tmp.name)
        expected = kept_per_bin.sum() / n_bins
        chi2 = float(np.sum((kept_per_bin - expected) ** 2 / max(1.0, expected)))
        ok = chi2 < 50.0 and int(kept_per_bin.sum()) > 0
        results.append(("reservoir_uniformity", ok,
                        f"chi2={chi2:.2f} sum={int(kept_per_bin.sum())}"))
    except Exception as e:
        results.append(("reservoir_uniformity", False, str(e)[:60]))

    # 22. v50.2.0 — #7 split holdout
    try:
        opt_sh = PortfolioOptimizer(contests, use_criteria=False, filter_history=False)
        pool_sh = [(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                   (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16),
                   (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17),
                   (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16),
                   (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16)]
        _ = opt_sh.select_mc_coverage(pool_sh, 3, threshold=12, seed=42,
                                      n_draws=200, verbose=False)
        audit_sh = getattr(opt_sh, '_last_mc_audit', {})
        ok = ('n_train' in audit_sh and 'n_holdout' in audit_sh
              and 'coverage_train' in audit_sh
              and 'coverage_holdout' in audit_sh
              and audit_sh['n_train'] + audit_sh['n_holdout'] == 200)
        results.append(("split_holdout_reports", ok,
                        f"train={audit_sh.get('n_train')} hold={audit_sh.get('n_holdout')}"))
    except Exception as e:
        results.append(("split_holdout_reports", False, str(e)[:60]))

    # 23. v50.2.0 — #8 mc_coverage_12 usa LS por padrão
    try:
        opt_ls = PortfolioOptimizer(contests, use_criteria=False, filter_history=False)
        pool_ls = opt_ls.generate_pool(30, seed=13)
        p_with_ls = opt_ls.optimize(5, method='mc_coverage_12',
                                    candidate_pool=pool_ls, seed=99,
                                    mc_n_draws=300, mc_max_candidates=30,
                                    apply_history_filter=False)
        p_no_ls = opt_ls.optimize(5, method='mc_coverage_12_semls',
                                  candidate_pool=pool_ls, seed=99,
                                  mc_n_draws=300, mc_max_candidates=30,
                                  apply_history_filter=False)
        ok = (len(p_with_ls) == 5 and len(p_no_ls) == 5
              and len({tuple(sorted(g)) for g in p_with_ls}) == 5
              and len({tuple(sorted(g)) for g in p_no_ls}) == 5)
        results.append(("mc_12_uses_ls_default", ok,
                        f"LS={len(p_with_ls)} noLS={len(p_no_ls)}"))
    except Exception as e:
        results.append(("mc_12_uses_ls_default", False, str(e)[:60]))

    # 24. v50.2.0 — #9 SeedSequence derive
    try:
        s_a = _derive_seeds(20260101, 5)
        s_b = _derive_seeds(20260101, 5)
        s_c = _derive_seeds(20260102, 5)
        ok = (len(s_a) == 5 and s_a == s_b and s_a != s_c
              and len(set(s_a)) == 5)
        results.append(("derive_seeds_deterministic", ok,
                        f"len={len(s_a)} equal={s_a==s_b} diff={s_a!=s_c}"))
    except Exception as e:
        results.append(("derive_seeds_deterministic", False, str(e)[:60]))

    # 25. v50.2.0 — #9 multiseed
    try:
        opt_ms = PortfolioOptimizer(contests, use_criteria=False, filter_history=False)
        pool_ms = opt_ms.generate_pool(30, seed=17)
        p_ms = opt_ms.optimize(5, method='mc_multiseed_12',
                               candidate_pool=pool_ms,
                               mc_n_seeds=3, mc_n_draws=300,
                               mc_max_candidates=30,
                               apply_history_filter=False)
        ms_audit = getattr(opt_ms, '_last_multiseed_audit', {})
        ok = (len(p_ms) == 5
              and len({tuple(sorted(g)) for g in p_ms}) == 5
              and 'seeds' in ms_audit and len(ms_audit['seeds']) == 3)
        results.append(("mc_multiseed_basic", ok,
                        f"n={len(p_ms)} seeds={ms_audit.get('seeds')}"))
    except Exception as e:
        results.append(("mc_multiseed_basic", False, str(e)[:60]))

    # 26. v50.2.0 — #10 null_same_pool_baseline
    try:
        opt_nb = PortfolioOptimizer(contests, use_criteria=False, filter_history=False)
        pool_nb = opt_nb.generate_pool(30, seed=21)
        p_nb = opt_nb.optimize(5, method='pair_covering',
                               candidate_pool=pool_nb, seed=21,
                               apply_history_filter=False)
        if not hasattr(opt_nb, 'null_same_pool_baseline'):
            results.append(("null_same_pool_baseline", False, "método ausente"))
        else:
            r = opt_nb.null_same_pool_baseline(p_nb, pool_nb,
                                               contests[-10:] if contests else [],
                                               n_null=10, seed=21)
            ok = (r is not None and r.get('from_pool') is True
                  and r.get('conditioned') is True)
            results.append(("null_same_pool_baseline", ok,
                            f"p={r['p_value']:.3f}" if r else "None"))
    except Exception as e:
        results.append(("null_same_pool_baseline", False, str(e)[:60]))

    # 27. v50.2.0 — #11 warn_mc_semantics
    try:
        import io as _io
        import contextlib as _ctx
        buf = _io.StringIO()
        with _ctx.redirect_stdout(buf):
            warn_mc_coverage_semantics()
        out = buf.getvalue()
        ok = ('cobertura' in out.lower() and 'não é desempenho' in out.lower())
        results.append(("warn_mc_semantics", ok, f"len={len(out)}"))
    except Exception as e:
        results.append(("warn_mc_semantics", False, str(e)[:60]))

    # 28. v50.2.1 — #12 seed search
    try:
        opt_ss = PortfolioOptimizer(contests, use_criteria=False, filter_history=False)
        pool_ss = opt_ss.generate_pool(30, seed=31)
        test_ss = contests[-5:] if contests and len(contests) >= 5 else [
            {'concurso': i, 'data': '', 'dezenas': sorted(random.Random(i).sample(range(1, 26), 15))}
            for i in range(5)]
        top_ss, audit_ss = opt_ss.search_best_seeds(
            n_games=3, n_seeds=3, method='pair_covering',
            test_draws=test_ss,
            metric='mean_hits',
            optimize_kwargs={'candidate_pool': pool_ss,
                             'apply_history_filter': False},
            verbose=False)
        ok = (len(top_ss) >= 1 and 'p_bonferroni' in audit_ss
              and 'seeds_tested' in audit_ss and 'metric_best' in audit_ss
              and audit_ss['seeds_tested'] == 3
              and 'n_unique_portfolios' in audit_ss)
        results.append(("search_best_seeds_basic", ok,
                        f"n={len(top_ss)} unique={audit_ss.get('n_unique_portfolios')} "
                        f"p_bonf={audit_ss.get('p_bonferroni', 0):.3f}"))
    except Exception as e:
        results.append(("search_best_seeds_basic", False, str(e)[:60]))

    # 29. v50.2.2 — #13 seed externa controla multiseed (não colapsa)
    try:
        opt_ind = PortfolioOptimizer(contests, use_criteria=False, filter_history=False)
        pool_ind = opt_ind.generate_pool(40, seed=41)
        # Duas seeds externas diferentes → carteiras devem diferir
        p_a = opt_ind.optimize(5, method='mc_multiseed_12',
                               candidate_pool=pool_ind, seed=111,
                               mc_n_seeds=3, mc_n_draws=200,
                               mc_max_candidates=40,
                               apply_history_filter=False)
        p_b = opt_ind.optimize(5, method='mc_multiseed_12',
                               candidate_pool=pool_ind, seed=999,
                               mc_n_seeds=3, mc_n_draws=200,
                               mc_max_candidates=40,
                               apply_history_filter=False)
        set_a = {tuple(sorted(g)) for g in p_a}
        set_b = {tuple(sorted(g)) for g in p_b}
        different = set_a != set_b
        # Mesma seed → mesmas carteiras (reprodutibilidade)
        p_a2 = opt_ind.optimize(5, method='mc_multiseed_12',
                                candidate_pool=pool_ind, seed=111,
                                mc_n_seeds=3, mc_n_draws=200,
                                mc_max_candidates=40,
                                apply_history_filter=False)
        set_a2 = {tuple(sorted(g)) for g in p_a2}
        same = set_a == set_a2
        ok = different and same and len(p_a) == 5 and len(p_b) == 5
        results.append(("multiseed_seed_independence", ok,
                        f"diff={different} repro={same}"))
    except Exception as e:
        results.append(("multiseed_seed_independence", False, str(e)[:60]))

    # 30. v50.2.2 — métricas 14/15 no backtest
    try:
        g_test = list(range(1, 16))
        draws_m = [
            {'dezenas': list(range(1, 15)) + [25]},   # 14 hits
            {'dezenas': list(range(1, 16))},           # 15 hits
            {'dezenas': list(range(1, 13)) + [20, 21, 22]},  # 12 hits
        ]
        bt_m = backtest_portfolio([g_test], draws_m)
        ok = (bt_m['hits_14'] == 1 and bt_m['hits_15'] == 1
              and bt_m['draws_with_14plus'] == 2
              and bt_m['draws_with_15'] == 1)
        results.append(("hits_14_15_metrics", ok,
                        f"h14={bt_m['hits_14']} h15={bt_m['hits_15']} "
                        f"d14+={bt_m['draws_with_14plus']} d15={bt_m['draws_with_15']}"))
    except Exception as e:
        results.append(("hits_14_15_metrics", False, str(e)[:60]))

    # 31. v50.2.3 — freeze / load round-trip
    try:
        port_f = [list(range(1, 16)), list(range(2, 17))]
        tmp_f = tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False, encoding='utf-8')
        tmp_f.close()
        rec = freeze_portfolio(
            port_f, seed=4217708714, method='mc_multiseed_12',
            meta={'n_draws': 100000, 'note': 'test'},
            out_path=tmp_f.name, verbose=False)
        loaded = load_frozen_portfolio(tmp_f.name, verbose=False)
        os.unlink(tmp_f.name)
        ok = (rec['portfolio_hash'] == loaded['portfolio_hash']
              and loaded['seed'] == 4217708714
              and loaded['portfolio'] == port_f
              and loaded['meta'].get('n_draws') == 100000)
        results.append(("freeze_load_roundtrip", ok,
                        f"hash={rec['portfolio_hash']} seed={loaded['seed']}"))
    except Exception as e:
        results.append(("freeze_load_roundtrip", False, str(e)[:60]))

    # 32. v50.2.3 — validate_frozen_seed basic
    try:
        port_v = [list(range(1, 16))]
        draws_v = [
            {'concurso': 1, 'dezenas': list(range(1, 15)) + [25]},
            {'concurso': 2, 'dezenas': list(range(1, 16))},
            {'concurso': 3, 'dezenas': list(range(1, 13)) + [20, 21, 22]},
            {'concurso': 4, 'dezenas': list(range(3, 18))},
            {'concurso': 5, 'dezenas': list(range(5, 20))},
        ]
        pool_v = [list(range(1, 16)), list(range(2, 17)),
                  list(range(3, 18)), list(range(4, 19)),
                  list(range(5, 20)), list(range(6, 21))]
        vr = validate_frozen_seed(
            port_v, draws_v, candidate_pool=pool_v,
            n_null=50, seed=7, window_size=2, verbose=False)
        ok = (vr['n_null'] >= 40
              and 'hits_14' in vr['p_values']
              and 'draws_with_14plus' in vr['p_values']
              and vr['real']['hits_14'] == 1
              and vr['real']['hits_15'] == 1
              and len(vr['windows']) >= 1
              and vr['from_pool'] is True)
        results.append(("validate_frozen_seed_basic", ok,
                        f"n_null={vr['n_null']} p14={vr['p_values'].get('hits_14', 1):.3f} "
                        f"windows={len(vr['windows'])}"))
    except Exception as e:
        results.append(("validate_frozen_seed_basic", False, str(e)[:60]))

    # --- Sumário ---
    passed = sum(1 for _, ok, _ in results if ok)
    print("\n" + "=" * 70)
    print(f"📋 RESULTADO FINAL: {passed}/{len(results)} aprovados")
    print("=" * 70)
    for name, ok, detail in results:
        print(f"   {'✅' if ok else '❌'} {name}: {detail}")
    return results


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("LABORATÓRIO DE ANÁLISE ESTRUTURAL DA LOTOFÁCIL v50.2.3")
    print("=" * 70)

    contests = load_all_contests() or []
    if not contests:
        print("⚠️  Nenhum concurso carregado (resultados_lotofacil.csv).")
        print("   Continuando sem backtest temporal.")

    try:
        load_criteria_games()
    except (FileNotFoundError, ValueError) as e:
        print(f"   ⚠️  Critérios: {e} — usando use_criteria=False")

    fixed = _ask_optional_int_list("Fixas (ENTER=pula): ")
    excluded = _ask_optional_int_list("Excluídas (ENTER=pula): ")
    semifixed = _ask_optional_int_list("Semifixas (ENTER=pula): ")
    try:
        min_semi = int(input("Min semifixas [0]: ").strip() or "0")
    except ValueError:
        min_semi = 0
    max_semi_s = input("Max semifixas (ENTER=sem cap): ").strip()
    max_semi = int(max_semi_s) if max_semi_s else None

    groups = input_groups(fixed=fixed, semifixed=semifixed, excluded=excluded)
    structural = _ask_structural_ranges()
    use_criteria = bool(CRITERIA_MASKS)

    opt = PortfolioOptimizer(
        contests, fixed=fixed, semifixed=semifixed,
        min_semifixed=min_semi, max_semifixed=max_semi,
        excluded=excluded, groups=groups,
        use_criteria=use_criteria, filter_history=True,
        **structural)

    try:
        n_games = int(input("\nTamanho da carteira [5]: ").strip() or "5")
    except ValueError:
        n_games = 5
    method = _ask_covering_method()
    joint_weights = _ask_joint_weights() if method == 'joint' else None

    mc_n_draws = DEFAULT_MC_N_DRAWS
    mc_max_cand = 5000
    mc_seeds = 10
    if method.startswith('mc_'):
        s = input(f"\nmc_n_draws [ENTER={DEFAULT_MC_N_DRAWS}]: ").strip()
        if s:
            try:
                mc_n_draws = int(s)
            except ValueError:
                pass
        if method == 'mc_multiseed_12':
            s = input("mc_n_seeds [ENTER=10]: ").strip()
            if s:
                try:
                    mc_seeds = int(s)
                except ValueError:
                    pass

    if method.startswith('mc_'):
        warn_mc_coverage_semantics()

    pool = None
    if input("Usar universos A/B se presentes? (s/n) [n]: ").strip().lower() == 's':
        pools, _ = opt.read_universe_pools()
        if 'AB' in pools and pools['AB']:
            pool = pools['AB']
            print(f"   → usando pool AB ({len(pool):,})")
    if pool is None:
        try:
            n_cand = int(input("n_candidates [600000]: ").strip() or "600000")
        except ValueError:
            n_cand = 600000
        pool = opt.generate_pool(n_cand, seed=None)

    portfolio = opt.optimize(
        n_games=n_games, method=method, candidate_pool=pool,
        seed=42, mc_n_draws=mc_n_draws,
        mc_max_candidates=mc_max_cand, mc_n_seeds=mc_seeds,
        joint_weights=joint_weights, apply_history_filter=False)

    print_portfolio_metrics(portfolio, label=method)
    audit_portfolio(portfolio, groups=groups, applied_criteria=use_criteria)

    # --- Backtest + nulo ---
    if contests:
        default_test = min(len(contests), 50)
        try:
            n_test = int(input(f"\nTest draws [ENTER={default_test}]: ").strip() or str(default_test))
        except ValueError:
            n_test = default_test
        test_draws = contests[-n_test:]
        bt = opt.backtest(portfolio, test_draws)
        print(f"\n🔬 BACKTEST (últimos {n_test} concursos)")
        print(f"   wins={bt['draws_with_win']}/{bt['n_test']} "
              f"({bt['draws_with_win_rate']*100:.1f}%) "
              f"hits_médio={bt['mean_hits']:.2f} "
              f"ROI={bt['roi']:+.2f}%")
        r_null = opt.null_same_pool_baseline(
            portfolio, pool, test_draws, n_null=200, seed=42,
            metric='draws_with_win_rate')
        print_null_comparison(r_null, label=method)

    # --- Seed search (opcional) ---
    if input("\nRodar seed search por backtest? (s/n) [n]: ").strip().lower() == 's':
        if not contests:
            print("⚠️  Sem contests para backtest; abortando seed search.")
        else:
            try:
                n_seeds = int(input("n_seeds [20]: ").strip() or "20")
            except ValueError:
                n_seeds = 20
            metric = input(
                "metric [mean_hits]\n"
                "  (mean_hits/wins/roi/n_success/hits_13/hits_14/hits_15/"
                "draws_with_14plus/draws_with_15): "
            ).strip() or 'mean_hits'
            metric_map = {
                'mean_hits': 'mean_hits',
                'wins': 'draws_with_win_rate',
                'roi': 'roi',
                'n_success': 'n_success',
                'hits_13': 'hits_13',
                'hits_14': 'hits_14',
                'hits_15': 'hits_15',
                'draws_with_14plus': 'draws_with_14plus',
                'draws_with_15': 'draws_with_15',
            }
            metric = metric_map.get(metric, metric)
            top_ss, audit_ss = opt.search_best_seeds(
                n_games=n_games, n_seeds=n_seeds,
                method=method, metric=metric,
                optimize_kwargs={'candidate_pool': pool,
                                 'mc_n_draws': mc_n_draws,
                                 'mc_max_candidates': mc_max_cand,
                                 'mc_n_seeds': mc_seeds,
                                 'joint_weights': joint_weights,
                                 'apply_history_filter': False},
                verbose=True)
            print_seed_search_results(top_ss, audit_ss, label=method)

            # --- Congelar melhor seed (opcional) ---
            if top_ss and input(
                    "\nCongelar a melhor seed encontrada? (s/n) [n]: "
            ).strip().lower() == 's':
                best = top_ss[0]
                freeze_portfolio(
                    best['portfolio'],
                    seed=best['seed'],
                    method=method,
                    meta={
                        'metric': metric,
                        'metric_value': best['metric_value'],
                        'hits_13': best.get('hits_13'),
                        'hits_14': best.get('hits_14'),
                        'hits_15': best.get('hits_15'),
                        'draws_with_14plus': best.get('draws_with_14plus'),
                        'n_test_search': audit_ss.get('test_draws'),
                        'mc_n_draws': mc_n_draws,
                        'mc_n_seeds': mc_seeds,
                        'p_bonferroni_search': audit_ss.get('p_bonferroni'),
                        'aviso': (
                            'Esta carteira foi ELEITA no seed search. '
                            'Valide em test_draws INDEPENDENTES '
                            '(não os mesmos usados no ranking).'
                        ),
                    },
                    verbose=True)

    # --- Validar carteira congelada (opcional) ---
    if input("\nValidar carteira congelada (JSON)? (s/n) [n]: ").strip().lower() == 's':
        fpath = input("Caminho do JSON congelado: ").strip()
        if not fpath or not os.path.isfile(fpath):
            print(f"⚠️  Arquivo não encontrado: {fpath!r}")
        else:
            try:
                rec = load_frozen_portfolio(fpath, verbose=True)
                port_v = rec['portfolio']
            except Exception as e:
                print(f"⚠️  Erro ao carregar: {e}")
                port_v = None
            if port_v and contests:
                try:
                    n_test_v = int(input(
                        f"n_test draws [ENTER={min(len(contests), 100)}]: "
                    ).strip() or str(min(len(contests), 100)))
                except ValueError:
                    n_test_v = min(len(contests), 100)
                test_v = contests[-n_test_v:]
                try:
                    n_null_v = int(input("n_null [1000]: ").strip() or "1000")
                except ValueError:
                    n_null_v = 1000
                try:
                    w_size = input("window_size (ENTER=sem janelas): ").strip()
                    w_size = int(w_size) if w_size else None
                except ValueError:
                    w_size = None
                # Prefer same pool if available
                pool_v = pool if 'pool' in dir() and pool else None
                if pool_v is None:
                    print("   (sem pool → nulo irrestrito)")
                print(f"\n⚠️  Use test_draws que a seed NÃO viu na eleição.")
                validate_frozen_seed(
                    port_v, test_v, candidate_pool=pool_v,
                    n_null=n_null_v, seed=42,
                    window_size=w_size, verbose=True)
            elif port_v:
                print("⚠️  Sem contests para validação.")


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        _contests = load_all_contests() or []
        run_pre_publication_tests(_contests)
    else:
        main()

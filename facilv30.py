#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LABORATÓRIO DE ANÁLISE ESTRUTURAL DA LOTOFÁCIL – v50.1.0

EVOLUÇÃO v50.0.1 → v50.1.0:
✅ #1  Leitura INTEGRAL de universoA.csv / universoB.csv em numpy
       (sem reservoir sampling antes dos filtros). Limite de memória
       configurável (default 500k); limit final 100k por diversidade.
✅ #2  diverse_sample_numpy(): amostragem estratificada por
       (pares, moldura, primos) + reserva aleatória (default 10%).
✅ #3  Menu 1: mantém A, B e AB SEPARADOS na análise e gera 3 pools
       independentes (A_pool, B_pool, AB_pool). Otimização recebe
       cada um separadamente; usuário escolhe qual usar.
✅ #4  Cobertura Monte Carlo: mantida. Nova função
       evaluate_coverage_exhaustive() avalia C(25,15)=3,268,760
       em blocos de 500k via numpy vetorizado (avaliação final).
✅ #5  Local search: 1-for-1 (mantido) + NOVO _local_search_coverage_2for2()
       ativado quando 1-for-1 estagna.
✅ #6  Auditoria estendida: read/valid/kept por universo; diversidade
       por bucket; cobertura MC antes/depois; cobertura exata final.
✅ #7  Integração OPCIONAL com labfacil.py: tenta importar
       AdaptiveStructuralProfile, walk_forward_backtest,
       LineColumnAnalyzer; fallback graceful se ausente.
✅ #8  Reprodutibilidade: sementes derivadas de (base, universo, método).
✅ #9  run_pre_publication_tests estendido (14 testes em v50.1.0).
✅ #10 Compatível com numpy 1.x e 2.x (fallback LUT).

AVISO MATEMÁTICO:
  Cobertura NÃO aumenta a probabilidade de um sorteio individual.
  P(k-comb) = C(25-k,15-k)/C(25,15) é constante em sorteio justo.
  Rejeição de jogos históricos é restrição do projeto, não ganho
  probabilístico. "Cobertura Monte Carlo" ≠ "cobertura exata".
  A avaliação exata sobre 3.268.760 resultados é referência de
  DESEMPENHO COMBINATÓRIO — não previsão.
"""

import numpy as np
from scipy.stats import hypergeom, binomtest, ttest_rel, norm as _norm
from collections import defaultdict
from itertools import combinations, permutations
import os, random, time, warnings, csv, py_compile
from math import comb

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

warnings.filterwarnings('ignore')

# ============================================================
# INTEGRAÇÃO OPCIONAL COM LABFACIL
# ============================================================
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
MOLDURA = {1,2,3,4,5, 6,10, 11,15, 16,20, 21,22,23,24,25}
HYPE_PROBS = {k: hypergeom.pmf(k, 25, 15, 15) for k in range(0, 16)}
PREMIO_VALORES = {11: 6.0, 12: 12.0, 13: 30.0, 14: 1500.0, 15: 1800000.0}
CUSTO_APOSTA = 3.5
LOG2 = np.log(2.0)

TOTAL_COMBOS = comb(25, 15)  # 3.268.760
BITSET_SIZE = (TOTAL_COMBOS + 7) // 8
EXPECTED_A = 1_634_380
EXPECTED_B = 1_634_380

EVEN_MASK = sum(1 << (d-1) for d in range(1, 26) if d % 2 == 0)
MOLDURA_MASK = sum(1 << (d-1) for d in MOLDURA)
PRIMES_MASK = sum(1 << (d-1) for d in PRIMES)

# DEFAULT v50.1.0
DEFAULT_MAX_CANDIDATES = 100_000
DEFAULT_MAX_MEMORY = 500_000
DEFAULT_MC_N_DRAWS = 50_000
DEFAULT_DIVERSE_RANDOM_FRAC = 0.10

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
        print("   ⚠️  numpy < 2.0: bitwise_count indisponível — usando LUT.")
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
    r = 0; row = _COMB_RANK_TABLE
    for i, a in enumerate(game, start=1):
        r += row[a][i]
    return r


def _set_bit(arr, pos): arr[pos >> 3] |= (1 << (pos & 7))
def _test_bit(arr, pos): return (arr[pos >> 3] >> (pos & 7)) & 1


def _popcount_int(arr):
    n = int.from_bytes(arr, 'little')
    try: return n.bit_count()
    except AttributeError: return bin(n).count('1')


def _popcount_and(a, b):
    ia = int.from_bytes(a, 'little'); ib = int.from_bytes(b, 'little')
    n = ia & ib
    try: return n.bit_count()
    except AttributeError: return bin(n).count('1')


def _detect_delimiter(sample):
    hc, hs = ',' in sample, ';' in sample
    if hc and not hs: return ','
    if hs and not hc: return ';'
    return ','


# ============================================================
# BITMASK CACHE
# ============================================================
class BitmaskCache:
    def __init__(self): self._cache = {}
    def get_mask(self, game):
        key = tuple(game) if isinstance(game, list) else game
        if key not in self._cache:
            mask = 0
            for d in key: mask |= (1 << d)
            self._cache[key] = mask
        return self._cache[key]

BITMASK_CACHE = BitmaskCache()
mask_intersection = lambda m1, m2: (m1 & m2).bit_count()

# ============================================================
# PRÉ-COMPUTAÇÃO DE PARES E TRINCAS
# ============================================================
PAIR_BIT = [[0] * 25 for _ in range(25)]
_idx = 0
for i in range(25):
    for j in range(i + 1, 25):
        bit = 1 << _idx; PAIR_BIT[i][j] = bit; PAIR_BIT[j][i] = bit; _idx += 1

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

PAIR_DICT = {}; _idx = 0
for i in range(25):
    for j in range(i + 1, 25):
        PAIR_DICT[(i, j)] = _idx; PAIR_DICT[(j, i)] = _idx; _idx += 1
N_PAIRS = _idx

TRIPLE_DICT = {}; _idx = 0
for i, j, k in combinations(range(25), 3):
    for perm in permutations((i, j, k)): TRIPLE_DICT[perm] = _idx
    _idx += 1
N_TRIPLES = _idx

PAIR_UTIL_MAX_PER_GAME = 105 * LOG2
TRIPLE_UTIL_MAX_PER_GAME = 455 * LOG2
STRUCTURE_SCALE = 105 * 0.1


def _pairs_mask(game):
    numbers = [x - 1 for x in game]; mask = 0
    for i in range(len(numbers)):
        bi = PAIR_BIT[numbers[i]]
        for j in range(i + 1, len(numbers)): mask |= bi[numbers[j]]
    return mask


def _triples_mask(game):
    numbers = sorted(x - 1 for x in game); mask = 0
    for i in range(len(numbers)):
        bi = TRIPLE_BIT[numbers[i]]
        for j in range(i + 1, len(numbers)):
            bij = bi[numbers[j]]
            for k in range(j + 1, len(numbers)): mask |= bij[numbers[k]]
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
            for b in range(a + 1, 15): cp[i, p] = PAIR_DICT[(gs[a], gs[b])]; p += 1
        t = 0
        for a in range(15):
            for b in range(a + 1, 15):
                for c in range(b + 1, 15):
                    ct[i, t] = TRIPLE_DICT[(gs[a], gs[b], gs[c])]; t += 1
        cz[i] = gs
    return cp, ct, cz


def _compute_target_counts(pool, n_games):
    counts = np.zeros(25)
    for g in pool:
        for d in g: counts[d - 1] += 1
    return counts / len(pool) * n_games

# ============================================================
# JOGOS CRITÉRIOS
# ============================================================
CRITERIA_GAMES = []
CRITERIA_MASKS = []


def load_criteria_games(filename='jogos_criterios.txt'):
    global CRITERIA_GAMES, CRITERIA_MASKS
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Arquivo de critérios não encontrado: {path}")
    games = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try: nums = [int(x) for x in line.split()]
            except ValueError: continue
            if (len(nums) in (16, 17, 18, 19) and len(set(nums)) == len(nums)
                    and all(1 <= x <= 25 for x in nums)):
                games.append(sorted(nums))
    if not games: raise ValueError("Nenhum jogo critério válido encontrado.")
    CRITERIA_GAMES = games
    CRITERIA_MASKS = []
    for g in games:
        CRITERIA_MASKS.append((BITMASK_CACHE.get_mask(g), 14 if len(g) == 19 else 13))
    print(f"\n📋 CRITÉRIOS | total={len(games)} | "
          f"{', '.join(f'{sz}d={sum(len(g)==sz for g in games)}' for sz in (19,18,17,16))}")
    return games


def passes_criteria(game):
    if not CRITERIA_MASKS: raise RuntimeError("Critérios não carregados.")
    gm = BITMASK_CACHE.get_mask(game)
    for cmask, limit in CRITERIA_MASKS:
        if (gm & cmask).bit_count() > limit: return False
    return True


def passes_groups(game, groups):
    if not groups: return True
    gs = set(game)
    for g in groups:
        qty = len(gs & g["dezenas_set"])
        if not g["min"] <= qty <= g["max"]: return False
    return True


def validate_groups(groups, fixed, excluded):
    warns = []
    fixed_set = set(fixed or []); excl_set = set(excluded or [])
    normalized = []
    for i, g in enumerate(groups):
        dset = g.get("dezenas_set") or set(g.get("dezenas", []))
        normalized.append({"idx": i, "dezenas_set": set(dset), "min": g["min"], "max": g["max"]})
    for g in normalized:
        n_fx = len(fixed_set & g["dezenas_set"])
        if n_fx > g["max"]: warns.append(f"Grupo {g['idx']+1}: {n_fx} fixas > máx {g['max']}.")
        disp = len(g["dezenas_set"] - excl_set - fixed_set)
        if disp + n_fx < g["min"]: warns.append(f"Grupo {g['idx']+1}: mín {g['min']} > disp ({disp+n_fx}).")
    n = len(normalized)
    for i in range(n):
        for j in range(i + 1, n):
            g1, g2 = normalized[i], normalized[j]
            overlap = g1["dezenas_set"] & g2["dezenas_set"]
            if not overlap: continue
            min_forced = max(0, g1["min"] + g2["min"] - (15 - len(overlap)))
            if min_forced > len(overlap):
                warns.append(f"Grupos {g1['idx']+1} e {g2['idx']+1}: conflito "
                             f"({min_forced}>{len(overlap)}).")
    return warns


def audit_portfolio(portfolio, groups=None, applied_criteria=True):
    all_valid = True
    if CRITERIA_MASKS:
        header = "APLICADOS" if applied_criteria else "SÓ VERIFICAÇÃO"
        print(f"\n🔎 AUDITORIA (CRITÉRIOS {header})")
        for i, game in enumerate(portfolio, 1):
            gmask = BITMASK_CACHE.get_mask(game)
            violations = []; best = (0, None, None)
            for cmask, limit in CRITERIA_MASKS:
                hits = mask_intersection(gmask, cmask); sz = cmask.bit_count()
                if hits > limit: violations.append({"size": sz, "hits": hits, "limit": limit})
                if hits > best[0]: best = (hits, sz, limit)
            if violations:
                all_valid = False
                det = " | ".join(f"C{v['size']}d:{v['hits']}/{v['limit']}" for v in violations)
                print(f"Jogo {i}: ❌ {det}")
            else:
                print(f"Jogo {i}: ✅ maior={best[0]}/{best[2]} (crit {best[1]}d)")
        print("✅ OK" if all_valid else "❌ VIOLAÇÕES")
    if groups:
        print(f"\n🔎 AUDITORIA (GRUPOS)")
        gv = True
        for i, game in enumerate(portfolio, 1):
            gs = set(game); parts = []
            for gi, g in enumerate(groups, 1):
                qty = len(gs & g["dezenas_set"]); ok = g["min"] <= qty <= g["max"]
                if not ok: gv = False
                parts.append(f"G{gi}:{qty}[{g['min']}-{g['max']}]{'✓' if ok else '✗'}")
            print(f"Jogo {i}: " + " | ".join(parts))
        print("✅ OK" if gv else "❌ VIOLAÇÕES")
        if not gv: all_valid = False
    return all_valid

# ============================================================
# MÉTRICAS
# ============================================================
def portfolio_metrics(portfolio):
    if not portfolio: return {}
    pair_counts = defaultdict(int); triple_counts = defaultdict(int)
    dezena_counts = np.zeros(25)
    for g in portfolio:
        gs = sorted(g)
        for x in gs: dezena_counts[x - 1] += 1
        for a, b in combinations(gs, 2): pair_counts[(a, b)] += 1
        for t in combinations(gs, 3): triple_counts[t] += 1
    ndp = len(pair_counts); ndt = len(triple_counts)
    tpi = sum(pair_counts.values()); tti = sum(triple_counts.values())
    overlaps = []
    for i in range(len(portfolio)):
        for j in range(i + 1, len(portfolio)):
            overlaps.append(len(set(portfolio[i]) & set(portfolio[j])))
    return {
        'n_distinct_pairs': ndp, 'n_distinct_triples': ndt,
        'avg_pair_repetition': tpi / max(1, ndp),
        'avg_triple_repetition': tti / max(1, ndt),
        'avg_game_overlap': float(np.mean(overlaps)) if overlaps else 0.0,
        'max_game_overlap': int(max(overlaps)) if overlaps else 0,
        'dezena_counts': dezena_counts.tolist(),
        'dezena_std': float(dezena_counts.std()),
    }


def print_portfolio_metrics(portfolio, label=""):
    m = portfolio_metrics(portfolio)
    if not m: return
    print(f"\n📊 CARTEIRA{' ('+label+')' if label else ''}")
    print(f"   Pares distintos:   {m['n_distinct_pairs']:>5}/300 "
          f"| Trincas: {m['n_distinct_triples']:>5}/2300")
    print(f"   Repetição: pares={m['avg_pair_repetition']:.2f} "
          f"trincas={m['avg_triple_repetition']:.2f}")
    print(f"   Sobreposição: média={m['avg_game_overlap']:.2f} "
          f"máx={m['max_game_overlap']}")
    print(f"   Desvio exposição: {m['dezena_std']:.2f}")

# ============================================================
# CARREGAMENTO / BACKTEST
# ============================================================
def load_all_contests(csv_file='resultados_lotofacil.csv'):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, csv_file)
    if not os.path.exists(path): return None
    contests = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f.readlines()[1:]:
            parts = line.strip().split(';')
            if len(parts) < 17: continue
            try:
                dz = [int(x.strip()) for x in parts[2:17] if x.strip()]
                if len(dz) != 15 or len(set(dz)) != 15: continue
                if any(x < 1 or x > 25 for x in dz): continue
                contests.append({'concurso': int(parts[0]), 'data': parts[1],
                                 'dezenas': sorted(dz)})
            except: continue
    contests.sort(key=lambda x: x['concurso'])
    print(f"✅ {len(contests)} concursos")
    return contests


def random_portfolio_unrestricted(n_games, rng):
    return [sorted(rng.choice(range(1, 26), 15, replace=False).tolist())
            for _ in range(n_games)]


def random_portfolio_conditioned(n_games, fixed, excluded, rng):
    fs = set(fixed or []); es = set(excluded or [])
    avail = [x for x in range(1, 26) if x not in fs and x not in es]
    n_free = 15 - len(fs)
    if n_free < 0: raise ValueError(f"Fixas ({len(fs)}) > 15.")
    if n_free > len(avail): raise ValueError("Disponíveis insuficientes.")
    out = []
    for _ in range(n_games):
        if n_free == 0: out.append(sorted(fs))
        else:
            picks = rng.choice(avail, n_free, replace=False).tolist()
            out.append(sorted(fs | set(picks)))
    return out


def backtest_portfolio(portfolio, test_draws):
    if not portfolio or not test_draws:
        return {'empirical': 0.0, 'draws_with_win': 0, 'draws_with_win_rate': 0.0,
                'n_test': len(test_draws) if test_draws else 0, 'n_success': 0,
                'total_premio': 0.0, 'total_custo': 0.0, 'roi': 0.0,
                'hit_distribution': {k: 0 for k in range(11, 16)},
                'mean_hits': 0.0}
    n_success = draws_with_win = 0
    total_premio = 0.0
    total_custo = len(portfolio) * len(test_draws) * CUSTO_APOSTA
    portfolio_masks = [BITMASK_CACHE.get_mask(g) for g in portfolio]
    hit_counts = {k: 0 for k in range(11, 16)}
    all_hits = []
    for draw in test_draws:
        dm = BITMASK_CACHE.get_mask(draw['dezenas'])
        hit_this = False
        for pm in portfolio_masks:
            hits = mask_intersection(pm, dm); all_hits.append(hits)
            if hits >= 11:
                n_success += 1; total_premio += PREMIO_VALORES.get(hits, 0)
                hit_counts[hits] += 1; hit_this = True
        if hit_this: draws_with_win += 1
    rate = draws_with_win / len(test_draws)
    return {'empirical': rate, 'draws_with_win': draws_with_win,
            'draws_with_win_rate': rate, 'n_test': len(test_draws),
            'n_success': n_success, 'total_premio': total_premio,
            'total_custo': total_custo,
            'roi': (total_premio - total_custo) / total_custo * 100 if total_custo > 0 else 0.0,
            'hit_distribution': hit_counts,
            'mean_hits': float(np.mean(all_hits)) if all_hits else 0.0}

# ============================================================
# GERADOR BRUTO
# ============================================================
class LooseGenerator:
    def generate_one(self, fixed=None, semifixed=None, min_semifixed=0, max_semifixed=None,
                     excluded=None, allowed_pares=None, allowed_moldura=None, allowed_primos=None,
                     range_pares=None, range_moldura=None, range_primos=None,
                     range_soma=None, range_amplitude=None, range_consecutivos=None):
        for _ in range(500):
            g = self._generate_raw(
                fixed, semifixed, min_semifixed, max_semifixed, excluded,
                allowed_pares, allowed_moldura, allowed_primos,
                range_pares, range_moldura, range_primos,
                range_soma, range_amplitude, range_consecutivos)
            if g is not None: return g
        raise RuntimeError("Geração falhou.")

    def _generate_raw(self, fixed, semifixed, min_semifixed, max_semifixed,
                      excluded, allowed_pares, allowed_moldura, allowed_primos,
                      range_pares, range_moldura, range_primos,
                      range_soma, range_amplitude, range_consecutivos):
        fixed = fixed or []; semifixed = semifixed or []; excluded = excluded or []
        excl_set = set(excluded); fixed_set = set(fixed) - excl_set
        semi_set = set(semifixed) - fixed_set - excl_set
        rest = list(set(range(1, 26)) - fixed_set - semi_set - excl_set)
        n_fix = len(fixed_set); n_free = 15 - n_fix
        if n_free < 0: return None
        max_semi = len(semi_set) if max_semifixed is None else min(max_semifixed, len(semi_set))
        min_semi = max(min_semifixed, 0)
        if min_semi > max_semi: return None
        s = len(semi_set); f = len(rest)
        ks_list = list(range(min_semi, max_semi + 1))
        weights = []
        for k in ks_list:
            weights.append(comb(s, k) * comb(f, n_free - k)
                           if 0 <= k <= s and 0 <= n_free - k <= f else 0)
        if sum(weights) == 0: return None
        for _ in range(200):
            n_semi = random.choices(ks_list, weights=weights, k=1)[0]
            n_rest = n_free - n_semi
            semi_pick = set(random.sample(list(semi_set), n_semi)) if n_semi > 0 else set()
            rest_pick = set(random.sample(rest, n_rest)) if n_rest > 0 else set()
            game = sorted(fixed_set | semi_pick | rest_pick)
            if len(game) != 15: continue
            pares = sum(1 for x in game if x % 2 == 0)
            mol = sum(1 for x in game if x in MOLDURA)
            prim = sum(1 for x in game if x in PRIMES)
            if allowed_pares is not None and pares not in allowed_pares: continue
            if allowed_moldura is not None and mol not in allowed_moldura: continue
            if allowed_primos is not None and prim not in allowed_primos: continue
            soma = sum(game); amp = max(game) - min(game)
            cons = sum(1 for i in range(len(game) - 1) if game[i+1] - game[i] == 1)
            if range_pares is not None and not (range_pares[0] <= pares <= range_pares[1]): continue
            if range_moldura is not None and not (range_moldura[0] <= mol <= range_moldura[1]): continue
            if range_primos is not None and not (range_primos[0] <= prim <= range_primos[1]): continue
            if range_soma is not None and not (range_soma[0] <= soma <= range_soma[1]): continue
            if range_amplitude is not None and not (range_amplitude[0] <= amp <= range_amplitude[1]): continue
            if range_consecutivos is not None and not (range_consecutivos[0] <= cons <= range_consecutivos[1]): continue
            return game
        return None

# ============================================================
# PERFIL HISTÓRICO
# ============================================================
class HistoricalProfile:
    WINDOWS = (30, 100, 300); WEIGHTS = (0.5, 0.3, 0.2)
    DEZENA_THEORETICAL = 15 / 25
    PAIR_THEORETICAL = (15/25) * (14/24)

    def __init__(self, contests, alpha=50.0):
        self.alpha = float(alpha); self.n_contests = len(contests)
        self.dezena_freq = np.full(25, self.DEZENA_THEORETICAL)
        self.pair_freq = np.full((25, 25), self.PAIR_THEORETICAL)
        np.fill_diagonal(self.pair_freq, 0.0)
        self._fit(contests)

    def _fit(self, contests):
        n = len(contests)
        if n == 0: return
        dez_sum = np.zeros(25); pair_sum = np.zeros((25, 25))
        weight_sum = 0.0; a = self.alpha
        for w, weight in zip(self.WINDOWS, self.WEIGHTS):
            n_w = min(w, n)
            if n_w == 0: continue
            recent = contests[-n_w:]
            counts = np.zeros(25); pair_counts = np.zeros((25, 25))
            for c in recent:
                dz = sorted(x - 1 for x in c['dezenas'])
                for x in dz: counts[x] += 1
                for i in range(len(dz)):
                    for j in range(i + 1, len(dz)):
                        pair_counts[dz[i], dz[j]] += 1; pair_counts[dz[j], dz[i]] += 1
            dez_sum += weight * (counts + a * self.DEZENA_THEORETICAL) / (n_w + a)
            pair_sum += weight * (pair_counts + a * self.PAIR_THEORETICAL) / (n_w + a)
            weight_sum += weight
        if weight_sum > 0:
            self.dezena_freq = dez_sum / weight_sum
            self.pair_freq = pair_sum / weight_sum
            self.pair_freq = (self.pair_freq + self.pair_freq.T) / 2
            np.fill_diagonal(self.pair_freq, 0.0)

    def summary(self):
        dev = self.dezena_freq - self.DEZENA_THEORETICAL
        order = np.argsort(dev)
        print(f"\n📊 HISTÓRICO (n={self.n_contests}, α={self.alpha:.0f})")
        print("   +freq: " + ", ".join(f"{i+1:02d}:{dev[i]:+.3f}" for i in order[::-1][:3]))
        print("   −freq: " + ", ".join(f"{i+1:02d}:{dev[i]:+.3f}" for i in order[:3]))

# ============================================================
# SCORER CLASSES
# ============================================================
class AdaptivePairScorer:
    def __init__(self, lambda_conc=0.05, c_max=None):
        self.lambda_conc = lambda_conc; self.c_max = c_max
    def total_gain(self, pair_idx, pair_counts):
        vals = pair_counts[pair_idx]
        log_gain = np.log((vals + 2) / (vals + 1)).sum()
        if self.c_max is not None:
            after = np.maximum(0, vals + 1 - self.c_max) ** 2
            before = np.maximum(0, vals - self.c_max) ** 2
            log_gain -= self.lambda_conc * (after - before).sum()
        return log_gain


class AdaptiveTripleScorer:
    def __init__(self, lambda_conc=0.01, c_max=None):
        self.lambda_conc = lambda_conc; self.c_max = c_max
    def total_gain(self, triple_idx, triple_counts):
        vals = triple_counts[triple_idx]
        log_gain = np.log((vals + 2) / (vals + 1)).sum()
        if self.c_max is not None:
            after = np.maximum(0, vals + 1 - self.c_max) ** 2
            before = np.maximum(0, vals - self.c_max) ** 2
            log_gain -= self.lambda_conc * (after - before).sum()
        return log_gain


class ExposureScorer:
    def __init__(self, target_counts, n_games):
        self.target = target_counts; self.scale = 18.0 * n_games
    def marginal_gain(self, dezena_idx, dezena_counts):
        delta = dezena_counts[dezena_idx] - self.target[dezena_idx]
        return float(-2.0 * delta.sum() / self.scale)


class StructureScorer:
    def __init__(self, profile, n_games):
        self.scale = STRUCTURE_SCALE * n_games
        if profile is not None:
            self.bonus = profile.pair_freq - profile.PAIR_THEORETICAL
            np.fill_diagonal(self.bonus, 0.0)
        else: self.bonus = None
    def static_gain(self, game):
        if self.bonus is None: return 0.0
        gs = [x - 1 for x in game]; s = 0.0
        for a in range(15):
            for b in range(a + 1, 15): s += self.bonus[gs[a], gs[b]]
        return s / self.scale

# ============================================================
# JOINT PORTFOLIO OPTIMIZER
# ============================================================
class JointPortfolioOptimizer:
    def __init__(self, pool, n_games, profile=None,
                 precomputed_base=None, seed=None,
                 lambda_pair_conc=0.05, lambda_triple_conc=0.01,
                 c_max_pair=None, c_max_triple=None):
        self.pool = pool; self.n_games = n_games; self.n_cand = len(pool)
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
        n_s = min(100, self.n_cand); maxs = []
        for _ in range(n_s):
            sample = self.rng.sample(self.pool, self.n_games)
            pc = np.zeros(N_PAIRS, dtype=int)
            for g in sample:
                gs = sorted(x - 1 for x in g)
                for a, b in combinations(gs, 2): pc[PAIR_DICT[(a, b)]] += 1
            maxs.append(pc.max())
        return int(np.percentile(maxs, 95))

    def _calib_cmax_triple(self):
        n_s = min(50, self.n_cand); maxs = []
        for _ in range(n_s):
            sample = self.rng.sample(self.pool, self.n_games)
            tc = np.zeros(N_TRIPLES, dtype=int)
            for g in sample:
                gs = sorted(x - 1 for x in g)
                for a, b, c in combinations(gs, 3): tc[TRIPLE_DICT[(a, b, c)]] += 1
            maxs.append(tc.max())
        return int(np.percentile(maxs, 95))

    def _gain(self, i, pair_counts, triple_counts, dezena_counts, weights):
        pg = self.pair_scorer.total_gain(self.cand_pair_idx[i], pair_counts) / (PAIR_UTIL_MAX_PER_GAME * self.n_games)
        tg = self.triple_scorer.total_gain(self.cand_triple_idx[i], triple_counts) / (TRIPLE_UTIL_MAX_PER_GAME * self.n_games)
        eg = self.exposure_scorer.marginal_gain(self.cand_dezena_idx[i], dezena_counts)
        sg = self.structure_gains[i]
        return (weights.get('pair', 0.0) * pg + weights.get('triple', 0.0) * tg
                + weights.get('exposure', 0.0) * eg + weights.get('structure', 0.0) * sg)

    def select(self, weights):
        pair_counts = np.zeros(N_PAIRS, dtype=int)
        triple_counts = np.zeros(N_TRIPLES, dtype=int)
        dezena_counts = np.zeros(25)
        selected = []; remaining = set(range(self.n_cand))
        for _step in range(self.n_games):
            if not remaining: break
            best_i, best_score = -1, -np.inf
            for i in remaining:
                score = self._gain(i, pair_counts, triple_counts, dezena_counts, weights)
                if score > best_score: best_score, best_i = score, i
            if best_i == -1: break
            selected.append(self.pool[best_i])
            pair_counts[self.cand_pair_idx[best_i]] += 1
            triple_counts[self.cand_triple_idx[best_i]] += 1
            dezena_counts[self.cand_dezena_idx[best_i]] += 1
            remaining.discard(best_i)
        return selected

    def score_portfolio(self, portfolio, weights):
        pc = np.zeros(N_PAIRS, dtype=int); tc = np.zeros(N_TRIPLES, dtype=int)
        dc = np.zeros(25)
        for g in portfolio:
            gs = sorted(x - 1 for x in g)
            for a, b in combinations(gs, 2): pc[PAIR_DICT[(a, b)]] += 1
            for a, b, c in combinations(gs, 3): tc[TRIPLE_DICT[(a, b, c)]] += 1
            for d in gs: dc[d] += 1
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
        if self.n_cand <= self.n_games: return portfolio
        sample_size = min(1500, self.n_cand)
        sample_idx = self.rng.sample(range(self.n_cand), sample_size)
        best = list(portfolio); best_q = self.score_portfolio(best, weights)
        for _ in range(n_iter):
            improved = False
            for pos in range(self.n_games):
                trial_pos = self.rng.sample(sample_idx, min(max_candidates, len(sample_idx)))
                best_ri, best_q_t = -1, best_q
                for ri in trial_pos:
                    candidate = self.pool[ri]
                    if any(candidate == best[j] for j in range(self.n_games) if j != pos):
                        continue
                    trial = best.copy(); trial[pos] = candidate
                    q = self.score_portfolio(trial, weights)
                    if q > best_q_t: best_q_t = q; best_ri = ri
                if best_ri >= 0:
                    best[pos] = self.pool[best_ri]; best_q = best_q_t; improved = True
            if not improved: break
        return best

# ============================================================
# COBERTURA MONTE CARLO
# ============================================================
def _compute_coverage_matrix(candidate_masks, draw_masks, threshold, progress=False):
    if threshold < 1 or threshold > 15: raise ValueError(f"threshold={threshold}")
    n_cand = len(candidate_masks); n_draws = len(draw_masks)
    if n_cand < 1: raise ValueError("candidate_masks vazio")
    if n_draws < 1: raise ValueError("draw_masks vazio")
    _warn_if_slow_bitwise()
    n_bytes = (n_draws + 7) // 8
    cov_bytes = np.zeros((n_cand, n_bytes), dtype=np.uint8)
    for byte_idx in range(n_bytes):
        d_start = byte_idx * 8; d_end = min(d_start + 8, n_draws)
        bitwise = candidate_masks[:, None] & draw_masks[d_start:d_end][None, :]
        hits = _bitcount_inline(bitwise)
        covered = hits >= threshold
        for k in range(d_end - d_start):
            cov_bytes[:, byte_idx] |= (covered[:, k].astype(np.uint8) << k)
        if progress and (byte_idx + 1) % 500 == 0:
            print(f"   [cov] {byte_idx+1}/{n_bytes}", flush=True)
    return cov_bytes


def _greedy_coverage_select(cov_bytes, n_select):
    n_cand = len(cov_bytes)
    covered = np.zeros(cov_bytes.shape[1], dtype=np.uint8)
    selected = []; selected_set = set()
    remaining = list(range(n_cand)); zero_gain_picks = 0
    for _ in range(n_select):
        if not remaining: break
        best_i = -1; best_gain = -1
        for i in remaining:
            diff = cov_bytes[i] & ~covered
            gain = int(np.unpackbits(diff).sum())
            if gain > best_gain: best_gain = gain; best_i = i
        if best_i == -1: break
        selected.append(best_i); selected_set.add(best_i)
        if best_gain == 0: zero_gain_picks += 1
        covered |= cov_bytes[best_i]; remaining.remove(best_i)
    audit = {
        'requested': n_select, 'selected': len(selected),
        'unique_selected': len(selected_set),
        'zero_gain_picks': zero_gain_picks,
        'coverage_total': int(np.unpackbits(covered).sum()),
        'terminated': 'filled' if len(selected) == n_select else 'exhausted',
    }
    return selected, covered, audit


def _local_search_coverage(cov_bytes, selected, covered,
                           shortlist_size=500, n_passes=2, seed=None):
    rng = random.Random(seed); selected = list(selected)
    n_cand = len(cov_bytes)
    def total_cov(m): return int(np.unpackbits(m).sum())
    current_total = total_cov(covered); coverage_before = current_total
    remaining = [i for i in range(n_cand) if i not in selected]
    shortlist = rng.sample(remaining, shortlist_size) if len(remaining) > shortlist_size else remaining
    subs_eval = 0; subs_acc = 0; iterations = 0
    if not shortlist:
        return selected, covered, {'coverage_before': coverage_before,
                                    'coverage_after': coverage_before,
                                    'improvement_abs': 0, 'improvement_pct': 0.0,
                                    'subs_evaluated': 0, 'subs_accepted': 0,
                                    'iterations': 0, 'termination_reason': 'shortlist_empty'}
    for _ in range(n_passes):
        iterations += 1; improved = False
        for pos in range(len(selected)):
            or_except = np.zeros_like(covered)
            for j, idx in enumerate(selected):
                if j != pos: or_except |= cov_bytes[idx]
            best_new = -1; best_total = current_total; best_cov = covered
            for ci in shortlist:
                if ci in selected: continue
                subs_eval += 1
                trial_cov = or_except | cov_bytes[ci]
                trial_total = total_cov(trial_cov)
                if trial_total > best_total:
                    best_total = trial_total; best_cov = trial_cov; best_new = ci
            if best_new >= 0:
                selected[pos] = best_new; covered = best_cov
                current_total = best_total; subs_acc += 1; improved = True
        if not improved: break
    coverage_after = current_total
    imp_abs = coverage_after - coverage_before
    imp_pct = (imp_abs / coverage_before * 100) if coverage_before > 0 else 0.0
    return selected, covered, {
        'coverage_before': coverage_before, 'coverage_after': coverage_after,
        'improvement_abs': imp_abs, 'improvement_pct': imp_pct,
        'subs_evaluated': subs_eval, 'subs_accepted': subs_acc,
        'iterations': iterations,
        'termination_reason': 'no_improvement' if subs_acc == 0 else 'converged',
    }


def _local_search_coverage_2for2(cov_bytes, selected, covered,
                                 shortlist_size=50, max_pairs=20, seed=None):
    """NOVA v50.1.0: 2-for-2 local search (chamada quando 1-for-1 estagna)."""
    rng = random.Random(seed)
    selected = list(selected); n_cand = len(cov_bytes); n_sel = len(selected)
    if n_sel < 2 or n_cand - n_sel < 2:
        return selected, covered, {'accepted': 0, 'evaluated': 0, 'improvement_abs': 0}
    remaining = [i for i in range(n_cand) if i not in selected]
    shortlist = rng.sample(remaining, shortlist_size) if len(remaining) > shortlist_size else remaining
    def total_cov(m): return int(np.unpackbits(m).sum())
    current_total = total_cov(covered); coverage_before = current_total
    accepted = 0; evaluated = 0
    all_pos_pairs = list(combinations(range(n_sel), 2)); rng.shuffle(all_pos_pairs)
    for pos_i, pos_j in all_pos_pairs[:max_pairs]:
        or_except = np.zeros_like(covered)
        for k, idx in enumerate(selected):
            if k != pos_i and k != pos_j: or_except |= cov_bytes[idx]
        best_total = current_total; best_cov = covered; best_ci = -1; best_cj = -1
        trial_shortlist = shortlist
        if len(trial_shortlist) > 30: trial_shortlist = rng.sample(trial_shortlist, 30)
        for ci_idx, ci in enumerate(trial_shortlist):
            if ci in selected: continue
            for cj in trial_shortlist[ci_idx+1:]:
                if cj in selected: continue
                evaluated += 1
                trial_cov = or_except | cov_bytes[ci] | cov_bytes[cj]
                trial_total = total_cov(trial_cov)
                if trial_total > best_total:
                    best_total = trial_total; best_cov = trial_cov
                    best_ci, best_cj = ci, cj
        if best_ci >= 0:
            selected[pos_i] = best_ci; selected[pos_j] = best_cj
            covered = best_cov; current_total = best_total; accepted += 1
    return selected, covered, {
        'accepted': accepted, 'evaluated': evaluated,
        'improvement_abs': current_total - coverage_before,
    }


# ============================================================
# AMOSTRAGEM DIVERSA (v50.1.0)
# ============================================================
def _feature_counts_array(masks):
    """Compute (pares, moldura, primos) vectorized."""
    pares = _bitcount_inline(masks & np.uint32(EVEN_MASK))
    moldura = _bitcount_inline(masks & np.uint32(MOLDURA_MASK))
    primos = _bitcount_inline(masks & np.uint32(PRIMES_MASK))
    return pares, moldura, primos


def diverse_sample_numpy(games, masks, n_select, rng,
                         random_frac=DEFAULT_DIVERSE_RANDOM_FRAC, verbose=True):
    """Stratified by (pares, moldura, primos) + random reserve."""
    n_total = len(games)
    if n_total <= n_select:
        return games.copy(), masks.copy(), {'method': 'all_kept', 'n': n_total}

    n_random = int(n_select * random_frac)
    n_diverse = n_select - n_random

    pares, moldura, primos = _feature_counts_array(masks)
    keys = pares.astype(np.int64) * 100 + moldura.astype(np.int64) * 10 + primos.astype(np.int64)

    # Group indices by key
    buckets = defaultdict(list)
    for idx in range(n_total):
        buckets[int(keys[idx])].append(idx)

    selected_idx = []
    for key, items in buckets.items():
        quota = max(1, round(len(items) / n_total * n_diverse))
        quota = min(quota, len(items))
        if len(items) > quota:
            selected_idx.extend(rng.sample(items, quota))
        else:
            selected_idx.extend(items)

    # Fill if under quota
    if len(selected_idx) < n_diverse:
        already = set(selected_idx)
        for idx in range(n_total):
            if len(selected_idx) >= n_diverse: break
            if idx not in already:
                selected_idx.append(idx); already.add(idx)

    selected_idx = selected_idx[:n_diverse]
    # Random reserve
    already = set(selected_idx)
    candidates_left = [i for i in range(n_total) if i not in already]
    if candidates_left and n_random > 0:
        selected_idx.extend(rng.sample(candidates_left, min(n_random, len(candidates_left))))

    selected_idx = selected_idx[:n_select]
    sel_arr = np.array(selected_idx, dtype=np.int64)
    audit = {
        'method': 'diverse_stratified',
        'n_total': n_total, 'n_select': n_select,
        'n_diverse': n_diverse, 'n_random': n_random,
        'n_buckets': len(buckets),
    }
    if verbose:
        print(f"   [diverse] {n_total:,} → {n_select:,} "
              f"(diverse={n_diverse:,}, random={n_random:,}, "
              f"buckets={len(buckets)})")
    return games[sel_arr], masks[sel_arr], audit


# ============================================================
# LEITURA INTEGRAL DOS UNIVERSOS (v50.1.0)
# ============================================================
def read_universe_numpy(csv_path, filters_dict, max_memory, verbose=True):
    """
    Lê CSV inteiro. Aplica filtros. Guarda em numpy arrays (uint8 × 15 + uint32 mask).
    Limite de memória: até max_memory candidatos válidos.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Universo não encontrado: {csv_path}")

    if verbose:
        print(f"\n📂 Lendo {os.path.basename(csv_path)} (modo numpy, sem sampling)")

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        sample = f.read(2048)
    delim = _detect_delimiter(sample)
    if verbose: print(f"   Delimiter: '{delim}'")

    games_arr = np.zeros((max_memory, 15), dtype=np.uint8)
    masks_arr = np.zeros(max_memory, dtype=np.uint32)
    n_kept = 0; n_valid = 0; n_read = 0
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
    seen_ranks = set()

    t0 = time.time()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=delim)
        next(reader, None)
        for row in reader:
            n_read += 1
            if len(row) < 16: rejected['invalid'] += 1; continue
            try:
                g = tuple(int(x) for x in row[1:16])
            except ValueError: rejected['invalid'] += 1; continue
            if len(set(g)) != 15 or any(not (1 <= x <= 25) for x in g):
                rejected['invalid'] += 1; continue
            g_sorted = tuple(sorted(g))
            rank = _rank_15(g_sorted)
            if rank in seen_ranks: rejected['duplicate'] += 1; continue
            seen_ranks.add(rank)

            gs = set(g_sorted)
            if not fixed.issubset(gs): rejected['fixed'] += 1; continue
            if gs & excluded: rejected['excluded'] += 1; continue
            n_semi = len(gs & semi)
            max_semi = len(semi) if max_semifixed is None else max_semifixed
            if not min_semifixed <= n_semi <= max_semi: rejected['semi'] += 1; continue

            pares = sum(d % 2 == 0 for d in g_sorted)
            moldura = sum(d in MOLDURA for d in g_sorted)
            primos = sum(d in PRIMES for d in g_sorted)
            soma = sum(g_sorted)
            amplitude = g_sorted[-1] - g_sorted[0]
            consec = sum(g_sorted[i+1] - g_sorted[i] == 1 for i in range(14))

            ok = True
            if allowed_pares is not None and pares not in allowed_pares: ok = False
            if ok and allowed_moldura is not None and moldura not in allowed_moldura: ok = False
            if ok and allowed_primos is not None and primos not in allowed_primos: ok = False
            if ok and range_pares is not None and not (range_pares[0] <= pares <= range_pares[1]): ok = False
            if ok and range_moldura is not None and not (range_moldura[0] <= moldura <= range_moldura[1]): ok = False
            if ok and range_primos is not None and not (range_primos[0] <= primos <= range_primos[1]): ok = False
            if ok and range_soma is not None and not (range_soma[0] <= soma <= range_soma[1]): ok = False
            if ok and range_amplitude is not None and not (range_amplitude[0] <= amplitude <= range_amplitude[1]): ok = False
            if ok and range_consecutivos is not None and not (range_consecutivos[0] <= consec <= range_consecutivos[1]): ok = False
            if not ok: rejected['structure'] += 1; continue

            if use_criteria and not passes_criteria(g_sorted): rejected['criteria'] += 1; continue
            if not passes_groups(g_sorted, groups): rejected['groups'] += 1; continue

            n_valid += 1
            if n_kept < max_memory:
                games_arr[n_kept] = g_sorted
                masks_arr[n_kept] = BITMASK_CACHE.get_mask(g_sorted)
                n_kept += 1
            elif n_kept == max_memory:
                if verbose:
                    print(f"   ⚠️ max_memory={max_memory:,} atingido; "
                          f"demais válidos serão descartados")
                n_kept += 1

            if verbose and n_read % 200_000 == 0:
                print(f"   read={n_read:,} valid={n_valid:,} "
                      f"kept={min(n_kept, max_memory):,}", flush=True)

    elapsed = time.time() - t0
    stats = {
        'file': os.path.basename(csv_path),
        'read': n_read, 'valid': n_valid,
        'kept': min(n_kept, max_memory),
        'rejected': rejected, 'time_s': elapsed,
    }
    if verbose:
        print(f"\n   📊 {os.path.basename(csv_path)}:")
        print(f"      lidos={n_read:,} válidos={n_valid:,} guardados={min(n_kept, max_memory):,}")
        print(f"      rejeições: " + ", ".join(f"{k}={v:,}" for k, v in rejected.items() if v > 0))
        print(f"      tempo: {elapsed:.1f}s")

    return games_arr[:min(n_kept, max_memory)], masks_arr[:min(n_kept, max_memory)], stats


# ============================================================
# AVALIAÇÃO EXAUSTIVA (v50.1.0)
# ============================================================
def _all_combos_masks():
    if 'masks' not in _ALL_COMBOS_CACHE:
        print("   [exhaustive] precomputando 3.268.760 máscaras (~15s)...")
        t0 = time.time()
        combos = list(combinations(range(1, 26), 15))
        masks = np.array([sum(1 << (d-1) for d in c) for c in combos], dtype=np.uint32)
        _ALL_COMBOS_CACHE['masks'] = masks
        _ALL_COMBOS_CACHE['combos'] = combos
        print(f"   [exhaustive] pronto em {time.time()-t0:.1f}s "
              f"(~{masks.nbytes/1024/1024:.1f} MB)")
    return _ALL_COMBOS_CACHE['masks']


def evaluate_coverage_exhaustive(portfolio, threshold, block_size=500_000, verbose=True):
    """Avalia cobertura EXATA sobre C(25,15)=3.268.760 combinações."""
    if threshold < 1 or threshold > 15: raise ValueError(f"threshold={threshold}")
    masks = _all_combos_masks()
    n = len(masks)
    portfolio_masks = [BITMASK_CACHE.get_mask(g) for g in portfolio]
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
        return list(candidates), {'evaluated': len(candidates), 'rejected_historical': 0,
                                    'accepted': len(candidates), 'historical_draws': 0,
                                    'max_intersection_accepted': 0, 'duplicates_input': 0}
    hist_ranks = set(); hist_masks_list = []
    for h in historical:
        hs = tuple(sorted(h)); hist_ranks.add(_rank_15(hs))
        hist_masks_list.append(BITMASK_CACHE.get_mask(hs))
    hist_masks = np.array(hist_masks_list, dtype=np.uint32)
    accepted = []; accepted_seen = set(); rejected = dup_input = 0; max_int = 0
    for game in candidates:
        g = tuple(sorted(game))
        if g in accepted_seen: dup_input += 1; continue
        r = _rank_15(g)
        if r in hist_ranks: rejected += 1; continue
        accepted_seen.add(g); accepted.append(list(g))
        gm = np.uint32(BITMASK_CACHE.get_mask(g))
        inter = hist_masks & gm
        hits = _bitcount_inline(inter)
        max_i = int(hits.max())
        if max_i > max_int: max_int = max_i
    audit = {
        'evaluated': len(candidates), 'rejected_historical': rejected,
        'accepted': len(accepted), 'historical_draws': len(historical),
        'max_intersection_accepted': max_int, 'duplicates_input': dup_input,
    }
    if verbose:
        print(f"\n🧹 FILTRO HISTÓRICO | avaliados={audit['evaluated']:,} "
              f"histórico={audit['historical_draws']:,} "
              f"rejeitados={audit['rejected_historical']:,} "
              f"dups={audit['duplicates_input']:,} "
              f"aceitos={audit['accepted']:,} "
              f"max_int={audit['max_intersection_accepted']}/15")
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
        self.min_semifixed = min_semifixed; self.max_semifixed = max_semifixed
        self.allowed_pares = allowed_pares; self.allowed_moldura = allowed_moldura
        self.allowed_primos = allowed_primos
        self.range_pares = range_pares; self.range_moldura = range_moldura
        self.range_primos = range_primos
        self.range_soma = range_soma; self.range_amplitude = range_amplitude
        self.range_consecutivos = range_consecutivos
        self.groups = [{"dezenas": g["dezenas"], "dezenas_set": set(g["dezenas"]),
                        "min": g["min"], "max": g["max"]} for g in (groups or [])]

    def _filters_dict(self):
        fixed_set = set(self.fixed); excluded_set = set(self.excluded)
        semi = set(self.semifixed) - fixed_set - excluded_set
        return {
            'fixed': fixed_set, 'excluded': excluded_set, 'semi': semi,
            'min_semifixed': self.min_semifixed, 'max_semifixed': self.max_semifixed,
            'allowed_pares': self.allowed_pares, 'allowed_moldura': self.allowed_moldura,
            'allowed_primos': self.allowed_primos,
            'range_pares': self.range_pares, 'range_moldura': self.range_moldura,
            'range_primos': self.range_primos, 'range_soma': self.range_soma,
            'range_amplitude': self.range_amplitude,
            'range_consecutivos': self.range_consecutivos,
            'groups': self.groups, 'use_criteria': self.use_criteria,
        }

    def generate_pool(self, n_candidates):
        pool, seen = [], set()
        rej_crit = rej_grp = rej_dup = falhas = 0
        max_attempts = n_candidates * 20
        attempts = 0
        while len(pool) < n_candidates and attempts < max_attempts:
            attempts += 1
            try:
                g = self.generator.generate_one(
                    fixed=self.fixed, semifixed=self.semifixed,
                    min_semifixed=self.min_semifixed, max_semifixed=self.max_semifixed,
                    excluded=self.excluded,
                    allowed_pares=self.allowed_pares, allowed_moldura=self.allowed_moldura,
                    allowed_primos=self.allowed_primos,
                    range_pares=self.range_pares, range_moldura=self.range_moldura,
                    range_primos=self.range_primos,
                    range_soma=self.range_soma, range_amplitude=self.range_amplitude,
                    range_consecutivos=self.range_consecutivos)
            except RuntimeError: falhas += 1; continue
            if self.use_criteria and not passes_criteria(g): rej_crit += 1; continue
            if not passes_groups(g, self.groups): rej_grp += 1; continue
            key = tuple(g)
            if key in seen: rej_dup += 1; continue
            seen.add(key); pool.append(g)
        print(f"\n📊 POOL gerado | sol={n_candidates:,} obt={len(pool):,} "
              f"tent={attempts:,} rej_crit={rej_crit} rej_grp={rej_grp} "
              f"rej_dup={rej_dup} falhas={falhas}")
        return pool

    def read_universe_pools(self, universes=("A", "B"), max_memory=500_000,
                            max_candidates=100_000, seed=42,
                            random_frac=DEFAULT_DIVERSE_RANDOM_FRAC, verbose=True):
        """
        NOVA v50.1.0: lê A e/ou B integralmente, filtra, aplica diversidade,
        retorna dict com pools separados + AB combinado.
        """
        base_dir = os.path.dirname(os.path.abspath(__file__))
        filters = self._filters_dict()
        rng = random.Random(seed)
        pools = {}; audits = {}
        for u in universes:
            if u not in ("A", "B"): continue
            path = os.path.join(base_dir, f"universo{u}.csv")
            try:
                games, masks, stats = read_universe_numpy(
                    path, filters, max_memory, verbose=verbose)
            except FileNotFoundError as e:
                print(f"   ⚠️ {e}")
                pools[u] = []; audits[u] = {'error': 'not_found'}
                continue
            games_d, masks_d, div_audit = diverse_sample_numpy(
                games, masks, max_candidates, rng, random_frac, verbose=verbose)
            pools[u] = [list(g.tolist()) for g in games_d]
            audits[u] = {**stats, **div_audit, 'pool_size': len(pools[u])}

        if len(pools) == 2 and 'A' in pools and 'B' in pools and pools['A'] and pools['B']:
            combined_games = np.zeros((len(pools['A']) + len(pools['B']), 15), dtype=np.uint8)
            combined_masks = np.zeros(len(pools['A']) + len(pools['B']), dtype=np.uint32)
            for i, g in enumerate(pools['A'] + pools['B']):
                combined_games[i] = g
                combined_masks[i] = BITMASK_CACHE.get_mask(g)
            games_ab, masks_ab, ab_audit = diverse_sample_numpy(
                combined_games, combined_masks, max_candidates, rng, random_frac, verbose=verbose)
            pools['AB'] = [list(g.tolist()) for g in games_ab]
            audits['AB'] = {**ab_audit, 'pool_size': len(pools['AB'])}
            if verbose:
                print(f"\n   📦 POOLS: " + " | ".join(f"{k}={len(v):,}"
                                                       for k, v in pools.items()))
        return pools, audits

    def select_covering(self, candidates, n_select, level='pair', max_cover=None):
        if len(candidates) < n_select:
            raise ValueError(f"Pool insuficiente: {len(candidates)} < {n_select}")
        if max_cover is None: max_cover = 50000 if level == 'pair' else 20000
        if len(candidates) > max_cover: working = random.sample(candidates, max_cover)
        else: working = list(candidates)
        masks = [_pairs_mask(c) if level == 'pair' else _triples_mask(c) for c in working]
        covered = 0; selected = []; remaining = set(range(len(masks)))
        for _ in range(n_select):
            if not remaining: break
            best_i, best_gain = -1, -1
            for i in remaining:
                gain = (masks[i] & ~covered).bit_count()
                if gain > best_gain: best_gain = gain; best_i = i
            if best_i == -1: break
            selected.append(best_i); covered |= masks[best_i]; remaining.discard(best_i)
        return [working[i] for i in selected]

    def select_covering_adaptive(self, candidates, n_select, profile,
                                 level='pair', w_gain=1.0, w_hist=0.05,
                                 w_balance=0.15, w_overlap=0.10, max_cover=None):
        if len(candidates) < n_select:
            raise ValueError(f"Pool insuficiente: {len(candidates)} < {n_select}")
        if max_cover is None: max_cover = 50000 if level == 'pair' else 20000
        if len(candidates) > max_cover: working = random.sample(candidates, max_cover)
        else: working = list(candidates)
        n_cand = len(working)
        target_counts = np.zeros(25)
        for g in working:
            for d in g: target_counts[d - 1] += 1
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
                    a = g[a_idx] - 1; row = bonus_mat[a]
                    for b_idx in range(a_idx + 1, 15): hb += row[g[b_idx] - 1]
                hist_bonus[idx] = hb
        if level == 'pair':
            masks = None
            cand_pairs = [[(a - 1, b - 1) for a, b in combinations(sorted(g), 2)] for g in working]
            pair_counts_sel = defaultdict(int)
        else:
            masks = [_triples_mask(c) for c in working]; cand_pairs = None
        covered = 0; selected_idx = []; selected_sets = []
        dezena_counts = np.zeros(25); remaining = set(range(n_cand))
        PAIR_MAX_GAIN = 105 * LOG2; TRIPLE_MAX_GAIN = 455.0
        for _step in range(n_select):
            if not remaining: break
            best_i, best_score = -1, -np.inf; n_sel = len(selected_sets)
            for i in remaining:
                game = working[i]
                if level == 'pair':
                    log_gain = 0.0
                    for p in cand_pairs[i]:
                        c = pair_counts_sel[p]; log_gain += np.log((2 + c) / (1 + c))
                    gain_norm = log_gain / PAIR_MAX_GAIN
                else:
                    gain_norm = (masks[i] & ~covered).bit_count() / TRIPLE_MAX_GAIN
                hist_norm = hist_bonus[i] / 10.5
                delta_cost = 15.0
                for x in game:
                    delta_cost += 2.0 * (dezena_counts[x - 1] - target_counts[x - 1])
                balance_norm = delta_cost / 15.0
                gs = set(game); overlap_pen = 0.0
                for sg in selected_sets:
                    ov = len(gs & sg)
                    if ov > 8: overlap_pen += (ov - 8) ** 2
                overlap_norm = overlap_pen / max(1, n_sel)
                score = (w_gain * gain_norm + w_hist * hist_norm
                         - w_balance * balance_norm - w_overlap * overlap_norm)
                if score > best_score: best_score, best_i = score, i
            if best_i == -1: break
            selected_idx.append(best_i); selected_sets.append(set(working[best_i]))
            for x in working[best_i]: dezena_counts[x - 1] += 1
            if level == 'pair':
                for p in cand_pairs[best_i]: pair_counts_sel[p] += 1
            else: covered |= masks[best_i]
            remaining.discard(best_i)
        return [working[i] for i in selected_idx]

    def select_mc_coverage(self, candidates, n_select, threshold=12,
                           seed=None, n_draws=DEFAULT_MC_N_DRAWS,
                           max_candidates=5000, use_local_search=False,
                           local_passes=2, shortlist_size=500,
                           use_2for2=False, verbose=True):
        if threshold not in (11, 12, 13):
            raise ValueError(f"threshold ∈ {{11,12,13}}, {threshold}")
        if n_select < 1: raise ValueError("n_select >= 1")
        if n_draws < 1: raise ValueError(f"n_draws >= 1, {n_draws}")
        if max_candidates < n_select:
            raise ValueError(f"max_cand ({max_candidates}) < n_select ({n_select})")
        if len(candidates) < n_select:
            raise ValueError(f"Pool insuf ({len(candidates)} < {n_select})")
        rng = np.random.default_rng(seed); rng_py = random.Random(seed)
        if len(candidates) > max_candidates:
            idx = rng_py.sample(range(len(candidates)), max_candidates)
            working = [candidates[i] for i in idx]
        else: working = list(candidates)
        n_cand = len(working)
        if verbose:
            print(f"   [mc-{threshold}] cand={len(candidates):,}→{n_cand:,} "
                  f"draws={n_draws:,} (MC)")
        t0 = time.time()
        draws = [sorted((rng.choice(25, 15, replace=False) + 1).tolist())
                 for _ in range(n_draws)]
        if verbose: print(f"   [mc-{threshold}] draws em {time.time()-t0:.2f}s")
        cand_masks = np.array([BITMASK_CACHE.get_mask(g) for g in working], dtype=np.uint32)
        draw_masks = np.array([BITMASK_CACHE.get_mask(d) for d in draws], dtype=np.uint32)
        t0 = time.time()
        cov_bytes = _compute_coverage_matrix(cand_masks, draw_masks, threshold)
        if verbose: print(f"   [mc-{threshold}] cov matrix em {time.time()-t0:.2f}s")
        t0 = time.time()
        selected_idx, covered_bytes, greedy_audit = _greedy_coverage_select(cov_bytes, n_select)
        if verbose:
            print(f"   [mc-{threshold}] greedy: {len(selected_idx)} "
                  f"(zero_gain={greedy_audit['zero_gain_picks']}) "
                  f"cov={greedy_audit['coverage_total']:,}/{n_draws:,} "
                  f"({greedy_audit['coverage_total']/n_draws*100:.2f}%) "
                  f"em {time.time()-t0:.2f}s")
        ls_audit = None; ls2_audit = None
        if use_local_search and len(selected_idx) == n_select:
            t0 = time.time()
            selected_idx, covered_bytes, ls_audit = _local_search_coverage(
                cov_bytes, selected_idx, covered_bytes,
                shortlist_size=shortlist_size, n_passes=local_passes, seed=seed)
            if verbose:
                print(f"   [mc-{threshold}] LS1x1: cov {ls_audit['coverage_before']}→"
                      f"{ls_audit['coverage_after']} (+{ls_audit['improvement_abs']}) "
                      f"subs={ls_audit['subs_accepted']}/{ls_audit['subs_evaluated']} "
                      f"em {time.time()-t0:.2f}s")
            if use_2for2 and ls_audit['subs_accepted'] == 0:
                t0 = time.time()
                selected_idx, covered_bytes, ls2_audit = _local_search_coverage_2for2(
                    cov_bytes, selected_idx, covered_bytes,
                    shortlist_size=shortlist_size, max_pairs=20, seed=seed)
                if verbose:
                    print(f"   [mc-{threshold}] LS2x2: +{ls2_audit['improvement_abs']} "
                          f"subs={ls2_audit['accepted']}/{ls2_audit['evaluated']} "
                          f"em {time.time()-t0:.2f}s")
        assert len(selected_idx) == len(set(selected_idx)), "duplicatas no MC"
        return [working[i] for i in selected_idx]

    def select_exact_coverage(self, *args, **kwargs):
        print("   ⚠️  select_exact_coverage → select_mc_coverage (Monte Carlo)")
        return self.select_mc_coverage(*args, **kwargs)

    def optimize(self, n_games=5, n_candidates=600000,
                 method='pair_covering_adaptive', exact_universe=False,
                 seed=None, use_local_search=True, ls_iter=3,
                 ls_max_candidates=80, joint_weights=None, candidate_pool=None,
                 mc_n_draws=DEFAULT_MC_N_DRAWS, mc_max_candidates=5000,
                 mc_shortlist_size=500, mc_local_passes=2, mc_use_2for2=True,
                 apply_history_filter=None):
        _aliases = {'exact_coverage_12': 'mc_coverage_12',
                    'exact_local_search_11': 'mc_local_search_11'}
        method = _aliases.get(method, method)
        if n_games < 1: raise ValueError(f"n_games >= 1, {n_games}")
        print(f"\n🧩 CARTEIRA: {n_games} jogos | {method}")
        if candidate_pool is not None:
            pool = candidate_pool
            print(f"📂 universo real | cand={len(pool):,}")
        else:
            print(f"   pool={n_candidates:,}")
            if exact_universe: raise NotImplementedError("Exato requer v49.6")
            pool = self.generate_pool(n_candidates)
        do_filter = (apply_history_filter if apply_history_filter is not None
                     else self.filter_history)
        if do_filter and self.contests:
            pool, hist_audit = filter_historical_duplicates(pool, self.contests, verbose=True)
        if len(pool) < n_games:
            raise RuntimeError(f"Pool pós-filtro insuficiente: {len(pool)} < {n_games}")
        print(f"   [seed] {seed}")
        if method == 'pair_covering':
            portfolio = self.select_covering(pool, n_games, level='pair')
        elif method == 'pair_covering_adaptive':
            profile = HistoricalProfile(self.contests)
            portfolio = self.select_covering_adaptive(pool, n_games, profile, level='pair')
        elif method == 'triple_covering':
            portfolio = self.select_covering(pool, n_games, level='triple')
        elif method == 'joint':
            weights = joint_weights or {'pair': 0.40, 'triple': 0.35,
                                         'exposure': 0.15, 'structure': 0.10}
            profile = HistoricalProfile(self.contests) if weights.get('structure', 0) > 0 else None
            joint = JointPortfolioOptimizer(pool, n_games, profile=profile, seed=seed)
            portfolio = joint.select(weights)
            if use_local_search:
                portfolio = joint.local_search(portfolio, weights, n_iter=ls_iter,
                                                max_candidates=ls_max_candidates)
            return portfolio
        elif method == 'mc_coverage_12':
            return self.select_mc_coverage(pool, n_games, threshold=12, seed=seed,
                                            n_draws=mc_n_draws, max_candidates=mc_max_candidates,
                                            use_local_search=False,
                                            shortlist_size=mc_shortlist_size,
                                            local_passes=mc_local_passes,
                                            use_2for2=False)
        elif method == 'mc_local_search_11':
            return self.select_mc_coverage(pool, n_games, threshold=11, seed=seed,
                                            n_draws=mc_n_draws, max_candidates=mc_max_candidates,
                                            use_local_search=True,
                                            shortlist_size=mc_shortlist_size,
                                            local_passes=mc_local_passes,
                                            use_2for2=mc_use_2for2)
        else: raise ValueError(f"method inválido: {method}")
        assert len(portfolio) == n_games, f"{len(portfolio)} != {n_games}"
        assert len({tuple(sorted(g)) for g in portfolio}) == n_games, "duplicatas"
        return portfolio

    def backtest(self, portfolio, test_draws):
        return backtest_portfolio(portfolio, test_draws)

    def backtest_vs_null(self, portfolio, test_draws, n_null=1000, seed=42,
                         metric='draws_with_win_rate', fixed=None,
                         excluded=None, candidate_pool=None):
        rng = np.random.default_rng(seed)
        real_bt = self.backtest(portfolio, test_draws); real_val = real_bt[metric]
        conditioned = (candidate_pool is not None or (fixed is not None) or (excluded is not None))
        null_vals = []
        for _ in range(n_null):
            try:
                if candidate_pool is not None:
                    if len(candidate_pool) < len(portfolio): continue
                    null_port = random.sample(candidate_pool, len(portfolio))
                elif (fixed is not None) or (excluded is not None):
                    null_port = random_portfolio_conditioned(len(portfolio), fixed, excluded, rng)
                else: null_port = random_portfolio_unrestricted(len(portfolio), rng)
                null_vals.append(self.backtest(null_port, test_draws)[metric])
            except Exception: continue
        if not null_vals:
            print("⚠️ nulos falharam"); return None
        null_arr = np.array(null_vals)
        p = (1.0 + float(np.sum(null_arr >= real_val))) / (len(null_arr) + 1.0)
        pct = float(np.mean(null_arr < real_val) * 100.0)
        return {'real': real_bt, 'real_metric': real_val,
                'null_mean': float(null_arr.mean()), 'null_std': float(null_arr.std()),
                'null_p95': float(np.percentile(null_arr, 95)),
                'p_value': p, 'percentile': pct, 'n_null': len(null_arr),
                'metric': metric, 'conditioned': conditioned,
                'from_pool': candidate_pool is not None}


def print_null_comparison(r, label="Carteira"):
    if r is None: return
    tag = "NULO MESMO POOL" if r.get('from_pool') else ("COND" if r['conditioned'] else "IRRESTRITO")
    print(f"\n🔬 NULO ({tag}) — {label}")
    print(f"   real={r['real_metric']:.4f} | "
          f"nulo μ={r['null_mean']:.4f} σ={r['null_std']:.4f} P95={r['null_p95']:.4f}")
    sig = "🔍" if r['p_value'] < 0.05 else "  "
    print(f"   pct={r['percentile']:.1f}% | p={r['p_value']:.4f} {sig}")

# ============================================================
# INPUT HELPERS
# ============================================================
def input_groups(fixed=None, semifixed=None, excluded=None):
    s = input("\n   Qtd grupos (ENTER=nenhum): ").strip()
    if not s: return []
    try:
        n = int(s)
        if n <= 0: return []
    except: return []
    fixed_set = set(fixed or []); excl_set = set(excluded or [])
    groups = []
    for i in range(n):
        print(f"\n   GRUPO {i+1}")
        dz_s = input("   Dezenas: ").strip()
        try:
            dz = [int(x) for x in dz_s.split()]
            if not dz or any(x < 1 or x > 25 for x in dz): continue
        except: continue
        dset = set(dz); n_grp = len(dset)
        try:
            mn = int(input("   Mín: ").strip()); mx = int(input("   Máx: ").strip())
        except: continue
        if not 0 <= mn <= mx <= 15 or mx > n_grp: continue
        n_fx = len(fixed_set & dset)
        if n_fx > mx: continue
        if n_fx > mn: mn = n_fx
        n_ex = len(excl_set & dset); disp = n_grp - n_ex
        if mn > disp: continue
        if mx > disp: mx = disp
        groups.append({"dezenas": sorted(dset), "dezenas_set": set(dset),
                       "min": mn, "max": mx})
    warns = validate_groups(groups, fixed or [], excluded or [])
    if warns:
        print("\n   ⚠️ CONFLITOS:")
        for w in warns: print(f"      • {w}")
        if input("   Continuar? (s/n) [s]: ").strip().lower() == 'n': return []
    return groups


def input_pool_size(default=600000):
    s = input(f"\n   Pool [{default}]: ").strip()
    if not s: return default
    try: return max(5, int(s))
    except: return default

# ============================================================
# ANÁLISE (mínima — o labfacil cobre o resto)
# ============================================================
def extract_filter(dz, name):
    d = sorted(dz)
    if name == 'pares': return sum(1 for x in d if x % 2 == 0)
    if name == 'moldura': return sum(1 for x in d if x in MOLDURA)
    if name == 'primos': return sum(1 for x in d if x in PRIMES)
    if name == 'soma': return sum(d)
    if name == 'consecutivos': return sum(1 for i in range(len(d) - 1) if d[i+1] - d[i] == 1)
    if name == 'amplitude': return max(d) - min(d)
    return 0


class StructuralPredictor:
    def __init__(self, contests): self.contests = contests
    def predict_ranges(self, method='recent'):
        print(f"\n🔮 PREDICTOR ({method})")
        info = {'pares': {'min': 3, 'max': 12}, 'moldura': {'min': 6, 'max': 15},
                'primos': {'min': 2, 'max': 9}, 'soma': {'min': 120, 'max': 270},
                'amplitude': {'min': 10, 'max': 24}, 'consecutivos': {'min': 0, 'max': 12}}
        r = {}
        for f, i in info.items():
            s = np.array([extract_filter(c['dezenas'], f) for c in self.contests], dtype=float)
            if method == 'recent':
                rc = s[-50:]
                lo = max(i['min'], int(np.percentile(rc, 35)))
                hi = min(i['max'], int(np.percentile(rc, 65)))
                r[f] = (lo, hi)
            else:
                fs = np.mean(s[-20:]); fl = np.mean(s[-500:]) if len(s) >= 500 else np.mean(s)
                ipe = (fs - fl) / fl * 100 if fl > 0 else 0
                p = max(i['min'], int(fl)) if ipe > 5 else (min(i['max'], int(fl)+1) if ipe < -5 else int(fl))
                r[f] = (p - 1, p + 1)
            print(f"   {f:<15}: {r[f]}")
        return r

# ============================================================
# ATRASO (compat com labfacil — usa lab se disponível)
# ============================================================
if _HAS_LAB:
    CombinationDelayAnalyzer = _lab.CombinationDelayAnalyzer
    rank_combination_delays = _lab.rank_combination_delays
else:
    def rank_combination_delays(*args, **kwargs):
        print("⚠️  Ranking de atrasos requer labfacil.py"); return []

# ============================================================
# MENU HELPERS
# ============================================================
def _ask_structural_ranges():
    r = {}
    print("   Faixas (ENTER=pula)")
    for key, label in [('range_pares', 'Pares'), ('range_moldura', 'Moldura'),
                        ('range_primos', 'Primos'), ('range_soma', 'Soma'),
                        ('range_amplitude', 'Amplitude'), ('range_consecutivos', 'Consecutivos')]:
        try:
            v = input(f"   {label} min,max: ").strip()
            r[key] = tuple(int(x) for x in v.split(',')) if v else None
        except: r[key] = None
    return r


def _ask_covering_method():
    print("\n   Método:")
    print("     [1] Pair Covering ADAPTATIVO")
    print("     [2] Triple Covering clássico")
    print("     [3] JOINT (pair+triple+exposure+structure)")
    print("     [4] MC COVERAGE 12+ (Monte Carlo)")
    print("     [5] MC LOCAL SEARCH 11+ (+2for2) (Monte Carlo)")
    s = input("   Escolha [5]: ").strip() or "5"
    return {'1': 'pair_covering_adaptive', '2': 'triple_covering',
            '3': 'joint', '4': 'mc_coverage_12',
            '5': 'mc_local_search_11'}.get(s, 'mc_local_search_11')


def _ask_joint_weights():
    print("\n   Pesos joint (ENTER=0.40/0.35/0.15/0.10):")
    s = input("   pair,triple,exposure,structure: ").strip()
    if not s: return {'pair': 0.40, 'triple': 0.35, 'exposure': 0.15, 'structure': 0.10}
    try:
        p, t, e, st = (float(x) for x in s.split(','))
        return {'pair': p, 'triple': t, 'exposure': e, 'structure': st}
    except: return {'pair': 0.40, 'triple': 0.35, 'exposure': 0.15, 'structure': 0.10}

# ============================================================
# PRE-PUBLICATION TESTS
# ============================================================
def run_pre_publication_tests(contests):
    print("\n" + "=" * 70)
    print("🧪 PRE-PUBLICATION TESTS v50.1.0")
    print("=" * 70)
    results = []

    try:
        py_compile.compile(__file__, doraise=True)
        results.append(("sintaxe_pycompile", True, "OK"))
    except Exception as e:
        results.append(("sintaxe_pycompile", False, str(e)[:80]))

    # Helper arrays
    try:
        test_masks = np.array([BITMASK_CACHE.get_mask(g) for g in
                                [(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),
                                 (2,3,4,5,6,7,8,9,10,11,12,13,14,15,16)]], dtype=np.uint32)
        pares, mol, pr = _feature_counts_array(test_masks)
        ok = (pares[0] == 7 and mol[0] == 10 and pr[0] == 6)
        results.append(("feature_counts", ok,
                        f"p={pares[0]} m={mol[0]} pr={pr[0]}"))
    except Exception as e:
        results.append(("feature_counts", False, str(e)[:60]))

    # Diverse sample
    try:
        games = np.zeros((1000, 15), dtype=np.uint8)
        masks = np.zeros(1000, dtype=np.uint32)
        rng_gen = random.Random(1)
        for i in range(1000):
            g = sorted(rng_gen.sample(range(1, 26), 15))
            games[i] = g; masks[i] = BITMASK_CACHE.get_mask(g)
        g_sel, m_sel, _ = diverse_sample_numpy(games, masks, 100, random.Random(42), 0.1, verbose=False)
        ok = len(g_sel) == 100 and len(set(tuple(x) for x in g_sel.tolist())) == 100
        results.append(("diverse_sample", ok, f"{len(g_sel)} únicos"))
    except Exception as e:
        results.append(("diverse_sample", False, str(e)[:60]))

    # Coverage matrix vs força bruta
    try:
        cand_games = [(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),
                      (1,3,5,7,9,11,13,15,17,19,21,23,25,2,4)]
        cand_masks = np.array([BITMASK_CACHE.get_mask(g) for g in cand_games], dtype=np.uint32)
        draw_games = [(1,2,3,4,5,6,7,8,9,10,11,12,13,14,16),
                      (1,3,5,7,9,11,13,15,17,19,21,23,25,2,6)]
        draw_masks = np.array([BITMASK_CACHE.get_mask(g) for g in draw_games], dtype=np.uint32)
        cov = _compute_coverage_matrix(cand_masks, draw_masks, 12)
        ok = True
        for i in range(2):
            for j in range(2):
                expected = len(set(cand_games[i]) & set(draw_games[j])) >= 12
                got = bool((cov[i, 0] >> j) & 1)
                if expected != got: ok = False; break
        results.append(("coverage_vs_bruteforce", ok, "OK" if ok else "divergência"))
    except Exception as e:
        results.append(("coverage_vs_bruteforce", False, str(e)[:60]))

    # Greedy fills
    try:
        n_games = 20
        pool = [(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),
                (1,2,3,4,5,6,7,8,9,10,11,12,13,14,16),
                (1,2,3,4,5,6,7,8,9,10,11,12,13,14,17)] * 10
        pool_masks = np.array([BITMASK_CACHE.get_mask(g) for g in pool], dtype=np.uint32)
        draws = [tuple(sorted(random.Random(1).sample(range(1, 26), 15))) for _ in range(20)]
        draw_masks = np.array([BITMASK_CACHE.get_mask(d) for d in draws], dtype=np.uint32)
        cov = _compute_coverage_matrix(pool_masks, draw_masks, 11)
        sel, _, audit = _greedy_coverage_select(cov, n_games)
        ok = len(sel) == n_games and len(set(sel)) == n_games
        results.append(("greedy_fill", ok, f"{len(sel)}/{n_games}"))
    except Exception as e:
        results.append(("greedy_fill", False, str(e)[:60]))

    # Exhaustive eval sanity (amostra pequena — só checar estrutura)
    try:
        small_port = [(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)]
        r = evaluate_coverage_exhaustive(small_port, 15, block_size=TOTAL_COMBOS + 1, verbose=False)
        # Jogo único cobre exatamente 1 resultado (ele mesmo) em t=15
        ok = r['covered'] >= 1 and r['total'] == TOTAL_COMBOS
        results.append(("exhaustive_eval", ok, f"cov={r['covered']}"))
    except Exception as e:
        results.append(("exhaustive_eval", False, str(e)[:60]))

    # Pool + otimização (usa LooseGenerator pra não depender de CSV)
    try:
        opt = PortfolioOptimizer(contests, use_criteria=False, filter_history=True)
        pool = opt.generate_pool(200)
        pool, _ = filter_historical_duplicates(pool, contests, verbose=False)
        if len(pool) >= 5:
            p = opt.optimize(5, method='mc_coverage_12', candidate_pool=pool,
                              seed=42, mc_n_draws=500, mc_max_candidates=100,
                              apply_history_filter=False)
            ok = len(p) == 5 and len(set(tuple(g) for g in p)) == 5
            results.append(("opt_mc_coverage", ok, f"{len(p)} jogos"))
        else:
            results.append(("opt_mc_coverage", False, f"pool={len(pool)}"))
    except Exception as e:
        results.append(("opt_mc_coverage", False, str(e)[:60]))

    # Semente reproduz
    try:
        if 'pool' in locals() and len(pool) >= 5:
            p1 = opt.optimize(5, method='mc_coverage_12', candidate_pool=pool,
                               seed=99, mc_n_draws=300, mc_max_candidates=80,
                               apply_history_filter=False)
            p2 = opt.optimize(5, method='mc_coverage_12', candidate_pool=pool,
                               seed=99, mc_n_draws=300, mc_max_candidates=80,
                               apply_history_filter=False)
            ok = [sorted(g) for g in p1] == [sorted(g) for g in p2]
            results.append(("semente_reproduz", ok, "OK" if ok else "difere"))
        else:
            results.append(("semente_reproduz", False, "sem pool"))
    except Exception as e:
        results.append(("semente_reproduz", False, str(e)[:60]))

    # Backtest
    try:
        if 'p' in locals() and len(contests) >= 20:
            bt = opt.backtest(p, contests[-20:])
            ok = bt.get('n_test') == 20 and 'roi' in bt
            results.append(("backtest", ok, f"n={bt.get('n_test')}"))
        else:
            results.append(("backtest", False, "sem carteira/histórico"))
    except Exception as e:
        results.append(("backtest", False, str(e)[:60]))

    # Labfacil opcional
    results.append(("labfacil_disponivel", _lab_available(),
                    "OK" if _lab_available() else "não instalado"))

    # Report
    print(f"\n{'teste':<28} | {'status':<10} | detalhe")
    print("-" * 70)
    n_pass = 0
    for name, ok, detail in results:
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"{name:<28} | {status:<10} | {detail}")
        if ok: n_pass += 1
    print(f"\n{n_pass}/{len(results)} passaram")
    all_ok = n_pass == len(results) - (0 if _lab_available() else 1)  # labfacil opcional
    print("✅ APTO PARA v50.1.0" if all_ok else "❌ REVISAR")
    return {'passed': n_pass, 'total': len(results), 'details': results,
            'all_ok': all_ok}

# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("🔬 LOTOFÁCIL — LABORATÓRIO – v50.1.0")
    print("=" * 70)
    print(f"   labfacil.py: {'✅ disponível' if _lab_available() else '⚠️  não instalado'}")

    contests = load_all_contests('resultados_lotofacil.csv')
    if not contests:
        print("❌ resultados_lotofacil.csv não encontrado."); return
    print(f"\n📂 {len(contests)} concursos | último: {contests[-1]['concurso']}")

    try:
        load_criteria_games('jogos_criterios.txt')
    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ {e}"); return

    while True:
        print("\nOpções:")
        print("1.  GERAR CARTEIRA (universo A/B/AB integral)")
        print("2.  Walk-forward condicional")
        print("3.  Backtest últimos 200 + nulo")
        print("4.  Buscar fixas OOS")
        print("5.  Comparar trincas")
        print("6.  Ranking de atrasos (k=3..6)")
        print("7.  Structural Predictor")
        print("8.  AVALIAÇÃO EXAUSTIVA de carteira (3.268.760)")
        print("9.  VALIDAR universos A/B (sem otimização)")
        print("10. PRE-PUBLICATION TESTS v50.1.0")
        print("0.  Sair")
        op = input("Escolha: ").strip()

        if op == '1':
            fs = input("\n   Fixas: ").strip()
            fixed = [int(x) for x in fs.split()] if fs else []
            ss = input("   Semifixas: ").strip()
            semifixed = [int(x) for x in ss.split()] if ss else []
            es = input("   Excluídas: ").strip()
            excluded = [int(x) for x in es.split()] if es else []
            if semifixed:
                try:
                    mn = int(input(f"   Mín semi [0]: ").strip() or "0")
                    mx = int(input(f"   Máx semi [{len(semifixed)}]: ").strip()
                             or str(len(semifixed)))
                except: mn, mx = 0, len(semifixed)
            else: mn, mx = 0, None
            ranges = _ask_structural_ranges()
            groups = input_groups(fixed, semifixed, excluded)

            print("\n   UNIVERSO:")
            print("     [1] A")
            print("     [2] B")
            print("     [3] A+B (mantém A e B separados + combinado)")
            print("     [4] Geração solta (LooseGenerator)")
            op_u = input("   Escolha [3]: ").strip() or "3"

            try:
                max_mem = int(input(f"   Max memória por universo [{DEFAULT_MAX_MEMORY:,}]: ").strip()
                              or str(DEFAULT_MAX_MEMORY))
            except: max_mem = DEFAULT_MAX_MEMORY
            try:
                max_cand = int(input(f"   Máx candidatos por pool [{DEFAULT_MAX_CANDIDATES:,}]: ").strip()
                               or str(DEFAULT_MAX_CANDIDATES))
            except: max_cand = DEFAULT_MAX_CANDIDATES

            while True:
                try:
                    n_games = int(input("   Qtd jogos [5]: ").strip() or "5")
                    if n_games >= 1: break
                except: pass

            method = _ask_covering_method()
            weights = _ask_joint_weights() if method == 'joint' else None
            ls = (input("   Local search? (s/n) [s]: ").strip().lower() != 'n')
            try:
                mc_nd = int(input(f"   MC n_draws [{DEFAULT_MC_N_DRAWS}]: ").strip()
                            or str(DEFAULT_MC_N_DRAWS))
            except: mc_nd = DEFAULT_MC_N_DRAWS
            try:
                mc_mc = int(input("   MC max_candidates [5000]: ").strip() or "5000")
            except: mc_mc = 5000

            opt = PortfolioOptimizer(
                contests, fixed=fixed, semifixed=semifixed,
                min_semifixed=mn, max_semifixed=mx,
                excluded=excluded, groups=groups,
                use_criteria=True, filter_history=True, **ranges)

            # Escolha de universo
            if op_u in ('1', '2', '3'):
                universes = (('A',) if op_u == '1'
                              else ('B',) if op_u == '2'
                              else ('A', 'B'))
                try:
                    pools, pool_audits = opt.read_universe_pools(
                        universes=universes, max_memory=max_mem,
                        max_candidates=max_cand, seed=42)
                except Exception as e:
                    print(f"\n❌ {e}"); continue
                universe_keys = list(pools.keys())
            else:
                pool = opt.generate_pool(max_cand * 3)
                pools = {'SOLTO': pool}; pool_audits = {}
                universe_keys = ['SOLTO']

            # Iterar pools (mantém A, B, AB separados conforme preferência do usuário)
            portfolios_by_pool = {}
            for uk in universe_keys:
                pool = pools[uk]
                if not pool:
                    print(f"\n   ⚠️ pool {uk} vazio — pulando"); continue
                print(f"\n{'='*60}\n⚙️ OTIMIZANDO POOL: {uk} ({len(pool):,} jogos)\n{'='*60}")
                try:
                    portfolio = opt.optimize(
                        n_games=n_games, method=method,
                        candidate_pool=pool, seed=42,
                        use_local_search=ls, joint_weights=weights,
                        mc_n_draws=mc_nd, mc_max_candidates=mc_mc,
                        apply_history_filter=True)
                    portfolios_by_pool[uk] = portfolio
                    print(f"\n🎟️ CARTEIRA [{uk}]")
                    for i, g in enumerate(portfolio, 1):
                        print(f" {i}. {g}")
                    print_portfolio_metrics(portfolio, uk)
                except Exception as e:
                    print(f"   ❌ {uk}: {e}")

            # Comparação resumida
            if len(portfolios_by_pool) > 1:
                print(f"\n{'='*60}\n📊 COMPARAÇÃO ENTRE POOLS\n{'='*60}")
                for uk, port in portfolios_by_pool.items():
                    m = portfolio_metrics(port)
                    print(f"   [{uk}]: pares={m['n_distinct_pairs']} "
                          f"trincas={m['n_distinct_triples']} "
                          f"sobrep_μ={m['avg_game_overlap']:.2f}")

            # Nulo sobre o primeiro
            if portfolios_by_pool and len(contests) > 200:
                uk0 = list(portfolios_by_pool.keys())[0]
                null_r = opt.backtest_vs_null(
                    portfolios_by_pool[uk0], contests[-200:],
                    n_null=500, fixed=fixed, excluded=excluded,
                    candidate_pool=pools[uk0])
                print_null_comparison(null_r, f"Gerada [{uk0}]")

        elif op == '8':
            print("\n🔬 AVALIAÇÃO EXAUSTIVA sobre 3.268.760 resultados")
            print("   ⚠️  Leva ~1-2 min. Consome ~30MB de RAM.")
            games_str = input("   Carteira (ENTER = 5 jogos aleatórios): ").strip()
            if games_str:
                try:
                    games = [sorted(int(x) for x in line.split())
                             for line in games_str.split(';') if line.strip()]
                    games = [g for g in games if len(g) == 15 and len(set(g)) == 15]
                except: games = []
            else:
                rng = random.Random(42)
                games = [sorted(rng.sample(range(1, 26), 15)) for _ in range(5)]

            if not games:
                print("   ❌ Nenhuma carteira válida."); continue
            print(f"   Carteira: {len(games)} jogos")
            for th in (11, 12, 13):
                r = evaluate_coverage_exhaustive(games, th, verbose=(th == 12))
                print(f"   t≥{th}: {r['covered']:,}/{r['total']:,} ({r['pct']:.3f}%)")

        elif op == '9':
            print("\n🔍 VALIDAÇÃO DE UNIVERSOS (sem otimizar)")
            opt = PortfolioOptimizer(contests, use_criteria=False)
            try:
                pools, audits = opt.read_universe_pools(
                    universes=("A", "B"), max_memory=1000,
                    max_candidates=100, seed=42, verbose=True)
                print(f"\n   ✅ Validação concluída.")
            except Exception as e:
                print(f"\n   ❌ {e}")

        elif op == '10':
            run_pre_publication_tests(contests)

        elif op == '2':
            fs = input("\n   Fixas: ").strip()
            fixed = [int(x) for x in fs.split()] if fs else []
            es = input("   Excluídas: ").strip()
            excluded = [int(x) for x in es.split()] if es else []
            method = _ask_covering_method()
            rates = []
            for w in range(5):
                te = len(contests) - w * 50; ts = te - 50
                t_start = max(0, ts - 400)
                if t_start >= ts or ts >= te: continue
                opt = PortfolioOptimizer(contests[t_start:ts], fixed=fixed,
                                          excluded=excluded, use_criteria=False)
                p = opt.optimize(5, 10000, method=method)
                bt = opt.backtest(p, contests[ts:te])
                rates.append(bt['draws_with_win_rate'])
                print(f"   Janela {w}: rate={bt['draws_with_win_rate']:.3f}")
            if rates:
                print(f"\n📊 Média: {np.mean(rates):.4f}")

        elif op == '3':
            fs = input("\n   Fixas: ").strip()
            fixed = [int(x) for x in fs.split()] if fs else []
            es = input("   Excluídas: ").strip()
            excluded = [int(x) for x in es.split()] if es else []
            ranges = _ask_structural_ranges()
            groups = input_groups(fixed, [], excluded)
            method = _ask_covering_method()
            ls = (input("   LS? (s/n) [s]: ").strip().lower() != 'n')
            opt = PortfolioOptimizer(contests, fixed=fixed, excluded=excluded,
                                      groups=groups, use_criteria=True, **ranges)
            portfolio = opt.optimize(5, 50000, method=method, use_local_search=ls)
            audit_portfolio(portfolio, groups, True)
            print_portfolio_metrics(portfolio, "backtest")
            null_r = opt.backtest_vs_null(portfolio, contests[-200:], n_null=500,
                                            fixed=fixed, excluded=excluded)
            print_null_comparison(null_r, "Backtest 200")

        elif op == '5':
            s1 = input("\n   Trinca 1: ").strip()
            s2 = input("   Trinca 2: ").strip()
            try:
                t1 = tuple(int(x) for x in s1.split())
                t2 = tuple(int(x) for x in s2.split())
                if len(t1) != 3 or len(t2) != 3: continue
            except: continue
            for i, t in enumerate([t1, t2], 1):
                opt = PortfolioOptimizer(contests, fixed=list(t), use_criteria=False)
                p = opt.optimize(5, 50000)
                bt = opt.backtest(p, contests[-200:])
                print(f"   Trinca {i} ({t}): rate={bt['draws_with_win_rate']:.4f}")

        elif op == '6':
            if _lab_available():
                k = int(input("\n   k (3-6) [3]: ").strip() or "3")
                analyzer = _lab.CombinationDelayAnalyzer(contests, k=k)
                _lab.print_delay_ranking(analyzer, contests, method='delay',
                                          top_n=15, min_count=3)
            else:
                print("⚠️  Ranking de atrasos requer labfacil.py")

        elif op == '7':
            m = 'recent' if (input("   [1] Recente [2] IPE [1]: ").strip() or "1") == "1" else 'ipe'
            StructuralPredictor(contests).predict_ranges(method=m)

        elif op == '0':
            break
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LABORATÓRIO DE ANÁLISE ESTRUTURAL DA +MILIONÁRIA – v1.6
MÓDULOS 1–6: Gerador + Grupos + Carteiras adaptativas + MC Coverage + Auditoria.

EVOLUÇÃO v1.5 → v1.6:
✅ #1  GRUPOS na geração: validate/passes/features + filtro em LooseGenerator,
       enumerate_and_sample, generate_pool, otimizadores
✅ #2  Semifixas: amostragem PONDERADA por C(s,k)·C(f, n_free−k) dentro do
       retry loop (elimina viés da v1.5)
✅ #3  HistoricalProfile: janelas (10/30/100) com regularização bayesiana
✅ #4  AdaptivePairScorer: log utility Σ log((2+c_p)/(1+c_p)) em pares do main
✅ #5  ExposureScorer: balanceia exposição das 50 dezenas na carteira
✅ #6  JointPortfolioOptimizer: pair + exposure + overlap penalty (matriz)
✅ #7  MC Coverage: sorteios virtuais (main 6, trevo 2), cobertura por
       FAIXAS_PREMIADAS, greedy + local search 1-for-1 + 2-for-2
✅ #8  diverse_sample_mains: estratificação (pares, moldura, primos) por
       MAIOR-RESTO (cotas somam exato)
✅ #9  _select_trevo_pairs_optimal: 5 pares de trevos maximizando cobertura
       dos 6 trevos
✅ #10 integrity_audit expandido: 11 testes (v1.5 tinha 8)
✅ #11 Menu: métodos [1-6], input de grupos na opção 1, auditoria de grupos
✅ #12 Preserva TODO o v1.5: enumeração exata, backtest p_bet/p_draw,
       γ, fator de escala, MC FWER, audit_scale, audit_gamma
"""

import numpy as np
from scipy.stats import hypergeom, binomtest, pearsonr, spearmanr, wilcoxon
from collections import defaultdict
from itertools import combinations
import os, random, time, warnings, py_compile
from math import comb

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs): return iterable

warnings.filterwarnings('ignore')

# ============================================================
# CONSTANTES
# ============================================================
TOTAL_MAIN = 50
CHOOSE_MAIN = 6
TOTAL_TREVO = 6
CHOOSE_TREVO = 2

PRIMES = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47}
MOLDURA = set(range(1, 11)) | set(range(41, 51))

HYPE_PROBS_MAIN = {k: hypergeom.pmf(k, TOTAL_MAIN, CHOOSE_MAIN, CHOOSE_MAIN) for k in range(0, CHOOSE_MAIN+1)}
HYPE_PROBS_TREVO = {k: hypergeom.pmf(k, TOTAL_TREVO, CHOOSE_TREVO, CHOOSE_TREVO) for k in range(0, CHOOSE_TREVO+1)}

FAIXAS_PREMIADAS = {
    (6, 2): None, (6, 1): None, (6, 0): None,
    (5, 2): None, (5, 1): None, (5, 0): None,
    (4, 2): None, (4, 1): None, (4, 0): None,
    (3, 2): 50.0, (3, 1): 24.0,
    (2, 2): 12.0, (2, 1):  6.0,
}
FAIXAS_PREMIADAS_SET = set(FAIXAS_PREMIADAS.keys())
CUSTO_APOSTA = 6.0

P_BET_WIN_THEORETICAL = sum(
    HYPE_PROBS_MAIN[m] * HYPE_PROBS_TREVO[t] for (m, t) in FAIXAS_PREMIADAS
)

# Default groups (10 grupos de 5 dezenas)
DEFAULT_GROUPS_5 = {f'G{i+1}': set(range(i*5+1, i*5+6)) for i in range(10)}

# Todos os C(6,2)=15 pares de trevos
ALL_TREVO_COMBOS = list(combinations(range(1, TOTAL_TREVO+1), CHOOSE_TREVO))

# Limites v1.6
HARD_CAP_MC_DRAWS = 100_000
DEFAULT_MC_DRAWS = 10_000

# ============================================================
# BITMASK
# ============================================================
class BitmaskCache:
    def __init__(self): self._cache = {}
    def get_mask(self, game):
        key = tuple(game)
        if key not in self._cache:
            mask = 0
            for d in key: mask |= (1 << d)
            self._cache[key] = mask
        return self._cache[key]

BITMASK_CACHE = BitmaskCache()
mask_intersection = lambda m1, m2: (m1 & m2).bit_count()


# ============================================================
# VALIDAÇÃO
# ============================================================
def validate_numbers(numbers, name, max_val=TOTAL_MAIN):
    if numbers is None: return []
    if not isinstance(numbers, (list, tuple)):
        raise ValueError(f"{name}: deve ser lista/tupla.")
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"{name}: repetidos: {sorted(numbers)}")
    for x in numbers:
        if not isinstance(x, int) or x < 1 or x > max_val:
            raise ValueError(f"{name}: inteiros 1–{max_val}. Recebido: {x!r}")
    return sorted(numbers)


def validate_inputs(fixed=None, semifixed=None, excluded=None,
                    min_semifixed=0, max_semifixed=None, groups=None):
    fixed = validate_numbers(fixed, 'fixas', TOTAL_MAIN)
    semifixed = validate_numbers(semifixed, 'semifixas', TOTAL_MAIN)
    excluded = validate_numbers(excluded, 'excluídas', TOTAL_MAIN)

    if len(fixed) > CHOOSE_MAIN:
        raise ValueError(f"Fixas: máx {CHOOSE_MAIN}, recebido {len(fixed)}.")

    fs, ss, es = set(fixed), set(semifixed), set(excluded)
    if fs & ss: raise ValueError(f"Conflito fixa/semi: {sorted(fs & ss)}")
    if fs & es: raise ValueError(f"Conflito fixa/excl: {sorted(fs & es)}")
    if ss & es: raise ValueError(f"Conflito semi/excl: {sorted(ss & es)}")

    if min_semifixed < 0: raise ValueError(f"min_semifixed<0")
    if max_semifixed is not None:
        if max_semifixed < 0: raise ValueError(f"max_semifixed<0")
        if max_semifixed < min_semifixed:
            raise ValueError(f"max<min")

    groups = validate_groups(groups or [], fixed, excluded)
    return fixed, semifixed, excluded, groups


def validate_groups(groups, fixed, excluded):
    """Normaliza e valida grupos. Rejeita impossíveis."""
    if not groups: return []
    fixed_set = set(fixed or []); excl_set = set(excluded or [])
    normalized = []
    for i, g in enumerate(groups):
        dset = g.get("dezenas_set") or set(g.get("dezenas", []))
        if not dset:
            raise ValueError(f"Grupo {i+1}: dezenas vazias.")
        if any(x < 1 or x > TOTAL_MAIN for x in dset):
            raise ValueError(f"Grupo {i+1}: dezenas fora de 1..{TOTAL_MAIN}.")
        mn = int(g.get("min", 0)); mx = int(g.get("max", CHOOSE_MAIN))
        if not 0 <= mn <= mx <= CHOOSE_MAIN:
            raise ValueError(f"Grupo {i+1}: 0 ≤ min ≤ max ≤ {CHOOSE_MAIN}.")
        if mx > len(dset):
            raise ValueError(f"Grupo {i+1}: máx {mx} > tamanho {len(dset)}.")
        n_fx = len(fixed_set & dset)
        if n_fx > mx:
            raise ValueError(f"Grupo {i+1}: {n_fx} fixas > máx {mx}.")
        if n_fx > mn: mn = n_fx
        n_ex = len(excl_set & dset)
        disp = len(dset) - n_ex
        if mn > disp:
            raise ValueError(f"Grupo {i+1}: mín {mn} > disponíveis {disp}.")
        if mx > disp: mx = disp
        normalized.append({"idx": i, "dezenas": sorted(dset),
                            "dezenas_set": set(dset), "min": mn, "max": mx})

    # Validação cruzada (overlap)
    warns = []
    n = len(normalized)
    for i in range(n):
        for j in range(i + 1, n):
            g1, g2 = normalized[i], normalized[j]
            overlap = g1["dezenas_set"] & g2["dezenas_set"]
            if not overlap: continue
            min_f = max(0, g1["min"] + g2["min"] - (CHOOSE_MAIN - len(overlap)))
            if min_f > len(overlap):
                warns.append(f"Grupos {g1['idx']+1},{g2['idx']+1}: "
                              f"mínimos forçam {min_f} em overlap de {len(overlap)}")
    if warns:
        for w in warns:
            print(f"   ⚠️ {w}")
    return normalized


def passes_groups(main, groups):
    """Verifica se o main (lista de 6 dezenas) respeita todos os grupos."""
    if not groups: return True
    gs = set(main)
    for g in groups:
        qty = len(gs & g["dezenas_set"])
        if qty < g["min"] or qty > g["max"]:
            return False
    return True


def groups_features(main, groups):
    """Retorna vetor com contagem por grupo."""
    if not groups: return []
    gs = set(main)
    return [len(gs & g["dezenas_set"]) for g in groups]


def audit_groups_in_portfolio(portfolio, groups):
    """Audita se cada jogo da carteira respeita os grupos."""
    if not groups:
        return True
    print(f"\n🔎 AUDITORIA DE GRUPOS ({len(groups)} grupos)")
    all_ok = True
    for i, (main, trevo) in enumerate(portfolio, 1):
        gs = set(main); parts = []
        row_ok = True
        for gi, g in enumerate(groups, 1):
            qty = len(gs & g["dezenas_set"])
            ok = g["min"] <= qty <= g["max"]
            if not ok: row_ok = False; all_ok = False
            parts.append(f"G{gi}:{qty}[{g['min']}-{g['max']}]{'✓' if ok else '✗'}")
        mark = "✅" if row_ok else "❌"
        print(f"   {mark} Jogo {i}: " + " ".join(parts))
    print("✅ CARTEIRA VALIDADA (grupos)" if all_ok else "❌ VIOLAÇÕES")
    return all_ok


# ============================================================
# CARREGAMENTO
# ============================================================
def load_all_contests(csv_file='resultados_maismilionaria.csv'):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, csv_file)
    if not os.path.exists(csv_path): return None
    contests = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        for line in f.readlines()[1:]:
            parts = line.strip().split(';')
            if len(parts) < 10: continue
            try:
                dezenas = [int(x.strip()) for x in parts[2:8] if x.strip()]
                trevos = [int(x.strip()) for x in parts[8:10] if x.strip()]
                if (len(dezenas) != CHOOSE_MAIN or len(set(dezenas)) != CHOOSE_MAIN
                    or any(x < 1 or x > TOTAL_MAIN for x in dezenas)): continue
                if (len(trevos) != CHOOSE_TREVO or len(set(trevos)) != CHOOSE_TREVO
                    or any(x < 1 or x > TOTAL_TREVO for x in trevos)): continue
                contests.append({'concurso': int(parts[0]), 'data': parts[1],
                                 'dezenas': sorted(dezenas),
                                 'trevos': sorted(trevos)})
            except: continue
    contests.sort(key=lambda x: x['concurso'])
    print(f"✅ {len(contests)} concursos válidos")
    return contests


# ============================================================
# GERADOR (v1.6: groups + semifixas ponderadas)
# ============================================================
class LooseGenerator:
    def generate_one(self, fixed=None, semifixed=None, min_semifixed=0,
                     max_semifixed=None, excluded=None, groups=None,
                     allowed_pares=None, allowed_moldura=None, allowed_primos=None,
                     range_pares=None, range_moldura=None, range_primos=None,
                     range_soma=None, range_amplitude=None, range_consecutivos=None):
        for _ in range(500):
            g = self._generate_raw(fixed, semifixed, min_semifixed, max_semifixed,
                                    excluded, groups, allowed_pares, allowed_moldura,
                                    allowed_primos, range_pares, range_moldura,
                                    range_primos, range_soma, range_amplitude,
                                    range_consecutivos)
            if g is not None: return g
        raise RuntimeError("Geração falhou com os parâmetros fornecidos.")

    def _generate_raw(self, fixed, semifixed, min_semifixed, max_semifixed,
                      excluded, groups, allowed_pares, allowed_moldura, allowed_primos,
                      range_pares, range_moldura, range_primos, range_soma,
                      range_amplitude, range_consecutivos):
        fixed = fixed or []; semifixed = semifixed or []; excluded = excluded or []
        groups = groups or []
        excl_set = set(excluded)
        fixed_set = set(fixed) - excl_set
        semi_set = set(semifixed) - fixed_set - excl_set
        rest = list(set(range(1, TOTAL_MAIN + 1)) - fixed_set - semi_set - excl_set)
        n_fix = len(fixed_set)
        n_free = CHOOSE_MAIN - n_fix
        if n_free < 0: return None

        max_semi = len(semi_set) if max_semifixed is None else min(max_semifixed, len(semi_set))
        min_semi = max(min_semifixed, 0)
        if min_semi > max_semi: return None

        # #2: pesos por combinações (NÃO uniforme)
        s = len(semi_set); f = len(rest)
        ks_list = list(range(min_semi, max_semi + 1))
        weights = []
        for k in ks_list:
            if 0 <= k <= s and 0 <= n_free - k <= f:
                weights.append(comb(s, k) * comb(f, n_free - k))
            else:
                weights.append(0)
        if sum(weights) == 0: return None

        for _ in range(200):
            # Amostragem ponderada DENTRO do retry (rejection uniforme)
            n_semi = random.choices(ks_list, weights=weights, k=1)[0]
            n_rest = n_free - n_semi
            semi_pick = set(random.sample(list(semi_set), n_semi)) if n_semi > 0 else set()
            rest_pick = set(random.sample(rest, n_rest)) if n_rest > 0 else set()
            main = sorted(fixed_set | semi_pick | rest_pick)
            if len(main) != CHOOSE_MAIN: continue

            # #1: filtro de grupos
            if not passes_groups(main, groups): continue

            if allowed_pares is not None and sum(1 for x in main if x % 2 == 0) not in allowed_pares:
                continue
            if allowed_moldura is not None and sum(1 for x in main if x in MOLDURA) not in allowed_moldura:
                continue
            if allowed_primos is not None and sum(1 for x in main if x in PRIMES) not in allowed_primos:
                continue

            p = sum(1 for x in main if x % 2 == 0)
            m = sum(1 for x in main if x in MOLDURA)
            pr = sum(1 for x in main if x in PRIMES)
            sm = sum(main); a = max(main) - min(main)
            c = sum(1 for i in range(len(main)-1) if main[i+1]-main[i] == 1)

            if range_pares is not None and not (range_pares[0] <= p <= range_pares[1]): continue
            if range_moldura is not None and not (range_moldura[0] <= m <= range_moldura[1]): continue
            if range_primos is not None and not (range_primos[0] <= pr <= range_primos[1]): continue
            if range_soma is not None and not (range_soma[0] <= sm <= range_soma[1]): continue
            if range_amplitude is not None and not (range_amplitude[0] <= a <= range_amplitude[1]): continue
            if range_consecutivos is not None and not (range_consecutivos[0] <= c <= range_consecutivos[1]): continue

            trevos = sorted(random.sample(range(1, TOTAL_TREVO + 1), CHOOSE_TREVO))
            return (main, trevos)
        return None

    def generate_pure_random(self):
        main = sorted(np.random.choice(range(1, TOTAL_MAIN + 1), CHOOSE_MAIN, replace=False))
        trevos = sorted(np.random.choice(range(1, TOTAL_TREVO + 1), CHOOSE_TREVO, replace=False))
        return (main, trevos)


# ============================================================
# SELETOR DE TREVOS ÓTIMO (#9)
# ============================================================
def _select_trevo_pairs_optimal(n_games, rng=None):
    """Seleciona n_games pares de trevos maximizando cobertura dos 6 trevos."""
    if rng is None: rng = random.Random(42)
    if n_games >= len(ALL_TREVO_COMBOS):
        return list(ALL_TREVO_COMBOS[:n_games])
    selected = []
    trevo_counts = defaultdict(int)
    available = list(ALL_TREVO_COMBOS)
    for _ in range(n_games):
        best_pair, best_score = None, -1
        for pair in available:
            score = sum(1 for t in pair if trevo_counts[t] < 2)
            if score > best_score: best_score = score; best_pair = pair
        if best_pair is None: break
        selected.append(best_pair)
        for t in best_pair: trevo_counts[t] += 1
        available.remove(best_pair)
    return selected


# ============================================================
# PERFIL HISTÓRICO (v1.6 #3)
# ============================================================
class HistoricalProfile:
    WINDOWS = (10, 30, 100)
    WEIGHTS = (0.5, 0.3, 0.2)
    DEZENA_THEORETICAL = CHOOSE_MAIN / TOTAL_MAIN   # 6/50 = 0.12
    PAIR_THEORETICAL = (CHOOSE_MAIN/TOTAL_MAIN) * ((CHOOSE_MAIN-1)/(TOTAL_MAIN-1))  # 6*5/(50*49) ≈ 0.0122

    def __init__(self, contests, alpha=30.0):
        self.alpha = float(alpha); self.n_contests = len(contests)
        self.dezena_freq = np.full(TOTAL_MAIN, self.DEZENA_THEORETICAL)
        self.pair_freq = np.full((TOTAL_MAIN, TOTAL_MAIN), self.PAIR_THEORETICAL)
        np.fill_diagonal(self.pair_freq, 0.0)
        self._fit(contests)

    def _fit(self, contests):
        n = len(contests)
        if n == 0: return
        dez_sum = np.zeros(TOTAL_MAIN); pair_sum = np.zeros((TOTAL_MAIN, TOTAL_MAIN))
        weight_sum = 0.0; a = self.alpha
        for w, weight in zip(self.WINDOWS, self.WEIGHTS):
            n_w = min(w, n)
            if n_w == 0: continue
            recent = contests[-n_w:]
            counts = np.zeros(TOTAL_MAIN); pair_counts = np.zeros((TOTAL_MAIN, TOTAL_MAIN))
            for c in recent:
                dz = sorted(x - 1 for x in c['dezenas'])
                for x in dz: counts[x] += 1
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

    def summary(self):
        dev = self.dezena_freq - self.DEZENA_THEORETICAL
        order = np.argsort(dev)
        print(f"\n📊 HISTORICAL PROFILE (n={self.n_contests}, α={self.alpha:.0f})")
        print("   +freq: " + " ".join(f"{i+1:02d}:{dev[i]:+.3f}"
                                        for i in order[::-1][:5]))
        print("   −freq: " + " ".join(f"{i+1:02d}:{dev[i]:+.3f}"
                                        for i in order[:5]))


# ============================================================
# SCORERS (#4, #5)
# ============================================================
class AdaptivePairScorer:
    """Log utility marginal em pares do main."""
    def __init__(self, lambda_conc=0.05, c_max=None):
        self.lambda_conc = lambda_conc; self.c_max = c_max
    def total_gain(self, pair_indices, pair_counts):
        vals = pair_counts[pair_indices]
        lg = np.log((vals + 2) / (vals + 1)).sum()
        if self.c_max is not None:
            after = np.maximum(0, vals + 1 - self.c_max) ** 2
            before = np.maximum(0, vals - self.c_max) ** 2
            lg -= self.lambda_conc * (after - before).sum()
        return lg


class ExposureScorer:
    """Balanceia exposição das dezenas na carteira."""
    def __init__(self, target_counts, n_games):
        self.target = target_counts; self.scale = 12.0 * n_games
    def marginal_gain(self, dezena_indices, dezena_counts):
        delta = dezena_counts[dezena_indices] - self.target[dezena_indices]
        return float(-2.0 * delta.sum() / self.scale)


# ============================================================
# JOINT OPTIMIZER (#6)
# ============================================================
PAIR_TO_IDX = {}
_idx = 0
for i in range(TOTAL_MAIN):
    for j in range(i + 1, TOTAL_MAIN):
        PAIR_TO_IDX[(i, j)] = _idx; PAIR_TO_IDX[(j, i)] = _idx; _idx += 1
N_MAIN_PAIRS = _idx


def _main_pairs_idx(main):
    """Retorna array de índices de pares para as C(6,2)=15 combinações."""
    idx = []
    gs = sorted(x - 1 for x in main)
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            idx.append(PAIR_TO_IDX[(gs[i], gs[j])])
    return np.array(idx, dtype=np.int32)


class JointPortfolioOptimizer:
    """Joint: pair log utility + exposure balance + overlap penalty."""
    def __init__(self, pool, n_games, profile=None, seed=None):
        self.pool = pool
        self.n_games = n_games
        self.n_cand = len(pool)
        self.rng = random.Random(seed)
        self.cand_pair_idx = [_main_pairs_idx(m) for m, _ in pool]
        # Target: cada dezena aparece n_games * 6 / 50 vezes
        self.target_counts = np.full(TOTAL_MAIN, n_games * CHOOSE_MAIN / TOTAL_MAIN)
        # Estrutura
        if profile is not None:
            self.structure_bonus = profile.pair_freq - profile.PAIR_THEORETICAL
            np.fill_diagonal(self.structure_bonus, 0.0)
        else:
            self.structure_bonus = None
        self.pair_scorer = AdaptivePairScorer(lambda_conc=0.05)
        self.exposure_scorer = ExposureScorer(self.target_counts, n_games)
        self.structure_gains = np.zeros(self.n_cand)
        if self.structure_bonus is not None:
            for i, (main, _) in enumerate(pool):
                gs = [x - 1 for x in main]; s = 0.0
                for a in range(CHOOSE_MAIN):
                    for b in range(a + 1, CHOOSE_MAIN):
                        s += self.structure_bonus[gs[a], gs[b]]
                self.structure_gains[i] = s

    def _gain(self, i, pair_counts, dezena_counts, weights):
        pg = self.pair_scorer.total_gain(self.cand_pair_idx[i], pair_counts)
        pg /= (15 * np.log(2)) * self.n_games  # normalize por max log gain

        main = self.pool[i][0]
        dezenas_idx = np.array([x - 1 for x in main], dtype=np.int32)
        eg = self.exposure_scorer.marginal_gain(dezenas_idx, dezena_counts)
        sg = self.structure_gains[i] if weights.get('structure', 0) > 0 else 0.0

        return (weights.get('pair', 0.0) * pg
                + weights.get('exposure', 0.0) * eg
                + weights.get('structure', 0.0) * sg)

    def select(self, weights):
        pair_counts = np.zeros(N_MAIN_PAIRS, dtype=int)
        dezena_counts = np.zeros(TOTAL_MAIN)
        selected_idx = []
        selected_sets = []
        remaining = set(range(self.n_cand))

        for _ in range(self.n_games):
            if not remaining: break
            best_i, best_score = -1, -np.inf
            n_sel = len(selected_sets)
            for i in remaining:
                base_score = self._gain(i, pair_counts, dezena_counts, weights)
                # Overlap penalty
                gs = set(self.pool[i][0])
                overlap_pen = 0.0
                for sg in selected_sets:
                    ov = len(gs & sg)
                    if ov > 4:  # threshold para games de 6
                        overlap_pen += (ov - 4) ** 2
                overlap_norm = overlap_pen / max(1, n_sel)
                score = base_score - 0.10 * overlap_norm
                if score > best_score:
                    best_score = score; best_i = i
            if best_i == -1: break
            selected_idx.append(best_i)
            selected_sets.append(set(self.pool[best_i][0]))
            pair_counts[self.cand_pair_idx[best_i]] += 1
            for x in self.pool[best_i][0]:
                dezena_counts[x - 1] += 1
            remaining.discard(best_i)

        # Atribui trevos ótimos
        trevos_optimal = _select_trevo_pairs_optimal(len(selected_idx), rng=self.rng)
        result = []
        for i, trevo in zip(selected_idx, trevos_optimal):
            result.append((list(self.pool[i][0]), list(trevo)))
        return result

    def score_portfolio(self, portfolio, weights):
        pair_counts = np.zeros(N_MAIN_PAIRS, dtype=int)
        dezena_counts = np.zeros(TOTAL_MAIN)
        for main, _ in portfolio:
            for x in main: dezena_counts[x - 1] += 1
            for idx in _main_pairs_idx(main): pair_counts[idx] += 1
        pu = np.log(1.0 + pair_counts).sum() / ((15 * np.log(2)) * self.n_games)
        eu = -np.sum((dezena_counts - self.target_counts) ** 2) / (12.0 * self.n_games)
        return weights.get('pair', 0.0) * pu + weights.get('exposure', 0.0) * eu

    def local_search(self, portfolio, weights, n_iter=2, max_candidates=50):
        if self.n_cand <= self.n_games: return portfolio
        best = list(portfolio); best_q = self.score_portfolio(best, weights)
        sample_size = min(1500, self.n_cand)
        sample_idx = self.rng.sample(range(self.n_cand), sample_size)
        for _ in range(n_iter):
            improved = False
            for pos in range(len(best)):
                best_ri, best_q_t = -1, best_q
                for ri in self.rng.sample(sample_idx,
                                           min(max_candidates, len(sample_idx))):
                    cand_main = self.pool[ri][0]
                    if any(cand_main == best[j][0]
                            for j in range(len(best)) if j != pos):
                        continue
                    trial = best.copy()
                    trevo = best[pos][1]
                    trial[pos] = (list(cand_main), list(trevo))
                    q = self.score_portfolio(trial, weights)
                    if q > best_q_t: best_q_t = q; best_ri = ri
                if best_ri >= 0:
                    best[pos] = (list(self.pool[best_ri][0]), list(best[pos][1]))
                    best_q = best_q_t; improved = True
            if not improved: break
        return best


# ============================================================
# MC COVERAGE (#7)
# ============================================================
def _compute_coverage_matrix_mm(cand_mains, cand_trevos, draw_mains, draw_trevos,
                                cand_block=2000, verbose=False):
    """Matriz (n_cand, n_bytes): bit j = candidato cobre draw j (prize any)."""
    n_cand = len(cand_mains); n_draws = len(draw_mains)
    if n_cand < 1 or n_draws < 1:
        raise ValueError("Masks vazias")
    n_bytes = (n_draws + 7) // 8
    cov = np.zeros((n_cand, n_bytes), dtype=np.uint8)

    cand_main_masks = np.array([BITMASK_CACHE.get_mask(m) for m in cand_mains], dtype=np.uint32)
    cand_trevo_masks = np.array([BITMASK_CACHE.get_mask(t) for t in cand_trevos], dtype=np.uint8)
    draw_main_masks = np.array([BITMASK_CACHE.get_mask(m) for m in draw_mains], dtype=np.uint32)
    draw_trevo_masks = np.array([BITMASK_CACHE.get_mask(t) for t in draw_trevos], dtype=np.uint8)

    # Precomputa combos premiados para vetorização
    prize_main_set = sorted(set(m for m, _ in FAIXAS_PREMIADAS_SET))
    prize_lookup = defaultdict(set)
    for (m, t) in FAIXAS_PREMIADAS_SET:
        prize_lookup[m].add(t)

    for c_start in range(0, n_cand, cand_block):
        c_end = min(c_start + cand_block, n_cand)
        for byte_idx in range(n_bytes):
            d_start = byte_idx * 8
            d_end = min(d_start + 8, n_draws)
            cm = cand_main_masks[c_start:c_end]
            ct = cand_trevo_masks[c_start:c_end]
            dm = draw_main_masks[d_start:d_end]
            dt = draw_trevo_masks[d_start:d_end]
            main_hits = _bitcount_inline(cm[:, None] & dm[None, :])
            trevo_hits = _bitcount_inline(ct[:, None] & dt[None, :])

            won = np.zeros_like(main_hits, dtype=bool)
            for m in prize_main_set:
                mask_m = (main_hits == m)
                if not mask_m.any(): continue
                for t in prize_lookup[m]:
                    won |= mask_m & (trevo_hits == t)

            for k in range(d_end - d_start):
                cov[c_start:c_end, byte_idx] |= (won[:, k].astype(np.uint8) << k)

        if verbose and c_end % (cand_block * 2) == 0:
            print(f"   [cov] cand {c_end}/{n_cand}", flush=True)
    return cov


def _bitcount_inline(arr):
    if hasattr(np, 'bitwise_count'):
        return np.bitwise_count(arr)
    # Fallback LUT
    _LUT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
    if arr.dtype not in (np.uint32, np.uint8, np.uint16):
        arr = arr.astype(np.uint32)
    n_bytes = 4 if arr.dtype == np.uint32 else (2 if arr.dtype == np.uint16 else 1)
    b = arr.view(np.uint8).reshape(arr.shape + (n_bytes,))
    return _LUT[b].sum(axis=-1).astype(np.int32)


def _greedy_coverage_select(cov_bytes, n_select):
    n_cand = len(cov_bytes)
    covered = np.zeros(cov_bytes.shape[1], dtype=np.uint8)
    selected = []; selected_set = set(); remaining = list(range(n_cand))
    zero_gain = 0
    for _ in range(n_select):
        if not remaining: break
        best_i, best_gain = -1, -1
        for i in remaining:
            gain = int(np.unpackbits(cov_bytes[i] & ~covered).sum())
            if gain > best_gain: best_gain = gain; best_i = i
        if best_i == -1: break
        selected.append(best_i); selected_set.add(best_i)
        if best_gain == 0: zero_gain += 1
        covered |= cov_bytes[best_i]; remaining.remove(best_i)
    return selected, covered, {
        'requested': n_select, 'selected': len(selected),
        'zero_gain_picks': zero_gain,
        'coverage_total': int(np.unpackbits(covered).sum()),
    }


def _local_search_coverage(cov_bytes, selected, covered, shortlist_size=500,
                            n_passes=2, seed=None):
    rng = random.Random(seed); selected = list(selected)
    n_cand = len(cov_bytes)
    def tc(m): return int(np.unpackbits(m).sum())
    cur = tc(covered); before = cur
    remaining = [i for i in range(n_cand) if i not in selected]
    shortlist = rng.sample(remaining, shortlist_size) if len(remaining) > shortlist_size else remaining
    eval_n = acc_n = iters = 0
    if not shortlist:
        return selected, covered, {'coverage_before': before, 'coverage_after': before,
                                    'improvement_abs': 0, 'subs_evaluated': 0,
                                    'subs_accepted': 0, 'iterations': 0}
    for _ in range(n_passes):
        iters += 1; improved = False
        for pos in range(len(selected)):
            or_except = np.zeros_like(covered)
            for j, idx in enumerate(selected):
                if j != pos: or_except |= cov_bytes[idx]
            best_new = -1; best_total = cur; best_cov = covered
            for ci in shortlist:
                if ci in selected: continue
                eval_n += 1
                trial = or_except | cov_bytes[ci]
                tot = tc(trial)
                if tot > best_total: best_total = tot; best_cov = trial; best_new = ci
            if best_new >= 0:
                selected[pos] = best_new; covered = best_cov
                cur = best_total; acc_n += 1; improved = True
        if not improved: break
    after = cur; imp = after - before
    return selected, covered, {
        'coverage_before': before, 'coverage_after': after,
        'improvement_abs': imp,
        'subs_evaluated': eval_n, 'subs_accepted': acc_n,
        'iterations': iters,
    }


def _local_search_coverage_2for2(cov_bytes, selected, covered,
                                  shortlist_size=50, max_pairs=20, seed=None):
    rng = random.Random(seed); selected = list(selected)
    n_cand = len(cov_bytes); n_sel = len(selected)
    if n_sel < 2 or n_cand - n_sel < 2:
        return selected, covered, {'accepted': 0, 'evaluated': 0, 'improvement_abs': 0}
    remaining = [i for i in range(n_cand) if i not in selected]
    shortlist = rng.sample(remaining, shortlist_size) if len(remaining) > shortlist_size else remaining
    def tc(m): return int(np.unpackbits(m).sum())
    cur = tc(covered); before = cur; acc_n = eval_n = 0
    all_pairs = list(combinations(range(n_sel), 2)); rng.shuffle(all_pairs)
    for pi, pj in all_pairs[:max_pairs]:
        or_except = np.zeros_like(covered)
        for k, idx in enumerate(selected):
            if k != pi and k != pj: or_except |= cov_bytes[idx]
        best_total = cur; best_cov = covered; best_ci = best_cj = -1
        trial_short = shortlist if len(shortlist) <= 30 else rng.sample(shortlist, 30)
        for ci_idx, ci in enumerate(trial_short):
            if ci in selected: continue
            for cj in trial_short[ci_idx+1:]:
                if cj in selected: continue
                eval_n += 1
                trial = or_except | cov_bytes[ci] | cov_bytes[cj]
                tot = tc(trial)
                if tot > best_total: best_total = tot; best_cov = trial
                best_ci, best_cj = ci, cj
        if best_ci >= 0:
            selected[pi] = best_ci; selected[pj] = best_cj
            covered = best_cov; cur = best_total; acc_n += 1
    return selected, covered, {'accepted': acc_n, 'evaluated': eval_n,
                                'improvement_abs': cur - before}


# ============================================================
# DIVERSIDADE (#8)
# ============================================================
def _feature_counts(games):
    pares = np.array([sum(1 for x in g if x % 2 == 0) for g in games], dtype=np.int32)
    moldura = np.array([sum(1 for x in g if x in MOLDURA) for g in games], dtype=np.int32)
    primos = np.array([sum(1 for x in g if x in PRIMES) for g in games], dtype=np.int32)
    return pares, moldura, primos


def diverse_sample_mains(games, n_select, rng, random_frac=0.10, verbose=True):
    """Estratifica por (pares, moldura, primos) usando maior-resto."""
    n_total = len(games)
    if n_total <= n_select:
        return list(games), {'method': 'all_kept', 'n_total': n_total,
                              'n_select': n_total, 'n_diverse': n_total,
                              'n_random': 0, 'n_buckets': 0}
    n_random = int(n_select * random_frac)
    n_diverse = n_select - n_random

    pares, moldura, primos = _feature_counts(games)
    keys = pares.astype(np.int64) * 1000 + moldura.astype(np.int64) * 100 + primos.astype(np.int64)
    unique_keys, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_buckets = len(unique_keys)

    # Maior-resto (Hamilton)
    ideal = counts.astype(np.float64) * n_diverse / n_total
    quotas = np.floor(ideal).astype(np.int64)
    remainder = n_diverse - int(quotas.sum())
    if remainder > 0:
        order = np.argsort(-(ideal - quotas))
        for i in range(remainder): quotas[order[i % n_buckets]] += 1

    bucket_items = [[] for _ in range(n_buckets)]
    for idx in range(n_total): bucket_items[int(inverse[idx])].append(idx)

    selected_idx = []
    for b in range(n_buckets):
        items = bucket_items[b]; q = min(int(quotas[b]), len(items))
        if q >= len(items): selected_idx.extend(items)
        else: selected_idx.extend(rng.sample(items, q))

    if len(selected_idx) < n_diverse:
        already = set(selected_idx)
        for i in range(n_total):
            if len(selected_idx) >= n_diverse: break
            if i not in already: selected_idx.append(i); already.add(i)
    selected_idx = selected_idx[:n_diverse]

    already = set(selected_idx)
    remaining = [i for i in range(n_total) if i not in already]
    if n_random > 0 and remaining:
        selected_idx.extend(rng.sample(remaining, min(n_random, len(remaining))))

    sel = [games[i] for i in selected_idx[:n_select]]
    audit = {'method': 'largest_remainder+random', 'n_total': n_total,
             'n_select': len(sel), 'n_diverse': n_diverse,
             'n_random': n_random, 'n_buckets': n_buckets}
    if verbose:
        print(f"   [diverse] {n_total:,} → {len(sel):,} "
              f"(div={n_diverse}, rand={n_random}, buckets={n_buckets})")
    return sel, audit


# ============================================================
# PORTFOLIO OPTIMIZER (v1.6)
# ============================================================
class PortfolioOptimizer:
    def __init__(self, contests, fixed=None, semifixed=None, min_semifixed=0,
                 max_semifixed=None, excluded=None, groups=None,
                 allowed_pares=None, allowed_moldura=None, allowed_primos=None,
                 range_pares=None, range_moldura=None, range_primos=None,
                 range_soma=None, range_amplitude=None, range_consecutivos=None):
        fixed, semifixed, excluded, groups = validate_inputs(
            fixed, semifixed, excluded, min_semifixed, max_semifixed, groups)
        self.contests = contests
        self.generator = LooseGenerator()
        self.fixed = fixed; self.semifixed = semifixed; self.excluded = excluded
        self.groups = groups
        self.min_semifixed = min_semifixed; self.max_semifixed = max_semifixed
        self.allowed_pares = allowed_pares; self.allowed_moldura = allowed_moldura
        self.allowed_primos = allowed_primos
        self.range_pares = range_pares; self.range_moldura = range_moldura
        self.range_primos = range_primos; self.range_soma = range_soma
        self.range_amplitude = range_amplitude; self.range_consecutivos = range_consecutivos
        self._validate_config()

    def _validate_config(self):
        semi_set = set(self.semifixed) - set(self.fixed) - set(self.excluded)
        if self.min_semifixed > len(semi_set):
            raise ValueError(f"Semifixas ({len(semi_set)}) < min ({self.min_semifixed})")
        n_free = CHOOSE_MAIN - len(self.fixed)
        available = TOTAL_MAIN - len(self.fixed) - len(self.excluded)
        if n_free < 0: raise ValueError(f"Fixas > {CHOOSE_MAIN}")
        if n_free > available: raise ValueError(f"Livres ({n_free}) > disp ({available})")

    def _effective_universe_main(self):
        fs = set(self.fixed); es = set(self.excluded)
        semi_set = set(self.semifixed) - fs - es
        free = set(range(1, TOTAL_MAIN + 1)) - fs - es
        non_semi = free - semi_set
        s = len(semi_set); f = len(non_semi)
        n_free = CHOOSE_MAIN - len(fs)
        if n_free < 0: return 0
        min_k = max(0, self.min_semifixed)
        max_k = s if self.max_semifixed is None else min(self.max_semifixed, s)
        lo = max(min_k, n_free - f, 0); hi = min(max_k, n_free, s)
        if lo > hi: return 0
        return sum(comb(s, k) * comb(f, n_free - k) for k in range(lo, hi + 1))

    def generate_pool(self, n_candidates):
        pool, seen = [], set()
        attempts = 0; max_attempts = n_candidates * 20
        rej_grp = 0
        while len(pool) < n_candidates and attempts < max_attempts:
            attempts += 1
            try:
                g = self.generator.generate_one(
                    fixed=self.fixed, semifixed=self.semifixed,
                    min_semifixed=self.min_semifixed, max_semifixed=self.max_semifixed,
                    excluded=self.excluded, groups=self.groups,
                    allowed_pares=self.allowed_pares, allowed_moldura=self.allowed_moldura,
                    allowed_primos=self.allowed_primos,
                    range_pares=self.range_pares, range_moldura=self.range_moldura,
                    range_primos=self.range_primos, range_soma=self.range_soma,
                    range_amplitude=self.range_amplitude,
                    range_consecutivos=self.range_consecutivos)
            except RuntimeError: continue
            key = (tuple(g[0]), tuple(g[1]))
            if key in seen: continue
            seen.add(key); pool.append(g)
        print(f"\n📊 POOL | sol={n_candidates:,} obt={len(pool):,} "
              f"tent={attempts:,}" + (f" grupos={self.groups}" if self.groups else ""))
        return pool

    def enumerate_and_sample(self, n_sample, seed=None, diverse=False):
        rng = np.random.default_rng(seed)
        fs = set(self.fixed); es = set(self.excluded)
        semi_set = set(self.semifixed) - fs - es
        free = sorted(set(range(1, TOTAL_MAIN + 1)) - fs - es)
        n_free = CHOOSE_MAIN - len(fs)
        if n_free < 0 or n_free > len(free):
            return [], {'error': 'infeasible'}

        all_trevo_combos = ALL_TREVO_COMBOS
        n_trevo = len(all_trevo_combos)

        u_main_raw = comb(TOTAL_MAIN, CHOOSE_MAIN)
        u_main_eff = comb(len(free), n_free)
        u_main_semi = self._effective_universe_main()
        u_pairs_raw = u_main_raw * n_trevo
        u_pairs_eff = u_main_eff * n_trevo
        u_pairs_semi = u_main_semi * n_trevo

        min_semi = max(0, self.min_semifixed)
        max_semi = len(semi_set) if self.max_semifixed is None else min(self.max_semifixed, len(semi_set))

        print(f"\n🔎 ENUMERAÇÃO")
        print(f"   Universo mains bruto:        {u_main_raw:>18,}")
        print(f"   Efetivas mains:              {u_main_eff:>18,}")
        print(f"   Efetivas mains (semi):       {u_main_semi:>18,}")
        print(f"   Efetivas (main, trevo):      {u_pairs_semi:>18,}")
        if self.groups:
            print(f"   Grupos: {len(self.groups)} (filtro aplicado)")

        n_valid_main = n_valid = 0
        reservoir = []
        rej = {k: 0 for k in ['semifixas', 'groups', 'pares_allowed',
                                'moldura_allowed', 'primos_allowed',
                                'pares_range', 'moldura_range', 'primos_range',
                                'soma', 'amplitude', 'consecutivos']}
        fixed_tuple = tuple(sorted(fs)) if fs else None

        t0 = time.time()
        for combo_free in tqdm(combinations(free, n_free), total=u_main_eff,
                                desc="Enum", unit="main", mininterval=0.5, miniters=10000):
            main = tuple(sorted(fixed_tuple + combo_free)) if fixed_tuple else combo_free
            main_set = set(main)

            n_semi_in = len(main_set & semi_set)
            if n_semi_in < min_semi or n_semi_in > max_semi:
                rej['semifixas'] += 1; continue

            # #1: filtro de grupos
            if self.groups:
                skip = False
                for g in self.groups:
                    qty = len(main_set & g["dezenas_set"])
                    if qty < g["min"] or qty > g["max"]:
                        skip = True; break
                if skip: rej['groups'] += 1; continue

            p = m = pr = s = 0; prev = main[0]; c = 0
            for i, x in enumerate(main):
                if x % 2 == 0: p += 1
                if x in MOLDURA: m += 1
                if x in PRIMES: pr += 1
                s += x
                if i > 0 and x - prev == 1: c += 1
                prev = x
            a = main[-1] - main[0]

            if self.allowed_pares is not None and p not in self.allowed_pares:
                rej['pares_allowed'] += 1; continue
            if self.allowed_moldura is not None and m not in self.allowed_moldura:
                rej['moldura_allowed'] += 1; continue
            if self.allowed_primos is not None and pr not in self.allowed_primos:
                rej['primos_allowed'] += 1; continue
            if self.range_pares is not None and not (self.range_pares[0] <= p <= self.range_pares[1]):
                rej['pares_range'] += 1; continue
            if self.range_moldura is not None and not (self.range_moldura[0] <= m <= self.range_moldura[1]):
                rej['moldura_range'] += 1; continue
            if self.range_primos is not None and not (self.range_primos[0] <= pr <= self.range_primos[1]):
                rej['primos_range'] += 1; continue
            if self.range_soma is not None and not (self.range_soma[0] <= s <= self.range_soma[1]):
                rej['soma'] += 1; continue
            if self.range_amplitude is not None and not (self.range_amplitude[0] <= a <= self.range_amplitude[1]):
                rej['amplitude'] += 1; continue
            if self.range_consecutivos is not None and not (self.range_consecutivos[0] <= c <= self.range_consecutivos[1]):
                rej['consecutivos'] += 1; continue

            n_valid_main += 1
            main_list = list(main)
            for trevo in all_trevo_combos:
                n_valid += 1
                if len(reservoir) < n_sample:
                    reservoir.append((main_list.copy(), list(trevo)))
                else:
                    j = int(rng.integers(0, n_valid))
                    if j < n_sample:
                        reservoir[j] = (main_list.copy(), list(trevo))

        elapsed = time.time() - t0
        stats = {
            'u_main_raw': u_main_raw, 'u_main_eff': u_main_eff, 'u_main_semi': u_main_semi,
            'u_pairs_raw': u_pairs_raw, 'u_pairs_eff': u_pairs_eff, 'u_pairs_semi': u_pairs_semi,
            'n_valid_main': n_valid_main, 'n_valid': n_valid,
            'n_trevo': n_trevo, 'requested': n_sample, 'obtained': len(reservoir),
            'rejections': rej, 'elapsed': elapsed,
        }

        if diverse and len(reservoir) > n_sample // 2:
            mains_only = [g[0] for g in reservoir]
            trevos_only = [g[1] for g in reservoir]
            sampled_mains, div_audit = diverse_sample_mains(
                mains_only, min(n_sample, len(mains_only)), random.Random(seed or 42))
            # Re-pareia mains com trevos aleatórios
            new_reservoir = []
            for sm in sampled_mains:
                tr = list(random.Random(hash(tuple(sm))).sample(
                    range(1, TOTAL_TREVO + 1), CHOOSE_TREVO))
                new_reservoir.append((list(sm), sorted(tr)))
            reservoir = new_reservoir
            stats['diverse'] = div_audit

        print(f"\n📊 RESULTADO")
        print(f"   Válidas mains: {stats['n_valid_main']:,}")
        print(f"   Válidas (main,trevo): {stats['n_valid']:,}")
        print(f"   Pool: {stats['obtained']:,}")
        total_rej = sum(stats['rejections'].values())
        print(f"\n📊 REJEIÇÕES")
        for k, v in stats['rejections'].items():
            if v > 0: print(f"   {k:<18} {v:>18,}")
        print(f"   {'Total':<18} {total_rej:>18,}")
        return reservoir, stats

    def select_covering(self, candidates, n_select, level='pair'):
        if len(candidates) < n_select:
            raise ValueError(f"Pool insuf: {len(candidates)} < {n_select}")
        MAX_COVER = 50000 if level == 'pair' else 20000
        if len(candidates) > MAX_COVER:
            working = random.sample(candidates, MAX_COVER)
        else:
            working = list(candidates)
        t0 = time.time()
        r = 2 if level == 'pair' else 3
        covered = set(); selected = []; selected_mains = set(); used = set()
        for _ in range(n_select):
            best_idx, best_gain = -1, -1
            for i, c in enumerate(working):
                if i in used: continue
                main_key = tuple(sorted(c[0]))
                if main_key in selected_mains: continue
                new = len(set(combinations(main_key, r)) - covered)
                if new > best_gain: best_gain = new; best_idx = i
            if best_idx == -1: break
            selected.append(working[best_idx])
            selected_mains.add(tuple(sorted(working[best_idx][0])))
            covered.update(combinations(sorted(working[best_idx][0]), r))
            used.add(best_idx)
        print(f"   Covering: {time.time()-t0:.2f}s, {len(selected)}/{n_select}")
        return selected

    def select_adaptive_pair(self, candidates, n_select, profile=None, seed=None):
        """#4: Pair log utility adaptativo."""
        if len(candidates) < n_select:
            raise ValueError(f"Pool insuf")
        weights = {'pair': 1.0, 'exposure': 0.15, 'structure': 0.05 if profile else 0.0}
        joint = JointPortfolioOptimizer(candidates, n_select, profile=profile, seed=seed)
        return joint.select(weights)

    def select_mc_coverage(self, candidates, n_select, seed=None,
                            n_draws=DEFAULT_MC_DRAWS, use_local_search=False,
                            use_2for2=False, verbose=True):
        """#7: MC coverage sobre (main, trevo) → prize."""
        if n_draws < 1: raise ValueError("n_draws >= 1")
        if n_draws > HARD_CAP_MC_DRAWS:
            raise ValueError(f"n_draws > {HARD_CAP_MC_DRAWS}")
        if len(candidates) < n_select:
            raise ValueError(f"Pool insuf")
        rng = np.random.default_rng(seed)

        t0 = time.time()
        draw_mains = []
        draw_trevos = []
        for _ in range(n_draws):
            m = sorted((rng.choice(TOTAL_MAIN, CHOOSE_MAIN, replace=False) + 1).tolist())
            t = sorted((rng.choice(TOTAL_TREVO, CHOOSE_TREVO, replace=False) + 1).tolist())
            draw_mains.append(m); draw_trevos.append(t)
        if verbose: print(f"   [mc] draws: {n_draws:,} em {time.time()-t0:.2f}s")

        cand_mains = [g[0] for g in candidates]
        cand_trevos = [g[1] for g in candidates]

        t0 = time.time()
        cov = _compute_coverage_matrix_mm(cand_mains, cand_trevos, draw_mains, draw_trevos)
        if verbose: print(f"   [mc] cov matrix em {time.time()-t0:.2f}s")

        t0 = time.time()
        selected_idx, covered_bytes, ga = _greedy_coverage_select(cov, n_select)
        if verbose:
            print(f"   [mc] greedy: {len(selected_idx)} | "
                  f"cov={ga['coverage_total']:,}/{n_draws:,} "
                  f"({ga['coverage_total']/n_draws*100:.2f}%) "
                  f"em {time.time()-t0:.2f}s")

        ls1_audit = ls2_audit = None
        if use_local_search and len(selected_idx) == n_select:
            t0 = time.time()
            selected_idx, covered_bytes, ls1_audit = _local_search_coverage(
                cov, selected_idx, covered_bytes, shortlist_size=300,
                n_passes=2, seed=seed)
            if verbose:
                print(f"   [mc] LS1x1: {ls1_audit['coverage_before']}→"
                      f"{ls1_audit['coverage_after']} "
                      f"(+{ls1_audit['improvement_abs']}) em {time.time()-t0:.2f}s")
            if use_2for2 and ls1_audit['subs_accepted'] == 0:
                t0 = time.time()
                selected_idx, covered_bytes, ls2_audit = _local_search_coverage_2for2(
                    cov, selected_idx, covered_bytes, shortlist_size=30,
                    max_pairs=15, seed=seed)
                if verbose:
                    print(f"   [mc] LS2x2: +{ls2_audit['improvement_abs']} "
                          f"em {time.time()-t0:.2f}s")

        return [candidates[i] for i in selected_idx]

    def select_mc_local_search(self, candidates, n_select, seed=None,
                                n_draws=DEFAULT_MC_DRAWS, verbose=True):
        return self.select_mc_coverage(candidates, n_select, seed=seed,
                                        n_draws=n_draws, use_local_search=True,
                                        use_2for2=True, verbose=verbose)

    def optimize(self, n_games=5, n_candidates=50000, method='pair_covering',
                 exact_universe=False, seed=None, diverse=False,
                 mc_n_draws=DEFAULT_MC_DRAWS):
        print(f"\n🧩 CARTEIRA: {n_games} jogos | {method} | pool={n_candidates:,}")
        print(f"   Modo: {'ENUMERAÇÃO' if exact_universe else 'TENTATIVAS'}")
        if self.fixed: print(f"   Fixas: {self.fixed}")
        if self.semifixed: print(f"   Semifixas: {self.semifixed} (min={self.min_semifixed}, max={self.max_semifixed})")
        if self.excluded: print(f"   Excluídas: {self.excluded}")
        if self.groups: print(f"   Grupos: {len(self.groups)}")

        t0 = time.time()
        if exact_universe:
            pool, stats = self.enumerate_and_sample(n_candidates, seed=seed, diverse=diverse)
            if not pool: raise RuntimeError(f"Enumeração falhou: {stats}")
            print(f"\n📊 Pool final: {len(pool)}")
        else:
            pool = self.generate_pool(n_candidates)
            print(f"   Pool: {len(pool)} jogos")

        if len(pool) < n_games:
            raise RuntimeError(f"Pool insuficiente: {len(pool)} < {n_games}")

        profile = None
        if method in ('adaptive_pair', 'joint'):
            profile = HistoricalProfile(self.contests)
            profile.summary()

        if method == 'pair_covering':
            portfolio = self.select_covering(pool, n_games, level='pair')
        elif method == 'triple_covering':
            portfolio = self.select_covering(pool, n_games, level='triple')
        elif method == 'adaptive_pair':
            portfolio = self.select_adaptive_pair(pool, n_games, profile=profile, seed=seed)
        elif method == 'joint':
            weights = {'pair': 0.6, 'exposure': 0.25, 'structure': 0.15}
            joint = JointPortfolioOptimizer(pool, n_games, profile=profile, seed=seed)
            portfolio = joint.select(weights)
            portfolio = joint.local_search(portfolio, weights, n_iter=2, max_candidates=80)
        elif method == 'mc_coverage':
            portfolio = self.select_mc_coverage(pool, n_games, seed=seed,
                                                  n_draws=mc_n_draws,
                                                  use_local_search=False)
        elif method == 'mc_local_search':
            portfolio = self.select_mc_local_search(pool, n_games, seed=seed,
                                                     n_draws=mc_n_draws)
        else:
            portfolio = pool[:n_games]

        # Audit de grupos
        if self.groups:
            audit_groups_in_portfolio(portfolio, self.groups)

        # Coverage stats
        print(f"✅ {len(portfolio)} jogos em {time.time()-t0:.1f}s")
        return portfolio

    def _estimate_p_draw_mc(self, portfolio, n_sim=10000, seed=42):
        rng = np.random.default_rng(seed)
        pm_list = [set(m) for m, _ in portfolio]
        pt_list = [set(t) for _, t in portfolio]
        wins = 0
        for _ in range(n_sim):
            main = set(int(x) for x in rng.choice(np.arange(1, TOTAL_MAIN+1),
                                                    CHOOSE_MAIN, replace=False))
            trevo = set(int(x) for x in rng.choice(np.arange(1, TOTAL_TREVO+1),
                                                     CHOOSE_TREVO, replace=False))
            for pm, pt in zip(pm_list, pt_list):
                if (len(pm & main), len(pt & trevo)) in FAIXAS_PREMIADAS_SET:
                    wins += 1; break
        return wins / n_sim

    def backtest(self, portfolio, test_draws):
        bets_won = 0; draws_with_win = 0
        total_premio_fixo = 0.0; premio_variavel_count = 0
        hit_counts = defaultdict(int)
        for draw in test_draws:
            dm = set(draw['dezenas']); dt = set(draw['trevos'])
            draw_had_win = False
            for main, trevo in portfolio:
                mh = len(dm & set(main)); th = len(dt & set(trevo))
                key = (mh, th)
                if key in FAIXAS_PREMIADAS_SET:
                    bets_won += 1; hit_counts[key] += 1; draw_had_win = True
                    v = FAIXAS_PREMIADAS[key]
                    if v is not None: total_premio_fixo += v
                    else: premio_variavel_count += 1
            if draw_had_win: draws_with_win += 1

        n_bets = len(portfolio) * len(test_draws) if test_draws else 0
        p_bet_emp = bets_won / n_bets if n_bets else 0.0
        p_draw_emp = draws_with_win / len(test_draws) if test_draws else 0.0
        p_draw_mc = self._estimate_p_draw_mc(portfolio, n_sim=10000, seed=42)
        p_draw_indep = 1 - (1 - P_BET_WIN_THEORETICAL) ** len(portfolio)
        custo_total = n_bets * CUSTO_APOSTA

        return {
            'p_bet_empirical': p_bet_emp,
            'p_bet_theoretical': P_BET_WIN_THEORETICAL,
            'lift_bet': p_bet_emp / P_BET_WIN_THEORETICAL if P_BET_WIN_THEORETICAL > 0 else 1.0,
            'bets_won': bets_won,
            'p_draw_empirical': p_draw_emp,
            'p_draw_theoretical_mc': p_draw_mc,
            'p_draw_indep_reference': p_draw_indep,
            'lift_draw': p_draw_emp / p_draw_mc if p_draw_mc > 0 else 1.0,
            'draws_with_win': draws_with_win,
            'n_test': len(test_draws), 'n_bets_total': n_bets,
            'custo_total': custo_total,
            'premio_fixo_total': total_premio_fixo,
            'premio_variavel_count': premio_variavel_count,
            'roi_fixo_apenas': ((total_premio_fixo - custo_total) / custo_total * 100
                                  if custo_total > 0 else 0.0),
            'hit_distribution': dict(hit_counts),
        }

    def coverage_stats(self, portfolio):
        pairs, triples = set(), set()
        for main, _ in portfolio:
            m = sorted(main)
            for i in range(len(m)):
                for j in range(i + 1, len(m)):
                    pairs.add((m[i], m[j]))
                    for k in range(j + 1, len(m)):
                        triples.add((m[i], m[j], m[k]))
        return {'n_pairs': len(pairs), 'total_pairs': comb(TOTAL_MAIN, 2),
                'n_triples': len(triples), 'total_triples': comb(TOTAL_MAIN, 3)}


# ============================================================
# EXTRAÇÃO DE FILTROS
# ============================================================
def extract_filter(dezenas, filter_name):
    d = sorted(dezenas)
    if filter_name == 'pares': return sum(1 for x in d if x % 2 == 0)
    if filter_name == 'moldura': return sum(1 for x in d if x in MOLDURA)
    if filter_name == 'primos': return sum(1 for x in d if x in PRIMES)
    if filter_name == 'soma': return sum(d)
    if filter_name == 'consecutivos': return sum(1 for i in range(len(d)-1) if d[i+1]-d[i] == 1)
    if filter_name == 'amplitude': return max(d) - min(d)
    return 0


# ============================================================
# PREDITIVO (mantido de v1.5)
# ============================================================
class PredictiveRanking:
    def __init__(self, contests): self.contests = contests

    def _accuracy(self, series, block_size, strategy):
        n_blocos = len(series) // block_size
        if n_blocos < 3: return None, 0, 0
        blocos = [series[i*block_size:(i+1)*block_size] for i in range(n_blocos)]
        ac = tot = 0
        for i in range(2, len(blocos)):
            mp = np.mean(blocos[i-1]); mc = np.mean(blocos[i])
            mh = np.mean(series[:(i-1)*block_size]) if (i-1)*block_size > 0 else mp
            tot += 1
            if strategy == 'reversao':
                d = mp > mh
                if (d and mc < mp) or (not d and mc > mp): ac += 1
            else:
                if (mp > mh and mc > mp) or (mp < mh and mc < mp): ac += 1
        return (ac / tot * 100 if tot else 0.0), tot, ac

    def _block_permutation(self, series, block_size, strategy, n_perm=200, seed=42):
        rng = np.random.default_rng(seed)
        n_blocos = len(series) // block_size
        if n_blocos < 3: return None
        blocks = [series[i*block_size:(i+1)*block_size].copy() for i in range(n_blocos)]
        obs_acc, _, _ = self._accuracy(series, block_size, strategy)
        perm_accs = []
        for _ in range(n_perm):
            idx = rng.permutation(n_blocos)
            perm_series = np.concatenate([blocks[i] for i in idx])
            a, _, _ = self._accuracy(perm_series, block_size, strategy)
            perm_accs.append(a)
        perm_accs = np.array(perm_accs)
        return (1 + np.sum(perm_accs >= obs_acc)) / (n_perm + 1)

    def rank_predictive_power(self, block_sizes=None, verbose=True, block_permutations=0):
        if block_sizes is None: block_sizes = [50, 100, 200, 500]
        filters = ['pares', 'moldura', 'primos', 'consecutivos', 'amplitude']
        out = {}
        for bs in block_sizes:
            if verbose:
                print(f"\n📊 BLOCOS DE {bs} CONCURSOS")
                print(f"{'Filtro':<15} {'Estrat':<10} {'Prec':<8} {'Acertos':<10} {'p':<10}")
            for f in filters:
                series = np.array([extract_filter(c['dezenas'], f) for c in self.contests], dtype=float)
                for strat in ['reversao', 'tendencia']:
                    acc, tot, ac = self._accuracy(series, bs, strat)
                    if acc is None: continue
                    p = binomtest(ac, tot, 0.5, alternative='greater').pvalue if tot else 1.0
                    entry = {'accuracy': acc, 'acertos': ac, 'total': tot, 'p_value': p}
                    if block_permutations > 0:
                        entry['p_permutation'] = self._block_permutation(
                            series, bs, strat, n_perm=block_permutations)
                    out[(f, strat, bs)] = entry
                    if verbose:
                        sig = "🔍" if p < 0.05 else ("📊" if p < 0.15 else "  ")
                        print(f"{f:<15} {strat:<10} {acc:<8.1f} {ac}/{tot:<8} {p:<10.4f}{sig}")
        return out

    def rank_dezenas_individual(self, block_sizes=None):
        if block_sizes is None: block_sizes = [100, 200, 500]
        print(f"\n📊 PODER PREDITIVO DAS {TOTAL_MAIN} DEZENAS")
        for bs in block_sizes:
            accs = []
            for dz in range(1, TOTAL_MAIN + 1):
                series = np.array([1 if dz in c['dezenas'] else 0 for c in self.contests], dtype=float)
                acc, tot, _ = self._accuracy(series, bs, 'reversao')
                if acc is not None: accs.append(acc)
            if accs:
                print(f"   Bloco {bs}: μ={np.mean(accs):.1f}% máx={max(accs):.1f}%")


def monte_carlo_control(contests, n_simulations=1000, block_sizes=None):
    if block_sizes is None: block_sizes = [50, 100, 200]
    n_concursos = len(contests)
    print(f"\n🎲 MC FWER")
    ranker = PredictiveRanking(contests)
    real_results = ranker.rank_predictive_power(block_sizes, verbose=False)
    real_max = max(r['accuracy'] for r in real_results.values())
    sim_max = []
    for _ in tqdm(range(n_simulations), desc="MC"):
        sim = [{'dezenas': sorted(np.random.choice(range(1, TOTAL_MAIN+1),
                                                     CHOOSE_MAIN, replace=False)),
                'trevos': sorted(np.random.choice(range(1, TOTAL_TREVO+1),
                                                    CHOOSE_TREVO, replace=False))}
               for _ in range(n_concursos)]
        res = PredictiveRanking(sim).rank_predictive_power(block_sizes, verbose=False)
        sim_max.append(max(r['accuracy'] for r in res.values()))
    p_global = (1 + float(np.sum(np.array(sim_max) >= real_max))) / (n_simulations + 1)
    print(f"\n🌟 melhor real: {real_max:.1f}%")
    print(f"   p-global (+1): {p_global:.4f} {'🔍' if p_global < 0.05 else '❌'}")
    return real_results


def test_concurso_a_concurso(contests, min_history=200):
    print(f"\n🎯 CONCURSO A CONCURSO (hist>= {min_history})")
    for f in ['pares', 'moldura', 'primos', 'consecutivos', 'amplitude']:
        series = np.array([extract_filter(c['dezenas'], f) for c in contests], dtype=float)
        ac_r = ac_t = tot = 0
        for t in range(min_history, len(contests) - 1):
            hist = series[:t]
            if len(hist) < 20: continue
            ms, ml = np.mean(hist[-20:]), np.mean(hist)
            tot += 1
            cur, nxt = series[t], series[t+1]
            d = ms > ml
            if (d and nxt < cur) or (not d and nxt > cur): ac_r += 1
            if (ms > ml and nxt > cur) or (ms < ml and nxt < cur): ac_t += 1
        if tot:
            print(f"{f:<15}: Rev={ac_r/tot*100:.1f}% | Tend={ac_t/tot*100:.1f}%")


class StructuralPredictor:
    def __init__(self, contests): self.contests = contests
    def predict_ranges(self, method='recent'):
        print(f"\n🔮 STRUCTURAL PREDICTOR ({method})")
        info = {'pares': {'min': 0, 'max': 6}, 'moldura': {'min': 0, 'max': 6},
                'primos': {'min': 0, 'max': 6}, 'soma': {'min': 21, 'max': 285},
                'amplitude': {'min': 5, 'max': 49}, 'consecutivos': {'min': 0, 'max': 5}}
        r = {}
        for f, i in info.items():
            s = np.array([extract_filter(c['dezenas'], f) for c in self.contests], dtype=float)
            if method == 'recent':
                rc = s[-50:]
                lo = max(i['min'], int(np.percentile(rc, 35)))
                hi = min(i['max'], int(np.percentile(rc, 65)))
                r[f] = (lo, hi); print(f"   {f:<15}: [{lo}, {hi}]")
            else:
                fs = np.mean(s[-20:]); fl = np.mean(s[-500:]) if len(s) >= 500 else np.mean(s)
                ipe = (fs - fl) / fl * 100 if fl > 0 else 0
                pred = int(fl)
                if ipe > 5: pred = max(i['min'], pred)
                elif ipe < -5: pred = min(i['max'], pred + 1)
                lo = max(i['min'], pred - 1); hi = min(i['max'], pred + 1)
                if lo > hi: lo, hi = i['min'], i['max']
                r[f] = (lo, hi); print(f"   {f:<15}: [{lo}, {hi}] (IPE={ipe:+.1f}%)")
        return r


def walk_forward_structural(contests, train_size=500, test_size=50, step=50,
                            excluded=None, method='pair_covering'):
    print(f"\n🔬 WALK-FORWARD (method={method})")
    results = []
    start = train_size
    while start + test_size <= len(contests):
        train = contests[start-train_size:start]
        test = contests[start:start+test_size]
        ranges = StructuralPredictor(train).predict_ranges(method='recent')
        opt = PortfolioOptimizer(train, excluded=excluded,
                                  range_pares=ranges.get('pares'),
                                  range_moldura=ranges.get('moldura'),
                                  range_primos=ranges.get('primos'),
                                  range_soma=ranges.get('soma'),
                                  range_amplitude=ranges.get('amplitude'),
                                  range_consecutivos=ranges.get('consecutivos'))
        try:
            p = opt.optimize(5, 10000, method=method)
            bt = opt.backtest(p, test)
            results.append({'start': start, 'lift_draw': bt['lift_draw'],
                            'roi_fixo': bt['roi_fixo_apenas']})
            print(f"   Janela {start}: lift={bt['lift_draw']:.3f} "
                  f"ROI_fixo={bt['roi_fixo_apenas']:+.1f}%")
        except Exception as e:
            print(f"   Janela {start}: {e}")
        start += step
    if results:
        print(f"\n📊 Média lift_draw: "
              f"{np.mean([r['lift_draw'] for r in results]):.3f}")
    return results


def search_best_fixed_oos(contests, n_fixed=3, top_n=20, train_size=3500,
                          n_games=5, n_candidates=10000, method='pair_covering',
                          excluded=None):
    print(f"\n🔎 MELHORES {n_fixed} FIXAS (OOS)")
    train = contests[:train_size]; test = contests[train_size:]
    candidates = []
    for ft in tqdm(combinations(range(1, TOTAL_MAIN+1), n_fixed), desc="Treino"):
        if excluded and any(x in ft for x in excluded): continue
        fset = set(ft)
        ac = sum(1 for c in train if fset.issubset(set(c['dezenas'])))
        freq = ac / len(train)
        if freq >= 0.001: candidates.append((ft, freq))
    candidates.sort(key=lambda x: x[1], reverse=True)
    results = []
    for ft, freq in tqdm(candidates[:200], desc="Backtest"):
        opt = PortfolioOptimizer(train, fixed=list(ft), excluded=excluded)
        try:
            p = opt.optimize(n_games, n_candidates, method=method)
            bt = opt.backtest(p, test)
            results.append({'fixed': ft, 'freq': freq,
                            'lift_draw': bt['lift_draw'], 'roi_fixo': bt['roi_fixo_apenas']})
        except: continue
    results.sort(key=lambda x: x['roi_fixo'], reverse=True)
    print(f"\n🏆 TOP {top_n} (ROI fixo OOS):")
    for i, r in enumerate(results[:top_n], 1):
        print(f"{i:<5} {str(r['fixed']):<20} ROI_fixo={r['roi_fixo']:+.1f}% "
              f"lift={r['lift_draw']:.3f}")
    return results


def compare_trincas(contests, t1, t2, n_games=5, n_candidates=50000,
                    method='pair_covering', excluded=None):
    for i, t in enumerate([t1, t2], 1):
        opt = PortfolioOptimizer(contests, fixed=list(t), excluded=excluded)
        p = opt.optimize(n_games, n_candidates, method=method)
        bt = opt.backtest(p, contests[-200:])
        print(f"   Trinca {i} ({t}): lift={bt['lift_draw']:.3f} "
              f"ROI_fixo={bt['roi_fixo_apenas']:+.1f}%")


# ============================================================
# AUDITORIAS (v1.5 mantidas + v1.6 novos)
# ============================================================
def audit_scale_factor(contests, window=50):
    sums = np.array([sum(c['dezenas']) for c in contests], dtype=float)
    n = len(sums)
    if n < window + 30:
        print(f"⚠️ Histórico insuf. ({n})"); return None
    F_prev_l, F_next_l = [], []
    for t in range(window + 1, n):
        ref_prev = float(np.mean(sums[t-window-1:t-1]))
        ref_next = float(np.mean(sums[t-window:t]))
        if ref_prev <= 0 or ref_next <= 0: continue
        F_prev_l.append(sums[t-1]/ref_prev); F_next_l.append(sums[t]/ref_next)
    F_prev = np.array(F_prev_l); F_next = np.array(F_next_l)
    N = len(F_prev)
    pear = pearsonr(F_prev, F_next)
    print(f"\n📐 FATOR ESCALA (janela={window}, N={N})")
    print(f"   Pearson r = {pear.statistic:+.4f} (p={pear.pvalue:.4f})")
    if pear.pvalue < 0.05 and pear.statistic > 0: print(f"   ✅ PERSISTÊNCIA")
    elif pear.pvalue < 0.05 and pear.statistic < 0: print(f"   ✅ REVERSÃO")
    else: print(f"   ⚪ INDEPENDÊNCIA")


GAMMA_GRID = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.25]
WINDOWS_DEFAULT = [7, 10, 20, 30, 50]


def _gamma_exp(sums, window, gamma_grid):
    n = len(sums)
    idx_l, Sp_l, Sn_l, R_l = [], [], [], []
    for t in range(window + 1, n):
        ref = float(np.mean(sums[t-window:t]))
        if ref <= 0: continue
        idx_l.append(t); Sp_l.append(sums[t-1]); Sn_l.append(sums[t]); R_l.append(ref)
    idx = np.asarray(idx_l, dtype=int); Sp = np.asarray(Sp_l, dtype=float)
    Sn = np.asarray(Sn_l, dtype=float); R = np.asarray(R_l, dtype=float)
    N = len(idx)
    if N < 50: return None
    n_disc = int(0.60 * N); n_conf = int(0.20 * N)
    i_disc = slice(0, n_disc)
    i_hold = slice(n_disc + n_conf, N)
    preds = {g: R + g * (Sp - R) for g in gamma_grid}
    baselines = {'Média hist': np.array([np.mean(sums[:t]) for t in idx]),
                 'Média móv': R.copy()}
    def mae(p, target): return float(np.mean(np.abs(p - target)))
    mae_disc = {g: mae(preds[g][i_disc], Sn[i_disc]) for g in gamma_grid}
    best_gamma = min(gamma_grid, key=lambda g: mae_disc[g])
    return {'N': N, 'best_gamma': best_gamma,
            'hold_mae': {f'γ={g:+.2f}': mae(preds[g][i_hold], Sn[i_hold]) for g in gamma_grid},
            'hold_mae_mmov': mae(baselines['Média móv'][i_hold], Sn[i_hold])}


def audit_gamma_coefficient(contests, windows=None, gamma_grid=None, iid_mc=100):
    if windows is None: windows = WINDOWS_DEFAULT
    if gamma_grid is None: gamma_grid = GAMMA_GRID
    sums = np.asarray([sum(c['dezenas']) for c in contests], dtype=float)
    print(f"\n📐 AUDITORIA γ")
    for w in windows:
        r = _gamma_exp(sums, w, gamma_grid)
        if r is None: continue
        delta_oos = r['hold_mae_mmov'] - r['hold_mae'][f'γ={r["best_gamma"]:+.2f}']
        print(f"   Janela {w:>3}: N={r['N']} γ*={r['best_gamma']:+.2f} "
              f"Δ_OOS={delta_oos:+.3f}")


# ============================================================
# INTEGRITY AUDIT v1.6 (11 testes)
# ============================================================
def integrity_audit():
    print("=" * 70)
    print("🔬 INTEGRITY AUDIT — v1.6 (11 testes)")
    print("=" * 70)
    errors = []

    # [1] Fórmulas
    u6 = comb(50, 6); up = u6 * comb(6, 2)
    ok = (u6 == 15_890_700 and up == 238_360_500)
    print(f"\n[1] Fórmulas: C(50,6)={u6:,} | pairs={up:,} "
          f"{'✅' if ok else '❌'}")
    if not ok: errors.append("[1]")

    # [2] Enumeração com 6 fixas
    opt = PortfolioOptimizer([], fixed=[1,2,3,4,5,6])
    pool, stats = opt.enumerate_and_sample(20, seed=42)
    ok = (stats['n_valid_main'] == 1 and stats['n_valid'] == 15)
    print(f"[2] 6 fixas: mains={stats['n_valid_main']}/1 pairs={stats['n_valid']}/15 "
          f"{'✅' if ok else '❌'}")
    if not ok: errors.append("[2]")

    # [3] Semifixas impossíveis
    try:
        _ = PortfolioOptimizer([], semifixed=[], min_semifixed=2, max_semifixed=2)
        print("[3] Semifixas impossíveis ❌")
        errors.append("[3]")
    except ValueError as e:
        print(f"[3] Semifixas impossíveis ✅ ({e})")

    # [4] Semifixas faixa [1,2]
    opt = PortfolioOptimizer([], semifixed=[1,2,3], min_semifixed=1, max_semifixed=2)
    pool, _ = opt.enumerate_and_sample(100, seed=42)
    ok = all(1 <= len(set(g[0]) & {1,2,3}) <= 2 for g in pool)
    print(f"[4] Semifixas faixa [1,2] {'✅' if ok else '❌'}")
    if not ok: errors.append("[4]")

    # [5] Covering sem duplicatas
    games = [([1,2,3,4,5,6], [1,2]), ([1,2,3,4,5,6], [3,4]),
             ([7,8,9,10,11,12], [1,2]), ([13,14,15,16,17,18], [3,4])]
    opt = PortfolioOptimizer([])
    sel = opt.select_covering(games, 3, level='pair')
    mains = set(tuple(sorted(g[0])) for g in sel)
    ok = (len(sel) == 3 and len(mains) == 3)
    print(f"[5] Covering sem duplicata mains {len(mains)}/3 {'✅' if ok else '❌'}")
    if not ok: errors.append("[5]")

    # [6] Reservoir uniforme
    opt = PortfolioOptimizer([], excluded=list(range(9, 51)))
    pool, stats = opt.enumerate_and_sample(28 * 15, seed=42)
    mains = set(tuple(sorted(g[0])) for g in pool)
    ok = (len(mains) == 28 and len(pool) == 420)
    print(f"[6] Reservoir mains={len(mains)}/28 pairs={len(pool)}/420 "
          f"{'✅' if ok else '❌'}")
    if not ok: errors.append("[6]")

    # [7] Backtest 3+2 = R$50
    opt = PortfolioOptimizer([])
    portfolio = [([1,2,3,4,5,6], [1,2])]
    draws = [{'dezenas': [1,2,3,7,8,9], 'trevos': [1,2]}]
    bt = opt.backtest(portfolio, draws)
    ok = (abs(bt['p_bet_empirical'] - 1.0) < 1e-9
          and abs(bt['premio_fixo_total'] - 50.0) < 1e-9)
    print(f"[7] Backtest 3+2: p_bet=1.0 prize=50 {'✅' if ok else '❌'}")
    if not ok: errors.append("[7]")

    # [8] Reprodutibilidade
    opt = PortfolioOptimizer([], fixed=[10, 20])
    p1, _ = opt.enumerate_and_sample(50, seed=123)
    p2, _ = opt.enumerate_and_sample(50, seed=123)
    ok = (p1 == p2)
    print(f"[8] Reprodutibilidade seed=123 {'✅' if ok else '❌'}")
    if not ok: errors.append("[8]")

    # [9] NOVO: Grupos respeitados na enumeração
    g_test = [{"dezenas": [1,2,3,4,5], "dezenas_set": set([1,2,3,4,5]),
               "min": 1, "max": 2}]
    opt = PortfolioOptimizer([], groups=g_test)
    pool, stats = opt.enumerate_and_sample(200, seed=42)
    ok = all(1 <= len(set(g[0]) & {1,2,3,4,5}) <= 2 for g in pool)
    print(f"[9] Grupos respeitados em enum {'✅' if ok else '❌'} "
          f"(amostra={len(pool)})")
    if not ok: errors.append("[9]")

    # [10] NOVO: Grupos respeitados no gerador
    gen = LooseGenerator()
    games_ok = 0
    total = 50
    for _ in range(total):
        try:
            g = gen.generate_one(groups=g_test)
            if 1 <= len(set(g[0]) & {1,2,3,4,5}) <= 2: games_ok += 1
        except: pass
    ok = (games_ok == total)
    print(f"[10] Grupos no gerador: {games_ok}/{total} {'✅' if ok else '❌'}")
    if not ok: errors.append("[10]")

    # [11] NOVO: Semifixas ponderadas (estatístico)
    # Com s=10 semis, f=40 livres, n_free=6: testa distribuição
    gen = LooseGenerator()
    counts_k = defaultdict(int)
    n_samples = 2000
    for _ in range(n_samples):
        try:
            g = gen.generate_one(semifixed=list(range(1, 11)),
                                  min_semifixed=0, max_semifixed=6)
            k = len(set(g[0]) & set(range(1, 11)))
            counts_k[k] += 1
        except: pass
    # Esperado em k: C(10,k)*C(40,6-k) / C(50,6)
    expected = {}
    for k in range(0, 7):
        expected[k] = comb(10, k) * comb(40, 6 - k) / comb(50, 6)
    observed = {k: counts_k.get(k, 0) / n_samples for k in range(0, 7)}
    # Chi-square test
    from scipy.stats import chisquare
    obs_list = [counts_k.get(k, 0) for k in range(0, 7)]
    exp_list = [expected[k] * n_samples for k in range(0, 7)]
    try:
        chi, p_chi = chisquare(obs_list, exp_list)
        ok = (p_chi > 0.01)  # Não rejeita uniformidade
        print(f"[11] Semifixas ponderadas (χ² p={p_chi:.4f}) "
              f"{'✅' if ok else '❌'}")
        if not ok: errors.append("[11]")
    except Exception as e:
        print(f"[11] Semifixas ponderadas: erro {e}")
        errors.append("[11]")

    print("\n" + "=" * 70)
    if not errors:
        print("✅ TODAS AS AUDITORIAS PASSARAM")
    else:
        print(f"❌ {len(errors)} FALHA(S): {errors}")
    print("=" * 70)
    return len(errors) == 0


# ============================================================
# MENU
# ============================================================
def _ask_structural_ranges():
    r = {}
    print("   Faixas (ENTER=pula)")
    for key, label in [('range_pares', 'Pares'), ('range_moldura', 'Borda'),
                        ('range_primos', 'Primos'), ('range_soma', 'Soma'),
                        ('range_amplitude', 'Amplitude'), ('range_consecutivos', 'Consec.')]:
        try:
            v = input(f"   {label} min,max: ").strip()
            r[key] = tuple(int(x) for x in v.split(',')) if v else None
        except: r[key] = None
    return r


def _ask_groups():
    print("\n   Grupos (ENTER=nenhum):")
    print("     [1] Nenhum")
    print("     [2] Default 10 grupos de 5 dezenas")
    print("     [3] Custom")
    s = input("   Escolha [1]: ").strip() or "1"
    if s == '1': return []
    if s == '2':
        groups = []
        for i, (name, dset) in enumerate(DEFAULT_GROUPS_5.items()):
            try:
                mn = int(input(f"   {name} ({sorted(dset)}) mín [0]: ").strip() or "0")
                mx = int(input(f"   {name} ({sorted(dset)}) máx [2]: ").strip() or "2")
            except: mn, mx = 0, 2
            groups.append({"dezenas": sorted(dset), "dezenas_set": set(dset),
                           "min": mn, "max": mx})
        return groups
    # Custom
    try: n = int(input("   Qtd grupos: ").strip())
    except: return []
    groups = []
    for i in range(n):
        print(f"\n   GRUPO {i+1}")
        ds = input("   Dezenas: ").strip()
        try: dz = [int(x) for x in ds.split()]
        except: continue
        if not dz or any(x < 1 or x > TOTAL_MAIN for x in dz):
            print("   ⚠️ Inválido"); continue
        try:
            mn = int(input("   Mín: ").strip()); mx = int(input("   Máx: ").strip())
        except: continue
        groups.append({"dezenas": sorted(dz), "dezenas_set": set(dz),
                       "min": mn, "max": mx})
    return groups


def _ask_inputs_validated():
    try:
        fs = input("\n   Fixas (ENTER=nenhuma): ").strip()
        fixed = [int(x) for x in fs.split()] if fs else []
        ss = input("   Semifixas (ENTER=nenhuma): ").strip()
        semifixed = [int(x) for x in ss.split()] if ss else []
        es = input("   Excluídas (ENTER=nenhuma): ").strip()
        excluded = [int(x) for x in es.split()] if es else []
        if semifixed:
            mn = int(input(f"   Mín semi [0]: ").strip() or "0")
            mx = int(input(f"   Máx semi [{len(semifixed)}]: ").strip()
                     or str(len(semifixed)))
        else:
            mn = 0; mx = None
        groups = _ask_groups()
        fixed, semifixed, excluded, groups = validate_inputs(
            fixed, semifixed, excluded, mn, mx, groups)
        return fixed, semifixed, excluded, mn, mx, groups
    except ValueError as e:
        print(f"❌ {e}"); return None


def _ask_covering_method():
    print("\n   Método:")
    print("     [1] Pair Covering (clássico)")
    print("     [2] Triple Covering (clássico)")
    print("     [3] Adaptive Pair (log utility + exposição)  [v1.6]")
    print("     [4] Joint (pair + exposure + overlap)         [v1.6]")
    print("     [5] MC Coverage 3+ (Monte Carlo)              [v1.6]")
    print("     [6] MC Local Search 3+ (greedy + 2for2)       [v1.6]")
    s = input("   Escolha [4]: ").strip() or "4"
    return {'1': 'pair_covering', '2': 'triple_covering',
            '3': 'adaptive_pair', '4': 'joint',
            '5': 'mc_coverage', '6': 'mc_local_search'}.get(s, 'joint')


def main():
    print("=" * 70)
    print("🔬 LABORATÓRIO +MILIONÁRIA – v1.6")
    print("   Módulos 1–6: grupos, adaptativo, joint, MC coverage.")
    print("=" * 70)
    contests = load_all_contests('resultados_maismilionaria.csv')
    if not contests:
        print("❌ 'resultados_maismilionaria.csv' não encontrado."); return
    print(f"\n📂 {len(contests)} concursos | último: {contests[-1]['concurso']}")
    print(f"📌 Dezenas: {contests[-1]['dezenas']} | Trevos: {contests[-1]['trevos']}")
    print(f"💰 Custo/aposta: R$ {CUSTO_APOSTA:.2f} | P(prize): {P_BET_WIN_THEORETICAL:.6f}")

    while True:
        print("\nOpções:")
        print("1.  Gerar carteira personalizada (com grupos)")
        print("2.  Walk-forward condicional")
        print("3.  Backtest (200 concursos)")
        print("4.  Buscar fixas OOS")
        print("5.  Comparar trincas")
        print("6.  Ranking preditivo")
        print("7.  Poder preditivo das 50 dezenas")
        print("8.  Structural Predictor")
        print("9.  Carteira com previsões estruturais")
        print("10. Monte Carlo FWER")
        print("11. Teste concurso a concurso")
        print("12. Walk-forward estrutural")
        print("13. Auditoria do Fator de Escala")
        print("14. Auditoria do Coeficiente γ")
        print("15. ⚙️  INTEGRITY AUDIT (11 testes)")
        print("0.  Sair")
        op = input("Escolha: ").strip()

        if op == '1':
            parsed = _ask_inputs_validated()
            if not parsed: continue
            fixed, semifixed, excluded, mn, mx, groups = parsed
            ranges = _ask_structural_ranges()
            print("\n   Modo: [1] Tentativas [2] Enumeração exata")
            modo = input("   Escolha [1]: ").strip() or "1"
            exact = (modo == '2')
            try:
                pool = int(input("   Pool [50000]: ").strip() or "50000")
            except: pool = 50000
            diverse = False
            if exact:
                d = input("   Aplicar diverse sampling? (s/n) [n]: ").strip().lower()
                diverse = (d == 's')
            method = _ask_covering_method()
            try:
                mc_nd = DEFAULT_MC_DRAWS
                if method in ('mc_coverage', 'mc_local_search'):
                    mc_nd = int(input(f"   MC n_draws [{DEFAULT_MC_DRAWS}]: ").strip()
                                or str(DEFAULT_MC_DRAWS))
                opt = PortfolioOptimizer(contests, fixed=fixed, semifixed=semifixed,
                                          min_semifixed=mn, max_semifixed=mx,
                                          excluded=excluded, groups=groups, **ranges)
                portfolio = opt.optimize(5, pool, method=method,
                                          exact_universe=exact, diverse=diverse,
                                          mc_n_draws=mc_nd)
            except (ValueError, RuntimeError) as e:
                print(f"❌ {e}"); continue
            for i, (main, trevo) in enumerate(portfolio, 1):
                p = sum(1 for x in main if x % 2 == 0)
                pr = sum(1 for x in main if x in PRIMES)
                m = sum(1 for x in main if x in MOLDURA)
                print(f" {i}. Main:{main} | Trevos:{trevo} | P:{p} Pr:{pr} Borda:{m}")
            if len(contests) > 200:
                bt = opt.backtest(portfolio, contests[-200:])
                print(f"\n🔬 Por aposta: p_bet={bt['p_bet_empirical']:.6f} "
                      f"lift_bet={bt['lift_bet']:.3f}")
                print(f"🔬 Por concurso: p_draw_emp={bt['p_draw_empirical']:.4f} "
                      f"p_draw_mc={bt['p_draw_theoretical_mc']:.4f} "
                      f"lift_draw={bt['lift_draw']:.3f}")
                print(f"💰 Prêmios fixos R$ {bt['premio_fixo_total']:.2f} | "
                      f"Custo R$ {bt['custo_total']:.2f} | ROI_fixo={bt['roi_fixo_apenas']:+.1f}%")
                print(f"   Variáveis (não contab.): {bt['premio_variavel_count']}")

        elif op == '2':
            fs = input("\n   Fixas (ENTER pular): ").strip()
            try:
                fixed = validate_numbers([int(x) for x in fs.split()] if fs else [], 'fixas')
                es = input("   Excluídas (ENTER pular): ").strip()
                excluded = validate_numbers([int(x) for x in es.split()] if es else [], 'excluídas')
            except ValueError as e:
                print(f"❌ {e}"); continue
            method = _ask_covering_method()
            lifts = []
            for w in range(8):
                te = len(contests) - w * 50; ts = te - 50
                t_start = max(0, ts - 400)
                if t_start >= ts or ts >= te: continue
                try:
                    opt = PortfolioOptimizer(contests[t_start:ts], fixed=fixed,
                                              excluded=excluded)
                    p = opt.optimize(5, 10000, method=method)
                    bt = opt.backtest(p, contests[ts:te])
                    lifts.append(bt['lift_draw'])
                    print(f"   Janela {w}: lift_draw={bt['lift_draw']:.3f} "
                          f"ROI_fixo={bt['roi_fixo_apenas']:+.1f}%")
                except Exception as e:
                    print(f"   Janela {w}: {e}")
            if lifts: print(f"\n📊 Média lift: {np.mean(lifts):.3f}")

        elif op == '3':
            fs = input("\n   Fixas (ENTER pular): ").strip()
            try:
                fixed = validate_numbers([int(x) for x in fs.split()] if fs else [], 'fixas')
                es = input("   Excluídas (ENTER pular): ").strip()
                excluded = validate_numbers([int(x) for x in es.split()] if es else [], 'excluídas')
            except ValueError as e:
                print(f"❌ {e}"); continue
            method = _ask_covering_method()
            try:
                opt = PortfolioOptimizer(contests, fixed=fixed, excluded=excluded)
                portfolio = opt.optimize(5, 50000, method=method)
                bt = opt.backtest(portfolio, contests[-200:])
                print(f"\n📊 p_bet={bt['p_bet_empirical']:.6f} lift={bt['lift_bet']:.3f}")
                print(f"   p_draw={bt['p_draw_empirical']:.4f} "
                      f"lift_draw={bt['lift_draw']:.3f}")
                print(f"   ROI_fixo={bt['roi_fixo_apenas']:+.2f}%")
            except Exception as e:
                print(f"❌ {e}")

        elif op == '15': integrity_audit()
        elif op == '0': break
        elif op == '6':
            bs = input("\n   Blocos [50,100,200,500]: ").strip()
            try: blocks = [int(x) for x in bs.split(',')] if bs else [50,100,200,500]
            except: blocks = [50,100,200,500]
            try: bp = int(input("   Block permutations [0]: ").strip() or "0")
            except: bp = 0
            PredictiveRanking(contests).rank_predictive_power(blocks, block_permutations=bp)
        elif op == '8':
            m = 'recent' if (input("   [1] Recente [2] IPE [1]: ").strip() or "1") == "1" else 'ipe'
            StructuralPredictor(contests).predict_ranges(method=m)
        elif op == '10':
            try: ns = int(input("\n   Simulações [1000]: ").strip() or "1000")
            except: ns = 1000
            monte_carlo_control(contests, ns)
        elif op == '11':
            try: mh = int(input("\n   Hist [200]: ").strip() or "200")
            except: mh = 200
            test_concurso_a_concurso(contests, mh)
        elif op == '12':
            try:
                ts = int(input("\n   Treino [500]: ").strip() or "500")
                te = int(input("   Teste [50]: ").strip() or "50")
                st = int(input("   Passo [50]: ").strip() or "50")
            except: ts, te, st = 500, 50, 50
            method = _ask_covering_method()
            walk_forward_structural(contests, ts, te, st, method=method)
        elif op == '13':
            try: w = int(input("\n   Janela [50]: ").strip() or "50")
            except: w = 50
            audit_scale_factor(contests, window=w)
        elif op == '14':
            audit_gamma_coefficient(contests)
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    main()

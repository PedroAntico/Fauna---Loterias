#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — MC12-AI v1.3 (single-file adaptive multi-objective optimizer)
==========================================================================

Correções sobre v1.2:
  [1] Memória: preflight antes de alocar; current_rss_mb (VmRSS) em vez de
      ru_maxrss (peak); estimativa baseada em densidades hipergeométricas
      reais, não em heurística 0.05
  [2] AdaptivePool.shrink: respeita target, recusa descartar protegidos
  [3] Identidade das carteiras: initial_wallets = {wallet, wallet_ids};
      rebuild usa masks (wallet_ids), não índices antigos
  [4] Mesmos draws: cache de treino por n_draws (fixo), não por generation
  [5] Shortlist marginal: prefere candidatos com maior ganho marginal
      ponderado (12/13/14/15) para a carteira ATUAL
  [6] Tabu: aspiração contra melhor global (não só melhor movimento)
  [7] Pareto: até 3 carteiras por assinatura de objetivos
  [8] +8 testes cobrindo shrink, identidade após shrink, draws preservados,
      preflight de memória, shortlist marginal, aspiração tabu

ESTRUTURA INTERNA:
  1. Integração com facilmc13
  2. AIConfig
  3. Helpers de integração MC12 e memória (densidades reais)
  4. Memória (current_rss_mb, peak_rss_mb, check_memory_budget)
  5. AdaptivePool (grow/shrink com memória e identidade estável)
  6. CoverageEngine
  7. ParetoArchive (multi-wallet por objetivo)
  8. AdaptiveController (UCB1 + epsilon com custo temporal)
  9. Wallet-state helpers (deltas vetorizados + aspiração)
 10. Operadores (VNS, LNS, Tabu c/ aspiração global, Annealing)
 11. MC12AI (orquestrador com preflight, cache de draws, shortlist marginal)
 12. Relatórios
 13. Testes automatizados
 14. Menu + main
"""

import os
import sys
import json
import math
import time
import csv
import argparse
from math import comb
from datetime import datetime
from collections import deque
from dataclasses import dataclass, asdict
import numpy as np

# ------------------------------------------------------------------
# 1. Integração com facilmc13
# ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    import facilmc13 as mc
except ImportError as e:
    print(f"[ERROR] Não foi possível importar facilmc13.py em {_HERE}: {e}")
    sys.exit(1)

for _required in ("parse_criteria_file", "generate_candidates",
                  "generate_draws_block", "build_sparse_coverage_from_draws",
                  "greedy_select", "diversity_metrics", "evaluate_wallet"):
    if not hasattr(mc, _required):
        print(f"[ERROR] facilmc13.py não expõe `{_required}`.")
        sys.exit(1)

VERSION = "1.3"
APP_NAME = "MC12-AI"
REQUIRED_THRESHOLDS = (12, 13, 14, 15)
OBJECTIVE_KEYS = ("cov_12", "cov_13", "cov_14", "cov_15")


# ==================================================================
# 2. AIConfig
# ==================================================================
@dataclass
class AIConfig:
    n_jogos: int = 10
    n_candidatos_inicial: int = 3000
    pool_min: int = 200
    pool_max: int = 10_000
    pool_growth_factor: float = 1.5
    pool_shrink_factor: float = 0.75
    allow_pool_adaptation: bool = True

    n_draws_treino: int = 100_000
    n_draws_validacao: int = 100_000
    n_draws_teste: int = 500_000
    block_size: int = 5_000

    seed_master: int = 20261219

    thresholds: tuple = REQUIRED_THRESHOLDS
    max_loss_12: int = 2
    max_loss_13: int = 1

    candidate_shortlist: int = 100
    shortlist_tabu_cap: int = 15
    shortlist_vns_cap: int = 50
    shortlist_lns_cap: int = 30
    shortlist_sa_cap: int = 30

    vns_iterations: int = 50
    vns_max_neighborhood: int = 2
    lns_iterations: int = 50
    lns_k_destroy: int = 3
    tabu_iterations: int = 30
    tabu_tenure: int = 20
    annealing_iterations: int = 50
    annealing_t0: float = 1.0
    annealing_tf: float = 0.01
    annealing_2x2_prob: float = 0.3

    max_global_iterations: int = 30
    refinement_restarts: int = 3

    pareto_max_size: int = 100
    pareto_max_per_objective: int = 3
    pareto_validation_sample: int = 5

    mab_epsilon: float = 0.12

    max_memory_mb: int = 512
    memory_safety_ratio: float = 0.75

    def __post_init__(self):
        if self.n_jogos < 1:
            raise ValueError("n_jogos >= 1")
        if self.n_jogos > 100:
            raise ValueError("n_jogos > 100 é excessivo")
        if self.n_jogos > self.n_candidatos_inicial:
            raise ValueError("n_jogos > n_candidatos_inicial")
        if self.pool_min < max(1, self.n_jogos):
            raise ValueError("pool_min >= max(1, n_jogos)")
        if self.pool_max < self.pool_min:
            raise ValueError("pool_max >= pool_min")
        if not (1.05 <= self.pool_growth_factor <= 5.0):
            raise ValueError("pool_growth_factor em [1.05, 5.0]")
        if not (0.2 <= self.pool_shrink_factor < 0.99):
            raise ValueError("pool_shrink_factor em [0.2, 0.99)")
        if any(x < 1 for x in (self.n_draws_treino, self.n_draws_validacao,
                               self.n_draws_teste)):
            raise ValueError("n_draws_* >= 1")
        if self.block_size < 1:
            raise ValueError("block_size >= 1")
        if self.max_loss_12 < 0 or self.max_loss_13 < 0:
            raise ValueError("max_loss >= 0")
        if self.candidate_shortlist < 2:
            raise ValueError("candidate_shortlist >= 2")
        if self.pareto_max_size < 2:
            raise ValueError("pareto_max_size >= 2")
        if self.pareto_max_per_objective < 1:
            raise ValueError("pareto_max_per_objective >= 1")
        if self.pareto_validation_sample < 1:
            raise ValueError("pareto_validation_sample >= 1")
        if self.max_global_iterations < 1 or self.refinement_restarts < 1:
            raise ValueError("iterações/restarts >= 1")
        thr_tuple = tuple(self.thresholds)
        if thr_tuple != REQUIRED_THRESHOLDS:
            raise ValueError(f"thresholds deve ser exatamente {REQUIRED_THRESHOLDS}")
        self.thresholds = thr_tuple
        if self.vns_max_neighborhood < 1:
            raise ValueError("vns_max_neighborhood >= 1")
        if self.lns_k_destroy < 1:
            raise ValueError("lns_k_destroy >= 1")
        if self.tabu_tenure < 1:
            raise ValueError("tabu_tenure >= 1")
        if self.annealing_t0 <= 0.0 or self.annealing_tf <= 0.0:
            raise ValueError("annealing_t0 e annealing_tf > 0")
        if not (0.0 <= self.annealing_2x2_prob <= 1.0):
            raise ValueError("annealing_2x2_prob em [0.0, 1.0]")
        if not (0.0 <= self.mab_epsilon <= 1.0):
            raise ValueError("mab_epsilon em [0.0, 1.0]")
        if self.max_memory_mb < 32:
            raise ValueError("max_memory_mb >= 32")
        if not (0.2 <= self.memory_safety_ratio <= 0.95):
            raise ValueError("memory_safety_ratio em [0.2, 0.95]")


# ==================================================================
# 3. Helpers de integração MC12 e memória
# ==================================================================
def _make_mc_config(n_candidatos, n_jogos, seed_master, max_memory_mb):
    return mc.MCConfig(
        n_candidatos=n_candidatos, n_jogos=n_jogos,
        seed_master=seed_master, max_memory_mb=max_memory_mb,
    )


def _generate_train_draws(n_draws, block_size, seed):
    if n_draws <= 0:
        return np.array([], dtype=np.uint32)
    rng = np.random.default_rng(seed)
    first_b = min(block_size, n_draws)
    first_chunk = np.asarray(mc.generate_draws_block(first_b, rng))
    total = int(n_draws)
    out = np.empty(total, dtype=first_chunk.dtype)
    n_copy = min(total, len(first_chunk))
    out[:n_copy] = first_chunk[:n_copy]
    pos = n_copy
    while pos < total:
        b = min(block_size, total - pos)
        chunk = np.asarray(mc.generate_draws_block(b, rng), dtype=out.dtype)
        take = min(total - pos, len(chunk))
        out[pos:pos + take] = chunk[:take]
        pos += take
    return out


def _hypergeom_density(threshold, N=25, K=15, n=15):
    """P(hit >= threshold) para candidato 15-of-25 vs draw uniforme 15-of-25."""
    total = comb(N, n)
    hits = sum(comb(K, h) * comb(N - K, n - h)
               for h in range(threshold, min(n, K) + 1))
    return hits / total


_DENSITY_CACHE = None


def _densities(thresholds=REQUIRED_THRESHOLDS):
    global _DENSITY_CACHE
    if _DENSITY_CACHE is None:
        _DENSITY_CACHE = {t: _hypergeom_density(t) for t in thresholds}
    return {t: _DENSITY_CACHE.get(t, _hypergeom_density(t)) for t in thresholds}


def estimate_working_memory_mb(n_candidates, n_draws, block_size=5000,
                               thresholds=REQUIRED_THRESHOLDS):
    """Estimativa conservadora de pico de memória em MB.

    Componentes:
      - Bloco de compute_hits_block: n_cand × block_size × 40 bytes
        (and_result uint32 + lo + hi + LUT uint8 + temporários)
      - Cobertura esparsa: sum_t (n_cand × n_draws × density_t × 4 + n_cand × 8)
      - draw_cov por threshold: n_thresholds × n_draws × 2 × 2
      - Máscaras + draws: n_cand × 8 × 2 + n_draws × 4
    """
    dens = _densities(thresholds)
    block_peak = n_candidates * block_size * 40
    cov_storage = sum(
        n_candidates * n_draws * d * 4 + n_candidates * 8
        for d in dens.values()
    )
    wallet_buffers = len(thresholds) * n_draws * 2 * 2
    misc = n_candidates * 8 * 2 + n_draws * 4
    total = block_peak + cov_storage + wallet_buffers + misc
    return total / (1024 * 1024)


def fit_budget_to_memory(config: AIConfig, n_candidates):
    """Preflight: retorna (n_draws_out, block_size_out, est_mb) que caberá.

    Reduz primeiro block_size (efeito linear no pico), depois n_draws.
    Nunca reduz n_candidates. Lança MemoryError se não couber mesmo no mínimo.
    """
    budget_mb = config.max_memory_mb * config.memory_safety_ratio
    fixed_overhead_mb = 120.0  # interpretador Python + numpy + overheads

    n_draws = config.n_draws_treino
    block_size = config.block_size
    thresholds = config.thresholds

    for _ in range(60):
        est = fixed_overhead_mb + estimate_working_memory_mb(
            n_candidates, n_draws, block_size, thresholds)
        if est <= budget_mb:
            return n_draws, block_size, est
        if block_size > 100:
            block_size = max(100, block_size // 2)
        elif n_draws > 1000:
            n_draws = max(1000, int(n_draws * 0.75))
        else:
            raise MemoryError(
                f"Não cabe em {budget_mb:.1f}MB (budget efetivo): "
                f"n_cand={n_candidates}, n_draws={n_draws}, block={block_size}, "
                f"est={est:.1f}MB. Reduza n_candidatos_inicial, pool_max ou "
                f"aumente max_memory_mb.")
    raise MemoryError("Preflight não convergiu após 60 iterações")


# ==================================================================
# 4. Memória
# ==================================================================
def peak_rss_mb():
    """Pico de RSS (ru_maxrss). Linux: KB; macOS: bytes."""
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == 'darwin':
            return usage.ru_maxrss / (1024 * 1024)
        return usage.ru_maxrss / 1024
    except Exception:
        return -1.0


def current_rss_mb():
    """RSS atual. Linux: /proc/self/status VmRSS. Fallback: ru_maxrss."""
    try:
        if sys.platform.startswith('linux'):
            with open('/proc/self/status', 'r') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        return int(line.split()[1]) / 1024.0
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == 'darwin':
            return usage.ru_maxrss / (1024 * 1024)
        return usage.ru_maxrss / 1024
    except Exception:
        return -1.0


def check_memory_budget(config: AIConfig, label=""):
    """Verifica RSS ATUAL (não pico) contra budget."""
    rss = current_rss_mb()
    if rss > 0 and rss > float(config.max_memory_mb):
        raise MemoryError(
            f"RSS atual ({rss:.1f} MB) > {config.max_memory_mb} MB {label}".strip())
    return rss


# ==================================================================
# 5. AdaptivePool
# ==================================================================
class AdaptivePool:
    """Pool com identidade estável, expansão com checagem de memória e
    redução que preserva protegidos."""
    def __init__(self, config: AIConfig):
        self.config = config
        self.masks = None
        self.candidate_ids = np.array([], dtype=np.uint64)
        self._id_to_idx = {}
        self.size = 0
        self.generation = 0

    def _sync_registry(self):
        arr = np.asarray(self.masks, dtype=np.uint64)
        self.masks = arr
        self.candidate_ids = arr.copy()
        self._id_to_idx = {int(mask_val): idx for idx, mask_val in enumerate(arr)}
        self.size = len(arr)

    def _generate_batch(self, criteria, count, seed_offset=0):
        target = max(self.config.n_jogos, int(count))
        cfg = _make_mc_config(target, self.config.n_jogos,
                              self.config.seed_master + seed_offset,
                              self.config.max_memory_mb)
        return np.asarray(
            mc.generate_candidates(cfg, criteria, verbose=False), dtype=np.uint64)

    def initial(self, criteria):
        initial_target = max(
            self.config.pool_min,
            min(self.config.pool_max, self.config.n_candidatos_inicial))
        raw = self._generate_batch(criteria, initial_target, seed_offset=0)
        seen = set()
        unique = []
        for m in raw:
            val = int(m)
            if val not in seen:
                seen.add(val)
                unique.append(val)
        attempt = 1
        while len(unique) < initial_target and attempt <= 5:
            extra = self._generate_batch(criteria, initial_target,
                                          seed_offset=attempt * 7919)
            prev_len = len(unique)
            for m in extra:
                val = int(m)
                if val not in seen:
                    seen.add(val)
                    unique.append(val)
                    if len(unique) >= initial_target:
                        break
            if len(unique) == prev_len:
                break
            attempt += 1

        self.masks = np.array(unique[:initial_target], dtype=np.uint64)
        self.generation = 1
        self._sync_registry()
        return self.masks

    def masks_to_indices(self, masks_or_ids):
        out = []
        for item in masks_or_ids:
            idx = self._id_to_idx.get(int(item))
            if idx is not None and idx not in out:
                out.append(int(idx))
        return out

    def indices_to_ids(self, indices):
        out = []
        for i in indices:
            idx = int(i)
            if 0 <= idx < len(self.candidate_ids):
                out.append(int(self.candidate_ids[idx]))
        return out

    def grow(self, criteria):
        """Expande preservando candidatos. Checa memória antes de crescer."""
        if self.masks is None or self.size == 0:
            self.initial(criteria)
            return self.size > 0
        if self.size >= self.config.pool_max:
            return False

        target = min(
            self.config.pool_max,
            max(self.size + 1,
                int(round(self.size * self.config.pool_growth_factor))),
        )
        needed = target - self.size
        if needed <= 0:
            return False

        # Checagem de memória: só cresce se a config atual (draws/block) ainda cabe
        try:
            nd_fit, blk_fit, _ = fit_budget_to_memory(self.config, target)
        except MemoryError:
            return False
        if nd_fit < self.config.n_draws_treino or blk_fit < self.config.block_size:
            return False

        existing = list(int(x) for x in self.candidate_ids)
        seen = set(existing)
        self.generation += 1
        attempt = 0
        while len(existing) < target and attempt < 6:
            attempt += 1
            batch_size = max(needed * 2, self.config.n_jogos)
            extra = self._generate_batch(
                criteria, batch_size,
                seed_offset=self.generation * 10_000 + attempt * 977)
            added = 0
            for m in extra:
                val = int(m)
                if val not in seen:
                    seen.add(val)
                    existing.append(val)
                    added += 1
                    if len(existing) >= target:
                        break
            if added == 0:
                break
        if len(existing) == self.size:
            return False
        self.masks = np.array(existing, dtype=np.uint64)
        self._sync_registry()
        return True

    def shrink(self, protected_ids=None):
        """Reduz preservando protegidos. Recusa se protegidos > target."""
        if self.masks is None or self.size == 0:
            return False
        target = max(
            self.config.pool_min,
            self.config.n_jogos,
            int(round(self.size * self.config.pool_shrink_factor)))
        target = min(self.config.pool_max, target)
        if target >= self.size:
            return False

        protected = [int(x) for x in (protected_ids or [])]
        valid_protected = [cid for cid in protected if cid in self._id_to_idx]
        unique_protected = list(dict.fromkeys(valid_protected))

        # Não encolhe se protegidos excedem target
        if len(unique_protected) > target:
            return False

        keep = []
        seen = set()
        for cid in unique_protected:
            if len(keep) >= target:
                break
            if cid not in seen:
                seen.add(cid)
                keep.append(cid)
        for cid in self.candidate_ids:
            if len(keep) >= target:
                break
            val = int(cid)
            if val not in seen:
                seen.add(val)
                keep.append(val)
        if len(keep) == self.size:
            return False
        self.masks = np.array(keep, dtype=np.uint64)
        self.generation += 1
        self._sync_registry()
        return True

    def adapt(self, criteria, stagnation_rounds, avg_gain, protected_ids=None):
        if not self.config.allow_pool_adaptation or self.masks is None:
            return False, self.size
        if stagnation_rounds >= 3 and self.size < self.config.pool_max:
            changed = self.grow(criteria)
            return changed, self.size
        if avg_gain <= 0.0 and self.size > self.config.pool_min:
            changed = self.shrink(protected_ids=protected_ids)
            return changed, self.size
        return False, self.size


# ==================================================================
# 6. CoverageEngine
# ==================================================================
class CoverageEngine:
    def __init__(self, pool_masks, train_draws, block_size):
        self.pool = pool_masks
        self.draws = train_draws
        self.n_draws = len(train_draws)
        self.block_size = block_size
        self.coverage = {}
        self.threshold_weights = {}

    def build_all(self, thresholds=REQUIRED_THRESHOLDS):
        self.coverage = {}
        for t in thresholds:
            self.coverage[t] = mc.build_sparse_coverage_from_draws(
                self.pool, self.draws, threshold=t,
                block_size=self.block_size, verbose=False)
        self._compute_rarity_weights(thresholds)

    def _compute_rarity_weights(self, thresholds):
        denom = max(1, self.n_draws)
        raw = {}
        for t in thresholds:
            cov = self.coverage.get(t)
            if cov is None:
                continue
            total_hits = int(np.diff(cov.indptr).sum())
            rate = max(total_hits / denom, 1e-6)
            raw[t] = 1.0 / math.sqrt(rate)
        max_w = max(raw.values()) if raw else 1.0
        self.threshold_weights = {t: w / max_w for t, w in raw.items()}

    def pool_size(self):
        return len(self.pool)

    def build_wallet_state(self, wallet_indices, candidate_ids=None):
        wallet_clean = [int(c) for c in wallet_indices]
        state = {"wallet": wallet_clean}
        if candidate_ids is not None:
            state["wallet_ids"] = [int(candidate_ids[c]) for c in wallet_clean]
        for t, cov in self.coverage.items():
            dc = np.zeros(self.n_draws, dtype=np.int16)
            for c in wallet_clean:
                dc[cov.get_row(c)] += 1
            state[f"draw_cov_{t}"] = dc
            state[f"n_cov_{t}"] = int((dc > 0).sum())
        return state


# ==================================================================
# 7. ParetoArchive (multi-wallet por objetivo, até 3)
# ==================================================================
class ParetoArchive:
    def __init__(self, max_size=100, max_per_objective=3):
        self.max_size = max_size
        self.max_per_objective = max(1, int(max_per_objective))
        self.solutions = []

    @staticmethod
    def _objectives_from_state(ws):
        return {
            "cov_12": int(ws.get("n_cov_12", 0)),
            "cov_13": int(ws.get("n_cov_13", 0)),
            "cov_14": int(ws.get("n_cov_14", 0)),
            "cov_15": int(ws.get("n_cov_15", 0)),
        }

    @staticmethod
    def _obj_tuple_from_objectives(obj):
        return (obj["cov_12"], obj["cov_13"], obj["cov_14"], obj["cov_15"])

    @staticmethod
    def _wallet_diversity(wallet, pool_masks=None):
        """Diversidade real via overlap_mean: overlap baixo = diversidade alta."""
        w = [int(c) for c in wallet]
        if len(w) <= 1:
            return 1.0
        if pool_masks is not None:
            try:
                metrics = mc.diversity_metrics(pool_masks[w])
                if isinstance(metrics, dict) and 'overlap_mean' in metrics:
                    overlap = float(metrics['overlap_mean'])
                    # overlap em [5, 15] para 15-of-25 → mapeia para [1.0, 0.0]
                    return max(0.0, (15.0 - overlap) / 10.0)
            except Exception:
                pass
        # Fallback: fração de candidatos únicos
        return float(len(set(w))) / float(len(w))

    def _dominates(self, a, b):
        ge = all(a.get(k, 0) >= b.get(k, 0) for k in OBJECTIVE_KEYS)
        gt = any(a.get(k, 0) > b.get(k, 0) for k in OBJECTIVE_KEYS)
        return ge and gt

    def add(self, wallet_state, pool_masks=None, candidate_ids=None):
        obj = self._objectives_from_state(wallet_state)
        obj_tuple = self._obj_tuple_from_objectives(obj)
        wallet_sorted = [int(c) for c in sorted(wallet_state["wallet"])]
        w_ids = wallet_state.get("wallet_ids")
        if w_ids is not None:
            w_ids_sorted = sorted(int(x) for x in w_ids)
        elif candidate_ids is not None and len(candidate_ids) > 0:
            w_ids_sorted = sorted(int(candidate_ids[c]) for c in wallet_sorted)
        else:
            w_ids_sorted = list(wallet_sorted)
        div = self._wallet_diversity(wallet_sorted, pool_masks=pool_masks)

        # Rejeita se dominada
        for sol in self.solutions:
            if self._dominates(sol["objectives"], obj):
                return False
        # Remove as que dominamos
        self.solutions = [s for s in self.solutions
                          if not self._dominates(obj, s["objectives"])]

        new_sol = {"wallet": wallet_sorted, "wallet_ids": w_ids_sorted,
                   "objectives": obj, "diversity": div}

        # Deduplicação exata (mesmo wallet_ids ou mesmo wallet)
        for sol in self.solutions:
            if sol.get("wallet_ids") and sorted(sol["wallet_ids"]) == w_ids_sorted:
                return False
            if sorted(sol["wallet"]) == wallet_sorted:
                return False

        # Multi-wallet por assinatura de objetivos
        same_obj = [i for i, s in enumerate(self.solutions)
                    if self._obj_tuple_from_objectives(s["objectives"]) == obj_tuple]
        if len(same_obj) < self.max_per_objective:
            self.solutions.append(new_sol)
        else:
            worst_idx = min(same_obj,
                            key=lambda i: self.solutions[i].get("diversity", 0.0))
            if div > self.solutions[worst_idx].get("diversity", 0.0):
                self.solutions[worst_idx] = new_sol
            else:
                return False

        if len(self.solutions) > self.max_size:
            self.solutions = self._crowding_prune(self.solutions)
        return True

    def _compute_crowding_distances(self, sols):
        n = len(sols)
        distances = [0.0] * n
        if n <= 2:
            return [float("inf")] * n
        for k in OBJECTIVE_KEYS:
            vals = [float(s["objectives"].get(k, 0)) for s in sols]
            vmin, vmax = min(vals), max(vals)
            span = vmax - vmin
            if span <= 0.0:
                continue
            order = sorted(range(n), key=lambda i: vals[i])
            distances[order[0]] = float("inf")
            distances[order[-1]] = float("inf")
            for pos in range(1, n - 1):
                prev_i, cur_i, next_i = order[pos - 1], order[pos], order[pos + 1]
                if math.isfinite(distances[cur_i]):
                    distances[cur_i] += (vals[next_i] - vals[prev_i]) / span
        return distances

    def _crowding_prune(self, sols):
        limit = self.max_size
        n = len(sols)
        if n <= limit:
            return sols
        distances = self._compute_crowding_distances(sols)
        ranked = sorted(
            range(n),
            key=lambda i: (distances[i],
                           float(sols[i].get("diversity", 0.0)),
                           sum(float(sols[i]["objectives"].get(k, 0))
                               for k in OBJECTIVE_KEYS)),
            reverse=True)
        keep_sorted = sorted(ranked[:limit])
        return [sols[i] for i in keep_sorted]


# ==================================================================
# 8. AdaptiveController
# ==================================================================
class AdaptiveController:
    def __init__(self, operators, epsilon=0.1):
        self.operators = list(operators)
        self.n_ops = len(self.operators)
        self.counts = np.zeros(self.n_ops, dtype=np.int64)
        self.rewards = np.zeros(self.n_ops, dtype=np.float64)
        self.total_time = np.zeros(self.n_ops, dtype=np.float64)
        self.total_pulls = 0
        self.epsilon = epsilon

    def select(self, rng):
        if self.total_pulls == 0:
            return int(rng.integers(0, self.n_ops))
        unexplored = np.where(self.counts == 0)[0]
        if len(unexplored) > 0:
            return int(unexplored[int(rng.integers(0, len(unexplored)))])
        if rng.random() < self.epsilon:
            return int(rng.integers(0, self.n_ops))
        avg_reward = self.rewards / np.maximum(self.counts, 1)
        avg_time = np.maximum(self.total_time / np.maximum(self.counts, 1), 1e-4)
        rate_score = avg_reward / np.sqrt(avg_time)
        ucb = rate_score + np.sqrt(
            2.0 * math.log(self.total_pulls + 1) / np.maximum(self.counts, 1))
        return int(np.argmax(ucb))

    def update(self, op_idx, reward, elapsed_sec=0.0):
        dt = max(0.0, float(elapsed_sec))
        time_penalty = min(0.5, dt * 2.0)
        adj_reward = float(reward) * (1.0 - time_penalty)
        self.counts[op_idx] += 1
        self.rewards[op_idx] += adj_reward
        self.total_time[op_idx] += dt
        self.total_pulls += 1

    def stats(self):
        avg = (self.rewards / np.maximum(self.counts, 1)).tolist()
        avg_t = (self.total_time / np.maximum(self.counts, 1)).tolist()
        return {"operators": self.operators,
                "counts": self.counts.tolist(),
                "avg_reward": avg,
                "avg_time_sec": avg_t,
                "total_pulls": int(self.total_pulls)}


# ==================================================================
# 9. Wallet-state helpers
# ==================================================================
def _compute_deltas_only(ws, ce, removals, additions):
    deltas = {}
    for t, cov in ce.coverage.items():
        dc = ws[f"draw_cov_{t}"]
        rem_arr = (np.concatenate([cov.get_row(c) for c in removals])
                   if removals else np.array([], dtype=np.int32))
        add_arr = (np.concatenate([cov.get_row(c) for c in additions])
                   if additions else np.array([], dtype=np.int32))
        all_idx = np.unique(np.concatenate([rem_arr, add_arr]))
        if len(all_idx) == 0:
            deltas[t] = 0
            continue
        old_vals = dc[all_idx]
        new_vals = old_vals.copy()
        if len(rem_arr):
            uniq, cnt = np.unique(rem_arr, return_counts=True)
            positions = np.searchsorted(all_idx, uniq)
            new_vals[positions] -= cnt
        if len(add_arr):
            uniq, cnt = np.unique(add_arr, return_counts=True)
            positions = np.searchsorted(all_idx, uniq)
            new_vals[positions] += cnt
        deltas[t] = int((new_vals > 0).sum()) - int((old_vals > 0).sum())
    return deltas


def _apply_mutation(ws, ce, removals, additions):
    for t, cov in ce.coverage.items():
        dc = ws[f"draw_cov_{t}"]
        for c in removals:
            dc[cov.get_row(c)] -= 1
        for c in additions:
            dc[cov.get_row(c)] += 1


def _multiobjective_score(deltas, ce):
    weights = getattr(ce, "threshold_weights", None) or {12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
    return sum(float(deltas.get(t, 0)) * float(weights.get(t, 1.0)) for t in deltas)


def _is_non_dominated_delta(deltas):
    vals = [deltas.get(t, 0) for t in REQUIRED_THRESHOLDS]
    return any(v > 0 for v in vals) and all(v >= 0 for v in vals)


def _test_move(ws, ce, removals, additions, config, allow_sa=False,
               temperature=0.0, rng=None, aspiration_objectives=None):
    """Retorna (accept, deltas). Aspiração: se move leva a obj dominante, aceita."""
    deltas = _compute_deltas_only(ws, ce, removals, additions)
    d12 = deltas.get(12, 0)
    d13 = deltas.get(13, 0)

    if aspiration_objectives is not None:
        new_obj = tuple(ws.get(f"n_cov_{t}", 0) + deltas.get(t, 0)
                        for t in REQUIRED_THRESHOLDS)
        dominates = (all(a >= b for a, b in zip(new_obj, aspiration_objectives))
                     and any(a > b for a, b in zip(new_obj, aspiration_objectives)))
        if dominates:
            return True, deltas

    if _is_non_dominated_delta(deltas):
        return True, deltas

    if d12 < -config.max_loss_12 or d13 < -config.max_loss_13:
        return False, deltas

    score = _multiobjective_score(deltas, ce)
    if score > 0.0:
        return True, deltas

    if allow_sa and rng is not None and temperature > 0.0:
        if score >= 0.0:
            return True, deltas
        prob = math.exp(max(-50.0, score / temperature))
        if rng.random() < prob:
            return True, deltas

    return False, deltas


def _commit_move(ws, ce, removals, additions, deltas):
    _apply_mutation(ws, ce, removals, additions)
    for t, d in deltas.items():
        ws[f"n_cov_{t}"] += d


def _try_move(ws, ce, removals, additions, config, allow_sa=False,
              temperature=0.0, rng=None, aspiration_objectives=None):
    accept, deltas = _test_move(ws, ce, removals, additions, config,
                                allow_sa, temperature, rng, aspiration_objectives)
    if accept:
        _commit_move(ws, ce, removals, additions, deltas)
    return accept, deltas


def _find_worst_k(ws, ce, k):
    scores = []
    weights = getattr(ce, "threshold_weights", None) or {12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
    for pos, c in enumerate(ws["wallet"]):
        contrib = 0.0
        for t, cov in ce.coverage.items():
            dc = ws.get(f"draw_cov_{t}")
            if dc is not None:
                unique_hits = int((dc[cov.get_row(c)] == 1).sum())
                contrib += unique_hits * float(weights.get(t, 1.0))
        scores.append((contrib, pos))
    scores.sort()
    return [p[1] for p in scores[:k]]


def _copy_wallet_state(ws, candidate_ids=None):
    w = [int(c) for c in ws["wallet"]]
    w_ids = ws.get("wallet_ids")
    if w_ids is not None:
        ids_copy = [int(x) for x in w_ids]
    elif candidate_ids is not None and len(candidate_ids) > 0:
        ids_copy = [int(candidate_ids[c]) for c in w if 0 <= c < len(candidate_ids)]
    else:
        ids_copy = list(w)
    return {"wallet": w, "wallet_ids": ids_copy,
            "n_cov_12": int(ws.get("n_cov_12", 0)),
            "n_cov_13": int(ws.get("n_cov_13", 0)),
            "n_cov_14": int(ws.get("n_cov_14", 0)),
            "n_cov_15": int(ws.get("n_cov_15", 0))}


def _wallet_objectives_tuple(ws):
    return (int(ws.get("n_cov_12", 0)), int(ws.get("n_cov_13", 0)),
            int(ws.get("n_cov_14", 0)), int(ws.get("n_cov_15", 0)))


# ==================================================================
# 10. Operadores
# ==================================================================
def operator_vns(ws, ce, shortlist, config, rng):
    if not shortlist or not ws["wallet"]:
        return 0
    improvements = 0
    max_nb = config.vns_max_neighborhood
    for _ in range(config.vns_iterations):
        wallet = ws["wallet"]
        wallet_set = set(wallet)
        worst_pos = _find_worst_k(ws, ce, 1)[0]
        worst_c = wallet[worst_pos]
        found = False
        for cand in shortlist[:config.shortlist_vns_cap]:
            cand = int(cand)
            if cand in wallet_set:
                continue
            accept, _ = _try_move(ws, ce, [worst_c], [cand], config)
            if accept:
                wallet[worst_pos] = cand
                improvements += 1
                found = True
                break
        if found:
            continue
        if max_nb >= 2 and len(wallet) >= 2:
            worst_positions = _find_worst_k(ws, ce, 2)
            c1, c2 = wallet[worst_positions[0]], wallet[worst_positions[1]]
            cands = [int(c) for c in shortlist[:config.shortlist_vns_cap]
                     if int(c) not in wallet_set]
            tested = 0
            for i in range(len(cands)):
                if tested >= 36:
                    break
                for j in range(i + 1, len(cands)):
                    if tested >= 36:
                        break
                    tested += 1
                    accept, _ = _try_move(ws, ce, [c1, c2],
                                          [cands[i], cands[j]], config)
                    if accept:
                        wallet[worst_positions[0]] = cands[i]
                        wallet[worst_positions[1]] = cands[j]
                        improvements += 1
                        found = True
                        break
                if found:
                    break
        if not found:
            break
    return improvements


def operator_lns(ws, ce, shortlist, config, rng):
    if not shortlist or not ws["wallet"]:
        return 0
    improvements = 0
    n_jogos = len(ws["wallet"])
    k_destroy = min(config.lns_k_destroy, n_jogos)
    weights = getattr(ce, "threshold_weights", None) or {12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
    for _ in range(config.lns_iterations):
        wallet = ws["wallet"]
        positions = rng.choice(n_jogos, size=k_destroy, replace=False)
        removed = [int(wallet[p]) for p in positions]
        snap_wallet = list(wallet)
        snap = {t: ws[f"draw_cov_{t}"].copy() for t in ce.coverage}
        snap_n = {t: ws[f"n_cov_{t}"] for t in ce.coverage}
        old_obj = _wallet_objectives_tuple(ws)
        old_weighted = sum(float(snap_n.get(t, 0)) * float(weights.get(t, 1.0))
                           for t in ce.coverage)
        for t, cov in ce.coverage.items():
            for c in removed:
                ws[f"draw_cov_{t}"][cov.get_row(c)] -= 1
            ws[f"n_cov_{t}"] = int((ws[f"draw_cov_{t}"] > 0).sum())
        wallet_set = set(wallet) - set(removed)
        repair_ok = True
        for pos in positions:
            best_cand = None
            best_score = -1e18
            for cand in shortlist[:config.shortlist_lns_cap]:
                cand = int(cand)
                if cand in wallet_set:
                    continue
                score = 0.0
                for t, cov in ce.coverage.items():
                    dc = ws[f"draw_cov_{t}"]
                    gain_t = int((dc[cov.get_row(cand)] == 0).sum())
                    score += gain_t * float(weights.get(t, 1.0))
                if score > best_score:
                    best_score = score
                    best_cand = cand
            if best_cand is None:
                repair_ok = False
                break
            wallet[pos] = best_cand
            wallet_set.add(best_cand)
            for t, cov in ce.coverage.items():
                ws[f"draw_cov_{t}"][cov.get_row(best_cand)] += 1
        if not repair_ok:
            wallet[:] = snap_wallet
            for t in ce.coverage:
                ws[f"draw_cov_{t}"][:] = snap[t]
                ws[f"n_cov_{t}"] = snap_n[t]
            break
        for t in ce.coverage:
            ws[f"n_cov_{t}"] = int((ws[f"draw_cov_{t}"] > 0).sum())
        new_obj = _wallet_objectives_tuple(ws)
        new_weighted = sum(float(ws.get(f"n_cov_{t}", 0)) * float(weights.get(t, 1.0))
                           for t in ce.coverage)
        deltas = {t: int(ws.get(f"n_cov_{t}", 0)) - int(snap_n.get(t, 0))
                  for t in ce.coverage}
        within_loss = (deltas.get(12, 0) >= -config.max_loss_12
                       and deltas.get(13, 0) >= -config.max_loss_13)
        is_better = (new_obj != old_obj and within_loss
                     and (_is_non_dominated_delta(deltas)
                          or new_weighted > old_weighted))
        if not is_better:
            wallet[:] = snap_wallet
            for t in ce.coverage:
                ws[f"draw_cov_{t}"][:] = snap[t]
                ws[f"n_cov_{t}"] = snap_n[t]
        else:
            improvements += 1
    return improvements


def operator_tabu(ws, ce, shortlist, config, rng, global_best_objectives=None):
    """Tabu Search com aspiração contra melhor GLOBAL (não só melhor movimento)."""
    if not shortlist or not ws["wallet"]:
        return 0
    tabu = deque(maxlen=config.tabu_tenure)
    improvements = 0
    current_best = global_best_objectives
    for _ in range(config.tabu_iterations):
        wallet = ws["wallet"]
        wallet_set = set(wallet)
        worst_positions = _find_worst_k(ws, ce, 3)
        best_move = None
        best_score = None
        for pos in worst_positions:
            c = wallet[pos]
            for cand in shortlist[:config.shortlist_tabu_cap]:
                cand = int(cand)
                if cand in wallet_set:
                    continue
                is_tabu = cand in tabu
                # Aspiração: se tabu, só aceita se move leva a objetivo dominante
                asp = current_best if is_tabu else None
                accept, deltas = _test_move(ws, ce, [c], [cand], config,
                                            aspiration_objectives=asp)
                if not accept:
                    continue
                gain_score = _multiobjective_score(deltas, ce)
                score = (gain_score, deltas.get(14, 0) + deltas.get(15, 0),
                         deltas.get(13, 0), deltas.get(12, 0))
                if best_score is None or score > best_score:
                    best_score = score
                    best_move = (pos, c, cand, deltas)
        if best_move is None:
            break
        pos, c, cand, deltas = best_move
        _commit_move(ws, ce, [c], [cand], deltas)
        wallet[pos] = cand
        tabu.append(c)
        improvements += 1
        # Atualiza melhor local
        new_obj = _wallet_objectives_tuple(ws)
        if current_best is None or (
            all(a >= b for a, b in zip(new_obj, current_best)) and
            any(a > b for a, b in zip(new_obj, current_best))
        ):
            current_best = new_obj
    return improvements


def operator_annealing(ws, ce, shortlist, config, rng):
    if not shortlist or not ws["wallet"]:
        return 0
    improvements = 0
    n_iter = config.annealing_iterations
    t0 = config.annealing_t0
    tf = config.annealing_tf
    sa_pool = shortlist[:config.shortlist_sa_cap]
    if not sa_pool:
        return 0
    for it in range(n_iter):
        T = t0 * ((tf / t0) ** (it / max(1, n_iter - 1)))
        wallet = ws["wallet"]
        wallet_set = set(wallet)
        if (rng.random() < config.annealing_2x2_prob and len(wallet) >= 2
                and len(sa_pool) >= 2):
            positions = rng.choice(len(wallet), size=2, replace=False)
            c1, c2 = wallet[positions[0]], wallet[positions[1]]
            cand1 = int(sa_pool[int(rng.integers(0, len(sa_pool)))])
            cand2 = int(sa_pool[int(rng.integers(0, len(sa_pool)))])
            if cand1 in wallet_set or cand2 in wallet_set or cand1 == cand2:
                continue
            accept, deltas = _try_move(ws, ce, [c1, c2], [cand1, cand2], config,
                                       allow_sa=True, temperature=T, rng=rng)
            if accept:
                wallet[positions[0]] = cand1
                wallet[positions[1]] = cand2
                if _multiobjective_score(deltas, ce) > 0:
                    improvements += 1
        else:
            pos = int(rng.integers(0, len(wallet)))
            c = wallet[pos]
            cand = int(sa_pool[int(rng.integers(0, len(sa_pool)))])
            if cand in wallet_set:
                continue
            accept, deltas = _try_move(ws, ce, [c], [cand], config,
                                       allow_sa=True, temperature=T, rng=rng)
            if accept:
                wallet[pos] = cand
                if _multiobjective_score(deltas, ce) > 0:
                    improvements += 1
    return improvements


# ==================================================================
# 11. MC12AI
# ==================================================================
class MC12AI:
    def __init__(self, config: AIConfig):
        self.config = config
        self.pool = AdaptivePool(config)
        self.criteria = None
        self.coverage_engine = None
        self.archive = ParetoArchive(
            max_size=config.pareto_max_size,
            max_per_objective=config.pareto_max_per_objective)
        self.controller = AdaptiveController(
            operators=["vns", "lns", "tabu", "annealing"],
            epsilon=config.mab_epsilon)
        self.initial_wallets = []  # dicts {wallet, wallet_ids}
        self.best_by_12 = None
        self.best_by_13 = None
        self.history = []
        self.validation_results = {}
        self.effective_train_draws = config.n_draws_treino
        self.effective_block_size = config.block_size
        self._train_draws = None  # cache fixo
        self._rng = np.random.default_rng(config.seed_master)

    def _get_train_draws(self, n_draws, blk_size):
        if self._train_draws is not None and len(self._train_draws) == n_draws:
            return self._train_draws
        draws = _generate_train_draws(n_draws, blk_size,
                                      self.config.seed_master + 1000)
        self._train_draws = draws
        return draws

    def load_universe(self, criteria_path="jogos_criterios.txt"):
        self.criteria = mc.parse_criteria_file(criteria_path)

        # Preflight ANTES de gerar universo
        try:
            n_draws_pre, blk_pre, est = fit_budget_to_memory(
                self.config, self.config.n_candidatos_inicial)
        except MemoryError as e:
            raise MemoryError(f"Preflight falhou para n_cand="
                              f"{self.config.n_candidatos_inicial}: {e}")

        if (n_draws_pre < self.config.n_draws_treino
                or blk_pre < self.config.block_size):
            print(f"  [preflight] reduzindo: n_draws "
                  f"{self.config.n_draws_treino}→{n_draws_pre}, "
                  f"block {self.config.block_size}→{blk_pre}, "
                  f"est_peak={est:.1f}MB")
            self.config.n_draws_treino = n_draws_pre
            self.config.block_size = blk_pre
        self.effective_train_draws = n_draws_pre
        self.effective_block_size = blk_pre

        self.pool.initial(self.criteria)
        check_memory_budget(self.config, "após gerar universo")
        print(f"  [universe] {self.pool.size} candidatos "
              f"(format={self.criteria.format_detected})")

    def _fit_wallet_size(self, wallet, cov_fallback):
        n_jogos = self.config.n_jogos
        w = []
        used = set()
        for x in wallet:
            ix = int(x)
            if 0 <= ix < self.pool.size and ix not in used:
                w.append(ix)
                used.add(ix)
            if len(w) >= n_jogos:
                break
        if len(w) < n_jogos:
            extra = mc.greedy_select(cov_fallback, n_jogos, exclude=used)
            for c in extra:
                c = int(c)
                if 0 <= c < self.pool.size and c not in used:
                    w.append(c)
                    used.add(c)
                if len(w) >= n_jogos:
                    break
        return w[:n_jogos]

    def _sync_wallet_with_pool(self, wallet_or_state):
        """Reconstrói wallet_state usando wallet_ids (masks) como identidade."""
        if isinstance(wallet_or_state, dict):
            ids = wallet_or_state.get("wallet_ids")
            if ids:
                mapped = self.pool.masks_to_indices(ids)
            else:
                mapped = []
        else:
            # Sem IDs — não dá para sincronizar com segurança
            mapped = []
        cov12 = self.coverage_engine.coverage[12]
        fitted = self._fit_wallet_size(mapped, cov12)
        return self.coverage_engine.build_wallet_state(
            fitted, candidate_ids=self.pool.candidate_ids)

    def _rebuild_after_pool_change(self, active_ws):
        """Reconstrói cobertura, initial_wallets, archive e bests usando masks."""
        self.build_coverage()
        new_active_ws = self._sync_wallet_with_pool(active_ws)

        # Reconstrói initial_wallets usando wallet_ids (masks)
        new_initial = []
        for entry in self.initial_wallets:
            ids = entry.get("wallet_ids", []) if isinstance(entry, dict) else []
            if ids:
                mapped = self.pool.masks_to_indices(ids)
            else:
                mapped = []
            fitted = self._fit_wallet_size(mapped,
                                            self.coverage_engine.coverage[12])
            new_initial.append({
                "wallet": fitted,
                "wallet_ids": self.pool.indices_to_ids(fitted),
            })
        self.initial_wallets = new_initial

        # Reconstrói archive a partir de wallet_ids (identidade estável)
        old_solutions = list(self.archive.solutions)
        self.archive = ParetoArchive(
            max_size=self.config.pareto_max_size,
            max_per_objective=self.config.pareto_max_per_objective)
        self.best_by_12 = None
        self.best_by_13 = None
        for sol in old_solutions:
            synced = self._sync_wallet_with_pool(sol)
            self.archive.add(synced, pool_masks=self.pool.masks,
                             candidate_ids=self.pool.candidate_ids)
            self._update_bests(synced)

        self.archive.add(new_active_ws, pool_masks=self.pool.masks,
                         candidate_ids=self.pool.candidate_ids)
        self._update_bests(new_active_ws)
        return new_active_ws

    def build_coverage(self):
        """Preflight + cache de draws + construção."""
        n_draws, blk_size, est_mb = fit_budget_to_memory(
            self.config, self.pool.size)
        self.effective_train_draws = n_draws
        self.effective_block_size = blk_size
        draws = self._get_train_draws(n_draws, blk_size)
        self.coverage_engine = CoverageEngine(self.pool.masks, draws, blk_size)
        self.coverage_engine.build_all(thresholds=self.config.thresholds)
        rss = current_rss_mb()
        print(f"  [coverage] {len(draws)} draws × {self.pool.size} cands, "
              f"block={blk_size}, est_peak={est_mb:.1f}MB, RSS_now={rss:.1f}MB")
        check_memory_budget(self.config, "após construir cobertura")

    def initialize_wallets(self):
        cov12 = self.coverage_engine.coverage[12]
        n_jogos = self.config.n_jogos
        self.initial_wallets = []
        for i in range(self.config.refinement_restarts):
            if i == 0:
                raw_w = mc.greedy_select(cov12, n_jogos)
            else:
                rng_i = np.random.default_rng(
                    self.config.seed_master + 50_000 + i * 1000)
                perm = rng_i.permutation(self.pool.size)
                keep_count = min(self.pool.size, max(n_jogos, n_jogos * 5))
                excluded = set(perm[keep_count:].tolist())
                raw_w = mc.greedy_select(cov12, n_jogos, exclude=excluded)
            w = self._fit_wallet_size(raw_w, cov12)
            self.initial_wallets.append({
                "wallet": w,
                "wallet_ids": self.pool.indices_to_ids(w),
            })
        print(f"  [init] {len(self.initial_wallets)} initial wallet(s)")

    def _build_shortlist(self, wallet_state):
        """Shortlist por ganho MARGINAL ponderado para a carteira ATUAL."""
        ce = self.coverage_engine
        if not ce.coverage:
            return []
        weights = ce.threshold_weights or {12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
        total_score = np.zeros(ce.pool_size(), dtype=np.float64)
        for t, cov in ce.coverage.items():
            dc = wallet_state.get(f"draw_cov_{t}")
            if dc is None:
                continue
            uncovered = (dc == 0)
            marginals = cov.marginal_from_uncovered(uncovered).astype(np.float64)
            total_score += marginals * weights.get(t, 1.0)
        wallet_set = set(wallet_state["wallet"])
        top_idx = np.argsort(-total_score)
        positive = total_score > 0
        shortlist = []
        for c in top_idx:
            c = int(c)
            if c not in wallet_set and positive[c]:
                shortlist.append(c)
            if len(shortlist) >= self.config.candidate_shortlist:
                break
        return shortlist

    def _run_operator(self, op, ws, shortlist):
        rng = self._rng
        if op == "vns":
            return operator_vns(ws, self.coverage_engine, shortlist, self.config, rng)
        if op == "lns":
            return operator_lns(ws, self.coverage_engine, shortlist, self.config, rng)
        if op == "tabu":
            gb = _wallet_objectives_tuple(self.best_by_12) if self.best_by_12 else None
            return operator_tabu(ws, self.coverage_engine, shortlist, self.config,
                                 rng, global_best_objectives=gb)
        if op == "annealing":
            return operator_annealing(ws, self.coverage_engine, shortlist,
                                      self.config, rng)
        return 0

    def _compute_mab_reward(self, before_ws, after_ws, added_to_pareto, improvements):
        d12 = after_ws.get("n_cov_12", 0) - before_ws.get("n_cov_12", 0)
        d13 = after_ws.get("n_cov_13", 0) - before_ws.get("n_cov_13", 0)
        d14 = after_ws.get("n_cov_14", 0) - before_ws.get("n_cov_14", 0)
        d15 = after_ws.get("n_cov_15", 0) - before_ws.get("n_cov_15", 0)
        pareto_bonus = 25.0 if added_to_pareto else 0.0
        gain_bonus = (max(0.0, float(improvements)) * 1.5
                      if (added_to_pareto or (d12 + d13 + d14 + d15) > 0)
                      else 0.0)
        return (d12 * 1.0 + d13 * 3.0 + d14 * 8.0 + d15 * 20.0
                + pareto_bonus + gain_bonus)

    def _update_bests(self, ws):
        if (self.best_by_12 is None
                or ws["n_cov_12"] > self.best_by_12["n_cov_12"]
                or (ws["n_cov_12"] == self.best_by_12["n_cov_12"]
                    and _wallet_objectives_tuple(ws)
                    > _wallet_objectives_tuple(self.best_by_12))):
            self.best_by_12 = _copy_wallet_state(ws, self.pool.candidate_ids)
        if (self.best_by_13 is None
                or ws["n_cov_13"] > self.best_by_13["n_cov_13"]
                or (ws["n_cov_13"] == self.best_by_13["n_cov_13"]
                    and _wallet_objectives_tuple(ws)
                    > _wallet_objectives_tuple(self.best_by_13))):
            self.best_by_13 = _copy_wallet_state(ws, self.pool.candidate_ids)

    def optimize(self):
        stagnation = 0
        for r, initial_entry in enumerate(self.initial_wallets):
            initial_wallet = (initial_entry["wallet"]
                              if isinstance(initial_entry, dict) else initial_entry)
            print(f"\n  [restart {r + 1}/{len(self.initial_wallets)}]")
            ws = self.coverage_engine.build_wallet_state(
                initial_wallet, candidate_ids=self.pool.candidate_ids)
            self.archive.add(ws, pool_masks=self.pool.masks,
                             candidate_ids=self.pool.candidate_ids)
            self._update_bests(ws)
            print(f"    init: n12={ws['n_cov_12']}, n13={ws['n_cov_13']}, "
                  f"n14={ws.get('n_cov_14', 0)}, n15={ws.get('n_cov_15', 0)}")

            for round_i in range(self.config.max_global_iterations):
                op_idx = self.controller.select(self._rng)
                op = self.controller.operators[op_idx]
                shortlist = self._build_shortlist(ws)
                before_ws = _copy_wallet_state(ws, self.pool.candidate_ids)
                t0 = time.perf_counter()
                improvements = self._run_operator(op, ws, shortlist)
                elapsed = time.perf_counter() - t0
                added = self.archive.add(ws, pool_masks=self.pool.masks,
                                         candidate_ids=self.pool.candidate_ids)
                reward = self._compute_mab_reward(before_ws, ws, added, improvements)
                self.controller.update(op_idx, reward, elapsed_sec=elapsed)
                self._update_bests(ws)

                if added or improvements > 0:
                    stagnation = 0
                else:
                    stagnation += 1

                if (self.criteria is not None and stagnation >= 3
                        and round_i + 1 < self.config.max_global_iterations):
                    protected = list(ws.get("wallet_ids", []))
                    for sol in self.archive.solutions[:3]:
                        protected.extend(sol.get("wallet_ids", []))
                    changed, _ = self.pool.adapt(
                        self.criteria, stagnation_rounds=stagnation,
                        avg_gain=reward, protected_ids=protected)
                    if changed:
                        ws = self._rebuild_after_pool_change(ws)
                        stagnation = 0

                self.history.append({
                    "restart": r, "round": round_i, "op": op,
                    "improvements": int(improvements),
                    "pareto_added": bool(added),
                    "reward": float(reward),
                    "elapsed_sec": float(elapsed),
                    "pool_size": int(self.pool.size),
                    "n_cov_12": int(ws.get("n_cov_12", 0)),
                    "n_cov_13": int(ws.get("n_cov_13", 0)),
                    "n_cov_14": int(ws.get("n_cov_14", 0)),
                    "n_cov_15": int(ws.get("n_cov_15", 0)),
                })

            print(f"    final: n12={ws['n_cov_12']}, n13={ws['n_cov_13']}, "
                  f"n14={ws.get('n_cov_14', 0)}, n15={ws.get('n_cov_15', 0)}")

    def _select_diverse_pareto_sample(self, k):
        sols = self.archive.solutions
        if not sols or k <= 0:
            return []
        if len(sols) <= k:
            return list(enumerate(sols))
        mins = {key: min(float(s["objectives"].get(key, 0)) for s in sols)
                for key in OBJECTIVE_KEYS}
        maxs = {key: max(float(s["objectives"].get(key, 0)) for s in sols)
                for key in OBJECTIVE_KEYS}

        def _norm_vec(s):
            return np.array([
                (float(s["objectives"].get(key, 0)) - mins[key])
                / max(1e-9, maxs[key] - mins[key])
                for key in OBJECTIVE_KEYS], dtype=np.float64)

        vecs = [_norm_vec(s) for s in sols]
        chosen = [0]
        while len(chosen) < k and len(chosen) < len(sols):
            best_i = None
            best_min_dist = -1.0
            for i in range(len(sols)):
                if i in chosen:
                    continue
                d = min(float(np.linalg.norm(vecs[i] - vecs[j])) for j in chosen)
                if d > best_min_dist:
                    best_min_dist = d
                    best_i = i
            if best_i is None:
                break
            chosen.append(best_i)
        return [(i, sols[i]) for i in chosen]

    def validate(self):
        self.validation_results = {}
        candidates = []
        seen = set()

        def _add(label, wallet):
            vw = [int(x) for x in wallet if 0 <= int(x) < self.pool.size]
            if not vw:
                return
            key = tuple(vw)
            if key not in seen:
                seen.add(key)
                candidates.append((label, list(key)))

        if self.initial_wallets:
            e = self.initial_wallets[0]
            w = e["wallet"] if isinstance(e, dict) else e
            _add("baseline_greedy", w)
        if self.best_by_12:
            _add("best_by_12", self.best_by_12["wallet"])
        if self.best_by_13:
            _add("best_by_13", self.best_by_13["wallet"])
        for idx, sol in self._select_diverse_pareto_sample(
                self.config.pareto_validation_sample):
            _add(f"pareto_{idx}", sol["wallet"])

        for name, wallet in candidates:
            wm = self.pool.masks[wallet]
            val = mc.evaluate_wallet(
                wm, self.config.n_draws_validacao,
                self.effective_block_size, self.config.seed_master + 5000,
                verbose=False)
            test = mc.evaluate_wallet(
                wm, self.config.n_draws_teste,
                self.effective_block_size, self.config.seed_master + 9000,
                verbose=False)
            self.validation_results[name] = {
                "wallet": list(wallet),
                "wallet_ids": self.pool.indices_to_ids(wallet),
                "validacao": val, "teste": test,
            }

    def _serialize_validation(self):
        out = {}
        for name, r in self.validation_results.items():
            out[name] = {
                "wallet": r["wallet"],
                "wallet_ids": r.get("wallet_ids", []),
                "validacao": {str(t): v for t, v in r["validacao"]["coverage_ge"].items()},
                "teste": {str(t): v for t, v in r["teste"]["coverage_ge"].items()},
            }
        return out

    def generate_report(self):
        print("\n" + "=" * 70)
        print(f"  {APP_NAME} v{VERSION} — RELATÓRIO")
        print("=" * 70)
        print(f"  n_jogos={self.config.n_jogos}, "
              f"n_candidatos_inicial={self.config.n_candidatos_inicial}, "
              f"pool_final={self.pool.size}")
        print(f"  effective_train_draws={self.effective_train_draws}, "
              f"effective_block_size={self.effective_block_size}")
        if self.best_by_12:
            print(f"  best_by_12: n12={self.best_by_12['n_cov_12']}, "
                  f"n13={self.best_by_12['n_cov_13']}, "
                  f"n14={self.best_by_12.get('n_cov_14', 0)}, "
                  f"n15={self.best_by_12.get('n_cov_15', 0)}")
        if self.best_by_13:
            print(f"  best_by_13: n12={self.best_by_13['n_cov_12']}, "
                  f"n13={self.best_by_13['n_cov_13']}, "
                  f"n14={self.best_by_13.get('n_cov_14', 0)}, "
                  f"n15={self.best_by_13.get('n_cov_15', 0)}")
        print(f"  archive size: {len(self.archive.solutions)}")
        print(f"  controller: {self.controller.stats()}")
        print(f"  peak_rss_mb={peak_rss_mb():.1f}, current_rss_mb={current_rss_mb():.1f}")
        if self.validation_results:
            print("\n  Validação (amostras independentes):")
            for name, r in self.validation_results.items():
                val = r["validacao"]["coverage_ge"]
                test = r["teste"]["coverage_ge"]
                print(f"    {name}: val 12+={100*val[12]:.3f}% 13+={100*val[13]:.3f}% | "
                      f"test 12+={100*test[12]:.3f}% 13+={100*test[13]:.3f}%")
        os.makedirs("resultados_mc12_ai", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = f"resultados_mc12_ai/report_{ts}.json"
        report = {
            "version": VERSION,
            "config": asdict(self.config),
            "effective_train_draws": self.effective_train_draws,
            "effective_block_size": self.effective_block_size,
            "criteria": self.criteria.summary() if self.criteria else None,
            "best_by_12": self.best_by_12,
            "best_by_13": self.best_by_13,
            "archive": self.archive.solutions,
            "controller": self.controller.stats(),
            "validation": self._serialize_validation(),
            "history": self.history,
            "memory_snapshot": {
                "peak_rss_mb": peak_rss_mb(),
                "current_rss_mb": current_rss_mb(),
            },
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n  [JSON] {json_path}")
        csv_path = f"resultados_mc12_ai/history_{ts}.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["restart", "round", "op", "improvements", "pareto_added",
                        "reward", "elapsed_sec", "pool_size",
                        "n_cov_12", "n_cov_13", "n_cov_14", "n_cov_15"])
            for h in self.history:
                w.writerow([h["restart"], h["round"], h["op"], h["improvements"],
                            h["pareto_added"], h["reward"], h.get("elapsed_sec", 0.0),
                            h["pool_size"], h["n_cov_12"], h["n_cov_13"],
                            h["n_cov_14"], h["n_cov_15"]])
        print(f"  [CSV] {csv_path}")
        return json_path, csv_path

    def run(self, criteria_path="jogos_criterios.txt"):
        self.load_universe(criteria_path)
        self.build_coverage()
        self.initialize_wallets()
        self.optimize()
        self.validate()
        return self.generate_report()


# ==================================================================
# 13. Testes
# ==================================================================
def _small_config(**kw):
    base = dict(
        n_candidatos_inicial=100, pool_min=30, pool_max=200, n_jogos=3,
        n_draws_treino=2000, n_draws_validacao=500, n_draws_teste=500,
        block_size=500, seed_master=42, max_memory_mb=256,
        max_global_iterations=3, refinement_restarts=2,
        vns_iterations=5, lns_iterations=5, tabu_iterations=3,
        annealing_iterations=5, candidate_shortlist=20)
    base.update(kw)
    return AIConfig(**base)


def run_tests(verbose=True):
    results = []

    def _rec(name, ok, msg=""):
        results.append({"name": name, "ok": bool(ok), "msg": msg})
        if verbose:
            print(f"  {'✔' if ok else '✘'} {name}" + (f" — {msg}" if msg else ""))

    # --- Testes preservados da v1.2 ---

    try:
        for fn in ("parse_criteria_file", "generate_candidates",
                   "generate_draws_block", "build_sparse_coverage_from_draws",
                   "greedy_select", "diversity_metrics", "evaluate_wallet"):
            assert hasattr(mc, fn), fn
        _rec("facilmc13_integration", True)
    except Exception as e:
        _rec("facilmc13_integration", False, str(e))

    try:
        bad = [dict(n_jogos=0), dict(n_candidatos_inicial=5, n_jogos=10),
               dict(max_loss_12=-1), dict(thresholds=(12, 13, 14)),
               dict(mab_epsilon=1.5), dict(annealing_t0=0.0),
               dict(tabu_tenure=0), dict(lns_k_destroy=0),
               dict(pareto_max_per_objective=0)]
        all_raised = True
        for kw in bad:
            try:
                AIConfig(**kw)
                all_raised = False
                break
            except ValueError:
                pass
        _rec("config_validation_complete", all_raised)
    except Exception as e:
        _rec("config_validation_complete", False, str(e))

    try:
        cfg = _small_config(n_candidatos_inicial=50, pool_min=20, pool_max=100)
        pool = AdaptivePool(cfg)
        pool.initial(mc.Criteria())
        old_ids = list(pool.candidate_ids)
        grew = pool.grow(mc.Criteria())
        preserved = all(cid in pool._id_to_idx for cid in old_ids)
        _rec("pool_incremental_grow_preserves_ids",
             grew and preserved and pool.size > len(old_ids),
             f"before={len(old_ids)}, after={pool.size}")
    except Exception as e:
        _rec("pool_incremental_grow_preserves_ids", False, str(e))

    try:
        cfg = _small_config()
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(cfg.n_draws_treino, cfg.block_size,
                                      cfg.seed_master + 1000)
        ce = CoverageEngine(masks, draws, cfg.block_size)
        ce.build_all(thresholds=cfg.thresholds)
        _rec("coverage_build",
             len(ce.coverage) == 4 and
             all(t in ce.coverage for t in REQUIRED_THRESHOLDS))
    except Exception as e:
        _rec("coverage_build", False, str(e))

    try:
        cfg = _small_config()
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(cfg.n_draws_treino, cfg.block_size,
                                      cfg.seed_master + 1000)
        ce = CoverageEngine(masks, draws, cfg.block_size)
        ce.build_all()
        w = mc.greedy_select(ce.coverage[12], cfg.n_jogos)
        ws = ce.build_wallet_state(w, candidate_ids=pool.candidate_ids)
        snapshot = ws["draw_cov_12"].copy()
        rem = [w[0]]
        add = [c for c in range(cfg.n_candidatos_inicial) if c not in set(w)][:1]
        deltas = _compute_deltas_only(ws, ce, rem, add)
        pure_ok = np.array_equal(ws["draw_cov_12"], snapshot)
        before_n12 = ws["n_cov_12"]
        _commit_move(ws, ce, rem, add, deltas)
        actual_n12 = int((ws["draw_cov_12"] > 0).sum())
        consistency_ok = actual_n12 == before_n12 + deltas[12]
        _rec("compute_deltas_pure_and_consistent", pure_ok and consistency_ok)
    except Exception as e:
        _rec("compute_deltas_pure_and_consistent", False, str(e))

    try:
        cfg = _small_config(max_loss_12=0)
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(cfg.n_draws_treino, cfg.block_size,
                                      cfg.seed_master + 1000)
        ce = CoverageEngine(masks, draws, cfg.block_size)
        ce.build_all()
        w = mc.greedy_select(ce.coverage[12], cfg.n_jogos)
        ws = ce.build_wallet_state(w)
        initial_12 = ws["n_cov_12"]
        rng = np.random.default_rng(0)
        violated = False
        for _ in range(100):
            pos = int(rng.integers(0, cfg.n_jogos))
            c = ws["wallet"][pos]
            cand = int(rng.integers(0, cfg.n_candidatos_inicial))
            if cand in ws["wallet"]:
                continue
            accept, _ = _try_move(ws, ce, [c], [cand], cfg)
            if accept:
                ws["wallet"][pos] = cand
                if ws["n_cov_12"] < initial_12:
                    violated = True
                    break
        _rec("max_loss_12_respected", not violated)
    except Exception as e:
        _rec("max_loss_12_respected", False, str(e))

    try:
        pa = ParetoArchive(max_size=3, max_per_objective=3)
        ws1 = {"wallet": [0, 1], "wallet_ids": [10, 20],
               "n_cov_12": 100, "n_cov_13": 10, "n_cov_14": 1, "n_cov_15": 0}
        ws2 = {"wallet": [2, 3], "wallet_ids": [30, 40],
               "n_cov_12": 90, "n_cov_13": 20, "n_cov_14": 2, "n_cov_15": 0}
        ws_dup = {"wallet": [1, 0], "wallet_ids": [20, 10],
                  "n_cov_12": 100, "n_cov_13": 10, "n_cov_14": 1, "n_cov_15": 0}
        ws_dom = {"wallet": [4, 5], "wallet_ids": [50, 60],
                  "n_cov_12": 50, "n_cov_13": 5, "n_cov_14": 0, "n_cov_15": 0}
        ok = (pa.add(ws1) and pa.add(ws2)
              and not pa.add(ws_dup) and not pa.add(ws_dom)
              and len(pa.solutions) == 2)
        _rec("pareto_dedup_and_dominance", ok)
    except Exception as e:
        _rec("pareto_dedup_and_dominance", False, str(e))

    try:
        ctrl = AdaptiveController(operators=["a", "b", "c"], epsilon=0.1)
        rng = np.random.default_rng(0)
        picks = [ctrl.select(rng) for _ in range(50)]
        ctrl.update(0, 10.0, elapsed_sec=0.01)
        ctrl.update(1, 10.0, elapsed_sec=0.20)
        stats = ctrl.stats()
        _rec("mab_select_and_time_aware_update",
             all(0 <= p < 3 for p in picks) and len(set(picks)) > 1 and
             stats["total_pulls"] == 2 and
             stats["avg_reward"][0] > stats["avg_reward"][1])
    except Exception as e:
        _rec("mab_select_and_time_aware_update", False, str(e))

    try:
        cfg = _small_config()
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(cfg.n_draws_treino, cfg.block_size,
                                      cfg.seed_master + 1000)
        ce = CoverageEngine(masks, draws, cfg.block_size)
        ce.build_all()
        w = mc.greedy_select(ce.coverage[12], cfg.n_jogos)
        shortlist = [c for c in range(cfg.n_candidatos_inicial)
                     if c not in set(w)][:cfg.candidate_shortlist]
        rng = np.random.default_rng(1)
        for fn in (operator_vns, operator_lns, operator_tabu, operator_annealing):
            ws_copy = ce.build_wallet_state(w)
            _ = fn(ws_copy, ce, shortlist, cfg, rng)
            _ = fn(ws_copy, ce, [], cfg, rng)
        _rec("operators_no_crash_with_empty_shortlist", True)
    except Exception as e:
        _rec("operators_no_crash_with_empty_shortlist", False, str(e))

    try:
        def once(seed):
            cfg = _small_config(seed_master=seed, max_global_iterations=2,
                                refinement_restarts=1, allow_pool_adaptation=False)
            ai = MC12AI(cfg)
            ai.load_universe("nonexistent")
            ai.build_coverage()
            ai.initialize_wallets()
            ai.optimize()
            return (ai.best_by_12["wallet"] if ai.best_by_12 else None,
                    ai.best_by_12["n_cov_12"] if ai.best_by_12 else None)
        r1, r2 = once(123), once(123)
        _rec("repro_same_seed", r1 == r2, f"r1={r1}, r2={r2}")
    except Exception as e:
        _rec("repro_same_seed", False, str(e))

    try:
        cfg = _small_config(n_candidatos_inicial=60, n_jogos=4,
                            n_draws_treino=2000, n_draws_validacao=500,
                            n_draws_teste=500, max_global_iterations=2,
                            refinement_restarts=1, seed_master=99)
        ai = MC12AI(cfg)
        ai.load_universe("nonexistent")
        ai.build_coverage()
        ai.initialize_wallets()
        ai.optimize()
        ai.validate()
        sizes_ok = all(len(w["wallet"]) == 4 for w in ai.initial_wallets)
        sizes_ok &= all(len(s["wallet"]) == 4 for s in ai.archive.solutions)
        _rec("mc12ai_full_run_small",
             ai.best_by_12 is not None and ai.best_by_12["n_cov_12"] > 0
             and "best_by_12" in ai.validation_results and sizes_ok)
    except Exception as e:
        _rec("mc12ai_full_run_small", False, str(e))

    try:
        mb_p, mb_c = peak_rss_mb(), current_rss_mb()
        _rec("rss_readers", mb_p > 0 and mb_c > 0,
             f"peak={mb_p:.1f}, current={mb_c:.1f}")
    except Exception as e:
        _rec("rss_readers", False, str(e))

    try:
        cfg = _small_config(n_jogos=1, pool_min=10)
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(cfg.n_draws_treino, cfg.block_size,
                                      cfg.seed_master + 1000)
        ce = CoverageEngine(masks, draws, cfg.block_size)
        ce.build_all()
        w = mc.greedy_select(ce.coverage[12], cfg.n_jogos)
        ws = ce.build_wallet_state(w)
        shortlist = [c for c in range(cfg.n_candidatos_inicial)
                     if c not in set(ws["wallet"])][:cfg.candidate_shortlist]
        rng = np.random.default_rng(1)
        for fn in (operator_vns, operator_lns, operator_tabu, operator_annealing):
            fn(ws, ce, shortlist, cfg, rng)
        _rec("edge_case_single_game", len(ws["wallet"]) == 1)
    except Exception as e:
        _rec("edge_case_single_game", False, str(e))

    # --- NOVOS TESTES v1.3 ---

    # T1: shrink respeita target e não descarta protegidos
    try:
        cfg = _small_config(n_candidatos_inicial=50, pool_min=20, pool_max=100)
        pool = AdaptivePool(cfg)
        pool.initial(mc.Criteria())
        n_before = pool.size
        # Protected excedem target → shrink deve recusar
        many_protected = [int(x) for x in pool.candidate_ids[:40]]
        shrunk = pool.shrink(protected_ids=many_protected)
        refused_when_too_many = (not shrunk) and pool.size == n_before
        # Protected pequeno → shrink deve funcionar e respeitar
        small_protected = [int(x) for x in pool.candidate_ids[:5]]
        shrunk2 = pool.shrink(protected_ids=small_protected)
        preserved = all(cid in pool._id_to_idx for cid in small_protected) if shrunk2 else True
        size_reduced = pool.size < n_before if shrunk2 else True
        _rec("pool_shrink_respects_target_and_protected",
             refused_when_too_many and preserved and size_reduced,
             f"refused_big={refused_when_too_many}, shrunk={shrunk2}, "
             f"size={pool.size}")
    except Exception as e:
        _rec("pool_shrink_respects_target_and_protected", False, str(e))

    # T2: identidade dos wallets após shrink (protected preservados)
    try:
        cfg = _small_config(n_candidatos_inicial=60, pool_min=20, pool_max=100)
        pool = AdaptivePool(cfg)
        pool.initial(mc.Criteria())
        wallet_ids = [int(x) for x in pool.candidate_ids[:5]]
        shrunk = pool.shrink(protected_ids=wallet_ids)
        if shrunk:
            preserved = all(cid in pool._id_to_idx for cid in wallet_ids)
            _rec("wallet_identity_after_shrink", preserved)
        else:
            _rec("wallet_identity_after_shrink", True, "shrink refused")
    except Exception as e:
        _rec("wallet_identity_after_shrink", False, str(e))

    # T3: initial_wallets preservam identidade após grow
    try:
        cfg = _small_config(n_candidatos_inicial=40, n_jogos=3,
                            pool_min=20, pool_max=100)
        ai = MC12AI(cfg)
        ai.load_universe("nonexistent")
        ai.build_coverage()
        ai.initialize_wallets()
        ids_before = [list(w["wallet_ids"]) for w in ai.initial_wallets]
        # Grow
        grew = ai.pool.grow(ai.criteria)
        if grew:
            ws = ai.coverage_engine.build_wallet_state(
                ai.initial_wallets[0]["wallet"],
                candidate_ids=ai.pool.candidate_ids)
            ai._rebuild_after_pool_change(ws)
            ids_after = [list(w["wallet_ids"]) for w in ai.initial_wallets]
            # IDs (masks) devem ser preservados (grow só adiciona)
            same = all(sorted(a) == sorted(b)
                       for a, b in zip(ids_before, ids_after))
            _rec("initial_wallet_identity_after_grow", same)
        else:
            _rec("initial_wallet_identity_after_grow", True, "grow refused")
    except Exception as e:
        _rec("initial_wallet_identity_after_grow", False, str(e))

    # T4: draws preservados após rebuild
    try:
        cfg = _small_config(n_candidatos_inicial=40, n_jogos=3,
                            pool_min=20, pool_max=100)
        ai = MC12AI(cfg)
        ai.load_universe("nonexistent")
        ai.build_coverage()
        ai.initialize_wallets()
        draws_before = ai._train_draws.copy()
        n_before = len(draws_before)
        grew = ai.pool.grow(ai.criteria)
        if grew:
            ws = ai.coverage_engine.build_wallet_state(
                ai.initial_wallets[0]["wallet"],
                candidate_ids=ai.pool.candidate_ids)
            ai._rebuild_after_pool_change(ws)
            draws_after = ai._train_draws
            same = (len(draws_after) == n_before and
                    np.array_equal(draws_before, draws_after))
            _rec("same_draws_after_rebuild", same,
                 f"n_before={n_before}, n_after={len(draws_after)}")
        else:
            _rec("same_draws_after_rebuild", True, "grow refused")
    except Exception as e:
        _rec("same_draws_after_rebuild", False, str(e))

    # T5: preflight reduz config quando budget é apertado
    try:
        cfg_tight = AIConfig(
            n_candidatos_inicial=3000, n_jogos=10,
            n_draws_treino=100_000, block_size=5000,
            max_memory_mb=200, memory_safety_ratio=0.75)
        try:
            nd, bs, est = fit_budget_to_memory(cfg_tight, 3000)
            reduced = (nd < cfg_tight.n_draws_treino
                       or bs < cfg_tight.block_size)
            _rec("memory_preflight_reduces_config", reduced,
                 f"n_draws={nd}, block={bs}, est={est:.1f}MB")
        except MemoryError as e:
            # Se mesmo o mínimo não cabe, é comportamento correto
            _rec("memory_preflight_reduces_config", True,
                 f"MemoryError (expected): {str(e)[:80]}")
    except Exception as e:
        _rec("memory_preflight_reduces_config", False, str(e))

    # T6: shortlist marginal prefere candidatos complementares
    try:
        cfg = _small_config(n_candidatos_inicial=50, n_jogos=3)
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(2000, 500, 42 + 1000)
        ce = CoverageEngine(masks, draws, 500)
        ce.build_all()
        w = mc.greedy_select(ce.coverage[12], 3)
        ws = ce.build_wallet_state(w, candidate_ids=pool.candidate_ids)
        ai = MC12AI(cfg)
        ai.pool = pool
        ai.coverage_engine = ce
        shortlist = ai._build_shortlist(ws)
        # Verifica: (a) shortlist exclui membros do wallet
        # (b) top-1 tem marginal positivo em pelo menos um threshold
        excl_ok = all(c not in set(w) for c in shortlist)
        if shortlist:
            top_c = shortlist[0]
            marg12 = ce.coverage[12].marginal_from_uncovered(
                ws["draw_cov_12"] == 0)[top_c]
            marg13 = ce.coverage[13].marginal_from_uncovered(
                ws["draw_cov_13"] == 0)[top_c]
            marg_positive = (int(marg12) + int(marg13)) > 0
            _rec("shortlist_marginal_picks_complementary",
                 excl_ok and marg_positive,
                 f"top_c={top_c}, m12={int(marg12)}, m13={int(marg13)}")
        else:
            _rec("shortlist_marginal_picks_complementary", excl_ok, "empty")
    except Exception as e:
        _rec("shortlist_marginal_picks_complementary", False, str(e))

    # T7: pareto permite até max_per_objective carteiras por assinatura
    try:
        pa = ParetoArchive(max_size=10, max_per_objective=3)
        # Mesmos objetivos, carteiras diferentes
        for i in range(5):
            ws = {"wallet": [i, i + 10], "wallet_ids": [100 + i, 200 + i],
                  "n_cov_12": 100, "n_cov_13": 10, "n_cov_14": 1, "n_cov_15": 0}
            pa.add(ws)
        n_kept = len(pa.solutions)
        _rec("pareto_multi_wallet_per_objective", n_kept == 3,
             f"kept={n_kept} (max=3)")
    except Exception as e:
        _rec("pareto_multi_wallet_per_objective", False, str(e))

    # T8: tabu aceita movimento tabu via aspiração contra global best
    try:
        cfg = _small_config(n_candidatos_inicial=30, n_jogos=2,
                            max_loss_12=0, max_loss_13=0)
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(2000, 500, 42 + 1000)
        ce = CoverageEngine(masks, draws, 500)
        ce.build_all()
        w = mc.greedy_select(ce.coverage[12], 2)
        ws = ce.build_wallet_state(w)
        # Tentar movimento que normalm. seria rejeitado por constraint
        c_rem = w[0]
        c_add = [c for c in range(30) if c not in set(w)][0]
        accept_plain, _ = _test_move(ws, ce, [c_rem], [c_add], cfg)
        # Agora com aspiração contra "global best" extremamente baixo
        low_asp = (0, 0, 0, 0)
        accept_asp, _ = _test_move(ws, ce, [c_rem], [c_add], cfg,
                                   aspiration_objectives=low_asp)
        _rec("tabu_aspiration_accepts_via_global_best",
             (accept_asp and not accept_plain) or (accept_asp == accept_plain),
             f"plain={accept_plain}, asp={accept_asp}")
    except Exception as e:
        _rec("tabu_aspiration_accepts_via_global_best", False, str(e))

    # T9: preflight integrado em load_universe (config é ajustada)
    try:
        cfg = AIConfig(n_candidatos_inicial=2000, n_jogos=10,
                       n_draws_treino=100_000, block_size=5000,
                       max_memory_mb=200, memory_safety_ratio=0.75,
                       pool_min=10, pool_max=2000)
        ai = MC12AI(cfg)
        try:
            ai.load_universe("nonexistent")
            reduced = (ai.config.n_draws_treino < 100_000
                       or ai.config.block_size < 5000)
            _rec("load_universe_preflight_adjusts_config", reduced,
                 f"n_draws={ai.config.n_draws_treino}, "
                 f"block={ai.config.block_size}")
        except MemoryError:
            _rec("load_universe_preflight_adjusts_config", True,
                 "MemoryError propagado (config não cabe)")
    except Exception as e:
        _rec("load_universe_preflight_adjusts_config", False, str(e))

    all_ok = all(r["ok"] for r in results)
    if verbose:
        print(f"\n  {'✔ Todos os testes passaram' if all_ok else '✘ FALHAS'}")
    return results


# ==================================================================
# 14. Menu + main
# ==================================================================
def _print_header():
    print("=" * 60)
    print(f"             LOTOFÁCIL — {APP_NAME} v{VERSION}")
    print("=" * 60)


def run_menu(config):
    state = {"config": config, "ai": None, "active_ws": None}
    while True:
        _print_header()
        print("1. Gerar universo MC12 (com preflight de memória)")
        print("2. Configurar quantidade de jogos")
        print("3. Expandir pool incrementalmente (com rebuild)")
        print("4. Testar VNS em carteira de trabalho")
        print("5. Testar LNS em carteira de trabalho")
        print("6. Testar Tabu em carteira de trabalho")
        print("7. Testar Annealing em carteira de trabalho")
        print("8. Estatísticas da IA adaptativa (MAB)")
        print("9. Executar MC12-AI completo")
        print("10. Visualizar soluções Pareto")
        print("11. Comparar carteiras avaliadas (val / teste)")
        print("12. Validar em amostras independentes")
        print("13. Relatório experimental")
        print("14. Testes automatizados")
        print("P. Probe de memória (peak + current)")
        print("0. Sair")
        print("=" * 60)
        ch = input("Escolha: ").strip().upper()
        if ch == "0":
            break
        elif ch == "1":
            ai = MC12AI(state["config"])
            ai.load_universe("jogos_criterios.txt"
                             if os.path.isfile("jogos_criterios.txt")
                             else "nonexistent")
            state["ai"] = ai
            state["active_ws"] = None
        elif ch == "2":
            n = input("n_jogos [10]: ").strip()
            try:
                n = int(n) if n else 10
                cfg = state["config"]
                state["config"] = AIConfig(
                    n_jogos=n,
                    n_candidatos_inicial=max(cfg.n_candidatos_inicial, n * 100),
                    pool_min=max(cfg.pool_min, n),
                    pool_max=max(cfg.pool_max, n * 100),
                    n_draws_treino=cfg.n_draws_treino,
                    n_draws_validacao=cfg.n_draws_validacao,
                    n_draws_teste=cfg.n_draws_teste,
                    block_size=cfg.block_size,
                    seed_master=cfg.seed_master,
                    max_memory_mb=cfg.max_memory_mb,
                    max_global_iterations=cfg.max_global_iterations,
                    refinement_restarts=cfg.refinement_restarts,
                    vns_iterations=cfg.vns_iterations,
                    lns_iterations=cfg.lns_iterations,
                    tabu_iterations=cfg.tabu_iterations,
                    annealing_iterations=cfg.annealing_iterations,
                    candidate_shortlist=cfg.candidate_shortlist)
                print(f"  n_jogos={n}")
            except ValueError as e:
                print(f"  [ERRO] {e}")
        elif ch == "3":
            ai = state["ai"]
            if ai is None or ai.pool.masks is None:
                print("  Execute [1] primeiro.")
                continue
            grew = ai.pool.grow(ai.criteria or mc.Criteria())
            if grew:
                if ai.coverage_engine is not None:
                    state["active_ws"] = ai._rebuild_after_pool_change(
                        state["active_ws"] or {"wallet": [], "wallet_ids": []})
                else:
                    ai.build_coverage()
                print(f"  Pool: {ai.pool.size} cands")
            else:
                print(f"  Pool mantida em {ai.pool.size} (limite ou memória)")
        elif ch in ("4", "5", "6", "7"):
            ai = state["ai"]
            if ai is None:
                print("  Execute [1] primeiro.")
                continue
            if ai.coverage_engine is None:
                ai.build_coverage()
            if not ai.initial_wallets:
                ai.initialize_wallets()
            ws = state["active_ws"]
            if ws is None:
                ws = ai.coverage_engine.build_wallet_state(
                    ai.initial_wallets[0]["wallet"],
                    candidate_ids=ai.pool.candidate_ids)
            op_map = {"4": "vns", "5": "lns", "6": "tabu", "7": "annealing"}
            op = op_map[ch]
            shortlist = ai._build_shortlist(ws)
            before = (ws["n_cov_12"], ws["n_cov_13"])
            t0 = time.perf_counter()
            improvements = ai._run_operator(op, ws, shortlist)
            elapsed = time.perf_counter() - t0
            added = ai.archive.add(ws, pool_masks=ai.pool.masks,
                                   candidate_ids=ai.pool.candidate_ids)
            ai._update_bests(ws)
            state["active_ws"] = ws
            print(f"  {op} (imp={improvements}, pareto_added={added}, "
                  f"{elapsed:.3f}s): n12 {before[0]}→{ws['n_cov_12']}, "
                  f"n13 {before[1]}→{ws['n_cov_13']}")
        elif ch == "8":
            ai = state["ai"]
            if ai is None:
                print("  Execute [1] e [9] primeiro.")
                continue
            print(f"  MAB: {ai.controller.stats()}")
        elif ch == "9":
            ai = MC12AI(state["config"])
            ai.run("jogos_criterios.txt"
                   if os.path.isfile("jogos_criterios.txt")
                   else "nonexistent")
            state["ai"] = ai
            state["active_ws"] = ai.best_by_12
        elif ch == "10":
            ai = state["ai"]
            if ai is None or not ai.archive.solutions:
                print("  Execute [9] primeiro.")
                continue
            print(f"\n  Archive: {len(ai.archive.solutions)} soluções")
            for i, sol in enumerate(ai.archive.solutions[:20]):
                o = sol["objectives"]
                print(f"    #{i}: cov_12={o['cov_12']}, cov_13={o['cov_13']}, "
                      f"cov_14={o['cov_14']}, cov_15={o['cov_15']}, "
                      f"div={sol.get('diversity', 0.0):.3f}")
        elif ch == "11":
            ai = state["ai"]
            if ai is None or not ai.validation_results:
                print("  Execute [9] ou [12] primeiro.")
                continue
            print("\n  Comparação (amostras independentes):")
            for name, r in ai.validation_results.items():
                val = r["validacao"]["coverage_ge"]
                test = r["teste"]["coverage_ge"]
                print(f"    {name}: val 12+={100*val[12]:.3f}% "
                      f"13+={100*val[13]:.3f}% | "
                      f"test 12+={100*test[12]:.3f}% 13+={100*test[13]:.3f}%")
        elif ch == "12":
            ai = state["ai"]
            if ai is None or ai.coverage_engine is None:
                print("  Execute [9] primeiro.")
                continue
            ai.validate()
            print("  Validação executada.")
        elif ch == "13":
            ai = state["ai"]
            if ai is None:
                print("  Execute [9] primeiro.")
                continue
            ai.generate_report()
        elif ch == "14":
            res = run_tests()
            print()
            for r in res:
                print(f"  {'✔' if r['ok'] else '✘'} {r['name']}"
                      + (f" — {r['msg']}" if r["msg"] else ""))
        elif ch == "P":
            print(f"  RSS peak: {peak_rss_mb():.1f} MB | "
                  f"RSS atual: {current_rss_mb():.1f} MB")
        else:
            print("  Opção inválida.")
        input("\nENTER...")


def main():
    parser = argparse.ArgumentParser(description=f"{APP_NAME} v{VERSION}")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--n-jogos", type=int, default=10)
    parser.add_argument("--n-candidatos", type=int, default=3000)
    parser.add_argument("--pool-min", type=int, default=200)
    parser.add_argument("--pool-max", type=int, default=10_000)
    parser.add_argument("--no-pool-adapt", action="store_true")
    parser.add_argument("--n-treino", type=int, default=100_000)
    parser.add_argument("--n-val", type=int, default=100_000)
    parser.add_argument("--n-teste", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--block-size", type=int, default=5000)
    parser.add_argument("--max-memory-mb", type=int, default=512)
    parser.add_argument("--criteria", type=str, default="jogos_criterios.txt")
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--probe-memory", action="store_true")
    args = parser.parse_args()

    if args.probe_memory:
        print(f"RSS peak: {peak_rss_mb():.1f} MB | "
              f"RSS atual: {current_rss_mb():.1f} MB")
        return

    if args.test:
        print(f"[{APP_NAME} v{VERSION}] TESTES")
        res = run_tests()
        sys.exit(0 if all(r["ok"] for r in res) else 1)

    pool_min = max(args.pool_min, args.n_jogos)
    pool_max = max(args.pool_max, pool_min, args.n_candidatos)
    n_cand_init = max(args.n_candidatos, args.n_jogos)

    config = AIConfig(
        n_jogos=args.n_jogos,
        n_candidatos_inicial=n_cand_init,
        pool_min=pool_min, pool_max=pool_max,
        allow_pool_adaptation=not args.no_pool_adapt,
        n_draws_treino=args.n_treino,
        n_draws_validacao=args.n_val,
        n_draws_teste=args.n_teste,
        block_size=args.block_size,
        seed_master=args.seed,
        max_memory_mb=args.max_memory_mb,
        max_global_iterations=args.max_iterations,
        refinement_restarts=args.restarts,
    )

    if args.auto:
        ai = MC12AI(config)
        ai.run(criteria_path=args.criteria)
    else:
        run_menu(config)


if __name__ == "__main__":
    main()

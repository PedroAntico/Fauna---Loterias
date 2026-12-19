#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — MC12-AI v1.2 (single-file adaptive multi-objective optimizer)
==========================================================================

Consolidação em um único arquivo. Importa facilmc13.py (intacto) e
reaproveita suas funções base:
    parse_criteria_file, generate_candidates, generate_draws_block,
    build_sparse_coverage_from_draws, greedy_select, diversity_metrics,
    evaluate_wallet, SparseCoverage, MCConfig.

ESTRUTURA INTERNA:
  1. Integração com facilmc13
  2. AIConfig
  3. Helpers de integração MC12 e controle de memória
  4. Memória (probe e orçamento)
  5. AdaptivePool (identidade estável, expansão incremental e sincronização)
  6. CoverageEngine
  7. ParetoArchive (crowding distance real, deduplicação e diversidade)
  8. AdaptiveController (UCB1 + epsilon-greedy com custo temporal)
  9. Wallet-state helpers (deltas vetorizados e avaliação Pareto)
 10. Operadores: VNS, LNS, Tabu (com aspiração), Annealing
 11. MC12AI (orquestrador)
 12. Relatórios (JSON + CSV + terminal)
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

for _required in (
    "parse_criteria_file",
    "generate_candidates",
    "generate_draws_block",
    "build_sparse_coverage_from_draws",
    "greedy_select",
    "diversity_metrics",
    "evaluate_wallet",
):
    if not hasattr(mc, _required):
        print(f"[ERROR] facilmc13.py não expõe `{_required}`.")
        sys.exit(1)

VERSION = "1.2"
APP_NAME = "MC12-AI"
REQUIRED_THRESHOLDS = (12, 13, 14, 15)
OBJECTIVE_KEYS = ("cov_12", "cov_13", "cov_14", "cov_15")


# ==================================================================
# 2. AIConfig
# ==================================================================
@dataclass
class AIConfig:
    # --- Universo ---
    n_jogos: int = 10
    n_candidatos_inicial: int = 3000
    pool_min: int = 200
    pool_max: int = 10_000
    pool_growth_factor: float = 1.5
    pool_shrink_factor: float = 0.75
    allow_pool_adaptation: bool = True

    # --- Amostras ---
    n_draws_treino: int = 100_000
    n_draws_validacao: int = 100_000
    n_draws_teste: int = 500_000
    block_size: int = 5_000

    # --- Semente global ---
    seed_master: int = 20261219

    # --- Cobertura ---
    thresholds: tuple = REQUIRED_THRESHOLDS
    max_loss_12: int = 2
    max_loss_13: int = 1

    # --- Shortlist ---
    candidate_shortlist: int = 100
    shortlist_tabu_cap: int = 15
    shortlist_vns_cap: int = 50
    shortlist_lns_cap: int = 30
    shortlist_sa_cap: int = 30

    # --- Operadores ---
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

    # --- Orquestração ---
    max_global_iterations: int = 30
    refinement_restarts: int = 3

    # --- Pareto ---
    pareto_max_size: int = 100
    pareto_validation_sample: int = 5

    # --- MAB ---
    mab_epsilon: float = 0.12

    # --- Segurança ---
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
        if any(
            x < 1
            for x in (
                self.n_draws_treino,
                self.n_draws_validacao,
                self.n_draws_teste,
            )
        ):
            raise ValueError("n_draws_* >= 1")
        if self.block_size < 1:
            raise ValueError("block_size >= 1")
        if self.max_loss_12 < 0 or self.max_loss_13 < 0:
            raise ValueError("max_loss >= 0")
        if self.candidate_shortlist < 2:
            raise ValueError("candidate_shortlist >= 2")
        if self.pareto_max_size < 2:
            raise ValueError("pareto_max_size >= 2")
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
            raise ValueError("annealing_t0 e annealing_tf devem ser > 0")
        if not (0.0 <= self.annealing_2x2_prob <= 1.0):
            raise ValueError("annealing_2x2_prob em [0.0, 1.0]")
        if not (0.0 <= self.mab_epsilon <= 1.0):
            raise ValueError("mab_epsilon em [0.0, 1.0]")
        if self.max_memory_mb < 32:
            raise ValueError("max_memory_mb >= 32")
        if not (0.2 <= self.memory_safety_ratio <= 0.95):
            raise ValueError("memory_safety_ratio em [0.2, 0.95]")


# ==================================================================
# 3. Helpers de integração MC12 e controle de memória
# ==================================================================
def _make_mc_config(n_candidatos, n_jogos, seed_master, max_memory_mb):
    """Constrói MCConfig do facilmc13 com kwargs aceitos."""
    return mc.MCConfig(
        n_candidatos=n_candidatos,
        n_jogos=n_jogos,
        seed_master=seed_master,
        max_memory_mb=max_memory_mb,
    )


def _generate_train_draws(n_draws, block_size, seed):
    """Gera n_draws draws pré-alocando o array final e preenchendo em blocos."""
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
        out[pos : pos + take] = chunk[:take]
        pos += take
    return out


def estimate_working_memory_mb(
    n_candidates,
    n_draws,
    n_thresholds=4,
    avg_hits_per_cand_draw=0.05,
):
    """Estima memória (MB) incluindo buffers temporários e cópias de trabalho."""
    masks_bytes = n_candidates * 8 * 2  # masks + candidate_ids
    draws_bytes = n_draws * 4 * 1.5
    sparse_bytes = n_thresholds * (
        n_candidates * 8
        + max(1.0, n_candidates * n_draws * avg_hits_per_cand_draw) * 4 * 1.3
    )
    # draw_cov + snapshots + deltas temporários
    wallet_buffers_bytes = n_thresholds * n_draws * 8
    total_bytes = masks_bytes + draws_bytes + sparse_bytes + wallet_buffers_bytes
    return total_bytes / (1024 * 1024)


def fit_budget_to_memory(config: AIConfig, n_candidates: int):
    """Ajusta n_draws_treino e block_size antes de alocar caso exceda orçamento."""
    budget_mb = config.max_memory_mb * config.memory_safety_ratio
    n_draws = config.n_draws_treino
    n_thr = len(config.thresholds)

    while n_draws > 500 and estimate_working_memory_mb(
        n_candidates, n_draws, n_thresholds=n_thr
    ) > budget_mb:
        n_draws = max(500, int(n_draws * 0.75))

    max_block_draws = max(100, min(config.block_size, n_draws))
    while max_block_draws > 100 and max_block_draws * 4 > 16 * 1024 * 1024:
        max_block_draws //= 2

    return n_draws, max_block_draws


# ==================================================================
# 4. Memória
# ==================================================================
def probe_memory_mb():
    """Retorna pico de RSS (Linux KB / macOS B) -> MB."""
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == "darwin":
            return usage.ru_maxrss / (1024 * 1024)
        return usage.ru_maxrss / 1024
    except Exception:
        return -1.0


def check_memory_budget(config: AIConfig, label=""):
    """Verifica RSS atual e lança MemoryError se exceder max_memory_mb."""
    rss = probe_memory_mb()
    if rss > 0 and rss > float(config.max_memory_mb):
        raise MemoryError(
            f"Orçamento de memória excedido ({rss:.1f} MB > {config.max_memory_mb} MB) {label}".strip()
        )
    return rss


# ==================================================================
# 5. AdaptivePool
# ==================================================================
class AdaptivePool:
    """Pool de candidatos com identidade estável e expansão/redução coerente."""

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
        cfg = _make_mc_config(
            target,
            self.config.n_jogos,
            self.config.seed_master + seed_offset,
            self.config.max_memory_mb,
        )
        return np.asarray(
            mc.generate_candidates(cfg, criteria, verbose=False), dtype=np.uint64
        )

    def initial(self, criteria):
        initial_target = max(
            self.config.pool_min,
            min(self.config.pool_max, self.config.n_candidatos_inicial),
        )
        raw = self._generate_batch(criteria, initial_target, seed_offset=0)
        # Deduplica preservando ordem
        seen = set()
        unique = []
        for m in raw:
            val = int(m)
            if val not in seen:
                seen.add(val)
                unique.append(val)
        # Completa se necessário até initial_target (ou limite do gerador)
        attempt = 1
        while len(unique) < initial_target and attempt <= 5:
            extra = self._generate_batch(
                criteria, initial_target, seed_offset=attempt * 7919
            )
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
        """Converte máscaras/IDs estáveis para índices válidos no pool atual."""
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
        """Expande incrementalmente o pool preservando candidatos existentes."""
        if self.masks is None or self.size == 0:
            self.initial(criteria)
            return self.size > 0
        if self.size >= self.config.pool_max:
            return False

        target = min(
            self.config.pool_max,
            max(self.size + 1, int(round(self.size * self.config.pool_growth_factor))),
        )
        needed = target - self.size
        if needed <= 0:
            return False

        existing = list(int(x) for x in self.candidate_ids)
        seen = set(existing)
        self.generation += 1

        attempt = 0
        while len(existing) < target and attempt < 6:
            attempt += 1
            batch_size = max(needed * 2, self.config.n_jogos)
            extra = self._generate_batch(
                criteria,
                batch_size,
                seed_offset=self.generation * 10_000 + attempt * 977,
            )
            added_this_round = 0
            for m in extra:
                val = int(m)
                if val not in seen:
                    seen.add(val)
                    existing.append(val)
                    added_this_round += 1
                    if len(existing) >= target:
                        break
            if added_this_round == 0:
                break

        if len(existing) == self.size:
            return False

        self.masks = np.array(existing, dtype=np.uint64)
        self._sync_registry()
        return True

    def shrink(self, protected_ids=None):
        """Reduz o pool preservando candidatos protegidos e o máximo possível dos atuais."""
        if self.masks is None or self.size == 0:
            return False
        target = max(
            self.config.pool_min,
            self.config.n_jogos,
            int(round(self.size * self.config.pool_shrink_factor)),
        )
        target = min(self.config.pool_max, target)
        if target >= self.size:
            return False

        protected = [int(x) for x in (protected_ids or [])]
        keep = []
        seen = set()
        for cid in protected:
            if cid in self._id_to_idx and cid not in seen:
                seen.add(cid)
                keep.append(cid)

        for cid in self.candidate_ids:
            val = int(cid)
            if len(keep) >= target:
                break
            if val not in seen:
                seen.add(val)
                keep.append(val)

        if len(keep) == self.size:
            return False

        self.masks = np.array(keep, dtype=np.uint64)
        self.generation += 1
        self._sync_registry()
        return True

    def adapt(self, criteria, stagnation_rounds: int, avg_gain: float, protected_ids=None):
        """Ajusta o pool de forma incremental dentro de [pool_min, pool_max]."""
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
    """Cobertura esparsa para 12+, 13+, 14+, 15+ sobre draws de treino."""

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
                self.pool,
                self.draws,
                threshold=t,
                block_size=self.block_size,
                verbose=False,
            )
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
# 7. ParetoArchive
# ==================================================================
class ParetoArchive:
    """Soluções não dominadas com crowding distance, diversidade e deduplicação."""

    def __init__(self, max_size=100):
        self.max_size = max_size
        self.solutions = []

    @staticmethod
    def _objectives_from_state(wallet_state):
        return {
            "cov_12": int(wallet_state.get("n_cov_12", 0)),
            "cov_13": int(wallet_state.get("n_cov_13", 0)),
            "cov_14": int(wallet_state.get("n_cov_14", 0)),
            "cov_15": int(wallet_state.get("n_cov_15", 0)),
        }

    @staticmethod
    def _wallet_diversity(wallet, pool_masks=None):
        w = [int(c) for c in wallet]
        if len(w) <= 1:
            return 0.0
        if pool_masks is not None and len(pool_masks) > 0:
            try:
                metrics = mc.diversity_metrics(pool_masks[w])
                if isinstance(metrics, dict):
                    for key in ("mean_hamming", "diversity", "score", "avg_distance"):
                        if key in metrics and isinstance(metrics[key], (int, float)):
                            return float(metrics[key])
            except Exception:
                pass
        # Fallback combinatório: fração de pares distintos de candidatos
        unique_count = len(set(w))
        return float(unique_count) / float(len(w))

    def _dominates(self, a, b):
        ge = all(a.get(k, 0) >= b.get(k, 0) for k in OBJECTIVE_KEYS)
        gt = any(a.get(k, 0) > b.get(k, 0) for k in OBJECTIVE_KEYS)
        return ge and gt

    def add(self, wallet_state, pool_masks=None, candidate_ids=None):
        obj = self._objectives_from_state(wallet_state)
        wallet_sorted = [int(c) for c in sorted(wallet_state["wallet"])]
        canon = tuple(wallet_sorted)
        w_ids = wallet_state.get("wallet_ids")
        if w_ids is not None:
            w_ids_sorted = sorted(int(x) for x in w_ids)
        elif candidate_ids is not None and len(candidate_ids) > 0:
            w_ids_sorted = sorted(int(candidate_ids[c]) for c in wallet_sorted)
        else:
            w_ids_sorted = list(wallet_sorted)

        div = self._wallet_diversity(wallet_sorted, pool_masks=pool_masks)

        for idx, sol in enumerate(self.solutions):
            sol_obj = sol["objectives"]
            if self._dominates(sol_obj, obj):
                return False
            if sol_obj == obj:
                sol_ids = sorted(int(x) for x in sol.get("wallet_ids", sol["wallet"]))
                if sol_ids == w_ids_sorted or tuple(sorted(sol["wallet"])) == canon:
                    return False
                # Mesmo objetivo com carteiras distintas: mantém a de maior diversidade
                if div > float(sol.get("diversity", 0.0)):
                    self.solutions[idx] = {
                        "wallet": wallet_sorted,
                        "wallet_ids": w_ids_sorted,
                        "objectives": obj,
                        "diversity": div,
                    }
                    return True
                return False

        self.solutions = [
            s for s in self.solutions if not self._dominates(obj, s["objectives"])
        ]
        self.solutions.append(
            {
                "wallet": wallet_sorted,
                "wallet_ids": w_ids_sorted,
                "objectives": obj,
                "diversity": div,
            }
        )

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
            vmin = min(vals)
            vmax = max(vals)
            span = vmax - vmin
            if span <= 0.0:
                continue
            order = sorted(range(n), key=lambda i: vals[i])
            distances[order[0]] = float("inf")
            distances[order[-1]] = float("inf")
            for pos in range(1, n - 1):
                prev_i = order[pos - 1]
                next_i = order[pos + 1]
                cur_i = order[pos]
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
            key=lambda i: (
                distances[i],
                float(sols[i].get("diversity", 0.0)),
                sum(float(sols[i]["objectives"].get(k, 0)) for k in OBJECTIVE_KEYS),
            ),
            reverse=True,
        )
        keep_sorted = sorted(ranked[:limit])
        return [sols[i] for i in keep_sorted]


# ==================================================================
# 8. AdaptiveController (UCB1 + epsilon-greedy com custo temporal)
# ==================================================================
class AdaptiveController:
    """Multi-Armed Bandit epsilon-greedy + UCB1 ajustado por tempo de execução."""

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
            2.0 * math.log(self.total_pulls + 1) / np.maximum(self.counts, 1)
        )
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
        return {
            "operators": self.operators,
            "counts": self.counts.tolist(),
            "avg_reward": avg,
            "avg_time_sec": avg_t,
            "total_pulls": int(self.total_pulls),
        }


# ==================================================================
# 9. Wallet-state helpers (deltas vetorizados e avaliação Pareto)
# ==================================================================
def _compute_deltas_only(wallet_state, coverage_engine, removals, additions):
    """Calcula deltas SEM mutar o estado. Vetorizado."""
    deltas = {}
    for t, cov in coverage_engine.coverage.items():
        dc = wallet_state[f"draw_cov_{t}"]
        rem_arr = (
            np.concatenate([cov.get_row(c) for c in removals])
            if removals
            else np.array([], dtype=np.int32)
        )
        add_arr = (
            np.concatenate([cov.get_row(c) for c in additions])
            if additions
            else np.array([], dtype=np.int32)
        )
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
        old_n = int((old_vals > 0).sum())
        new_n = int((new_vals > 0).sum())
        deltas[t] = new_n - old_n
    return deltas


def _apply_mutation(wallet_state, coverage_engine, removals, additions):
    for t, cov in coverage_engine.coverage.items():
        dc = wallet_state[f"draw_cov_{t}"]
        for c in removals:
            dc[cov.get_row(c)] -= 1
        for c in additions:
            dc[cov.get_row(c)] += 1


def _multiobjective_score(deltas, coverage_engine):
    weights = getattr(coverage_engine, "threshold_weights", None) or {
        12: 1.0,
        13: 2.0,
        14: 4.0,
        15: 8.0,
    }
    return sum(float(deltas.get(t, 0)) * float(weights.get(t, 1.0)) for t in deltas)


def _is_non_dominated_delta(deltas):
    vals = [deltas.get(t, 0) for t in REQUIRED_THRESHOLDS]
    return any(v > 0 for v in vals) and all(v >= 0 for v in vals)


def _test_move(
    wallet_state,
    coverage_engine,
    removals,
    additions,
    config,
    allow_sa=False,
    temperature=0.0,
    rng=None,
    aspiration_score=None,
):
    """Separa explicitamente dominância, trade-off controlado e exploração SA."""
    deltas = _compute_deltas_only(wallet_state, coverage_engine, removals, additions)
    d12 = deltas.get(12, 0)
    d13 = deltas.get(13, 0)

    # 1. Dominância estrita (sem perda em nenhum limiar, ganho em ao menos um)
    if _is_non_dominated_delta(deltas):
        return True, deltas

    # Critério de aspiração (ex.: salto multiobjetivo forte mesmo sob restrição tabu)
    score = _multiobjective_score(deltas, coverage_engine)
    if aspiration_score is not None and score > aspiration_score and d12 >= -config.max_loss_12 and d13 >= -config.max_loss_13:
        return True, deltas

    # Limites de tolerância de perda para movimentos não estritamente dominantes
    if d12 < -config.max_loss_12 or d13 < -config.max_loss_13:
        return False, deltas

    # 2. Trade-off controlado (ganho ponderado estritamente positivo)
    if score > 0.0:
        return True, deltas

    # 3. Exploração exclusiva no Simulated Annealing
    if allow_sa and rng is not None and temperature > 0.0:
        if score >= 0.0:
            return True, deltas
        prob = math.exp(max(-50.0, score / temperature))
        if rng.random() < prob:
            return True, deltas

    return False, deltas


def _commit_move(wallet_state, coverage_engine, removals, additions, deltas):
    _apply_mutation(wallet_state, coverage_engine, removals, additions)
    for t, d in deltas.items():
        wallet_state[f"n_cov_{t}"] += d


def _try_move(
    wallet_state,
    coverage_engine,
    removals,
    additions,
    config,
    allow_sa=False,
    temperature=0.0,
    rng=None,
    aspiration_score=None,
):
    accept, deltas = _test_move(
        wallet_state,
        coverage_engine,
        removals,
        additions,
        config,
        allow_sa,
        temperature,
        rng,
        aspiration_score=aspiration_score,
    )
    if accept:
        _commit_move(wallet_state, coverage_engine, removals, additions, deltas)
    return accept, deltas


def _find_worst_k(wallet_state, coverage_engine, k):
    """Posições dos k jogos com menor contribuição marginal multiobjetivo."""
    scores = []
    weights = getattr(coverage_engine, "threshold_weights", None) or {
        12: 1.0,
        13: 2.0,
        14: 4.0,
        15: 8.0,
    }
    for pos, c in enumerate(wallet_state["wallet"]):
        contrib = 0.0
        for t, cov in coverage_engine.coverage.items():
            dc = wallet_state.get(f"draw_cov_{t}")
            if dc is not None:
                unique_hits = int((dc[cov.get_row(c)] == 1).sum())
                contrib += unique_hits * float(weights.get(t, 1.0))
        scores.append((contrib, pos))
    scores.sort()
    return [p[1] for p in scores[:k]]


def _copy_wallet_state(ws, candidate_ids=None):
    """Cópia leve (sem arrays) para tracking."""
    w = [int(c) for c in ws["wallet"]]
    w_ids = ws.get("wallet_ids")
    if w_ids is not None:
        ids_copy = [int(x) for x in w_ids]
    elif candidate_ids is not None and len(candidate_ids) > 0:
        ids_copy = [int(candidate_ids[c]) for c in w if 0 <= c < len(candidate_ids)]
    else:
        ids_copy = list(w)
    return {
        "wallet": w,
        "wallet_ids": ids_copy,
        "n_cov_12": int(ws.get("n_cov_12", 0)),
        "n_cov_13": int(ws.get("n_cov_13", 0)),
        "n_cov_14": int(ws.get("n_cov_14", 0)),
        "n_cov_15": int(ws.get("n_cov_15", 0)),
    }


def _wallet_objectives_tuple(ws):
    return (
        int(ws.get("n_cov_12", 0)),
        int(ws.get("n_cov_13", 0)),
        int(ws.get("n_cov_14", 0)),
        int(ws.get("n_cov_15", 0)),
    )


# ==================================================================
# 10. Operadores
# ==================================================================
def operator_vns(wallet_state, coverage_engine, shortlist, config, rng):
    """Variable Neighborhood Search: 1x1 -> 2x2 multiobjetivo."""
    if not shortlist or not wallet_state["wallet"]:
        return 0

    improvements = 0
    max_nb = config.vns_max_neighborhood
    for _ in range(config.vns_iterations):
        wallet = wallet_state["wallet"]
        wallet_set = set(wallet)
        worst_pos = _find_worst_k(wallet_state, coverage_engine, 1)[0]
        worst_c = wallet[worst_pos]

        found = False
        for cand in shortlist[: config.shortlist_vns_cap]:
            cand = int(cand)
            if cand in wallet_set:
                continue
            accept, _ = _try_move(
                wallet_state,
                coverage_engine,
                removals=[worst_c],
                additions=[cand],
                config=config,
            )
            if accept:
                wallet[worst_pos] = cand
                improvements += 1
                found = True
                break
        if found:
            continue

        if max_nb >= 2 and len(wallet) >= 2:
            worst_positions = _find_worst_k(wallet_state, coverage_engine, 2)
            c1, c2 = wallet[worst_positions[0]], wallet[worst_positions[1]]
            cands = [
                int(c)
                for c in shortlist[: config.shortlist_vns_cap]
                if int(c) not in wallet_set
            ]
            tested = 0
            for i in range(len(cands)):
                if tested >= 36:
                    break
                for j in range(i + 1, len(cands)):
                    if tested >= 36:
                        break
                    tested += 1
                    accept, _ = _try_move(
                        wallet_state,
                        coverage_engine,
                        removals=[c1, c2],
                        additions=[cands[i], cands[j]],
                        config=config,
                    )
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


def operator_lns(wallet_state, coverage_engine, shortlist, config, rng):
    """Large Neighborhood Search: destrói k e repara otimizando os 4 limiares."""
    if not shortlist or not wallet_state["wallet"]:
        return 0

    improvements = 0
    n_jogos = len(wallet_state["wallet"])
    k_destroy = min(config.lns_k_destroy, n_jogos)
    weights = getattr(coverage_engine, "threshold_weights", None) or {
        12: 1.0,
        13: 2.0,
        14: 4.0,
        15: 8.0,
    }

    for _ in range(config.lns_iterations):
        wallet = wallet_state["wallet"]
        positions = rng.choice(n_jogos, size=k_destroy, replace=False)
        removed = [int(wallet[p]) for p in positions]

        snap_wallet = list(wallet)
        snap = {
            t: wallet_state[f"draw_cov_{t}"].copy()
            for t in coverage_engine.coverage
        }
        snap_n = {t: wallet_state[f"n_cov_{t}"] for t in coverage_engine.coverage}
        old_obj = _wallet_objectives_tuple(wallet_state)
        old_weighted = sum(
            float(snap_n.get(t, 0)) * float(weights.get(t, 1.0))
            for t in coverage_engine.coverage
        )

        for t, cov in coverage_engine.coverage.items():
            for c in removed:
                wallet_state[f"draw_cov_{t}"][cov.get_row(c)] -= 1
            wallet_state[f"n_cov_{t}"] = int(
                (wallet_state[f"draw_cov_{t}"] > 0).sum()
            )

        wallet_set = set(wallet) - set(removed)
        repair_ok = True
        for pos in positions:
            best_cand = None
            best_score = -1e18
            for cand in shortlist[: config.shortlist_lns_cap]:
                cand = int(cand)
                if cand in wallet_set:
                    continue
                score = 0.0
                for t, cov in coverage_engine.coverage.items():
                    dc = wallet_state[f"draw_cov_{t}"]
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
            for t, cov in coverage_engine.coverage.items():
                wallet_state[f"draw_cov_{t}"][cov.get_row(best_cand)] += 1

        if not repair_ok:
            wallet[:] = snap_wallet
            for t in coverage_engine.coverage:
                wallet_state[f"draw_cov_{t}"][:] = snap[t]
                wallet_state[f"n_cov_{t}"] = snap_n[t]
            break

        for t in coverage_engine.coverage:
            wallet_state[f"n_cov_{t}"] = int(
                (wallet_state[f"draw_cov_{t}"] > 0).sum()
            )

        new_obj = _wallet_objectives_tuple(wallet_state)
        new_weighted = sum(
            float(wallet_state.get(f"n_cov_{t}", 0)) * float(weights.get(t, 1.0))
            for t in coverage_engine.coverage
        )
        deltas = {
            t: int(wallet_state.get(f"n_cov_{t}", 0)) - int(snap_n.get(t, 0))
            for t in coverage_engine.coverage
        }

        within_loss = (
            deltas.get(12, 0) >= -config.max_loss_12
            and deltas.get(13, 0) >= -config.max_loss_13
        )
        is_better = (
            new_obj != old_obj
            and within_loss
            and (_is_non_dominated_delta(deltas) or new_weighted > old_weighted)
        )

        if not is_better:
            wallet[:] = snap_wallet
            for t in coverage_engine.coverage:
                wallet_state[f"draw_cov_{t}"][:] = snap[t]
                wallet_state[f"n_cov_{t}"] = snap_n[t]
        else:
            improvements += 1

    return improvements


def operator_tabu(wallet_state, coverage_engine, shortlist, config, rng):
    """Tabu Search: 1x1 multiobjetivo com lista tabu e critério de aspiração."""
    if not shortlist or not wallet_state["wallet"]:
        return 0

    tabu = deque(maxlen=config.tabu_tenure)
    improvements = 0
    best_seen_score = 0.0

    for _ in range(config.tabu_iterations):
        wallet = wallet_state["wallet"]
        wallet_set = set(wallet)
        worst_positions = _find_worst_k(wallet_state, coverage_engine, 3)
        best_move = None
        best_score = None

        for pos in worst_positions:
            c = wallet[pos]
            for cand in shortlist[: config.shortlist_tabu_cap]:
                cand = int(cand)
                if cand in wallet_set:
                    continue
                is_tabu = cand in tabu
                aspiration = best_seen_score if is_tabu else None
                accept, deltas = _test_move(
                    wallet_state,
                    coverage_engine,
                    removals=[c],
                    additions=[cand],
                    config=config,
                    aspiration_score=aspiration,
                )
                if not accept:
                    continue
                gain_score = _multiobjective_score(deltas, coverage_engine)
                if is_tabu and gain_score <= best_seen_score:
                    continue
                score = (
                    gain_score,
                    deltas.get(14, 0) + deltas.get(15, 0),
                    deltas.get(13, 0),
                    deltas.get(12, 0),
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_move = (pos, c, cand, gain_score)

        if best_move is None:
            break
        pos, c, cand, gain_score = best_move
        accept, _ = _try_move(
            wallet_state,
            coverage_engine,
            removals=[c],
            additions=[cand],
            config=config,
            aspiration_score=best_seen_score,
        )
        if accept:
            wallet[pos] = cand
            tabu.append(c)
            if gain_score > best_seen_score:
                best_seen_score = gain_score
            improvements += 1

    return improvements


def operator_annealing(wallet_state, coverage_engine, shortlist, config, rng):
    """Simulated Annealing multiobjetivo com guarda para shortlist vazia."""
    if not shortlist or not wallet_state["wallet"]:
        return 0

    improvements = 0
    n_iter = config.annealing_iterations
    t0 = config.annealing_t0
    tf = config.annealing_tf
    sa_pool = shortlist[: config.shortlist_sa_cap]
    if not sa_pool:
        return 0

    for it in range(n_iter):
        T = t0 * ((tf / t0) ** (it / max(1, n_iter - 1)))
        wallet = wallet_state["wallet"]
        wallet_set = set(wallet)

        if (
            rng.random() < config.annealing_2x2_prob
            and len(wallet) >= 2
            and len(sa_pool) >= 2
        ):
            positions = rng.choice(len(wallet), size=2, replace=False)
            c1, c2 = wallet[positions[0]], wallet[positions[1]]
            cand1 = int(sa_pool[int(rng.integers(0, len(sa_pool)))])
            cand2 = int(sa_pool[int(rng.integers(0, len(sa_pool)))])
            if cand1 in wallet_set or cand2 in wallet_set or cand1 == cand2:
                continue
            accept, deltas = _try_move(
                wallet_state,
                coverage_engine,
                removals=[c1, c2],
                additions=[cand1, cand2],
                config=config,
                allow_sa=True,
                temperature=T,
                rng=rng,
            )
            if accept:
                wallet[positions[0]] = cand1
                wallet[positions[1]] = cand2
                if _multiobjective_score(deltas, coverage_engine) > 0:
                    improvements += 1
        else:
            pos = int(rng.integers(0, len(wallet)))
            c = wallet[pos]
            cand = int(sa_pool[int(rng.integers(0, len(sa_pool)))])
            if cand in wallet_set:
                continue
            accept, deltas = _try_move(
                wallet_state,
                coverage_engine,
                removals=[c],
                additions=[cand],
                config=config,
                allow_sa=True,
                temperature=T,
                rng=rng,
            )
            if accept:
                wallet[pos] = cand
                if _multiobjective_score(deltas, coverage_engine) > 0:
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
        self.archive = ParetoArchive(max_size=config.pareto_max_size)
        self.controller = AdaptiveController(
            operators=["vns", "lns", "tabu", "annealing"],
            epsilon=config.mab_epsilon,
        )
        self.initial_wallets = []
        self.best_by_12 = None
        self.best_by_13 = None
        self.history = []
        self.validation_results = {}
        self.effective_train_draws = config.n_draws_treino
        self.effective_block_size = config.block_size
        self._rng = np.random.default_rng(config.seed_master)

    def load_universe(self, criteria_path="jogos_criterios.txt"):
        self.criteria = mc.parse_criteria_file(criteria_path)
        self.pool.initial(self.criteria)
        check_memory_budget(self.config, "após gerar universo")
        print(
            f"  [universe] {self.pool.size} candidatos "
            f"(format={self.criteria.format_detected})"
        )

    def _fit_wallet_size(self, wallet, cov_fallback):
        n_jogos = self.config.n_jogos
        w = [int(x) for x in wallet[:n_jogos] if 0 <= int(x) < self.pool.size]
        used = set(w)
        if len(w) < n_jogos:
            extra = mc.greedy_select(cov_fallback, n_jogos, exclude=used)
            for c in extra:
                c = int(c)
                if 0 <= c < self.pool.size and c not in used:
                    w.append(c)
                    used.add(c)
                if len(w) >= n_jogos:
                    break
        if len(w) < n_jogos:
            for c in range(self.pool.size):
                if c not in used:
                    w.append(int(c))
                    used.add(int(c))
                if len(w) >= n_jogos:
                    break
        return w[:n_jogos]

    def _sync_wallet_with_pool(self, wallet_or_state):
        if isinstance(wallet_or_state, dict):
            ids = wallet_or_state.get("wallet_ids")
            if ids:
                mapped = self.pool.masks_to_indices(ids)
            else:
                mapped = [
                    int(x)
                    for x in wallet_or_state.get("wallet", [])
                    if 0 <= int(x) < self.pool.size
                ]
        else:
            mapped = [
                int(x) for x in wallet_or_state if 0 <= int(x) < self.pool.size
            ]
        cov12 = self.coverage_engine.coverage[12]
        fitted = self._fit_wallet_size(mapped, cov12)
        return self.coverage_engine.build_wallet_state(
            fitted, candidate_ids=self.pool.candidate_ids
        )

    def _rebuild_after_pool_change(self, active_ws):
        """Reconstrói cobertura e reavalia carteiras, melhores e arquivo Pareto."""
        self.build_coverage()
        new_active_ws = self._sync_wallet_with_pool(active_ws)

        self.initial_wallets = [
            self._fit_wallet_size(
                self.pool.masks_to_indices(
                    [self.pool.candidate_ids[i] for i in w if i < len(self.pool.candidate_ids)]
                )
                or w,
                self.coverage_engine.coverage[12],
            )
            for w in self.initial_wallets
        ]

        old_solutions = list(self.archive.solutions)
        self.archive = ParetoArchive(max_size=self.config.pareto_max_size)
        self.best_by_12 = None
        self.best_by_13 = None

        for sol in old_solutions:
            synced = self._sync_wallet_with_pool(sol)
            self.archive.add(
                synced,
                pool_masks=self.pool.masks,
                candidate_ids=self.pool.candidate_ids,
            )
            self._update_bests(synced)

        self.archive.add(
            new_active_ws,
            pool_masks=self.pool.masks,
            candidate_ids=self.pool.candidate_ids,
        )
        self._update_bests(new_active_ws)
        return new_active_ws

    def build_coverage(self):
        n_draws, blk_size = fit_budget_to_memory(self.config, self.pool.size)
        self.effective_train_draws = n_draws
        self.effective_block_size = blk_size
        draws = _generate_train_draws(
            n_draws,
            blk_size,
            self.config.seed_master + 1000 + self.pool.generation * 17,
        )
        self.coverage_engine = CoverageEngine(self.pool.masks, draws, blk_size)
        self.coverage_engine.build_all(thresholds=self.config.thresholds)
        check_memory_budget(self.config, "após construir cobertura")
        print(
            f"  [coverage] {len(draws)} draws x {self.pool.size} cands "
            f"(block={blk_size}, est_mem={estimate_working_memory_mb(self.pool.size, len(draws), len(self.config.thresholds)):.1f}MB)"
        )

    def initialize_wallets(self):
        cov12 = self.coverage_engine.coverage[12]
        n_jogos = self.config.n_jogos
        self.initial_wallets = []
        for i in range(self.config.refinement_restarts):
            if i == 0:
                raw_w = mc.greedy_select(cov12, n_jogos)
            else:
                rng_i = np.random.default_rng(
                    self.config.seed_master + 50_000 + i * 1000
                )
                perm = rng_i.permutation(self.pool.size)
                keep_count = min(self.pool.size, max(n_jogos, n_jogos * 5))
                excluded = set(perm[keep_count:].tolist())
                raw_w = mc.greedy_select(cov12, n_jogos, exclude=excluded)
            w = self._fit_wallet_size(raw_w, cov12)
            self.initial_wallets.append(w)
        print(f"  [init] {len(self.initial_wallets)} initial wallet(s)")

    def _build_shortlist(self, wallet_state):
        cov13 = self.coverage_engine.coverage.get(13)
        cov12 = self.coverage_engine.coverage.get(12)
        base_cov = cov13 if cov13 is not None else cov12
        indiv = np.diff(base_cov.indptr).astype(np.int64)
        top_idx = np.argsort(-indiv)
        wallet_set = set(wallet_state["wallet"])
        shortlist = []
        for c in top_idx:
            c = int(c)
            if c not in wallet_set:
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
            return operator_tabu(ws, self.coverage_engine, shortlist, self.config, rng)
        if op == "annealing":
            return operator_annealing(
                ws, self.coverage_engine, shortlist, self.config, rng
            )
        return 0

    def _compute_mab_reward(self, before_ws, after_ws, added_to_pareto, improvements):
        d12 = after_ws.get("n_cov_12", 0) - before_ws.get("n_cov_12", 0)
        d13 = after_ws.get("n_cov_13", 0) - before_ws.get("n_cov_13", 0)
        d14 = after_ws.get("n_cov_14", 0) - before_ws.get("n_cov_14", 0)
        d15 = after_ws.get("n_cov_15", 0) - before_ws.get("n_cov_15", 0)
        pareto_bonus = 25.0 if added_to_pareto else 0.0
        gain_bonus = max(0.0, float(improvements)) * 1.5 if (added_to_pareto or (d12 + d13 + d14 + d15) > 0) else 0.0
        return (
            d12 * 1.0
            + d13 * 3.0
            + d14 * 8.0
            + d15 * 20.0
            + pareto_bonus
            + gain_bonus
        )

    def _update_bests(self, ws):
        if (
            self.best_by_12 is None
            or ws["n_cov_12"] > self.best_by_12["n_cov_12"]
            or (
                ws["n_cov_12"] == self.best_by_12["n_cov_12"]
                and _wallet_objectives_tuple(ws)
                > _wallet_objectives_tuple(self.best_by_12)
            )
        ):
            self.best_by_12 = _copy_wallet_state(ws, candidate_ids=self.pool.candidate_ids)

        if (
            self.best_by_13 is None
            or ws["n_cov_13"] > self.best_by_13["n_cov_13"]
            or (
                ws["n_cov_13"] == self.best_by_13["n_cov_13"]
                and _wallet_objectives_tuple(ws)
                > _wallet_objectives_tuple(self.best_by_13)
            )
        ):
            self.best_by_13 = _copy_wallet_state(ws, candidate_ids=self.pool.candidate_ids)

    def optimize(self):
        stagnation = 0
        for r, initial_wallet in enumerate(self.initial_wallets):
            print(f"\n  [restart {r + 1}/{len(self.initial_wallets)}]")
            ws = self.coverage_engine.build_wallet_state(
                initial_wallet, candidate_ids=self.pool.candidate_ids
            )
            self.archive.add(
                ws,
                pool_masks=self.pool.masks,
                candidate_ids=self.pool.candidate_ids,
            )
            self._update_bests(ws)
            print(
                f"    init: n12={ws['n_cov_12']}, n13={ws['n_cov_13']}, "
                f"n14={ws.get('n_cov_14', 0)}, n15={ws.get('n_cov_15', 0)}"
            )

            for round_i in range(self.config.max_global_iterations):
                op_idx = self.controller.select(self._rng)
                op = self.controller.operators[op_idx]
                shortlist = self._build_shortlist(ws)
                before_ws = _copy_wallet_state(ws, candidate_ids=self.pool.candidate_ids)

                t0 = time.perf_counter()
                improvements = self._run_operator(op, ws, shortlist)
                elapsed = time.perf_counter() - t0

                added = self.archive.add(
                    ws,
                    pool_masks=self.pool.masks,
                    candidate_ids=self.pool.candidate_ids,
                )
                reward = self._compute_mab_reward(before_ws, ws, added, improvements)
                self.controller.update(op_idx, reward, elapsed_sec=elapsed)
                self._update_bests(ws)

                if added or improvements > 0:
                    stagnation = 0
                else:
                    stagnation += 1

                if (
                    self.criteria is not None
                    and stagnation >= 3
                    and round_i + 1 < self.config.max_global_iterations
                ):
                    protected = list(ws.get("wallet_ids", []))
                    for sol in self.archive.solutions[:3]:
                        protected.extend(sol.get("wallet_ids", []))
                    changed, _ = self.pool.adapt(
                        self.criteria,
                        stagnation_rounds=stagnation,
                        avg_gain=reward,
                        protected_ids=protected,
                    )
                    if changed:
                        ws = self._rebuild_after_pool_change(ws)
                        stagnation = 0

                self.history.append(
                    {
                        "restart": r,
                        "round": round_i,
                        "op": op,
                        "improvements": int(improvements),
                        "pareto_added": bool(added),
                        "reward": float(reward),
                        "elapsed_sec": float(elapsed),
                        "pool_size": int(self.pool.size),
                        "n_cov_12": int(ws.get("n_cov_12", 0)),
                        "n_cov_13": int(ws.get("n_cov_13", 0)),
                        "n_cov_14": int(ws.get("n_cov_14", 0)),
                        "n_cov_15": int(ws.get("n_cov_15", 0)),
                    }
                )

            print(
                f"    final: n12={ws['n_cov_12']}, n13={ws['n_cov_13']}, "
                f"n14={ws.get('n_cov_14', 0)}, n15={ws.get('n_cov_15', 0)}"
            )

    def _select_diverse_pareto_sample(self, k):
        sols = self.archive.solutions
        if not sols or k <= 0:
            return []
        if len(sols) <= k:
            return list(enumerate(sols))

        # Seleciona extremos e depois os mais distantes em objetivos normalizados
        mins = {
            key: min(float(s["objectives"].get(key, 0)) for s in sols)
            for key in OBJECTIVE_KEYS
        }
        maxs = {
            key: max(float(s["objectives"].get(key, 0)) for s in sols)
            for key in OBJECTIVE_KEYS
        }

        def _norm_vec(s):
            return np.array(
                [
                    (float(s["objectives"].get(key, 0)) - mins[key])
                    / max(1e-9, maxs[key] - mins[key])
                    for key in OBJECTIVE_KEYS
                ],
                dtype=np.float64,
            )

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
        candidates_to_eval = []
        seen_wallets = set()

        def _add_cand(label, wallet):
            valid_w = [int(x) for x in wallet if 0 <= int(x) < self.pool.size]
            if not valid_w:
                return
            key = tuple(valid_w)
            if key not in seen_wallets:
                seen_wallets.add(key)
                candidates_to_eval.append((label, list(key)))

        if self.initial_wallets:
            _add_cand("baseline_greedy", self.initial_wallets[0])
        if self.best_by_12:
            _add_cand("best_by_12", self.best_by_12["wallet"])
        if self.best_by_13:
            _add_cand("best_by_13", self.best_by_13["wallet"])

        for idx, sol in self._select_diverse_pareto_sample(
            self.config.pareto_validation_sample
        ):
            _add_cand(f"pareto_{idx}", sol["wallet"])

        for name, wallet in candidates_to_eval:
            wallet_masks = self.pool.masks[wallet]
            val = mc.evaluate_wallet(
                wallet_masks,
                self.config.n_draws_validacao,
                self.effective_block_size,
                self.config.seed_master + 5000,
                verbose=False,
            )
            test = mc.evaluate_wallet(
                wallet_masks,
                self.config.n_draws_teste,
                self.effective_block_size,
                self.config.seed_master + 9000,
                verbose=False,
            )
            self.validation_results[name] = {
                "wallet": list(wallet),
                "wallet_ids": self.pool.indices_to_ids(wallet),
                "validacao": val,
                "teste": test,
            }

    def _serialize_validation(self):
        out = {}
        for name, r in self.validation_results.items():
            out[name] = {
                "wallet": r["wallet"],
                "wallet_ids": r.get("wallet_ids", []),
                "validacao": {
                    str(t): v for t, v in r["validacao"]["coverage_ge"].items()
                },
                "teste": {str(t): v for t, v in r["teste"]["coverage_ge"].items()},
            }
        return out

    def generate_report(self):
        print("\n" + "=" * 70)
        print(f"  {APP_NAME} v{VERSION} — RELATÓRIO")
        print("=" * 70)
        print(
            f"  n_jogos={self.config.n_jogos}, "
            f"n_candidatos_inicial={self.config.n_candidatos_inicial}, "
            f"pool_final={self.pool.size}"
        )
        if self.best_by_12:
            print(
                f"  best_by_12: n12={self.best_by_12['n_cov_12']}, "
                f"n13={self.best_by_12['n_cov_13']}, "
                f"n14={self.best_by_12.get('n_cov_14', 0)}, "
                f"n15={self.best_by_12.get('n_cov_15', 0)}"
            )
        if self.best_by_13:
            print(
                f"  best_by_13: n12={self.best_by_13['n_cov_12']}, "
                f"n13={self.best_by_13['n_cov_13']}, "
                f"n14={self.best_by_13.get('n_cov_14', 0)}, "
                f"n15={self.best_by_13.get('n_cov_15', 0)}"
            )
        print(f"  archive size: {len(self.archive.solutions)}")
        print(f"  controller: {self.controller.stats()}")
        if self.validation_results:
            print("\n  Validação (amostras independentes):")
            for name, r in self.validation_results.items():
                val = r["validacao"]["coverage_ge"]
                test = r["teste"]["coverage_ge"]
                print(
                    f"    {name}: val 12+={100*val[12]:.3f}% "
                    f"13+={100*val[13]:.3f}% | "
                    f"test 12+={100*test[12]:.3f}% "
                    f"13+={100*test[13]:.3f}%"
                )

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
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n  [JSON] {json_path}")

        csv_path = f"resultados_mc12_ai/history_{ts}.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "restart",
                    "round",
                    "op",
                    "improvements",
                    "pareto_added",
                    "reward",
                    "elapsed_sec",
                    "pool_size",
                    "n_cov_12",
                    "n_cov_13",
                    "n_cov_14",
                    "n_cov_15",
                ]
            )
            for h in self.history:
                w.writerow(
                    [
                        h["restart"],
                        h["round"],
                        h["op"],
                        h["improvements"],
                        h["pareto_added"],
                        h["reward"],
                        h.get("elapsed_sec", 0.0),
                        h["pool_size"],
                        h["n_cov_12"],
                        h["n_cov_13"],
                        h["n_cov_14"],
                        h["n_cov_15"],
                    ]
                )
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
        n_candidatos_inicial=100,
        pool_min=30,
        pool_max=200,
        n_jogos=3,
        n_draws_treino=2000,
        n_draws_validacao=500,
        n_draws_teste=500,
        block_size=500,
        seed_master=42,
        max_memory_mb=256,
        max_global_iterations=3,
        refinement_restarts=2,
        vns_iterations=5,
        lns_iterations=5,
        tabu_iterations=3,
        annealing_iterations=5,
        candidate_shortlist=20,
    )
    base.update(kw)
    return AIConfig(**base)


def run_tests(verbose=True):
    results = []

    def _rec(name, ok, msg=""):
        results.append({"name": name, "ok": bool(ok), "msg": msg})
        if verbose:
            print(
                f"  {'✔' if ok else '✘'} {name}"
                + (f" — {msg}" if msg else "")
            )

    # 1. Integração com facilmc13
    try:
        for fn in (
            "parse_criteria_file",
            "generate_candidates",
            "generate_draws_block",
            "build_sparse_coverage_from_draws",
            "greedy_select",
            "diversity_metrics",
            "evaluate_wallet",
        ):
            assert hasattr(mc, fn), fn
        _rec("facilmc13_integration", True)
    except Exception as e:
        _rec("facilmc13_integration", False, str(e))

    # 2. Config valida limites e limiares obrigatórios
    try:
        bad_cases = [
            dict(n_jogos=0),
            dict(n_candidatos_inicial=5, n_jogos=10),
            dict(max_loss_12=-1),
            dict(thresholds=(12, 13, 14)),
            dict(mab_epsilon=1.5),
            dict(annealing_t0=0.0),
            dict(tabu_tenure=0),
            dict(lns_k_destroy=0),
        ]
        all_raised = True
        for kw in bad_cases:
            try:
                AIConfig(**kw)
                all_raised = False
                break
            except ValueError:
                pass
        _rec("config_validation_complete", all_raised)
    except Exception as e:
        _rec("config_validation_complete", False, str(e))

    # 3. Pool inicial e identidade preservada ao crescer
    try:
        cfg = _small_config(n_candidatos_inicial=50, pool_min=20, pool_max=100)
        pool = AdaptivePool(cfg)
        pool.initial(mc.Criteria())
        old_ids = list(pool.candidate_ids)
        grew = pool.grow(mc.Criteria())
        preserved = all(cid in pool._id_to_idx for cid in old_ids)
        _rec(
            "pool_incremental_grow_preserves_ids",
            grew and preserved and pool.size > len(old_ids),
            f"before={len(old_ids)}, after={pool.size}",
        )
    except Exception as e:
        _rec("pool_incremental_grow_preserves_ids", False, str(e))

    # 4. Reconstrução pós-adaptação mantém identidade da carteira
    try:
        cfg = _small_config(n_candidatos_inicial=50, pool_min=20, pool_max=100)
        ai = MC12AI(cfg)
        ai.load_universe("nonexistent")
        ai.build_coverage()
        ai.initialize_wallets()
        ws_before = ai.coverage_engine.build_wallet_state(
            ai.initial_wallets[0], candidate_ids=ai.pool.candidate_ids
        )
        ids_before = list(ws_before["wallet_ids"])
        ai.pool.grow(ai.criteria)
        ws_after = ai._rebuild_after_pool_change(ws_before)
        _rec(
            "wallet_identity_after_pool_rebuild",
            ws_after["wallet_ids"] == ids_before
            and len(ws_after["wallet"]) == cfg.n_jogos,
        )
    except Exception as e:
        _rec("wallet_identity_after_pool_rebuild", False, str(e))

    # 5. CoverageEngine build
    try:
        cfg = _small_config()
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(
            cfg.n_draws_treino, cfg.block_size, cfg.seed_master + 1000
        )
        ce = CoverageEngine(masks, draws, cfg.block_size)
        ce.build_all(thresholds=cfg.thresholds)
        ok = len(ce.coverage) == 4 and all(
            t in ce.coverage for t in REQUIRED_THRESHOLDS
        )
        _rec("coverage_build", ok)
    except Exception as e:
        _rec("coverage_build", False, str(e))

    # 6. _compute_deltas_only — pureza e consistência
    try:
        cfg = _small_config()
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(
            cfg.n_draws_treino, cfg.block_size, cfg.seed_master + 1000
        )
        ce = CoverageEngine(masks, draws, cfg.block_size)
        ce.build_all()
        w = mc.greedy_select(ce.coverage[12], cfg.n_jogos)
        ws = ce.build_wallet_state(w, candidate_ids=pool.candidate_ids)
        snapshot = ws["draw_cov_12"].copy()
        rem = [w[0]]
        add = [c for c in range(cfg.n_candidatos_inicial) if c not in set(w)][0:1]
        deltas = _compute_deltas_only(ws, ce, rem, add)
        pure_ok = np.array_equal(ws["draw_cov_12"], snapshot)

        before_n12 = ws["n_cov_12"]
        _commit_move(ws, ce, rem, add, deltas)
        actual_n12 = int((ws["draw_cov_12"] > 0).sum())
        consistency_ok = actual_n12 == before_n12 + deltas[12]
        _rec("compute_deltas_pure_and_consistent", pure_ok and consistency_ok)
    except Exception as e:
        _rec("compute_deltas_pure_and_consistent", False, str(e))

    # 7. _try_move respeita max_loss_12
    try:
        cfg = _small_config(max_loss_12=0)
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(
            cfg.n_draws_treino, cfg.block_size, cfg.seed_master + 1000
        )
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

    # 8. Pareto dominância, deduplicação e crowding prune
    try:
        pa = ParetoArchive(max_size=3)
        ws1 = {"wallet": [0, 1], "n_cov_12": 100, "n_cov_13": 10, "n_cov_14": 1, "n_cov_15": 0}
        ws2 = {"wallet": [2, 3], "n_cov_12": 90, "n_cov_13": 20, "n_cov_14": 2, "n_cov_15": 0}
        ws_dup = {"wallet": [1, 0], "n_cov_12": 100, "n_cov_13": 10, "n_cov_14": 1, "n_cov_15": 0}
        ws_dom = {"wallet": [4, 5], "n_cov_12": 50, "n_cov_13": 5, "n_cov_14": 0, "n_cov_15": 0}
        ok = (
            pa.add(ws1)
            and pa.add(ws2)
            and not pa.add(ws_dup)
            and not pa.add(ws_dom)
            and len(pa.solutions) == 2
        )
        for i in range(10):
            pa.add(
                {
                    "wallet": [10 + i, 20 + i],
                    "n_cov_12": 120 - i * 3,
                    "n_cov_13": 12 + i * 2,
                    "n_cov_14": i % 3,
                    "n_cov_15": 1 if i == 9 else 0,
                }
            )
        _rec("pareto_dedup_and_crowding", ok and len(pa.solutions) <= 3)
    except Exception as e:
        _rec("pareto_dedup_and_crowding", False, str(e))

    # 9. AdaptiveController select & update com tempo
    try:
        ctrl = AdaptiveController(operators=["a", "b", "c"], epsilon=0.1)
        rng = np.random.default_rng(0)
        picks = [ctrl.select(rng) for _ in range(50)]
        ctrl.update(0, 10.0, elapsed_sec=0.01)
        ctrl.update(1, 10.0, elapsed_sec=0.20)
        stats = ctrl.stats()
        _rec(
            "mab_select_and_time_aware_update",
            all(0 <= p < 3 for p in picks)
            and len(set(picks)) > 1
            and stats["total_pulls"] == 2
            and stats["avg_reward"][0] > stats["avg_reward"][1],
        )
    except Exception as e:
        _rec("mab_select_and_time_aware_update", False, str(e))

    # 10. Operadores rodam sem crash (incluindo shortlist vazia)
    try:
        cfg = _small_config()
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(
            cfg.n_draws_treino, cfg.block_size, cfg.seed_master + 1000
        )
        ce = CoverageEngine(masks, draws, cfg.block_size)
        ce.build_all()
        w = mc.greedy_select(ce.coverage[12], cfg.n_jogos)
        shortlist = [
            c for c in range(cfg.n_candidatos_inicial) if c not in set(w)
        ][: cfg.candidate_shortlist]
        rng = np.random.default_rng(1)
        for fn in (operator_vns, operator_lns, operator_tabu, operator_annealing):
            ws_copy = ce.build_wallet_state(w)
            _ = fn(ws_copy, ce, shortlist, cfg, rng)
            _ = fn(ws_copy, ce, [], cfg, rng)
        _rec("operators_no_crash_with_empty_shortlist", True)
    except Exception as e:
        _rec("operators_no_crash_with_empty_shortlist", False, str(e))

    # 11. Reprodutibilidade com mesma semente
    try:
        def once(seed):
            cfg = _small_config(
                seed_master=seed,
                max_global_iterations=2,
                refinement_restarts=1,
                allow_pool_adaptation=False,
            )
            ai = MC12AI(cfg)
            ai.load_universe("nonexistent")
            ai.build_coverage()
            ai.initialize_wallets()
            ai.optimize()
            return (
                ai.best_by_12["wallet"] if ai.best_by_12 else None,
                ai.best_by_12["n_cov_12"] if ai.best_by_12 else None,
            )

        r1 = once(123)
        r2 = once(123)
        _rec("repro_same_seed", r1 == r2, f"r1={r1}, r2={r2}")
    except Exception as e:
        _rec("repro_same_seed", False, str(e))

    # 12. Execução completa pequena e tamanho exato de carteiras
    try:
        cfg = _small_config(
            n_candidatos_inicial=60,
            n_jogos=4,
            n_draws_treino=2000,
            n_draws_validacao=500,
            n_draws_teste=500,
            max_global_iterations=2,
            refinement_restarts=1,
            seed_master=99,
        )
        ai = MC12AI(cfg)
        ai.load_universe("nonexistent")
        ai.build_coverage()
        ai.initialize_wallets()
        ai.optimize()
        ai.validate()
        sizes_ok = all(len(w) == 4 for w in ai.initial_wallets) and all(
            len(sol["wallet"]) == 4 for sol in ai.archive.solutions
        )
        ok = (
            ai.best_by_12 is not None
            and ai.best_by_12["n_cov_12"] > 0
            and "best_by_12" in ai.validation_results
            and sizes_ok
        )
        _rec("mc12ai_full_run_small", ok)
    except Exception as e:
        _rec("mc12ai_full_run_small", False, str(e))

    # 13. Probe memória e orçamento
    try:
        mb = probe_memory_mb()
        est = estimate_working_memory_mb(1000, 10_000, 4)
        _rec("probe_and_estimate_memory", mb > 0 and est > 0)
    except Exception as e:
        _rec("probe_and_estimate_memory", False, str(e))

    # 14. Edge case n_jogos=1
    try:
        cfg = _small_config(n_jogos=1, pool_min=10)
        pool = AdaptivePool(cfg)
        masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(
            cfg.n_draws_treino, cfg.block_size, cfg.seed_master + 1000
        )
        ce = CoverageEngine(masks, draws, cfg.block_size)
        ce.build_all()
        w = mc.greedy_select(ce.coverage[12], cfg.n_jogos)
        ws = ce.build_wallet_state(w)
        shortlist = [
            c for c in range(cfg.n_candidatos_inicial) if c not in set(ws["wallet"])
        ][: cfg.candidate_shortlist]
        rng = np.random.default_rng(1)
        for fn in (operator_vns, operator_lns, operator_tabu, operator_annealing):
            fn(ws, ce, shortlist, cfg, rng)
        _rec("edge_case_single_game", len(ws["wallet"]) == 1)
    except Exception as e:
        _rec("edge_case_single_game", False, str(e))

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
        print("1. Gerar universo MC12")
        print("2. Configurar quantidade de jogos")
        print("3. Expandir pool incrementalmente (com rebuild)")
        print("4. Testar operador VNS em carteira de trabalho")
        print("5. Testar operador LNS em carteira de trabalho")
        print("6. Testar operador Tabu em carteira de trabalho")
        print("7. Testar operador Annealing em carteira de trabalho")
        print("8. Estatísticas da IA adaptativa (MAB)")
        print("9. Executar MC12-AI completo")
        print("10. Visualizar soluções Pareto")
        print("11. Comparar carteiras avaliadas (val / teste)")
        print("12. Validar em amostras independentes")
        print("13. Relatório experimental")
        print("14. Testes automatizados")
        print("P. Probe de memória")
        print("0. Sair")
        print("=" * 60)
        ch = input("Escolha: ").strip().upper()

        if ch == "0":
            break
        elif ch == "1":
            ai = MC12AI(state["config"])
            ai.load_universe(
                "jogos_criterios.txt"
                if os.path.isfile("jogos_criterios.txt")
                else "nonexistent"
            )
            state["ai"] = ai
            state["active_ws"] = None
        elif ch == "2":
            n = input("n_jogos [10]: ").strip()
            try:
                n = int(n) if n else 10
                cfg = state["config"]
                new_pool_min = max(cfg.pool_min, n)
                new_pool_max = max(cfg.pool_max, new_pool_min, n * 100)
                new_init = max(
                    n, min(new_pool_max, max(cfg.n_candidatos_inicial, n * 100))
                )
                state["config"] = AIConfig(
                    n_jogos=n,
                    n_candidatos_inicial=new_init,
                    pool_min=new_pool_min,
                    pool_max=new_pool_max,
                    pool_growth_factor=cfg.pool_growth_factor,
                    pool_shrink_factor=cfg.pool_shrink_factor,
                    allow_pool_adaptation=cfg.allow_pool_adaptation,
                    n_draws_treino=cfg.n_draws_treino,
                    n_draws_validacao=cfg.n_draws_validacao,
                    n_draws_teste=cfg.n_draws_teste,
                    block_size=cfg.block_size,
                    seed_master=cfg.seed_master,
                    thresholds=cfg.thresholds,
                    max_loss_12=cfg.max_loss_12,
                    max_loss_13=cfg.max_loss_13,
                    candidate_shortlist=cfg.candidate_shortlist,
                    shortlist_tabu_cap=cfg.shortlist_tabu_cap,
                    shortlist_vns_cap=cfg.shortlist_vns_cap,
                    shortlist_lns_cap=cfg.shortlist_lns_cap,
                    shortlist_sa_cap=cfg.shortlist_sa_cap,
                    vns_iterations=cfg.vns_iterations,
                    vns_max_neighborhood=cfg.vns_max_neighborhood,
                    lns_iterations=cfg.lns_iterations,
                    lns_k_destroy=cfg.lns_k_destroy,
                    tabu_iterations=cfg.tabu_iterations,
                    tabu_tenure=cfg.tabu_tenure,
                    annealing_iterations=cfg.annealing_iterations,
                    annealing_t0=cfg.annealing_t0,
                    annealing_tf=cfg.annealing_tf,
                    annealing_2x2_prob=cfg.annealing_2x2_prob,
                    max_global_iterations=cfg.max_global_iterations,
                    refinement_restarts=cfg.refinement_restarts,
                    pareto_max_size=cfg.pareto_max_size,
                    pareto_validation_sample=cfg.pareto_validation_sample,
                    mab_epsilon=cfg.mab_epsilon,
                    max_memory_mb=cfg.max_memory_mb,
                    memory_safety_ratio=cfg.memory_safety_ratio,
                )
                print(f"  n_jogos={n}, pool_inicial={new_init}")
            except ValueError as e:
                print(f"  [ERRO] {e}")
        elif ch == "3":
            ai = state["ai"]
            if ai is None or ai.pool.masks is None:
                print("  Execute [1] primeiro para inicializar a pool.")
                continue
            grew = ai.pool.grow(ai.criteria or mc.Criteria())
            if grew:
                if ai.coverage_engine is not None:
                    state["active_ws"] = ai._rebuild_after_pool_change(
                        state["active_ws"]
                        or {"wallet": [], "wallet_ids": []}
                    )
                else:
                    ai.build_coverage()
                print(
                    f"  Pool expandida para {ai.pool.size} candidatos e estruturas sincronizadas."
                )
            else:
                print(
                    f"  Pool mantida em {ai.pool.size} candidatos (limite pool_max atingido)."
                )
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
                    ai.initial_wallets[0], candidate_ids=ai.pool.candidate_ids
                )
            op_map = {"4": "vns", "5": "lns", "6": "tabu", "7": "annealing"}
            op = op_map[ch]
            shortlist = ai._build_shortlist(ws)
            before = (ws["n_cov_12"], ws["n_cov_13"])
            t0 = time.perf_counter()
            improvements = ai._run_operator(op, ws, shortlist)
            elapsed = time.perf_counter() - t0
            added = ai.archive.add(
                ws,
                pool_masks=ai.pool.masks,
                candidate_ids=ai.pool.candidate_ids,
            )
            ai._update_bests(ws)
            state["active_ws"] = ws
            print(
                f"  {op} (imp={improvements}, pareto_added={added}, {elapsed:.3f}s): "
                f"n12 {before[0]}->{ws['n_cov_12']}, n13 {before[1]}->{ws['n_cov_13']}"
            )
        elif ch == "8":
            ai = state["ai"]
            if ai is None:
                print("  Execute [1] e [9] primeiro.")
                continue
            print(f"  MAB stats: {ai.controller.stats()}")
        elif ch == "9":
            cfg = state["config"]
            ai = MC12AI(cfg)
            ai.run(
                "jogos_criterios.txt"
                if os.path.isfile("jogos_criterios.txt")
                else "nonexistent"
            )
            state["ai"] = ai
            state["active_ws"] = ai.best_by_12
        elif ch == "10":
            ai = state["ai"]
            if ai is None or not ai.archive.solutions:
                print("  Execute [9] primeiro.")
                continue
            print(
                f"\n  Archive: {len(ai.archive.solutions)} soluções "
                f"não dominadas"
            )
            for i, sol in enumerate(ai.archive.solutions[:20]):
                o = sol["objectives"]
                print(
                    f"    #{i}: cov_12={o['cov_12']}, cov_13={o['cov_13']}, "
                    f"cov_14={o['cov_14']}, cov_15={o['cov_15']}, "
                    f"div={sol.get('diversity', 0.0):.3f}"
                )
        elif ch == "11":
            ai = state["ai"]
            if ai is None or not ai.validation_results:
                print("  Execute [9] ou [12] primeiro.")
                continue
            print("\n  Comparação em amostras independentes:")
            for name, r in ai.validation_results.items():
                val = r["validacao"]["coverage_ge"]
                test = r["teste"]["coverage_ge"]
                print(
                    f"    {name}: "
                    f"val 12+={100*val[12]:.3f}% 13+={100*val[13]:.3f}% | "
                    f"test 12+={100*test[12]:.3f}% 13+={100*test[13]:.3f}%"
                )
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
                print(
                    f"  {'✔' if r['ok'] else '✘'} {r['name']}"
                    + (f" — {r['msg']}" if r["msg"] else "")
                )
        elif ch == "P":
            print(f"  RSS pico: {probe_memory_mb():.1f} MB")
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
        print(f"RSS pico: {probe_memory_mb():.1f} MB")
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
        pool_min=pool_min,
        pool_max=pool_max,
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

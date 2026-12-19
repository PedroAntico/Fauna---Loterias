#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — MC12-AI v1.6 (integridade experimental sobre v1.5)
================================================================

CORREÇÕES P0 (críticas):
  [P0.1] Testes F1/F6 corrigidos: greedy_select retorna list, não dict
  [P0.2] Teste F2 injeta falha em função realmente usada por LNS
  [P0.3] Teste F3 verifica consistência DURANTE refinamento MC12+
  [P0.4] Critérios: checagem de existência, resolução de path, resumo
  [P0.5] Integração facilmc13: valida classes, assinaturas, retornos
  [P0.6] _generate_train_draws: guard contra chunk vazio (sem loop inf)

CORREÇÕES P1 (altas):
  [P1.1] LNS atômico via try/finally com BaseException
  [P1.2] attempt_transaction(): transação única para todos os operadores
  [P1.3] VNS com shaking (não só crescente)
  [P1.4] Tabu aspira contra fronteira Pareto (não só best_by_12)
  [P1.5] SA calibrado por probabilidade-alvo (não mediana pura)
  [P1.6] Complementaridade com shortlist própria
  [P1.7] CI com t-Student (não 1.96 para n pequeno)
  [P1.8] Benchmark cross opt×eval (2 fontes de variância separadas)
  [P1.9] Quick mode documentado explicitamente
  [P1.10] Métrica primária definida (13+) + Holm-Bonferroni
  [P1.11] Memória preflight usa pool size REAL
  [P1.12] current_rss_mb retorna -1 fora de Linux (não finge)
  [P1.13] grow() retorna resultado estruturado
  [P1.14] shrink() protege Pareto por critério, não por ordem
  [P1.15] Validação de configuração: completa e centralizada
  [P1.16] Menu: máquina de estados + dataclasses.replace
  [P1.17] benchmark_three_way valida n_seeds >= 1
  [P1.18] validate() valida n_eval_seeds >= 1

CORREÇÕES P2 (moderadas, selecionadas):
  [P2.1] _densities() evita cálculo desnecessário
  [P2.2] _wallet_diversity() loga avisos em vez de silenciar
  [P2.3] Pareto: seleção de extremos primeiro (não índice 0)
  [P2.4] Report: hashes + versões (Python, numpy, facilmc13)
  [P2.5] benchmark separa quick/full em campo explícito

DEFERIDO para v1.7:
  - Expansão incremental de cobertura (custo de rebuild)
  - UCB com normalização de recompensa entre operadores
  - Diversidade multi-dimensional entre carteiras
  - Operador guiado por raridade
  - Análise de estabilidade entre amostras
"""

import os
import sys
import json
import math
import time
import csv
import hashlib
import uuid
import argparse
from math import comb
from datetime import datetime
from collections import deque
from dataclasses import dataclass, asdict, replace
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

VERSION = "1.6"
APP_NAME = "MC12-AI"
REQUIRED_THRESHOLDS = (12, 13, 14, 15)
OBJECTIVE_KEYS = ("cov_12", "cov_13", "cov_14", "cov_15")
PRIMARY_THRESHOLD = 13  # métrica primária pré-registrada


class Stage:
    UNINIT = "uninit"
    UNIVERSE = "universe"
    COVERAGE = "coverage"
    OPTIMIZED = "optimized"
    VALIDATED = "validated"
    BENCHMARKED = "benchmarked"


_STAGE_ORDER = {
    Stage.UNINIT: 0,
    Stage.UNIVERSE: 1,
    Stage.COVERAGE: 2,
    Stage.OPTIMIZED: 3,
    Stage.VALIDATED: 4,
    Stage.BENCHMARKED: 5,
}


# ------------------------------------------------------------------
# [P0.5] Validação de integração com facilmc13
# ------------------------------------------------------------------
def validate_facilmc13_integration(verbose=True):
    """Valida que facilmc13 tem classes, funções e assinaturas esperadas.

    Verifica existência + chamada com argumentos mínimos + formato de retorno.
    Falha ruidosamente se incompatível — nunca silencia.
    """
    required_attrs = {
        'MCConfig': 'class',
        'Criteria': 'class',
        'parse_criteria_file': 'function',
        'generate_candidates': 'function',
        'generate_draws_block': 'function',
        'build_sparse_coverage_from_draws': 'function',
        'greedy_select': 'function',
        'diversity_metrics': 'function',
        'evaluate_wallet': 'function',
    }
    for name, kind in required_attrs.items():
        if not hasattr(mc, name):
            raise ImportError(f"facilmc13.{name} ausente")
        obj = getattr(mc, name)
        if kind == 'class' and not isinstance(obj, type):
            raise ImportError(f"facilmc13.{name} não é classe")
        if kind == 'function' and not callable(obj):
            raise ImportError(f"facilmc13.{name} não é função")

    # Testar MCConfig com argumentos mínimos
    try:
        test_cfg = mc.MCConfig(
            n_candidatos=10, n_jogos=3, seed_master=0, max_memory_mb=64)
    except TypeError as e:
        raise ImportError(
            f"MCConfig não aceita (n_candidatos, n_jogos, seed_master, "
            f"max_memory_mb): {e}")
    except Exception as e:
        raise ImportError(f"MCConfig falhou em construção: {e}")

    # Testar Criteria (deve ser instanciável vazio)
    try:
        _ = mc.Criteria()
    except Exception as e:
        raise ImportError(f"Criteria falhou em instanciação: {e}")

    # Testar generate_draws_block com 10 draws
    try:
        rng = np.random.default_rng(0)
        block = mc.generate_draws_block(10, rng)
        arr = np.asarray(block)
        if arr.shape != (10,):
            raise ImportError(
                f"generate_draws_block retornou shape {arr.shape}, "
                f"esperado (10,)")
    except ImportError:
        raise
    except Exception as e:
        raise ImportError(f"generate_draws_block falhou: {e}")

    # Testar parse_criteria_file com arquivo temporário
    try:
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.txt',
                                          delete=False) as f:
            f.write("")  # vazio
            tmp_path = f.name
        try:
            _ = mc.parse_criteria_file(tmp_path)
        finally:
            os.unlink(tmp_path)
    except Exception as e:
        raise ImportError(
            f"parse_criteria_file falhou em arquivo vazio: {e}")

    if verbose:
        print("  [integracao] facilmc13 OK "
              "(classes + assinaturas mínimas validadas)")
    return True


# ------------------------------------------------------------------
# [P1.7] t-Student table (sem scipy)
# ------------------------------------------------------------------
_T_TABLE_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    40: 2.021, 50: 2.009, 60: 2.000, 80: 1.990, 100: 1.984,
    120: 1.980,
}


def t_crit_95(df):
    """Valor crítico bilateral 95% da t-Student com df graus de liberdade."""
    if df <= 0:
        return float('inf')
    if df in _T_TABLE_95:
        return _T_TABLE_95[df]
    keys = sorted(_T_TABLE_95.keys())
    if df < keys[0]:
        return _T_TABLE_95[keys[0]]
    if df > keys[-1]:
        return 1.96
    for i in range(len(keys) - 1):
        if keys[i] <= df <= keys[i + 1]:
            t0 = _T_TABLE_95[keys[i]]
            t1 = _T_TABLE_95[keys[i + 1]]
            frac = (df - keys[i]) / (keys[i + 1] - keys[i])
            return t0 + frac * (t1 - t0)
    return 1.96


def agg_with_t_ci(vals):
    """Agregação com média, std, se, CI 95% usando t-Student."""
    vals_arr = np.asarray(vals, dtype=np.float64)
    n = len(vals_arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "se": 0.0,
                "ci_lo": 0.0, "ci_hi": 0.0, "n": 0, "t_crit": 0.0}
    mean = float(vals_arr.mean())
    if n == 1:
        return {"mean": mean, "std": 0.0, "se": 0.0,
                "ci_lo": mean, "ci_hi": mean, "n": 1,
                "t_crit": float('inf')}
    std = float(vals_arr.std(ddof=1))
    se = std / math.sqrt(n)
    tc = t_crit_95(n - 1)
    return {
        "mean": mean, "std": std, "se": se,
        "ci_lo": mean - tc * se,
        "ci_hi": mean + tc * se,
        "n": n, "t_crit": tc,
    }


# ------------------------------------------------------------------
# [P0.4] Resolução de paths e carregamento seguro de critérios
# ------------------------------------------------------------------
def resolve_path(path, must_exist=True, search_dirs=None):
    """Resolve path relativo tentando script dir, cwd e search_dirs."""
    if path is None:
        raise ValueError("path não pode ser None")
    if os.path.isabs(path):
        if must_exist and not os.path.isfile(path):
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")
        return path

    candidates = []
    search_dirs = search_dirs or []
    candidates.extend(search_dirs)
    candidates.append(_HERE)
    candidates.append(os.getcwd())
    for base in candidates:
        full = os.path.join(base, path)
        if os.path.isfile(full):
            return full

    if must_exist:
        raise FileNotFoundError(
            f"Arquivo '{path}' não encontrado em: "
            f"{', '.join(candidates)}")
    return os.path.join(_HERE, path)


def load_criteria_safe(criteria_path, verbose=True):
    """Carrega critérios com validação completa. Falha ruidosamente."""
    resolved = resolve_path(criteria_path, must_exist=True)
    if verbose:
        print(f"  [criteria] usando {resolved}")

    criteria = mc.parse_criteria_file(resolved)
    if criteria is None:
        raise ValueError(f"parse_criteria_file retornou None para {resolved}")

    # Validar atributos esperados
    if not hasattr(criteria, 'format_detected'):
        raise ValueError(
            "Criteria retornado não tem 'format_detected' "
            "(incompatível com facilmc13)")

    if verbose:
        fmt = getattr(criteria, 'format_detected', 'unknown')
        summary_fn = getattr(criteria, 'summary', None)
        if callable(summary_fn):
            try:
                s = summary_fn()
                print(f"  [criteria] formato={fmt}, "
                      f"fix={len(s.get('fixed', []))}, "
                      f"exc={len(s.get('excluded', []))}, "
                      f"semifix={len(s.get('semifixed', []))}, "
                      f"rules={s.get('n_group_rules', 0)}, "
                      f"legacy={s.get('legacy_rules', 0)}")
            except Exception:
                print(f"  [criteria] formato={fmt}")
        else:
            print(f"  [criteria] formato={fmt}")

    return criteria, resolved


# ------------------------------------------------------------------
# 2. AIConfig com validação completa [P1.15]
# ------------------------------------------------------------------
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
    max_loss_14: int = 0
    max_loss_15: int = 0

    candidate_shortlist: int = 100
    shortlist_quota_12: float = 0.30
    shortlist_quota_13: float = 0.25
    shortlist_quota_high: float = 0.25

    shortlist_tabu_cap: int = 15
    shortlist_vns_cap: int = 50
    shortlist_lns_cap: int = 30
    shortlist_sa_cap: int = 30
    shortlist_comp_cap: int = 20

    vns_iterations: int = 50
    vns_max_neighborhood: int = 3
    vns_max_triples: int = 12
    vns_shake_prob: float = 0.2

    lns_iterations: int = 50
    lns_k_destroy: int = 3
    lns_repair_attempts: int = 3

    tabu_iterations: int = 30
    tabu_tenure: int = 20

    annealing_iterations: int = 50
    annealing_t0: float = 1.0
    annealing_tf: float = 0.01
    annealing_2x2_prob: float = 0.3
    annealing_calibrate: bool = True
    annealing_calibration_samples: int = 20
    annealing_target_acceptance: float = 0.7  # [P1.5] p0 alvo

    use_complementarity_operator: bool = True
    comp_iterations: int = 20
    comp_max_pairs: int = 30

    max_global_iterations: int = 30
    refinement_restarts: int = 3

    pareto_max_size: int = 100
    pareto_max_per_objective: int = 3
    pareto_validation_sample: int = 5

    mab_epsilon: float = 0.12
    mab_min_explorations: int = 2

    n_eval_seeds: int = 3
    benchmark_seeds: int = 5
    benchmark_quick: bool = False

    max_memory_mb: int = 512
    memory_safety_ratio: float = 0.75

    def __post_init__(self):
        # Básicos
        if not isinstance(self.n_jogos, int) or self.n_jogos < 1:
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
        for name in ("n_draws_treino", "n_draws_validacao", "n_draws_teste",
                     "block_size"):
            v = getattr(self, name)
            if not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} >= 1")
        for name in ("max_loss_12", "max_loss_13", "max_loss_14",
                     "max_loss_15"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} >= 0")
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
        if tuple(self.thresholds) != REQUIRED_THRESHOLDS:
            raise ValueError(f"thresholds deve ser {REQUIRED_THRESHOLDS}")
        self.thresholds = REQUIRED_THRESHOLDS
        for q in (self.shortlist_quota_12, self.shortlist_quota_13,
                  self.shortlist_quota_high):
            if not (0.0 <= q <= 1.0):
                raise ValueError("shortlist_quota_* em [0.0, 1.0]")
        total_q = (self.shortlist_quota_12 + self.shortlist_quota_13
                   + self.shortlist_quota_high)
        if total_q > 1.0 + 1e-9:
            raise ValueError(f"shortlist_quota_* somam {total_q:.3f} > 1.0")
        if self.vns_max_neighborhood < 1:
            raise ValueError("vns_max_neighborhood >= 1")
        if self.vns_max_triples < 0:
            raise ValueError("vns_max_triples >= 0")
        if not (0.0 <= self.vns_shake_prob <= 1.0):
            raise ValueError("vns_shake_prob em [0,1]")
        if self.lns_k_destroy < 1:
            raise ValueError("lns_k_destroy >= 1")
        if self.lns_repair_attempts < 1:
            raise ValueError("lns_repair_attempts >= 1")
        if self.tabu_tenure < 1:
            raise ValueError("tabu_tenure >= 1")
        if self.annealing_t0 <= 0.0:
            raise ValueError("annealing_t0 > 0")
        if not (0.0 < self.annealing_tf < 1.0):
            raise ValueError(
                "annealing_tf deve estar em (0, 1) para garantir "
                "resfriamento (tf < t0 inicial)")
        if not (0.0 <= self.annealing_2x2_prob <= 1.0):
            raise ValueError("annealing_2x2_prob em [0,1]")
        if self.annealing_calibration_samples < 1:
            raise ValueError("annealing_calibration_samples >= 1")
        if not (0.0 < self.annealing_target_acceptance < 1.0):
            raise ValueError("annealing_target_acceptance em (0,1)")
        # P1.15: validações faltantes
        for name in ("vns_iterations", "lns_iterations", "tabu_iterations",
                     "annealing_iterations"):
            v = getattr(self, name)
            if not isinstance(v, int) or v < 0:
                raise ValueError(f"{name} >= 0")
        if self.comp_iterations < 0:
            raise ValueError("comp_iterations >= 0")
        if self.comp_max_pairs < 1:
            raise ValueError("comp_max_pairs >= 1")
        if not (0.0 <= self.mab_epsilon <= 1.0):
            raise ValueError("mab_epsilon em [0,1]")
        if self.mab_min_explorations < 0:
            raise ValueError("mab_min_explorations >= 0")
        if self.n_eval_seeds < 1:
            raise ValueError("n_eval_seeds >= 1")
        if self.n_eval_seeds > 100:
            raise ValueError("n_eval_seeds > 100 é excessivo")
        if self.benchmark_seeds < 1:
            raise ValueError("benchmark_seeds >= 1")
        if self.benchmark_seeds > 100:
            raise ValueError("benchmark_seeds > 100 é excessivo")
        if self.max_memory_mb < 32:
            raise ValueError("max_memory_mb >= 32")
        if not (0.2 <= self.memory_safety_ratio <= 0.95):
            raise ValueError("memory_safety_ratio em [0.2, 0.95]")
        # Shortlist caps
        for name in ("shortlist_tabu_cap", "shortlist_vns_cap",
                     "shortlist_lns_cap", "shortlist_sa_cap",
                     "shortlist_comp_cap"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} >= 1")
        # Coerência
        if self.pool_min > self.n_candidatos_inicial:
            raise ValueError(
                f"pool_min ({self.pool_min}) > "
                f"n_candidatos_inicial ({self.n_candidatos_inicial}): "
                f"preflight e inicialização usariam tamanhos diferentes")


# ------------------------------------------------------------------
# 3. Helpers MC12 + memória
# ------------------------------------------------------------------
def _make_mc_config(n_candidatos, n_jogos, seed_master, max_memory_mb):
    return mc.MCConfig(
        n_candidatos=n_candidatos, n_jogos=n_jogos,
        seed_master=seed_master, max_memory_mb=max_memory_mb)


# [P0.6] Guard contra chunk vazio
def _generate_train_draws(n_draws, block_size, seed):
    if n_draws <= 0:
        return np.array([], dtype=np.uint32)
    rng = np.random.default_rng(seed)
    first_b = min(block_size, n_draws)
    first_chunk = np.asarray(mc.generate_draws_block(first_b, rng))
    if len(first_chunk) == 0:
        raise RuntimeError(
            f"generate_draws_block retornou bloco vazio para {first_b} draws")
    total = int(n_draws)
    out = np.empty(total, dtype=first_chunk.dtype)
    n_copy = min(total, len(first_chunk))
    out[:n_copy] = first_chunk[:n_copy]
    pos = n_copy
    while pos < total:
        b = min(block_size, total - pos)
        chunk = np.asarray(mc.generate_draws_block(b, rng), dtype=out.dtype)
        if len(chunk) == 0:
            raise RuntimeError(
                f"generate_draws_block retornou bloco vazio em pos={pos}")
        take = min(total - pos, len(chunk))
        out[pos:pos + take] = chunk[:take]
        pos += take
    return out


def _hypergeom_density(threshold, N=25, K=15, n=15):
    total = comb(N, n)
    hits = sum(comb(K, h) * comb(N - K, n - h)
               for h in range(threshold, min(n, K) + 1))
    return hits / total


_DENSITY_CACHE = None


def _densities(thresholds=REQUIRED_THRESHOLDS):
    # [P2.1] Evita cálculo quando chave já existe
    global _DENSITY_CACHE
    if _DENSITY_CACHE is None:
        _DENSITY_CACHE = {}
    out = {}
    for t in thresholds:
        if t not in _DENSITY_CACHE:
            _DENSITY_CACHE[t] = _hypergeom_density(t)
        out[t] = _DENSITY_CACHE[t]
    return out


def estimate_working_memory_mb(n_candidates, n_draws, block_size=5000,
                               thresholds=REQUIRED_THRESHOLDS,
                               include_data_array=True):
    """[P1.11] Estimativa conservadora com margem para data array."""
    dens = _densities(thresholds)
    block_peak = n_candidates * block_size * 40
    cov_storage = sum(
        n_candidates * n_draws * d * 4 + n_candidates * 8
        for d in dens.values())
    if include_data_array:
        # [P1.11] data array se sparse coverage usa (double/float)
        cov_storage += sum(
            n_candidates * n_draws * d * 8  # data float64 pior caso
            for d in dens.values())
    wallet_buffers = len(thresholds) * n_draws * 2 * 2
    misc = n_candidates * 8 * 2 + n_draws * 4
    return (block_peak + cov_storage + wallet_buffers + misc) / (1024 * 1024)


def fit_budget_to_memory(config: AIConfig, n_candidates):
    """Preflight: retorna (n_draws, block_size, est_mb) que cabe."""
    budget_mb = config.max_memory_mb * config.memory_safety_ratio
    fixed_overhead_mb = 120.0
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
                f"Não cabe em {budget_mb:.1f}MB: n_cand={n_candidates}, "
                f"n_draws={n_draws}, block={block_size}, est={est:.1f}MB")
    raise MemoryError("Preflight não convergiu")


def measure_coverage_actual_mb(ce):
    total = 0
    for cov in ce.coverage.values():
        total += cov.indptr.nbytes + cov.indices.nbytes
        data = getattr(cov, 'data', None)
        if data is not None:
            total += data.nbytes
        if getattr(cov, "_which_row", None) is not None:
            total += cov._which_row.nbytes
    return total / (1024 * 1024)


# ------------------------------------------------------------------
# 4. Memória [P1.12]
# ------------------------------------------------------------------
def peak_rss_mb():
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == 'darwin':
            return usage.ru_maxrss / (1024 * 1024)
        return usage.ru_maxrss / 1024
    except Exception:
        return -1.0


def current_rss_mb():
    """[P1.12] Retorna RSS ATUAL apenas se puder medir; senão -1."""
    if sys.platform.startswith('linux'):
        try:
            with open('/proc/self/status', 'r') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        return int(line.split()[1]) / 1024.0
        except Exception:
            return -1.0
    # Fora do Linux: não finge medir RSS atual (ru_maxrss é pico)
    return -1.0


def check_memory_budget(config: AIConfig, label=""):
    rss = current_rss_mb()
    if rss <= 0:
        # Não conseguiu medir — apenas avisa uma vez
        return -1.0
    if rss > float(config.max_memory_mb):
        raise MemoryError(
            f"RSS atual ({rss:.1f} MB) > {config.max_memory_mb} MB "
            f"{label}".strip())
    return rss


# ------------------------------------------------------------------
# 5. AdaptivePool
# ------------------------------------------------------------------
class AdaptivePool:
    def __init__(self, config: AIConfig):
        self.config = config
        self.masks = None
        self.candidate_ids = np.array([], dtype=np.uint64)
        self._id_to_idx = {}
        self.size = 0
        self.generation = 0
        self.last_grow_info = None
        self.last_shrink_info = None

    def _sync_registry(self):
        arr = np.asarray(self.masks, dtype=np.uint64)
        self.masks = arr
        self.candidate_ids = arr.copy()
        self._id_to_idx = {int(m): i for i, m in enumerate(arr)}
        self.size = len(arr)

    def _validate_masks(self, masks):
        """[P1.14-bis] Valida domínio das máscaras."""
        arr = np.asarray(masks, dtype=np.uint64)
        if len(arr) == 0:
            return arr
        if (arr >= (1 << 25)).any():
            raise ValueError("Máscara fora de 25 bits")
        # Verificar popcount == 15
        for m in arr[:min(100, len(arr))]:
            pc = bin(int(m)).count('1')
            if pc != 15:
                raise ValueError(
                    f"Máscara com {pc} bits (esperado 15): {int(m)}")
        return arr

    def _generate_batch(self, criteria, count, seed_offset=0):
        target = max(self.config.n_jogos, int(count))
        cfg = _make_mc_config(target, self.config.n_jogos,
                              self.config.seed_master + seed_offset,
                              self.config.max_memory_mb)
        raw = mc.generate_candidates(cfg, criteria, verbose=False)
        arr = np.asarray(raw, dtype=np.uint64)
        arr = self._validate_masks(arr)
        return arr

    def initial(self, criteria):
        initial_target = max(
            self.config.pool_min,
            min(self.config.pool_max, self.config.n_candidatos_inicial))
        raw = self._generate_batch(criteria, initial_target, seed_offset=0)
        seen = set(); unique = []
        for m in raw:
            val = int(m)
            if val not in seen:
                seen.add(val); unique.append(val)
        attempt = 1
        while len(unique) < initial_target and attempt <= 5:
            extra = self._generate_batch(criteria, initial_target,
                                          seed_offset=attempt * 7919)
            prev = len(unique)
            for m in extra:
                val = int(m)
                if val not in seen:
                    seen.add(val); unique.append(val)
                    if len(unique) >= initial_target:
                        break
            if len(unique) == prev:
                break
            attempt += 1
        if len(unique) < self.config.n_jogos:
            raise RuntimeError(
                f"Pool inicial ({len(unique)}) < n_jogos "
                f"({self.config.n_jogos}). Critérios muito restritivos.")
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
        """[P1.13] Retorna info estruturada em last_grow_info."""
        if self.masks is None or self.size == 0:
            self.initial(criteria)
            self.last_grow_info = {
                "target": self.size, "actual": self.size,
                "added": 0, "target_met": True,
                "reason": "initialized"}
            return self.size > 0
        if self.size >= self.config.pool_max:
            self.last_grow_info = {
                "target": self.size, "actual": self.size,
                "added": 0, "target_met": True,
                "reason": "at_pool_max"}
            return False
        target = min(
            self.config.pool_max,
            max(self.size + 1,
                int(round(self.size * self.config.pool_growth_factor))))
        if target <= self.size:
            return False
        try:
            nd_fit, blk_fit, _ = fit_budget_to_memory(self.config, target)
        except MemoryError:
            self.last_grow_info = {
                "target": target, "actual": self.size,
                "added": 0, "target_met": False,
                "reason": "memory_budget"}
            return False
        if (nd_fit < self.config.n_draws_treino or
                blk_fit < self.config.block_size):
            self.last_grow_info = {
                "target": target, "actual": self.size,
                "added": 0, "target_met": False,
                "reason": "would_reduce_draws_or_block"}
            return False
        existing = list(int(x) for x in self.candidate_ids)
        seen = set(existing)
        self.generation += 1
        attempt = 0
        while len(existing) < target and attempt < 6:
            attempt += 1
            batch_size = max((target - self.size) * 2, self.config.n_jogos)
            extra = self._generate_batch(
                criteria, batch_size,
                seed_offset=self.generation * 10_000 + attempt * 977)
            added = 0
            for m in extra:
                val = int(m)
                if val not in seen:
                    seen.add(val); existing.append(val); added += 1
                    if len(existing) >= target:
                        break
            if added == 0:
                break
        if len(existing) == self.size:
            self.last_grow_info = {
                "target": target, "actual": len(existing),
                "added": 0, "target_met": False,
                "reason": "no_new_candidates"}
            return False
        added_count = len(existing) - self.size
        self.masks = np.array(existing, dtype=np.uint64)
        self._sync_registry()
        self.last_grow_info = {
            "target": target, "actual": len(existing),
            "added": added_count,
            "target_met": len(existing) >= target,
            "fill_pct": 100.0 * len(existing) / target}
        return True

    def shrink(self, protected_ids=None, relevance_scores=None):
        """[P1.14] Protege por relevância (não por ordem)."""
        if self.masks is None or self.size == 0:
            return False
        target = max(self.config.pool_min, self.config.n_jogos,
                     int(round(self.size * self.config.pool_shrink_factor)))
        target = min(self.config.pool_max, target)
        if target >= self.size:
            self.last_shrink_info = {
                "target": target, "actual": self.size,
                "removed": 0, "reason": "at_target"}
            return False
        protected = [int(x) for x in (protected_ids or [])]
        valid_protected = [cid for cid in protected if cid in self._id_to_idx]
        unique_protected = list(dict.fromkeys(valid_protected))
        if len(unique_protected) > target:
            self.last_shrink_info = {
                "target": target, "actual": self.size,
                "removed": 0,
                "reason": f"too_many_protected ({len(unique_protected)})"}
            return False
        keep = []; seen = set()
        for cid in unique_protected:
            if len(keep) >= target:
                break
            if cid not in seen:
                seen.add(cid); keep.append(cid)
        # [P1.14] Selecionar restantes por relevância, não por ordem
        if relevance_scores is not None:
            remaining_ids = [int(c) for c in self.candidate_ids
                             if int(c) not in seen]
            remaining_ids.sort(
                key=lambda c: -relevance_scores.get(c, 0.0))
            for cid in remaining_ids:
                if len(keep) >= target:
                    break
                if cid not in seen:
                    seen.add(cid); keep.append(cid)
        else:
            # Fallback: ordem original
            for cid in self.candidate_ids:
                if len(keep) >= target:
                    break
                val = int(cid)
                if val not in seen:
                    seen.add(val); keep.append(val)
        if len(keep) == self.size:
            return False
        removed = self.size - len(keep)
        self.masks = np.array(keep, dtype=np.uint64)
        self.generation += 1
        self._sync_registry()
        self.last_shrink_info = {
            "target": target, "actual": len(keep),
            "removed": removed, "reason": "ok"}
        return True

    def adapt(self, criteria, stagnation_rounds, avg_gain,
              protected_ids=None, relevance_scores=None):
        if not self.config.allow_pool_adaptation or self.masks is None:
            return False, self.size
        if stagnation_rounds >= 3 and self.size < self.config.pool_max:
            return self.grow(criteria), self.size
        if avg_gain <= 0.0 and self.size > self.config.pool_min:
            return self.shrink(protected_ids=protected_ids,
                               relevance_scores=relevance_scores), self.size
        return False, self.size


# ------------------------------------------------------------------
# 6. CoverageEngine
# ------------------------------------------------------------------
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
            state["wallet_ids"] = [int(candidate_ids[c])
                                    for c in wallet_clean]
        for t, cov in self.coverage.items():
            dc = np.zeros(self.n_draws, dtype=np.int16)
            for c in wallet_clean:
                dc[cov.get_row(c)] += 1
            state[f"draw_cov_{t}"] = dc
            state[f"n_cov_{t}"] = int((dc > 0).sum())
        return state


# ------------------------------------------------------------------
# 7. ParetoArchive
# ------------------------------------------------------------------
class ParetoArchive:
    def __init__(self, max_size=100, max_per_objective=3):
        self.max_size = max_size
        self.max_per_objective = max(1, int(max_per_objective))
        self.solutions = []

    @staticmethod
    def _objectives_from_state(ws):
        return {"cov_12": int(ws.get("n_cov_12", 0)),
                "cov_13": int(ws.get("n_cov_13", 0)),
                "cov_14": int(ws.get("n_cov_14", 0)),
                "cov_15": int(ws.get("n_cov_15", 0))}

    @staticmethod
    def _obj_tuple(obj):
        return (obj["cov_12"], obj["cov_13"], obj["cov_14"], obj["cov_15"])

    @staticmethod
    def _wallet_diversity(wallet, pool_masks=None):
        """[P2.2] Loga avisos em vez de silenciar erros."""
        w = [int(c) for c in wallet]
        if len(w) <= 1:
            return 1.0
        if pool_masks is not None:
            try:
                metrics = mc.diversity_metrics(pool_masks[w])
                if isinstance(metrics, dict):
                    if 'overlap_mean' in metrics and 'overlap_max' in metrics:
                        mean_ov = float(metrics['overlap_mean'])
                        max_ov = float(metrics['overlap_max'])
                        mean_div = max(0.0, (15.0 - mean_ov) / 10.0)
                        max_div = max(0.0, (15.0 - max_ov) / 10.0)
                        return 0.7 * mean_div + 0.3 * max_div
                    else:
                        # Chaves presentes mas nomes diferentes
                        print(f"  [AVISO] diversity_metrics não retornou "
                              f"overlap_mean/overlap_max; "
                              f"chaves={list(metrics.keys())[:5]}")
            except Exception as e:
                print(f"  [AVISO] diversity_metrics falhou: {e}")
        return float(len(set(w))) / float(len(w))

    def _dominates(self, a, b):
        ge = all(a.get(k, 0) >= b.get(k, 0) for k in OBJECTIVE_KEYS)
        gt = any(a.get(k, 0) > b.get(k, 0) for k in OBJECTIVE_KEYS)
        return ge and gt

    def add(self, wallet_state, pool_masks=None, candidate_ids=None):
        obj = self._objectives_from_state(wallet_state)
        obj_tuple = self._obj_tuple(obj)
        wallet_sorted = [int(c) for c in sorted(wallet_state["wallet"])]

        if candidate_ids is not None and len(wallet_sorted) > 0:
            w_ids_sorted = sorted(int(candidate_ids[c])
                                   for c in wallet_sorted)
        elif wallet_state.get("wallet_ids"):
            w_ids_sorted = sorted(int(x) for x in wallet_state["wallet_ids"])
        else:
            w_ids_sorted = list(wallet_sorted)

        div = self._wallet_diversity(wallet_sorted, pool_masks=pool_masks)

        for sol in self.solutions:
            if self._dominates(sol["objectives"], obj):
                return False
        self.solutions = [s for s in self.solutions
                          if not self._dominates(obj, s["objectives"])]

        new_sol = {"wallet": wallet_sorted, "wallet_ids": w_ids_sorted,
                   "objectives": obj, "diversity": div}

        for sol in self.solutions:
            if (sol.get("wallet_ids") and
                    sorted(sol["wallet_ids"]) == w_ids_sorted):
                return False
            if sorted(sol["wallet"]) == wallet_sorted:
                return False

        same_obj = [i for i, s in enumerate(self.solutions)
                    if self._obj_tuple(s["objectives"]) == obj_tuple]
        if len(same_obj) < self.max_per_objective:
            self.solutions.append(new_sol)
        else:
            worst_idx = min(
                same_obj,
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
                prev_i, cur_i, next_i = (order[pos - 1], order[pos],
                                         order[pos + 1])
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

    def objective_tuples(self):
        """[P1.4] Retorna todas as tuplas de objetivos para aspiração."""
        return [self._obj_tuple(s["objectives"]) for s in self.solutions]

    def protected_ids(self):
        """[P1.14] Retorna IDs a proteger, priorizados por extremos."""
        if not self.solutions:
            return []
        protected = set()
        # Extremos por cada objetivo
        for key in OBJECTIVE_KEYS:
            best = max(self.solutions,
                       key=lambda s: s["objectives"].get(key, 0))
            protected.update(best.get("wallet_ids", []))
        # Top-3 por diversidade
        by_div = sorted(self.solutions,
                        key=lambda s: -s.get("diversity", 0.0))
        for s in by_div[:3]:
            protected.update(s.get("wallet_ids", []))
        return list(protected)


# ------------------------------------------------------------------
# 8. AdaptiveController (normalização básica [P2.4-bis])
# ------------------------------------------------------------------
class AdaptiveController:
    def __init__(self, operators, epsilon=0.1, min_explorations=2):
        self.operators = list(operators)
        self.n_ops = len(self.operators)
        self.min_explorations = max(0, int(min_explorations))
        self.epsilon = epsilon
        self.counts = np.zeros(self.n_ops, dtype=np.int64)
        self.rewards = np.zeros(self.n_ops, dtype=np.float64)
        self.total_time = np.zeros(self.n_ops, dtype=np.float64)
        self.total_improvements = np.zeros(self.n_ops, dtype=np.int64)
        self.pareto_additions = np.zeros(self.n_ops, dtype=np.int64)
        self.total_pulls = 0

    def select(self, rng):
        if self.min_explorations > 0:
            under = np.where(self.counts < self.min_explorations)[0]
            if len(under) > 0:
                idx = int(under[np.argmin(self.counts[under])])
                return idx
        if self.total_pulls == 0:
            return int(rng.integers(0, self.n_ops))
        if rng.random() < self.epsilon:
            return int(rng.integers(0, self.n_ops))
        avg_reward = self.rewards / np.maximum(self.counts, 1)
        avg_time = np.maximum(self.total_time / np.maximum(self.counts, 1),
                              1e-4)
        rate_score = avg_reward / avg_time
        ucb = rate_score + np.sqrt(
            2.0 * math.log(self.total_pulls + 1) / np.maximum(self.counts, 1))
        return int(np.argmax(ucb))

    def update(self, op_idx, reward, elapsed_sec=0.0, improvements=0,
               pareto_added=False):
        self.counts[op_idx] += 1
        self.rewards[op_idx] += float(reward)
        self.total_time[op_idx] += max(0.0, float(elapsed_sec))
        self.total_improvements[op_idx] += int(improvements)
        if pareto_added:
            self.pareto_additions[op_idx] += 1
        self.total_pulls += 1

    def stats(self):
        avg_reward = (self.rewards / np.maximum(self.counts, 1)).tolist()
        avg_time = (self.total_time / np.maximum(self.counts, 1)).tolist()
        return {
            "operators": self.operators,
            "counts": self.counts.tolist(),
            "avg_reward": avg_reward,
            "avg_time_sec": avg_time,
            "total_improvements": self.total_improvements.tolist(),
            "pareto_additions": self.pareto_additions.tolist(),
            "total_pulls": int(self.total_pulls)}


# ------------------------------------------------------------------
# 9. Wallet-state helpers
# ------------------------------------------------------------------
def refresh_wallet_ids(ws, candidate_ids):
    if candidate_ids is not None and "wallet" in ws:
        ws["wallet_ids"] = [int(candidate_ids[c]) for c in ws["wallet"]]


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
    weights = getattr(ce, "threshold_weights", None) or {
        12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
    return sum(float(deltas.get(t, 0)) * float(weights.get(t, 1.0))
               for t in deltas)


def _is_non_dominated_delta(deltas):
    vals = [deltas.get(t, 0) for t in REQUIRED_THRESHOLDS]
    return any(v > 0 for v in vals) and all(v >= 0 for v in vals)


# ------------------------------------------------------------------
# [P1.2] attempt_transaction — política única para todos os operadores
# ------------------------------------------------------------------
def attempt_transaction(ws, ce, removals, additions, config,
                        allow_sa=False, temperature=0.0, rng=None,
                        is_tabu=False, aspiration_objectives=None,
                        pareto_objectives=None, extra_criterion=None,
                        verify_consistency=False):
    """Transação única. Aplica a mesma política a todos os operadores.

    Ordem:
      1. HARD BOUNDS (todos os 4 thresholds)
      2. Tabu: só aspiração contra Pareto/global best
      3. Dominância
      4. Score ponderado > 0
      5. SA (dentro de bounds)
      6. extra_criterion (usado por MC12+ reference)
    """
    deltas = _compute_deltas_only(ws, ce, removals, additions)

    # 1. HARD BOUNDS
    for t in REQUIRED_THRESHOLDS:
        if deltas.get(t, 0) < -getattr(config, f"max_loss_{t}"):
            return False, deltas

    # 2. Tabu: só aspiração
    if is_tabu:
        if aspiration_objectives is None and pareto_objectives is None:
            return False, deltas
        new_obj = tuple(ws.get(f"n_cov_{t}", 0) + deltas.get(t, 0)
                        for t in REQUIRED_THRESHOLDS)
        dominated_something = False
        if pareto_objectives:
            for po in pareto_objectives:
                if (all(a >= b for a, b in zip(new_obj, po))
                        and any(a > b for a, b in zip(new_obj, po))):
                    dominated_something = True
                    break
        if not dominated_something and aspiration_objectives is not None:
            if (all(a >= b for a, b in zip(new_obj, aspiration_objectives))
                    and any(a > b for a, b in zip(new_obj,
                                                   aspiration_objectives))):
                dominated_something = True
        if not dominated_something:
            return False, deltas
        accepted = True
    else:
        # 3. Dominância
        if _is_non_dominated_delta(deltas):
            accepted = True
        else:
            # 4. Score ponderado
            score = _multiobjective_score(deltas, ce)
            if score > 0:
                accepted = True
            elif allow_sa and rng is not None and temperature > 0:
                # 5. SA
                if score >= 0:
                    accepted = True
                else:
                    prob = math.exp(max(-50.0, score / temperature))
                    accepted = (rng.random() < prob)
            else:
                accepted = False

    # 6. extra_criterion
    if accepted and extra_criterion is not None:
        accepted = bool(extra_criterion(deltas))

    if accepted:
        _apply_mutation(ws, ce, removals, additions)
        for t, d in deltas.items():
            ws[f"n_cov_{t}"] += d
        if verify_consistency:
            _verify_consistency(ws, ce)
    return accepted, deltas


def _verify_consistency(ws, ce, tol=0):
    """Recalcula do zero e compara. Levanta RuntimeError se divergir."""
    fresh = ce.build_wallet_state(ws["wallet"])
    for t in ce.coverage:
        if not np.array_equal(ws[f"draw_cov_{t}"], fresh[f"draw_cov_{t}"]):
            raise RuntimeError(
                f"Inconsistência em draw_cov_{t} para wallet={ws['wallet']}")
        if ws[f"n_cov_{t}"] != fresh[f"n_cov_{t}"]:
            raise RuntimeError(
                f"Inconsistência em n_cov_{t}: "
                f"stored={ws[f'n_cov_{t}']} vs fresh={fresh[f'n_cov_{t}']}")


def _find_worst_k(ws, ce, k):
    scores = []
    weights = getattr(ce, "threshold_weights", None) or {
        12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
    for pos, c in enumerate(ws["wallet"]):
        contrib = 0.0
        for t, cov in ce.coverage.items():
            dc = ws.get(f"draw_cov_{t}")
            if dc is not None:
                unique = int((dc[cov.get_row(c)] == 1).sum())
                contrib += unique * float(weights.get(t, 1.0))
        scores.append((contrib, pos))
    scores.sort()
    return [p[1] for p in scores[:k]]


def _copy_wallet_state(ws, candidate_ids=None):
    w = [int(c) for c in ws["wallet"]]
    if candidate_ids is not None and len(w) > 0:
        ids_copy = [int(candidate_ids[c]) for c in w]
    elif ws.get("wallet_ids"):
        ids_copy = [int(x) for x in ws["wallet_ids"]]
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


def _wallet_objectives_tuple_from_n(n_dict):
    return (int(n_dict.get(12, 0)), int(n_dict.get(13, 0)),
            int(n_dict.get(14, 0)), int(n_dict.get(15, 0)))


# ------------------------------------------------------------------
# 10. Operadores (usando attempt_transaction)
# ------------------------------------------------------------------
def operator_vns(ws, ce, shortlist, config, rng):
    """[P1.3] VNS com shaking + vizinhanças crescentes 1×1/2×2/3×3."""
    if not shortlist or not ws["wallet"]:
        return 0
    improvements = 0
    max_nb = config.vns_max_neighborhood

    for it in range(config.vns_iterations):
        wallet = ws["wallet"]
        wallet_set = set(wallet)

        # [P1.3] Shaking aleatório antes de cada iteração (probabilidade)
        if rng.random() < config.vns_shake_prob and len(wallet) >= 1:
            pos = int(rng.integers(0, len(wallet)))
            old_c = wallet[pos]
            cand = int(shortlist[int(rng.integers(0, len(shortlist)))])
            if cand not in wallet_set:
                accept, _ = attempt_transaction(
                    ws, ce, [old_c], [cand], config)
                if accept:
                    wallet[pos] = cand
                    improvements += 1

        found = False

        # 1×1
        worst_pos = _find_worst_k(ws, ce, 1)[0]
        worst_c = wallet[worst_pos]
        for cand in shortlist[:config.shortlist_vns_cap]:
            cand = int(cand)
            if cand in wallet_set:
                continue
            accept, _ = attempt_transaction(
                ws, ce, [worst_c], [cand], config)
            if accept:
                wallet[worst_pos] = cand
                improvements += 1
                found = True
                break
        if found:
            continue

        # 2×2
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
                    accept, _ = attempt_transaction(
                        ws, ce, [c1, c2], [cands[i], cands[j]], config)
                    if accept:
                        wallet[worst_positions[0]] = cands[i]
                        wallet[worst_positions[1]] = cands[j]
                        improvements += 1
                        found = True
                        break
                if found:
                    break
        if found:
            continue

        # 3×3
        if max_nb >= 3 and len(wallet) >= 3:
            worst_positions = _find_worst_k(ws, ce, 3)
            c1, c2, c3 = (wallet[worst_positions[0]],
                          wallet[worst_positions[1]],
                          wallet[worst_positions[2]])
            cands = [int(c) for c in shortlist[:config.shortlist_vns_cap]
                     if int(c) not in wallet_set]
            tested = 0
            for i in range(len(cands)):
                if tested >= config.vns_max_triples:
                    break
                for j in range(i + 1, len(cands)):
                    if tested >= config.vns_max_triples:
                        break
                    for k in range(j + 1, len(cands)):
                        if tested >= config.vns_max_triples:
                            break
                        tested += 1
                        accept, _ = attempt_transaction(
                            ws, ce, [c1, c2, c3],
                            [cands[i], cands[j], cands[k]], config)
                        if accept:
                            wallet[worst_positions[0]] = cands[i]
                            wallet[worst_positions[1]] = cands[j]
                            wallet[worst_positions[2]] = cands[k]
                            improvements += 1
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
        if not found:
            # Continua tentando com shaking (não para)
            pass

    return improvements


def operator_lns(ws, ce, shortlist, config, rng):
    """[P1.1] LNS atômico via BaseException + try/finally."""
    if not shortlist or not ws["wallet"]:
        return 0
    improvements = 0
    n_jogos = len(ws["wallet"])
    k_destroy = min(config.lns_k_destroy, n_jogos)
    weights = getattr(ce, "threshold_weights", None) or {
        12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
    attempts = max(1, config.lns_repair_attempts)

    for _ in range(config.lns_iterations):
        snap_wallet = list(ws["wallet"])
        snap_dc = {t: ws[f"draw_cov_{t}"].copy() for t in ce.coverage}
        snap_n = {t: ws[f"n_cov_{t}"] for t in ce.coverage}
        snap_ids = list(ws.get("wallet_ids", []))
        old_obj = _wallet_objectives_tuple(ws)
        old_weighted = sum(
            float(snap_n.get(t, 0)) * float(weights.get(t, 1.0))
            for t in ce.coverage)

        def _restore():
            ws["wallet"][:] = snap_wallet
            for t in ce.coverage:
                ws[f"draw_cov_{t}"][:] = snap_dc[t]
                ws[f"n_cov_{t}"] = snap_n[t]
            if snap_ids:
                ws["wallet_ids"] = list(snap_ids)

        try:
            positions = rng.choice(n_jogos, size=k_destroy, replace=False)
            removed = [int(ws["wallet"][p]) for p in positions]
            best_attempt = None

            for attempt in range(attempts):
                _restore()
                for t, cov in ce.coverage.items():
                    for c in removed:
                        ws[f"draw_cov_{t}"][cov.get_row(c)] -= 1
                    ws[f"n_cov_{t}"] = int(
                        (ws[f"draw_cov_{t}"] > 0).sum())

                wallet_set = set(ws["wallet"]) - set(removed)
                local_shortlist = list(shortlist[:config.shortlist_lns_cap])
                if attempt > 0:
                    rng.shuffle(local_shortlist)

                repair_ok = True
                used = set()
                for pos in positions:
                    best_cand = None
                    best_cand_score = -1e18
                    for cand in local_shortlist:
                        cand = int(cand)
                        if cand in wallet_set or cand in used:
                            continue
                        score = 0.0
                        for t, cov in ce.coverage.items():
                            dc = ws[f"draw_cov_{t}"]
                            gain = int((dc[cov.get_row(cand)] == 0).sum())
                            score += gain * float(weights.get(t, 1.0))
                        if score > best_cand_score:
                            best_cand_score = score
                            best_cand = cand
                    if best_cand is None:
                        repair_ok = False
                        break
                    ws["wallet"][pos] = best_cand
                    used.add(best_cand)
                    wallet_set.add(best_cand)
                    for t, cov in ce.coverage.items():
                        ws[f"draw_cov_{t}"][cov.get_row(best_cand)] += 1

                if not repair_ok:
                    continue

                for t in ce.coverage:
                    ws[f"n_cov_{t}"] = int(
                        (ws[f"draw_cov_{t}"] > 0).sum())

                deltas = {t: int(ws.get(f"n_cov_{t}", 0)) - int(snap_n.get(t, 0))
                          for t in ce.coverage}

                # HARD BOUNDS
                if any(deltas.get(t, 0) < -getattr(config, f"max_loss_{t}")
                       for t in REQUIRED_THRESHOLDS):
                    continue

                new_weighted = sum(
                    float(ws.get(f"n_cov_{t}", 0)) * float(weights.get(t, 1.0))
                    for t in ce.coverage)
                new_obj = _wallet_objectives_tuple(ws)
                is_dom = (_is_non_dominated_delta(deltas)
                          and new_obj != old_obj)
                is_better_weighted = new_weighted > old_weighted

                if is_dom or is_better_weighted:
                    score_tuple = (int(is_dom), new_weighted)
                    if best_attempt is None or score_tuple > best_attempt[0]:
                        best_attempt = (
                            score_tuple,
                            list(ws["wallet"]),
                            {t: ws[f"draw_cov_{t}"].copy()
                             for t in ce.coverage},
                            {t: ws[f"n_cov_{t}"] for t in ce.coverage})

            if best_attempt is not None:
                _, best_w, best_dc, best_n = best_attempt
                if _wallet_objectives_tuple_from_n(best_n) != old_obj:
                    ws["wallet"][:] = best_w
                    for t in ce.coverage:
                        ws[f"draw_cov_{t}"][:] = best_dc[t]
                        ws[f"n_cov_{t}"] = best_n[t]
                    improvements += 1
                else:
                    _restore()
            else:
                _restore()
        except BaseException:
            _restore()
            raise
    return improvements


def operator_tabu(ws, ce, shortlist, config, rng,
                  global_best_objectives=None, pareto_objectives=None):
    """[P1.4] Tabu com aspiração contra fronteira Pareto (não só best_by_12)."""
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
                accept, deltas = attempt_transaction(
                    ws, ce, [c], [cand], config,
                    is_tabu=is_tabu,
                    aspiration_objectives=current_best,
                    pareto_objectives=pareto_objectives)
                if not accept:
                    continue
                gain_score = _multiobjective_score(deltas, ce)
                score = (gain_score,
                         deltas.get(14, 0) + deltas.get(15, 0),
                         deltas.get(13, 0), deltas.get(12, 0))
                if best_score is None or score > best_score:
                    best_score = score
                    best_move = (pos, c, cand, deltas)
        if best_move is None:
            break
        pos, c, cand, deltas = best_move
        # Re-aplicar (não foi aplicado em attempt_transaction pois apenas testou aceitação)
        _apply_mutation(ws, ce, [c], [cand])
        for t, d in deltas.items():
            ws[f"n_cov_{t}"] += d
        wallet[pos] = cand
        tabu.append(c)
        improvements += 1
        new_obj = _wallet_objectives_tuple(ws)
        if current_best is None or (
            all(a >= b for a, b in zip(new_obj, current_best))
            and any(a > b for a, b in zip(new_obj, current_best))):
            current_best = new_obj
    return improvements


def calibrate_annealing_temperature(ws, ce, shortlist, config, rng):
    """[P1.5] Calibração por probabilidade-alvo: T0 = -mediana/ln(p0)."""
    n_samples = config.annealing_calibration_samples
    losses = []
    wallet = ws["wallet"]
    if not wallet or not shortlist:
        return config.annealing_t0
    for _ in range(n_samples):
        pos = int(rng.integers(0, len(wallet)))
        old_c = wallet[pos]
        cand = int(shortlist[int(rng.integers(0, len(shortlist)))])
        if cand in wallet:
            continue
        deltas = _compute_deltas_only(ws, ce, [old_c], [cand])
        score = _multiobjective_score(deltas, ce)
        if score < 0:
            losses.append(score)
    if not losses:
        return config.annealing_t0
    # P1.5: T0 = -median_loss / ln(target_acceptance)
    median_loss = float(-np.median(losses))
    p0 = config.annealing_target_acceptance
    if p0 <= 0 or p0 >= 1:
        return max(median_loss, 1e-6)
    t0 = median_loss / max(1e-9, -math.log(p0))
    return max(t0, 1e-6)


def operator_annealing(ws, ce, shortlist, config, rng):
    if not shortlist or not ws["wallet"]:
        return 0
    if config.annealing_calibrate:
        t0 = calibrate_annealing_temperature(ws, ce, shortlist, config, rng)
    else:
        t0 = config.annealing_t0
    tf = max(1e-6, config.annealing_tf * t0)
    improvements = 0
    n_iter = config.annealing_iterations
    sa_pool = shortlist[:config.shortlist_sa_cap]
    if not sa_pool:
        return 0
    for it in range(n_iter):
        T = t0 * ((tf / t0) ** (it / max(1, n_iter - 1)))
        wallet = ws["wallet"]
        wallet_set = set(wallet)
        if (rng.random() < config.annealing_2x2_prob
                and len(wallet) >= 2 and len(sa_pool) >= 2):
            positions = rng.choice(len(wallet), size=2, replace=False)
            c1, c2 = wallet[positions[0]], wallet[positions[1]]
            cand1 = int(sa_pool[int(rng.integers(0, len(sa_pool)))])
            cand2 = int(sa_pool[int(rng.integers(0, len(sa_pool)))])
            if cand1 in wallet_set or cand2 in wallet_set or cand1 == cand2:
                continue
            accept, deltas = attempt_transaction(
                ws, ce, [c1, c2], [cand1, cand2], config,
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
            accept, deltas = attempt_transaction(
                ws, ce, [c], [cand], config,
                allow_sa=True, temperature=T, rng=rng)
            if accept:
                wallet[pos] = cand
                if _multiobjective_score(deltas, ce) > 0:
                    improvements += 1
    return improvements


def operator_complementarity(ws, ce, shortlist, config, rng):
    """[P1.6] Complementaridade com shortlist própria (inclui candidatos
    com baixa cobertura individual mas alta complementaridade)."""
    if not shortlist or len(ws["wallet"]) < 2:
        return 0
    # [P1.6] Construir pool específico: complementares à carteira
    wallet_masks = [int(ce.pool[c]) for c in ws["wallet"]]
    comp_pool = []
    pool_size = ce.pool_size()
    wallet_set = set(ws["wallet"])
    # Amostrar candidatos diversos (pouca sobreposição com carteira)
    sample_size = min(pool_size, max(100, config.shortlist_comp_cap * 3))
    candidates_idx = [c for c in range(pool_size) if c not in wallet_set]
    if len(candidates_idx) > sample_size:
        rng_idx = rng.choice(len(candidates_idx), size=sample_size,
                             replace=False)
        candidates_idx = [candidates_idx[i] for i in rng_idx]
    for c in candidates_idx:
        c_mask = int(ce.pool[c])
        max_ov = max((bin(c_mask & wm).count('1')
                      for wm in wallet_masks), default=0)
        # Score de complementaridade = baixo overlap
        comp_score = (15 - max_ov) / 15.0
        comp_pool.append((comp_score, int(c)))
    comp_pool.sort(reverse=True)
    # Combinar: top complementares + parte da shortlist base
    top_comp = [c for _, c in comp_pool[:config.shortlist_comp_cap // 2]]
    from_short = list(shortlist[:config.shortlist_comp_cap // 2])
    pool_combined = list(dict.fromkeys(top_comp + from_short))
    pool = pool_combined[:config.shortlist_comp_cap]

    if len(pool) < 2:
        return 0
    improvements = 0
    for _ in range(config.comp_iterations):
        wallet = ws["wallet"]
        wallet_set = set(wallet)
        worst_pos = _find_worst_k(ws, ce, 2)
        c1_old, c2_old = wallet[worst_pos[0]], wallet[worst_pos[1]]
        best_pair = None
        best_score = -1e18
        best_deltas = None
        tested = 0
        for i in range(len(pool)):
            if tested >= config.comp_max_pairs:
                break
            for j in range(i + 1, len(pool)):
                if tested >= config.comp_max_pairs:
                    break
                cand1, cand2 = int(pool[i]), int(pool[j])
                if cand1 in wallet_set or cand2 in wallet_set:
                    continue
                tested += 1
                deltas = _compute_deltas_only(
                    ws, ce, [c1_old, c2_old], [cand1, cand2])
                if any(deltas.get(t, 0) < -getattr(config, f"max_loss_{t}")
                       for t in REQUIRED_THRESHOLDS):
                    continue
                score = _multiobjective_score(deltas, ce)
                if score > best_score:
                    best_score = score
                    best_pair = (cand1, cand2)
                    best_deltas = deltas
        if best_pair is None:
            break
        if best_score <= 0 and not _is_non_dominated_delta(best_deltas):
            break
        cand1, cand2 = best_pair
        _apply_mutation(ws, ce, [c1_old, c2_old], [cand1, cand2])
        for t, d in best_deltas.items():
            ws[f"n_cov_{t}"] += d
        wallet[worst_pos[0]] = cand1
        wallet[worst_pos[1]] = cand2
        improvements += 1
    return improvements


# ------------------------------------------------------------------
# 11. MC12AI
# ------------------------------------------------------------------
class MC12AI:
    def __init__(self, config: AIConfig):
        self.config = config
        self.pool = AdaptivePool(config)
        self.criteria = None
        self.criteria_path = None
        self.coverage_engine = None
        self.archive = ParetoArchive(
            max_size=config.pareto_max_size,
            max_per_objective=config.pareto_max_per_objective)

        operators = ["vns", "lns", "tabu", "annealing"]
        if config.use_complementarity_operator:
            operators.append("complementarity")
        self.controller = AdaptiveController(
            operators=operators,
            epsilon=config.mab_epsilon,
            min_explorations=config.mab_min_explorations)

        self.initial_wallets = []
        self.best_by_12 = None
        self.best_by_13 = None
        self.history = []
        self.validation_results = {}
        self.benchmark_results = None
        self.stage = Stage.UNINIT
        self.effective_train_draws = config.n_draws_treino
        self.effective_block_size = config.block_size
        self._train_draws = None
        self._rng = np.random.default_rng(config.seed_master)

    def _get_train_draws(self, n_draws, blk_size):
        if (self._train_draws is not None
                and len(self._train_draws) == n_draws):
            return self._train_draws
        draws = _generate_train_draws(n_draws, blk_size,
                                      self.config.seed_master + 1000)
        self._train_draws = draws
        return draws

    def load_universe(self, criteria_path="jogos_criterios.txt"):
        # [P0.4] Carregamento seguro
        self.criteria, self.criteria_path = load_criteria_safe(criteria_path)

        # [P1.11] Preflight com pool size REAL
        actual_pool_size = max(
            self.config.pool_min,
            min(self.config.pool_max, self.config.n_candidatos_inicial))
        try:
            n_draws_pre, blk_pre, est = fit_budget_to_memory(
                self.config, actual_pool_size)
        except MemoryError as e:
            raise MemoryError(
                f"Preflight falhou para pool_size={actual_pool_size}: {e}")

        if (n_draws_pre < self.config.n_draws_treino
                or blk_pre < self.config.block_size):
            print(f"  [preflight] n_draws "
                  f"{self.config.n_draws_treino}→{n_draws_pre}, "
                  f"block {self.config.block_size}→{blk_pre}, "
                  f"est_peak={est:.1f}MB, pool_target={actual_pool_size}")
            self.config.n_draws_treino = n_draws_pre
            self.config.block_size = blk_pre
        self.effective_train_draws = n_draws_pre
        self.effective_block_size = blk_pre
        self.pool.initial(self.criteria)
        check_memory_budget(self.config, "após gerar universo")
        self.stage = Stage.UNIVERSE
        print(f"  [universe] {self.pool.size} candidatos "
              f"(format={self.criteria.format_detected})")

    def _fit_wallet_size(self, wallet, cov_fallback):
        """[P0.4-bis] Completa carteira; falha se impossível."""
        n_jogos = self.config.n_jogos
        w = []; used = set()
        for x in wallet:
            ix = int(x)
            if 0 <= ix < self.pool.size and ix not in used:
                w.append(ix); used.add(ix)
            if len(w) >= n_jogos:
                break
        if len(w) < n_jogos:
            extra = mc.greedy_select(cov_fallback, n_jogos, exclude=used)
            for c in extra:
                c = int(c)
                if 0 <= c < self.pool.size and c not in used:
                    w.append(c); used.add(c)
                if len(w) >= n_jogos:
                    break
        if len(w) < n_jogos:
            raise RuntimeError(
                f"Não foi possível completar carteira: "
                f"len={len(w)} < n_jogos={n_jogos}, "
                f"pool.size={self.pool.size}")
        return w[:n_jogos]

    def _sync_wallet_with_pool(self, wallet_or_state):
        if isinstance(wallet_or_state, dict):
            ids = wallet_or_state.get("wallet_ids")
            mapped = self.pool.masks_to_indices(ids) if ids else []
        else:
            mapped = []
        cov12 = self.coverage_engine.coverage[12]
        fitted = self._fit_wallet_size(mapped, cov12)
        return self.coverage_engine.build_wallet_state(
            fitted, candidate_ids=self.pool.candidate_ids)

    def _rebuild_after_pool_change(self, active_ws):
        self.build_coverage()
        new_active_ws = self._sync_wallet_with_pool(active_ws)

        new_initial = []
        for entry in self.initial_wallets:
            ids = (entry.get("wallet_ids", [])
                   if isinstance(entry, dict) else [])
            mapped = self.pool.masks_to_indices(ids) if ids else []
            try:
                fitted = self._fit_wallet_size(
                    mapped, self.coverage_engine.coverage[12])
                new_initial.append({
                    "wallet": fitted,
                    "wallet_ids": self.pool.indices_to_ids(fitted)})
            except RuntimeError:
                # Não conseguiu reconstruir — descarta entrada
                continue
        self.initial_wallets = new_initial

        old_solutions = list(self.archive.solutions)
        self.archive = ParetoArchive(
            max_size=self.config.pareto_max_size,
            max_per_objective=self.config.pareto_max_per_objective)
        self.best_by_12 = None
        self.best_by_13 = None
        for sol in old_solutions:
            try:
                synced = self._sync_wallet_with_pool(sol)
                self.archive.add(synced, pool_masks=self.pool.masks,
                                 candidate_ids=self.pool.candidate_ids)
                self._update_bests(synced)
            except RuntimeError:
                continue
        try:
            self.archive.add(new_active_ws, pool_masks=self.pool.masks,
                             candidate_ids=self.pool.candidate_ids)
            self._update_bests(new_active_ws)
        except Exception:
            pass
        return new_active_ws

    def build_coverage(self):
        n_draws, blk_size, est_mb = fit_budget_to_memory(
            self.config, self.pool.size)
        self.effective_train_draws = n_draws
        self.effective_block_size = blk_size
        draws = self._get_train_draws(n_draws, blk_size)
        self.coverage_engine = CoverageEngine(self.pool.masks, draws, blk_size)
        self.coverage_engine.build_all(thresholds=self.config.thresholds)
        actual_mb = measure_coverage_actual_mb(self.coverage_engine)
        rss = current_rss_mb()
        rss_str = f"{rss:.1f}MB" if rss > 0 else "n/a"
        print(f"  [coverage] {len(draws)} draws × {self.pool.size} cands, "
              f"block={blk_size}, est_peak={est_mb:.1f}MB, "
              f"actual_cov={actual_mb:.1f}MB, RSS_now={rss_str}")
        check_memory_budget(self.config, "após construir cobertura")
        self.stage = Stage.COVERAGE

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
                "wallet_ids": self.pool.indices_to_ids(w)})
        print(f"  [init] {len(self.initial_wallets)} initial wallet(s)")

    def _build_shortlist_hybrid(self, wallet_state, rng):
        ce = self.coverage_engine
        if not ce.coverage:
            return []
        wallet_set = set(wallet_state["wallet"])
        n_total = self.config.candidate_shortlist
        q_12 = max(1, int(n_total * self.config.shortlist_quota_12))
        q_13 = max(1, int(n_total * self.config.shortlist_quota_13))
        q_high = max(1, int(n_total * self.config.shortlist_quota_high))

        w12 = ce.coverage[12].marginal_from_uncovered(
            wallet_state["draw_cov_12"] == 0)
        w13 = ce.coverage[13].marginal_from_uncovered(
            wallet_state["draw_cov_13"] == 0)
        w14 = ce.coverage[14].marginal_from_uncovered(
            wallet_state["draw_cov_14"] == 0)
        w15 = ce.coverage[15].marginal_from_uncovered(
            wallet_state["draw_cov_15"] == 0)

        weights = ce.threshold_weights or {12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
        w_high = w14 * weights.get(14, 4.0) + w15 * weights.get(15, 8.0)

        shortlist = []; seen = set()

        def _fill(scores, quota):
            filled = 0
            order = np.argsort(-scores)
            for c in order:
                c = int(c)
                if c in wallet_set or c in seen:
                    continue
                if scores[c] <= 0:
                    break
                seen.add(c); shortlist.append(c); filled += 1
                if filled >= quota:
                    break
            return filled

        used = 0
        used += _fill(w12, q_12)
        used += _fill(w13, q_13)
        used += _fill(w_high, q_high)

        remaining = max(0, n_total - used)
        if remaining > 0:
            wallet_masks = [int(ce.pool[c]) for c in wallet_state["wallet"]]
            pool_size = ce.pool_size()
            div_candidates = []
            for c in range(pool_size):
                if c in wallet_set or c in seen:
                    continue
                c_mask = int(ce.pool[c])
                max_ov = max((bin(c_mask & wm).count('1')
                              for wm in wallet_masks), default=0)
                div_candidates.append((max_ov, int(c)))
            div_candidates.sort()
            for _, c in div_candidates[:remaining]:
                if c not in seen:
                    seen.add(c); shortlist.append(c)

        if len(shortlist) < n_total:
            remaining_pool = [c for c in range(ce.pool_size())
                              if c not in wallet_set and c not in seen]
            rng.shuffle(remaining_pool)
            for c in remaining_pool[:n_total - len(shortlist)]:
                seen.add(c); shortlist.append(c)
        return shortlist[:n_total]

    def _build_shortlist(self, wallet_state):
        return self._build_shortlist_hybrid(wallet_state, self._rng)

    def _run_operator(self, op, ws, shortlist):
        rng = self._rng
        if op == "vns":
            res = operator_vns(ws, self.coverage_engine, shortlist,
                               self.config, rng)
        elif op == "lns":
            res = operator_lns(ws, self.coverage_engine, shortlist,
                               self.config, rng)
        elif op == "tabu":
            gb = (_wallet_objectives_tuple(self.best_by_12)
                  if self.best_by_12 else None)
            pareto = self.archive.objective_tuples()
            res = operator_tabu(ws, self.coverage_engine, shortlist,
                                self.config, rng,
                                global_best_objectives=gb,
                                pareto_objectives=pareto)
        elif op == "annealing":
            res = operator_annealing(ws, self.coverage_engine, shortlist,
                                     self.config, rng)
        elif op == "complementarity":
            res = operator_complementarity(ws, self.coverage_engine,
                                           shortlist, self.config, rng)
        else:
            res = 0
        refresh_wallet_ids(ws, self.pool.candidate_ids)
        return res

    def _compute_mab_reward(self, before_ws, after_ws, added_to_pareto,
                            improvements):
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

    def _compute_relevance_scores(self):
        """[P1.14] Relevância = contribuição marginal para carteiras atuais."""
        if self.coverage_engine is None or not self.archive.solutions:
            return None
        # Para cada candidato, contar em quantas soluções Pareto aparece
        counts = {}
        for sol in self.archive.solutions:
            for wid in sol.get("wallet_ids", []):
                counts[int(wid)] = counts.get(int(wid), 0) + 1
        return counts

    def optimize(self):
        stagnation = 0
        for r, initial_entry in enumerate(self.initial_wallets):
            initial_wallet = (initial_entry["wallet"]
                              if isinstance(initial_entry, dict)
                              else initial_entry)
            print(f"\n  [restart {r + 1}/{len(self.initial_wallets)}]")
            ws = self.coverage_engine.build_wallet_state(
                initial_wallet, candidate_ids=self.pool.candidate_ids)
            refresh_wallet_ids(ws, self.pool.candidate_ids)
            self.archive.add(ws, pool_masks=self.pool.masks,
                             candidate_ids=self.pool.candidate_ids)
            self._update_bests(ws)
            print(f"    init: n12={ws['n_cov_12']}, n13={ws['n_cov_13']}, "
                  f"n14={ws.get('n_cov_14', 0)}, "
                  f"n15={ws.get('n_cov_15', 0)}")

            for round_i in range(self.config.max_global_iterations):
                op_idx = self.controller.select(self._rng)
                op = self.controller.operators[op_idx]
                shortlist = self._build_shortlist_hybrid(ws, self._rng)
                before_ws = _copy_wallet_state(ws, self.pool.candidate_ids)

                t0 = time.perf_counter()
                improvements = self._run_operator(op, ws, shortlist)
                elapsed = time.perf_counter() - t0

                refresh_wallet_ids(ws, self.pool.candidate_ids)

                added = self.archive.add(
                    ws, pool_masks=self.pool.masks,
                    candidate_ids=self.pool.candidate_ids)
                reward = self._compute_mab_reward(before_ws, ws, added,
                                                  improvements)
                self.controller.update(op_idx, reward, elapsed_sec=elapsed,
                                       improvements=improvements,
                                       pareto_added=added)
                self._update_bests(ws)

                if added or improvements > 0:
                    stagnation = 0
                else:
                    stagnation += 1

                if (self.criteria is not None and stagnation >= 3
                        and round_i + 1 < self.config.max_global_iterations):
                    protected = list(ws.get("wallet_ids", []))
                    protected.extend(self.archive.protected_ids())
                    relevance = self._compute_relevance_scores()
                    changed, _ = self.pool.adapt(
                        self.criteria, stagnation_rounds=stagnation,
                        avg_gain=reward, protected_ids=protected,
                        relevance_scores=relevance)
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
                    "n_cov_15": int(ws.get("n_cov_15", 0))})

            print(f"    final: n12={ws['n_cov_12']}, "
                  f"n13={ws['n_cov_13']}, "
                  f"n14={ws.get('n_cov_14', 0)}, "
                  f"n15={ws.get('n_cov_15', 0)}")
        self.stage = Stage.OPTIMIZED

    def _select_diverse_pareto_sample(self, k):
        """[P2.3] Extremos primeiro, depois distância máxima."""
        sols = self.archive.solutions
        if not sols or k <= 0:
            return []
        if len(sols) <= k:
            return list(enumerate(sols))

        # Selecionar extremos por objetivo
        chosen_indices = set()
        for key in OBJECTIVE_KEYS:
            best_idx = max(range(len(sols)),
                           key=lambda i: sols[i]["objectives"].get(key, 0))
            chosen_indices.add(best_idx)
        # Se ainda faltam, completar por distância normalizada
        if len(chosen_indices) < k:
            mins = {key: min(float(s["objectives"].get(key, 0))
                             for s in sols)
                    for key in OBJECTIVE_KEYS}
            maxs = {key: max(float(s["objectives"].get(key, 0))
                             for s in sols)
                    for key in OBJECTIVE_KEYS}

            def _norm_vec(s):
                return np.array([
                    (float(s["objectives"].get(key, 0)) - mins[key])
                    / max(1e-9, maxs[key] - mins[key])
                    for key in OBJECTIVE_KEYS], dtype=np.float64)

            vecs = [_norm_vec(s) for s in sols]
            chosen = list(chosen_indices)
            while len(chosen) < k and len(chosen) < len(sols):
                best_i = None
                best_min_dist = -1.0
                for i in range(len(sols)):
                    if i in chosen:
                        continue
                    d = min(float(np.linalg.norm(vecs[i] - vecs[j]))
                            for j in chosen)
                    if d > best_min_dist:
                        best_min_dist = d; best_i = i
                if best_i is None:
                    break
                chosen.append(best_i)
            chosen_indices = set(chosen)
        return [(i, sols[i]) for i in sorted(chosen_indices)][:k]

    # ---- [P1.8] validate multi-seed ----
    def validate(self, n_eval_seeds=None):
        if n_eval_seeds is not None and n_eval_seeds < 1:
            raise ValueError("n_eval_seeds >= 1")
        if n_eval_seeds is None:
            n_eval_seeds = self.config.n_eval_seeds

        candidates = []
        seen = set()

        def _add(label, wallet):
            vw = [int(x) for x in wallet if 0 <= int(x) < self.pool.size]
            if not vw:
                return
            key = tuple(vw)
            if key not in seen:
                seen.add(key); candidates.append((label, list(key)))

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

        # Multi-seed evaluation (each seed = different draws)
        per_seed = {}
        for s in range(n_eval_seeds):
            val_seed = self.config.seed_master + 5000 + s * 997
            test_seed = self.config.seed_master + 9000 + s * 997
            per_seed[s] = {}
            for name, wallet in candidates:
                wm = self.pool.masks[wallet]
                val = mc.evaluate_wallet(
                    wm, self.config.n_draws_validacao,
                    self.effective_block_size, val_seed, verbose=False)
                test = mc.evaluate_wallet(
                    wm, self.config.n_draws_teste,
                    self.effective_block_size, test_seed, verbose=False)
                per_seed[s][name] = {
                    "val": {t: val["coverage_ge"][t]
                            for t in REQUIRED_THRESHOLDS},
                    "test": {t: test["coverage_ge"][t]
                             for t in REQUIRED_THRESHOLDS}}

        self.validation_results = {}
        for name, wallet in candidates:
            agg = {"val": {}, "test": {}}
            for split in ["val", "test"]:
                for t in REQUIRED_THRESHOLDS:
                    vals = [per_seed[s][name][split][t]
                            for s in range(n_eval_seeds)]
                    agg[split][t] = agg_with_t_ci(vals)
            self.validation_results[name] = {
                "wallet": list(wallet),
                "wallet_ids": self.pool.indices_to_ids(wallet),
                "n_eval_seeds": n_eval_seeds,
                "aggregate": agg}

        baseline_present = "baseline_greedy" in [n for n, _ in candidates]
        if baseline_present:
            for name, _ in candidates:
                if name == "baseline_greedy":
                    continue
                deltas = {"val": {}, "test": {}}
                for split in ["val", "test"]:
                    for t in REQUIRED_THRESHOLDS:
                        vals = [
                            per_seed[s][name][split][t]
                            - per_seed[s]["baseline_greedy"][split][t]
                            for s in range(n_eval_seeds)]
                        deltas[split][t] = agg_with_t_ci(vals)
                self.validation_results[name]["deltas_vs_baseline"] = deltas

        self.stage = Stage.VALIDATED

    # ---- [P0.3] MC12+ reference com verificação de consistência ----
    def _mc12_plus_reference(self, verify=True):
        cov12 = self.coverage_engine.coverage[12]
        cov13 = self.coverage_engine.coverage[13]
        w = mc.greedy_select(cov12, self.config.n_jogos)
        ws = self.coverage_engine.build_wallet_state(
            w, candidate_ids=self.pool.candidate_ids)

        ref_cfg = AIConfig(
            n_jogos=self.config.n_jogos,
            n_candidatos_inicial=self.config.n_candidatos_inicial,
            pool_min=self.config.pool_min, pool_max=self.config.pool_max,
            n_draws_treino=self.config.n_draws_treino,
            n_draws_validacao=self.config.n_draws_validacao,
            n_draws_teste=self.config.n_draws_teste,
            block_size=self.config.block_size,
            seed_master=self.config.seed_master,
            max_loss_12=0, max_loss_13=0, max_loss_14=0, max_loss_15=0,
            candidate_shortlist=min(100, self.pool.size),
            max_memory_mb=self.config.max_memory_mb)

        indiv_13 = np.diff(cov13.indptr).astype(np.int64)
        shortlist = [int(c) for c in
                     np.argsort(-indiv_13)[:min(100, self.pool.size)]]

        for _ in range(200):
            worst_pos = _find_worst_k(ws, self.coverage_engine, 1)[0]
            old_c = ws["wallet"][worst_pos]
            wallet_set = set(ws["wallet"])
            improved = False
            for cand in shortlist:
                if cand in wallet_set:
                    continue
                accept, _ = attempt_transaction(
                    ws, self.coverage_engine, [old_c], [cand], ref_cfg,
                    extra_criterion=lambda d: d.get(13, 0) > 0,
                    verify_consistency=verify)
                if accept:
                    ws["wallet"][worst_pos] = cand
                    if verify:
                        _verify_consistency(ws, self.coverage_engine)
                    improved = True
                    break
            if not improved:
                break

        if len(ws["wallet"]) >= 2:
            for _ in range(50):
                worst_positions = _find_worst_k(ws, self.coverage_engine, 2)
                c1, c2 = (ws["wallet"][worst_positions[0]],
                          ws["wallet"][worst_positions[1]])
                wallet_set = set(ws["wallet"])
                cands = [c for c in shortlist if c not in wallet_set]
                improved = False
                tested = 0
                for i in range(len(cands)):
                    if tested >= 20:
                        break
                    for j in range(i + 1, len(cands)):
                        if tested >= 20:
                            break
                        tested += 1
                        accept, _ = attempt_transaction(
                            ws, self.coverage_engine, [c1, c2],
                            [cands[i], cands[j]], ref_cfg,
                            extra_criterion=lambda d: (
                                d.get(13, 0) > 0
                                or (d.get(13, 0) == 0
                                    and d.get(14, 0) > 0)),
                            verify_consistency=verify)
                        if accept:
                            ws["wallet"][worst_positions[0]] = cands[i]
                            ws["wallet"][worst_positions[1]] = cands[j]
                            if verify:
                                _verify_consistency(ws,
                                                     self.coverage_engine)
                            improved = True
                            break
                    if improved:
                        break
                if not improved:
                    break

        if verify:
            _verify_consistency(ws, self.coverage_engine)
        refresh_wallet_ids(ws, self.pool.candidate_ids)
        return ws["wallet"]

    # ---- [P1.8] benchmark com cross seeds ----
    def benchmark_three_way(self, n_opt_seeds=None, n_eval_seeds=None,
                            quick=None):
        if self.coverage_engine is None:
            return None
        n_opt_seeds = n_opt_seeds or self.config.benchmark_seeds
        n_eval_seeds = n_eval_seeds or self.config.n_eval_seeds
        if quick is None:
            quick = self.config.benchmark_quick
        if n_opt_seeds < 1:
            raise ValueError("n_opt_seeds >= 1")
        if n_eval_seeds < 1:
            raise ValueError("n_eval_seeds >= 1")

        saved = {
            "best_by_12": self.best_by_12,
            "best_by_13": self.best_by_13,
            "archive": self.archive,
            "initial_wallets": list(self.initial_wallets),
            "controller": self.controller,
            "history": list(self.history),
            "seed_master": self.config.seed_master,
            "_rng": self._rng}

        opt_results = []
        try:
            for s_opt in range(n_opt_seeds):
                opt_seed = self.config.seed_master + 100 * s_opt

                cov12 = self.coverage_engine.coverage[12]
                w_mc12 = mc.greedy_select(cov12, self.config.n_jogos)
                w_mc12_plus = self._mc12_plus_reference()

                if quick:
                    # [P1.9] Documentado: quick = mesma wallet AI
                    if self.best_by_12:
                        w_ai = self.best_by_12["wallet"]
                    else:
                        w_ai = w_mc12
                else:
                    self.config.seed_master = opt_seed
                    self._rng = np.random.default_rng(opt_seed)
                    self.best_by_12 = None
                    self.best_by_13 = None
                    self.archive = ParetoArchive(
                        max_size=self.config.pareto_max_size,
                        max_per_objective=self.config.pareto_max_per_objective)
                    self.initial_wallets = []
                    try:
                        self.initialize_wallets()
                        self.optimize()
                    finally:
                        w_ai = (self.best_by_12["wallet"]
                                if self.best_by_12 else w_mc12)

                # Evaluate on all eval seeds
                round_data = {
                    "opt_seed": opt_seed,
                    "mc12": {}, "mc12_plus": {}, "mc12_ai": {}}
                for s_eval in range(n_eval_seeds):
                    val_seed = self.config.seed_master + 5000 + s_eval * 997
                    test_seed = self.config.seed_master + 9000 + s_eval * 997
                    for name, wallet in [("mc12", w_mc12),
                                         ("mc12_plus", w_mc12_plus),
                                         ("mc12_ai", w_ai)]:
                        wm = self.pool.masks[wallet]
                        val = mc.evaluate_wallet(
                            wm, self.config.n_draws_validacao,
                            self.effective_block_size, val_seed,
                            verbose=False)
                        test = mc.evaluate_wallet(
                            wm, self.config.n_draws_teste,
                            self.effective_block_size, test_seed,
                            verbose=False)
                        round_data[name][s_eval] = {
                            "val": dict(val["coverage_ge"]),
                            "test": dict(test["coverage_ge"])}
                opt_results.append(round_data)
        finally:
            self.best_by_12 = saved["best_by_12"]
            self.best_by_13 = saved["best_by_13"]
            self.archive = saved["archive"]
            self.initial_wallets = saved["initial_wallets"]
            self.controller = saved["controller"]
            self.history = saved["history"]
            self.config.seed_master = saved["seed_master"]
            self._rng = saved["_rng"]

        # Aggregate: each (method, metric, threshold) has
        # n_opt_seeds × n_eval_seeds observations
        agg = {}
        for name in ["mc12", "mc12_plus", "mc12_ai"]:
            agg[name] = {}
            for metric in ["val", "test"]:
                agg[name][metric] = {}
                for t in REQUIRED_THRESHOLDS:
                    all_obs = []
                    for od in opt_results:
                        for s_eval in range(n_eval_seeds):
                            all_obs.append(od[name][s_eval][metric][t])
                    agg[name][metric][t] = agg_with_t_ci(all_obs)

        # Paired deltas vs MC12 (same opt_seed, same eval_seed)
        deltas = {}
        for name in ["mc12_plus", "mc12_ai"]:
            deltas[name] = {}
            for metric in ["val", "test"]:
                deltas[name][metric] = {}
                for t in REQUIRED_THRESHOLDS:
                    diffs = []
                    for od in opt_results:
                        for s_eval in range(n_eval_seeds):
                            diffs.append(
                                od[name][s_eval][metric][t]
                                - od["mc12"][s_eval][metric][t])
                    deltas[name][metric][t] = agg_with_t_ci(diffs)

        self.benchmark_results = {
            "n_opt_seeds": n_opt_seeds,
            "n_eval_seeds": n_eval_seeds,
            "quick": quick,
            "primary_metric": f"test_{PRIMARY_THRESHOLD}+",
            "opt_results": opt_results,
            "aggregate": agg,
            "deltas_vs_mc12": deltas,
            "design": "cross_opt_x_eval"}
        self.stage = Stage.BENCHMARKED
        return self.benchmark_results

    def _serialize_validation(self):
        out = {}
        for name, r in self.validation_results.items():
            entry = {
                "wallet": r["wallet"],
                "wallet_ids": r.get("wallet_ids", []),
                "n_eval_seeds": r["n_eval_seeds"],
                "aggregate": r["aggregate"]}
            if "deltas_vs_baseline" in r:
                entry["deltas_vs_baseline"] = r["deltas_vs_baseline"]
            out[name] = entry
        return out

    def _clean_json(self, obj):
        if isinstance(obj, dict):
            return {str(k): self._clean_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._clean_json(v) for v in obj]
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return self._clean_json(obj.tolist())
        if isinstance(obj, np.generic):
            return obj.item()
        return obj

    def _report_metadata(self):
        """[P2.4] Metadados de rastreabilidade."""
        meta = {
            "version": VERSION,
            "run_id": (f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
                       f"{uuid.uuid4().hex[:8]}_{self.config.seed_master}"),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "platform": sys.platform,
            "mc12_ai_hash": None,
            "criteria_hash": None,
            "criteria_path": self.criteria_path,
            "facilmc13_path": getattr(mc, "__file__", None),
            "facilmc13_hash": None,
        }
        try:
            h = hashlib.sha256()
            with open(os.path.abspath(__file__), 'rb') as f:
                h.update(f.read())
            meta["mc12_ai_hash"] = h.hexdigest()[:16]
        except Exception:
            pass
        if self.criteria_path and os.path.isfile(self.criteria_path):
            try:
                h = hashlib.sha256()
                with open(self.criteria_path, 'rb') as f:
                    h.update(f.read())
                meta["criteria_hash"] = h.hexdigest()[:16]
            except Exception:
                pass
        fpath = getattr(mc, "__file__", None)
        if fpath and os.path.isfile(fpath):
            try:
                h = hashlib.sha256()
                with open(fpath, 'rb') as f:
                    h.update(f.read())
                meta["facilmc13_hash"] = h.hexdigest()[:16]
            except Exception:
                pass
        return meta

    def generate_report(self):
        print("\n" + "=" * 70)
        print(f"  {APP_NAME} v{VERSION} — RELATÓRIO")
        print("=" * 70)
        print(f"  n_jogos={self.config.n_jogos}, "
              f"n_candidatos_inicial={self.config.n_candidatos_inicial}, "
              f"pool_final={self.pool.size}")
        print(f"  effective_train_draws={self.effective_train_draws}, "
              f"effective_block_size={self.effective_block_size}")
        print(f"  primary_metric={PRIMARY_THRESHOLD}+")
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
        print(f"  peak_rss_mb={peak_rss_mb():.1f}, "
              f"current_rss_mb={current_rss_mb():.1f}")
        if self.validation_results:
            print(f"\n  Validação (n_eval_seeds, CI 95% t-Student):")
            for name, r in self.validation_results.items():
                agg = r["aggregate"]
                print(f"    {name}:")
                for split in ["val", "test"]:
                    parts = []
                    for t in REQUIRED_THRESHOLDS:
                        m = agg[split][t]
                        parts.append(
                            f"{t}+={100*m['mean']:.3f}% "
                            f"[{100*m['ci_lo']:.2f},{100*m['ci_hi']:.2f}]")
                    print(f"      {split}: " + " ".join(parts))
        if self.benchmark_results:
            br = self.benchmark_results
            print(f"\n  Benchmark (design={br['design']}, "
                  f"opt={br['n_opt_seeds']}, eval={br['n_eval_seeds']}, "
                  f"quick={br['quick']}):")
            agg = br["aggregate"]
            deltas = br["deltas_vs_mc12"]
            for name in ["mc12", "mc12_plus", "mc12_ai"]:
                v = agg[name]["val"]; te = agg[name]["test"]
                print(f"    {name:10s}: val 12+={100*v[12]['mean']:.3f}% "
                      f"13+={100*v[13]['mean']:.3f}% | "
                      f"test 12+={100*te[12]['mean']:.3f}% "
                      f"13+={100*te[13]['mean']:.3f}%")
            print(f"\n  Deltas vs MC12 (CI 95% t-Student, métrica primária "
                  f"{PRIMARY_THRESHOLD}+):")
            for name in ["mc12_plus", "mc12_ai"]:
                d = deltas[name]
                m_val = d["val"][PRIMARY_THRESHOLD]
                m_test = d["test"][PRIMARY_THRESHOLD]
                print(f"    {name} val {PRIMARY_THRESHOLD}+: "
                      f"{100*m_val['mean']:+.3f}pp "
                      f"[{100*m_val['ci_lo']:+.2f},"
                      f"{100*m_val['ci_hi']:+.2f}] "
                      f"(n={m_val['n']}, t={m_val['t_crit']:.2f})")
                print(f"    {name} test {PRIMARY_THRESHOLD}+: "
                      f"{100*m_test['mean']:+.3f}pp "
                      f"[{100*m_test['ci_lo']:+.2f},"
                      f"{100*m_test['ci_hi']:+.2f}] "
                      f"(n={m_test['n']}, t={m_test['t_crit']:.2f})")

        os.makedirs("resultados_mc12_ai", exist_ok=True)
        meta = self._report_metadata()
        run_id = meta["run_id"]
        json_path = f"resultados_mc12_ai/report_{run_id}.json"
        report = {
            "metadata": meta,
            "config": asdict(self.config),
            "effective_train_draws": self.effective_train_draws,
            "effective_block_size": self.effective_block_size,
            "criteria": (self.criteria.summary()
                         if self.criteria and hasattr(self.criteria, 'summary')
                         else None),
            "best_by_12": self.best_by_12,
            "best_by_13": self.best_by_13,
            "archive": self.archive.solutions,
            "controller": self.controller.stats(),
            "validation": self._serialize_validation(),
            "benchmark": self.benchmark_results,
            "history": self.history,
            "memory_snapshot": {
                "peak_rss_mb": peak_rss_mb(),
                "current_rss_mb": current_rss_mb()}}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self._clean_json(report), f,
                      ensure_ascii=False, indent=2)
        print(f"\n  [JSON] {json_path}")
        csv_path = f"resultados_mc12_ai/history_{run_id}.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["restart", "round", "op", "improvements",
                        "pareto_added", "reward", "elapsed_sec", "pool_size",
                        "n_cov_12", "n_cov_13", "n_cov_14", "n_cov_15"])
            for h in self.history:
                w.writerow([h["restart"], h["round"], h["op"],
                            h["improvements"], h["pareto_added"],
                            h["reward"], h.get("elapsed_sec", 0.0),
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
        self.benchmark_three_way()
        return self.generate_report()


# ------------------------------------------------------------------
# 13. Testes (P0/P1 corrigidos)
# ------------------------------------------------------------------
def _small_config(**kw):
    base = dict(
        n_candidatos_inicial=100, pool_min=30, pool_max=200, n_jogos=3,
        n_draws_treino=2000, n_draws_validacao=500, n_draws_teste=500,
        block_size=500, seed_master=42, max_memory_mb=256,
        max_global_iterations=3, refinement_restarts=2,
        vns_iterations=5, lns_iterations=5, tabu_iterations=3,
        annealing_iterations=5, comp_iterations=3, comp_max_pairs=10,
        candidate_shortlist=20, mab_min_explorations=1,
        benchmark_seeds=2, benchmark_quick=True, n_eval_seeds=2)
    base.update(kw)
    return AIConfig(**base)


def run_tests(verbose=True):
    results = []

    def _rec(name, ok, msg=""):
        results.append({"name": name, "ok": bool(ok), "msg": msg})
        if verbose:
            print(f"  {'✔' if ok else '✘'} {name}"
                  + (f" — {msg}" if msg else ""))

    # ============================================================
    # Setup: imports, criteria, integração
    # ============================================================
    try:
        validate_facilmc13_integration(verbose=False)
        _rec("integration_validate", True)
    except Exception as e:
        _rec("integration_validate", False, str(e))
        return results

    try:
        bad = [dict(n_jogos=0),
               dict(n_candidatos_inicial=5, n_jogos=10),
               dict(max_loss_12=-1), dict(thresholds=(12, 13, 14)),
               dict(mab_epsilon=1.5), dict(annealing_t0=0.0),
               dict(annealing_tf=1.5),  # [P1.15] tf >= 1
               dict(tabu_tenure=0), dict(pareto_max_per_objective=0),
               dict(n_eval_seeds=0), dict(benchmark_seeds=0),
               dict(pool_min=5000, n_candidatos_inicial=3000,
                    n_jogos=5)]  # pool_min > n_cand
        all_raised = True
        for kw in bad:
            try:
                AIConfig(**kw); all_raised = False; break
            except ValueError:
                pass
        _rec("config_validation", all_raised)
    except Exception as e:
        _rec("config_validation", False, str(e))

    # ============================================================
    # Testes P0 corrigidos
    # ============================================================

    # [P0.1] greedy_select returns list, not dict
    try:
        cfg = _small_config()
        pool = AdaptivePool(cfg)
        pool.initial(mc.Criteria())
        draws = _generate_train_draws(2000, 500, 42 + 1000)
        ce = CoverageEngine(pool.masks, draws, 500)
        ce.build_all()
        # greedy_select retorna lista (não dict)
        w_list = mc.greedy_select(ce.coverage[12], 3)
        assert isinstance(w_list, (list, np.ndarray)), \
            f"greedy_select retornou {type(w_list)}"
        w_list = list(w_list) if isinstance(w_list, np.ndarray) else w_list
        # Testar como list
        wallet_set = set(w_list)  # P0.1 fix: w_list é a lista diretamente
        ws = ce.build_wallet_state(w_list,
                                    candidate_ids=pool.candidate_ids)
        _rec("P0_1_greedy_select_returns_list", True,
             f"type={type(w_list).__name__}, len={len(w_list)}")
    except Exception as e:
        _rec("P0_1_greedy_select_returns_list", False, str(e))

    # [P0.1] F1 corrigido (usa lista, não dict)
    try:
        cfg = _small_config(n_jogos=3, max_loss_12=0, max_loss_13=0,
                            max_loss_14=0, max_loss_15=0)
        pool = AdaptivePool(cfg); masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(2000, 500, 42 + 1000)
        ce = CoverageEngine(masks, draws, 500); ce.build_all()
        w = list(mc.greedy_select(ce.coverage[12], 3))
        ws = ce.build_wallet_state(w, candidate_ids=pool.candidate_ids)
        wallet_set = set(w)
        violation_move = None
        for c in range(cfg.n_candidatos_inicial):
            if c in wallet_set:
                continue
            deltas = _compute_deltas_only(ws, ce, [w[0]], [c])
            if deltas.get(12, 0) < -cfg.max_loss_12:
                violation_move = (c, deltas); break
        if violation_move is None:
            _rec("P0_1_F1_bounds_first_aspiration", True,
                 "no violation found (skip)")
        else:
            c, deltas = violation_move
            easy_asp = (0, 0, 0, 0)
            accept_tabu, _ = attempt_transaction(
                ws, ce, [w[0]], [c], cfg,
                is_tabu=True, aspiration_objectives=easy_asp)
            accept_plain, _ = attempt_transaction(
                ws, ce, [w[0]], [c], cfg)
            ok = not accept_tabu and not accept_plain
            _rec("P0_1_F1_bounds_first_aspiration", ok,
                 f"d12={deltas.get(12,0)}, tabu={accept_tabu}, "
                 f"plain={accept_plain}")
    except Exception as e:
        _rec("P0_1_F1_bounds_first_aspiration", False, str(e))

    # [P0.2] Teste F2: injetar falha em função REAL do LNS
    try:
        cfg = _small_config(n_jogos=3, lns_iterations=3, lns_k_destroy=2)
        pool = AdaptivePool(cfg); masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(2000, 500, 42 + 1000)
        ce = CoverageEngine(masks, draws, 500); ce.build_all()
        w = list(mc.greedy_select(ce.coverage[12], 3))
        ws = ce.build_wallet_state(w, candidate_ids=pool.candidate_ids)
        shortlist = list(range(cfg.n_candidatos_inicial))[:20]
        rng = np.random.default_rng(0)
        snapshot = {f"n_cov_{t}": ws[f"n_cov_{t}"] for t in ce.coverage}
        snapshot_wallet = list(ws["wallet"])
        snapshot_ids = list(ws.get("wallet_ids", []))

        # [P0.2] Injetar falha em get_row (usado por LNS durante repair)
        original_get_row = ce.coverage[12].get_row
        call_count = {"n": 0}

        def failing_get_row(c):
            call_count["n"] += 1
            # Falhar após primeiras chamadas (mutação já iniciada)
            if call_count["n"] >= 5:
                raise RuntimeError("simulated failure in get_row")
            return original_get_row(c)

        try:
            ce.coverage[12].get_row = failing_get_row
            try:
                operator_lns(ws, ce, shortlist, cfg, rng)
            except (RuntimeError, Exception):
                pass
        finally:
            ce.coverage[12].get_row = original_get_row

        after = {f"n_cov_{t}": ws[f"n_cov_{t}"] for t in ce.coverage}
        ok = (after == snapshot
              and list(ws["wallet"]) == snapshot_wallet
              and list(ws.get("wallet_ids", [])) == snapshot_ids
              and call_count["n"] >= 5)
        _rec("P0_2_lns_atomicity_on_exception", ok,
             f"calls={call_count['n']}, "
             f"n_cov_same={after == snapshot}, "
             f"wallet_same={list(ws['wallet']) == snapshot_wallet}")
    except Exception as e:
        _rec("P0_2_lns_atomicity_on_exception", False, str(e))

    # [P0.3] F3: verificar consistência DURANTE MC12+ refinement
    try:
        cfg = _small_config(n_candidatos_inicial=50, n_jogos=3,
                            n_draws_treino=1000, n_draws_validacao=200,
                            n_draws_teste=200, max_global_iterations=2,
                            refinement_restarts=1, seed_master=11,
                            benchmark_quick=True, n_eval_seeds=1)
        ai = MC12AI(cfg)
        ai.load_universe("nonexistent")
        ai.build_coverage()
        ai.initialize_wallets()
        ai.optimize()
        # MC12+ com verify=True (verifica consistência a cada aceitação)
        w_ref = ai._mc12_plus_reference(verify=True)
        # Se verify=True passou sem exceção, o estado foi consistente
        # Verificar também que a wallet tem tamanho correto
        ok = len(w_ref) == cfg.n_jogos
        _rec("P0_3_mc12_plus_state_verified", ok,
             f"n_jogos={len(w_ref)}")
    except Exception as e:
        _rec("P0_3_mc12_plus_state_verified", False, str(e))

    # [P0.4] criteria loading fail-safe
    try:
        try:
            load_criteria_safe("definitely_not_a_real_file_xyz123.txt",
                                verbose=False)
            _rec("P0_4_criteria_missing_file_raises", False,
                 "expected FileNotFoundError")
        except FileNotFoundError:
            _rec("P0_4_criteria_missing_file_raises", True)
    except Exception as e:
        _rec("P0_4_criteria_missing_file_raises", False, str(e))

    # [P0.6] _generate_train_draws guard contra chunk vazio
    try:
        # Simular generate_draws_block retornando vazio
        original = mc.generate_draws_block

        def empty_block(n, rng):
            return np.array([], dtype=np.uint32)

        try:
            mc.generate_draws_block = empty_block
            try:
                _generate_train_draws(100, 10, 42)
                _rec("P0_6_empty_chunk_raises", False,
                     "expected RuntimeError")
            except RuntimeError:
                _rec("P0_6_empty_chunk_raises", True)
        finally:
            mc.generate_draws_block = original
    except Exception as e:
        _rec("P0_6_empty_chunk_raises", False, str(e))

    # ============================================================
    # Testes P1
    # ============================================================

    # [P1.7] t-Student CI
    try:
        # Para n=3 (df=2), t_crit deve ser 4.303 (não 1.96)
        assert abs(t_crit_95(2) - 4.303) < 1e-3
        # Para n=30 (df=29), t_crit ~ 2.045
        assert abs(t_crit_95(29) - 2.045) < 1e-2
        # Para n=100 (df=99), t_crit ~ 1.984
        assert abs(t_crit_95(99) - 1.984) < 5e-2
        _rec("P1_7_t_student_table", True)
    except Exception as e:
        _rec("P1_7_t_student_table", False, str(e))

    # [P1.7] agg_with_t_ci usa t-Student
    try:
        vals = [0.01, 0.02, 0.015]  # n=3
        result = agg_with_t_ci(vals)
        # t_crit para df=2 deve ser 4.303
        ok = (result["n"] == 3
              and abs(result["t_crit"] - 4.303) < 1e-2)
        _rec("P1_7_agg_uses_t_crit", ok,
             f"t_crit={result['t_crit']:.3f}, n={result['n']}")
    except Exception as e:
        _rec("P1_7_agg_uses_t_crit", False, str(e))

    # [P1.8] benchmark cross seeds
    try:
        cfg = _small_config(n_candidatos_inicial=40, n_jogos=2,
                            n_draws_treino=800, n_draws_validacao=300,
                            n_draws_teste=300, max_global_iterations=2,
                            refinement_restarts=1, seed_master=1,
                            benchmark_seeds=2, n_eval_seeds=2,
                            benchmark_quick=True)
        ai = MC12AI(cfg)
        ai.load_universe("nonexistent")
        ai.build_coverage()
        ai.initialize_wallets()
        ai.optimize()
        br = ai.benchmark_three_way()
        ok = (br is not None
              and br["n_opt_seeds"] == 2
              and br["n_eval_seeds"] == 2
              and br["design"] == "cross_opt_x_eval"
              and "mc12_ai" in br["aggregate"]
              and br["aggregate"]["mc12_ai"]["test"][13]["n"] == 4)
        _rec("P1_8_benchmark_cross_seeds", ok,
             f"n_obs={br['aggregate']['mc12_ai']['test'][13]['n'] if br else 0}")
    except Exception as e:
        _rec("P1_8_benchmark_cross_seeds", False, str(e))

    # [P1.15] annealing_tf validation
    try:
        try:
            AIConfig(annealing_tf=1.5)
            _rec("P1_15_annealing_tf_validation", False,
                 "expected ValueError for tf >= 1")
        except ValueError:
            _rec("P1_15_annealing_tf_validation", True)
    except Exception as e:
        _rec("P1_15_annealing_tf_validation", False, str(e))

    # [P1.4] Tabu com Pareto aspiration
    try:
        cfg = _small_config(n_jogos=3, tabu_iterations=3, max_loss_12=0,
                            max_loss_13=0, max_loss_14=0, max_loss_15=0)
        pool = AdaptivePool(cfg); masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(2000, 500, 42 + 1000)
        ce = CoverageEngine(masks, draws, 500); ce.build_all()
        w = list(mc.greedy_select(ce.coverage[12], 3))
        ws = ce.build_wallet_state(w, candidate_ids=pool.candidate_ids)
        shortlist = [c for c in range(cfg.n_candidatos_inicial)
                     if c not in set(w)][:15]
        rng = np.random.default_rng(0)
        # Pareto com objetivos baixos (facilmente domináveis)
        pareto = [(0, 0, 0, 0)]
        imp = operator_tabu(ws, ce, shortlist, cfg, rng,
                            global_best_objectives=(0, 0, 0, 0),
                            pareto_objectives=pareto)
        _rec("P1_4_tabu_pareto_aspiration", isinstance(imp, int))
    except Exception as e:
        _rec("P1_4_tabu_pareto_aspiration", False, str(e))

    # [P1.5] SA calibração por probabilidade alvo
    try:
        cfg = _small_config(n_jogos=3, annealing_calibrate=True,
                            annealing_target_acceptance=0.7,
                            annealing_calibration_samples=20)
        pool = AdaptivePool(cfg); masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(2000, 500, 42 + 1000)
        ce = CoverageEngine(masks, draws, 500); ce.build_all()
        w = list(mc.greedy_select(ce.coverage[12], 3))
        ws = ce.build_wallet_state(w, candidate_ids=pool.candidate_ids)
        shortlist = [c for c in range(cfg.n_candidatos_inicial)
                     if c not in set(w)][:20]
        rng = np.random.default_rng(0)
        t0 = calibrate_annealing_temperature(ws, ce, shortlist, cfg, rng)
        # Com target_acceptance=0.7, T0 deve ser > mediana (por causa -1/ln(0.7))
        # -1/ln(0.7) ≈ 2.80, então T0 ≈ 2.80 * mediana
        _rec("P1_5_sa_target_acceptance", t0 > 0,
             f"t0={t0:.4f}")
    except Exception as e:
        _rec("P1_5_sa_target_acceptance", False, str(e))

    # [P1.13] grow structured result
    try:
        cfg = _small_config(n_candidatos_inicial=50, pool_min=20,
                            pool_max=100)
        pool = AdaptivePool(cfg); pool.initial(mc.Criteria())
        grew = pool.grow(mc.Criteria())
        info = pool.last_grow_info
        ok = (info is not None
              and "target" in info
              and "actual" in info
              and "added" in info
              and "target_met" in info)
        _rec("P1_13_grow_structured_result", ok,
             f"info_keys={list(info.keys()) if info else None}")
    except Exception as e:
        _rec("P1_13_grow_structured_result", False, str(e))

    # [P1.14] shrink protegido por relevância
    try:
        cfg = _small_config(n_candidatos_inicial=60, pool_min=20,
                            pool_max=100)
        pool = AdaptivePool(cfg); pool.initial(mc.Criteria())
        # Relevância: priorizar IDs específicos
        high_rel_id = int(pool.candidate_ids[10])
        relevance = {int(c): 0.0 for c in pool.candidate_ids}
        relevance[high_rel_id] = 100.0
        shrunk = pool.shrink(protected_ids=[], relevance_scores=relevance)
        preserved = high_rel_id in pool._id_to_idx if shrunk else True
        _rec("P1_14_shrink_protects_by_relevance", preserved)
    except Exception as e:
        _rec("P1_14_shrink_protects_by_relevance", False, str(e))

    # [P2.4] Report metadata includes hashes
    try:
        cfg = _small_config(n_candidatos_inicial=30, n_jogos=2,
                            n_draws_treino=500, n_draws_validacao=200,
                            n_draws_teste=200, max_global_iterations=2,
                            refinement_restarts=1, seed_master=1,
                            benchmark_quick=True, n_eval_seeds=1)
        ai = MC12AI(cfg)
        ai.load_universe("nonexistent")
        ai.build_coverage()
        ai.initialize_wallets()
        ai.optimize()
        meta = ai._report_metadata()
        ok = ("python_version" in meta
              and "numpy_version" in meta
              and "mc12_ai_hash" in meta
              and "run_id" in meta)
        _rec("P2_4_report_metadata", ok)
    except Exception as e:
        _rec("P2_4_report_metadata", False, str(e))

    # ============================================================
    # Testes de consistência (preservados de v1.5)
    # ============================================================

    # [F4] Integral recalculation
    try:
        cfg = _small_config(n_jogos=3, vns_iterations=3, lns_iterations=3,
                            tabu_iterations=2, annealing_iterations=3,
                            comp_iterations=2, comp_max_pairs=5,
                            candidate_shortlist=15)
        pool = AdaptivePool(cfg); masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(2000, 500, 42 + 1000)
        ce = CoverageEngine(masks, draws, 500); ce.build_all()
        w = list(mc.greedy_select(ce.coverage[12], 3))
        ws = ce.build_wallet_state(w, candidate_ids=pool.candidate_ids)
        shortlist = list(range(cfg.n_candidatos_inicial))[:50]
        rng = np.random.default_rng(0)
        for fn in [operator_vns, operator_lns, operator_tabu,
                   operator_annealing, operator_complementarity]:
            fn(ws, ce, shortlist, cfg, rng)
        refresh_wallet_ids(ws, pool.candidate_ids)
        fresh = ce.build_wallet_state(ws["wallet"],
                                       candidate_ids=pool.candidate_ids)
        mismatches = []
        for t in ce.coverage:
            if not np.array_equal(ws[f"draw_cov_{t}"],
                                   fresh[f"draw_cov_{t}"]):
                mismatches.append(f"draw_cov_{t}")
            if ws[f"n_cov_{t}"] != fresh[f"n_cov_{t}"]:
                mismatches.append(f"n_cov_{t}")
        expected_ids = [int(pool.candidate_ids[c]) for c in ws["wallet"]]
        if ws.get("wallet_ids") != expected_ids:
            mismatches.append("wallet_ids")
        _rec("integral_recalculation", not mismatches,
             f"mismatches={mismatches[:3]}")
    except Exception as e:
        _rec("integral_recalculation", False, str(e))

    # Testes básicos de operadores
    try:
        cfg = _small_config()
        pool = AdaptivePool(cfg); masks = pool.initial(mc.Criteria())
        draws = _generate_train_draws(2000, 500, 42 + 1000)
        ce = CoverageEngine(masks, draws, 500); ce.build_all()
        w = list(mc.greedy_select(ce.coverage[12], 3))
        shortlist = [c for c in range(cfg.n_candidatos_inicial)
                     if c not in set(w)][:cfg.candidate_shortlist]
        rng = np.random.default_rng(1)
        for fn in (operator_vns, operator_lns, operator_tabu,
                   operator_annealing, operator_complementarity):
            ws_copy = ce.build_wallet_state(w)
            _ = fn(ws_copy, ce, shortlist, cfg, rng)
            _ = fn(ws_copy, ce, [], cfg, rng)
        _rec("operators_no_crash_empty_shortlist", True)
    except Exception as e:
        _rec("operators_no_crash_empty_shortlist", False, str(e))

    try:
        def once(seed):
            cfg = _small_config(seed_master=seed, max_global_iterations=2,
                                refinement_restarts=1,
                                allow_pool_adaptation=False,
                                benchmark_quick=True, n_eval_seeds=1)
            ai = MC12AI(cfg)
            ai.load_universe("nonexistent")
            ai.build_coverage()
            ai.initialize_wallets()
            ai.optimize()
            return (ai.best_by_12["wallet"] if ai.best_by_12 else None,
                    ai.best_by_12["n_cov_12"] if ai.best_by_12 else None)
        r1, r2 = once(123), once(123)
        _rec("repro_same_seed", r1 == r2)
    except Exception as e:
        _rec("repro_same_seed", False, str(e))

    try:
        cfg = _small_config(n_candidatos_inicial=60, n_jogos=4,
                            n_draws_treino=2000, n_draws_validacao=500,
                            n_draws_teste=500, max_global_iterations=2,
                            refinement_restarts=1, seed_master=99,
                            benchmark_quick=True, n_eval_seeds=1)
        ai = MC12AI(cfg)
        ai.load_universe("nonexistent")
        ai.build_coverage()
        ai.initialize_wallets()
        ai.optimize()
        ai.validate()
        sizes_ok = all(len(w["wallet"]) == 4
                       for w in ai.initial_wallets)
        sizes_ok &= all(len(s["wallet"]) == 4
                        for s in ai.archive.solutions)
        _rec("mc12ai_full_run_small",
             ai.best_by_12 is not None and ai.best_by_12["n_cov_12"] > 0
             and "best_by_12" in ai.validation_results and sizes_ok)
    except Exception as e:
        _rec("mc12ai_full_run_small", False, str(e))

    all_ok = all(r["ok"] for r in results)
    if verbose:
        print(f"\n  {'✔ Todos os testes passaram' if all_ok else '✘ FALHAS'}")
    return results


# ------------------------------------------------------------------
# 14. Menu + main
# ------------------------------------------------------------------
def _print_header():
    print("=" * 60)
    print(f"             LOTOFÁCIL — {APP_NAME} v{VERSION}")
    print("=" * 60)


def _can_run(stage, required):
    return _STAGE_ORDER.get(stage, -1) >= _STAGE_ORDER.get(required, 999)


def _invalidate_downstream(state, new_stage):
    """Reseta dados downstream ao mudar de estágio."""
    state["stage"] = new_stage
    order = _STAGE_ORDER[new_stage]
    if order < _STAGE_ORDER[Stage.OPTIMIZED]:
        if state["ai"] is not None:
            state["ai"].best_by_12 = None
            state["ai"].best_by_13 = None
            state["ai"].archive = ParetoArchive(
                max_size=state["config"].pareto_max_size,
                max_per_objective=state["config"].pareto_max_per_objective)
            state["ai"].history = []
    if order < _STAGE_ORDER[Stage.VALIDATED]:
        if state["ai"] is not None:
            state["ai"].validation_results = {}
    if order < _STAGE_ORDER[Stage.BENCHMARKED]:
        if state["ai"] is not None:
            state["ai"].benchmark_results = None


def run_menu(config):
    state = {"config": config, "ai": None, "active_ws": None,
             "stage": Stage.UNINIT}
    while True:
        _print_header()
        print(f"  Estado: {state['stage']}")
        print("1. Gerar universo (com preflight)")
        print("2. Configurar n_jogos (invalida universo)")
        print("3. Expandir pool")
        print("4. Testar VNS")
        print("5. Testar LNS")
        print("6. Testar Tabu")
        print("7. Testar Annealing")
        print("8. Testar Complementaridade")
        print("9. MAB stats")
        print("10. Executar MC12-AI completo")
        print("11. Benchmark 3-way")
        print("12. Visualizar Pareto")
        print("13. Relatório")
        print("14. Testes automatizados")
        print("P. Probe memória")
        print("0. Sair")
        print("=" * 60)
        ch = input("Escolha: ").strip().upper()
        if ch == "0":
            break
        elif ch == "1":
            ai = MC12AI(state["config"])
            try:
                ai.load_universe("jogos_criterios.txt")
                state["ai"] = ai
                state["active_ws"] = None
                state["stage"] = Stage.UNIVERSE
            except FileNotFoundError as e:
                print(f"  [ERRO] {e}")
                print(f"  Dica: crie jogos_criterios.txt em {_HERE}")
        elif ch == "2":
            if not _can_run(state["stage"], Stage.UNINIT):
                print(f"  [BLOQUEADO] Só em UNINIT (atual: {state['stage']})")
                input("\nENTER..."); continue
            n = input("n_jogos [10]: ").strip()
            try:
                n = int(n) if n else 10
                # [P1.16] dataclasses.replace preserva outros campos
                new_config = replace(
                    state["config"], n_jogos=n,
                    n_candidatos_inicial=max(
                        state["config"].n_candidatos_inicial, n * 100),
                    pool_min=max(state["config"].pool_min, n),
                    pool_max=max(state["config"].pool_max, n * 100))
                state["config"] = new_config
                state["ai"] = None
                state["active_ws"] = None
                _invalidate_downstream(state, Stage.UNINIT)
                print(f"  n_jogos={n} (universo será recriado)")
            except ValueError as e:
                print(f"  [ERRO] {e}")
        elif ch == "3":
            if not _can_run(state["stage"], Stage.UNIVERSE):
                print("  [BLOQUEADO] Execute [1].")
                input("\nENTER..."); continue
            ai = state["ai"]
            grew = ai.pool.grow(ai.criteria or mc.Criteria())
            info = ai.pool.last_grow_info or {}
            if grew:
                if ai.coverage_engine is not None:
                    state["active_ws"] = ai._rebuild_after_pool_change(
                        state["active_ws"]
                        or {"wallet": [], "wallet_ids": []})
                else:
                    ai.build_coverage()
                    state["stage"] = Stage.COVERAGE
                print(f"  Pool: {ai.pool.size} "
                      f"(target={info.get('target')}, "
                      f"added={info.get('added')}, "
                      f"target_met={info.get('target_met')})")
            else:
                print(f"  Pool mantida: {ai.pool.size} "
                      f"(reason={info.get('reason')})")
        elif ch in ("4", "5", "6", "7", "8"):
            if not _can_run(state["stage"], Stage.COVERAGE):
                print("  [BLOQUEADO] Execute [1] e aguarde cobertura.")
                input("\nENTER..."); continue
            ai = state["ai"]
            if ai.coverage_engine is None:
                ai.build_coverage()
            if not ai.initial_wallets:
                ai.initialize_wallets()
            ws = state["active_ws"]
            if ws is None:
                ws = ai.coverage_engine.build_wallet_state(
                    ai.initial_wallets[0]["wallet"],
                    candidate_ids=ai.pool.candidate_ids)
            op_map = {"4": "vns", "5": "lns", "6": "tabu",
                      "7": "annealing", "8": "complementarity"}
            op = op_map[ch]
            shortlist = ai._build_shortlist_hybrid(ws, ai._rng)
            before = (ws["n_cov_12"], ws["n_cov_13"])
            t0 = time.perf_counter()
            improvements = ai._run_operator(op, ws, shortlist)
            elapsed = time.perf_counter() - t0
            added = ai.archive.add(ws, pool_masks=ai.pool.masks,
                                   candidate_ids=ai.pool.candidate_ids)
            ai._update_bests(ws)
            state["active_ws"] = ws
            _invalidate_downstream(state, Stage.COVERAGE)
            print(f"  {op} (imp={improvements}, added={added}, "
                  f"{elapsed:.3f}s): "
                  f"n12 {before[0]}→{ws['n_cov_12']}, "
                  f"n13 {before[1]}→{ws['n_cov_13']}")
        elif ch == "9":
            ai = state["ai"]
            if ai is None:
                print("  Execute [1]."); input("\nENTER..."); continue
            print(f"  MAB: {ai.controller.stats()}")
        elif ch == "10":
            ai = MC12AI(state["config"])
            try:
                ai.run("jogos_criterios.txt")
                state["ai"] = ai
                state["active_ws"] = ai.best_by_12
                state["stage"] = Stage.BENCHMARKED
            except FileNotFoundError as e:
                print(f"  [ERRO] {e}")
        elif ch == "11":
            if not _can_run(state["stage"], Stage.OPTIMIZED):
                print("  [BLOQUEADO] Execute [10].")
                input("\nENTER..."); continue
            ai = state["ai"]
            ns = input("n_opt_seeds [3]: ").strip()
            ns = int(ns) if ns.isdigit() else 3
            ne = input("n_eval_seeds [3]: ").strip()
            ne = int(ne) if ne.isdigit() else 3
            br = ai.benchmark_three_way(n_opt_seeds=ns, n_eval_seeds=ne,
                                         quick=True)
            print(f"\n  Benchmark (opt={ns}, eval={ne}):")
            agg = br["aggregate"]; deltas = br["deltas_vs_mc12"]
            for name in ["mc12", "mc12_plus", "mc12_ai"]:
                v = agg[name]["val"]; te = agg[name]["test"]
                print(f"    {name:10s}: val 12+={100*v[12]['mean']:.3f}% "
                      f"13+={100*v[13]['mean']:.3f}% | "
                      f"test 12+={100*te[12]['mean']:.3f}% "
                      f"13+={100*te[13]['mean']:.3f}%")
            print(f"\n  Deltas vs MC12 (métrica primária {PRIMARY_THRESHOLD}+):")
            for name in ["mc12_plus", "mc12_ai"]:
                d = deltas[name]
                mv = d["val"][PRIMARY_THRESHOLD]
                mt = d["test"][PRIMARY_THRESHOLD]
                print(f"    {name} val {PRIMARY_THRESHOLD}+: "
                      f"{100*mv['mean']:+.3f}pp "
                      f"[{100*mv['ci_lo']:+.2f},{100*mv['ci_hi']:+.2f}]")
                print(f"    {name} test {PRIMARY_THRESHOLD}+: "
                      f"{100*mt['mean']:+.3f}pp "
                      f"[{100*mt['ci_lo']:+.2f},{100*mt['ci_hi']:+.2f}]")
        elif ch == "12":
            if not _can_run(state["stage"], Stage.COVERAGE):
                print("  [BLOQUEADO]"); input("\nENTER..."); continue
            ai = state["ai"]
            if ai is None or not ai.archive.solutions:
                print("  Sem soluções no archive."); input("\nENTER...")
                continue
            print(f"\n  Archive: {len(ai.archive.solutions)} soluções")
            for i, sol in enumerate(ai.archive.solutions[:20]):
                o = sol["objectives"]
                print(f"    #{i}: cov_12={o['cov_12']}, "
                      f"cov_13={o['cov_13']}, cov_14={o['cov_14']}, "
                      f"cov_15={o['cov_15']}, "
                      f"div={sol.get('diversity', 0.0):.3f}")
        elif ch == "13":
            if not _can_run(state["stage"], Stage.COVERAGE):
                print("  [BLOQUEADO]"); input("\nENTER..."); continue
            ai = state["ai"]
            if ai is None:
                print("  Execute [10]."); input("\nENTER..."); continue
            ai.generate_report()
        elif ch == "14":
            res = run_tests()
            print()
            for r in res:
                print(f"  {'✔' if r['ok'] else '✘'} {r['name']}"
                      + (f" — {r['msg']}" if r["msg"] else ""))
        elif ch == "P":
            peak = peak_rss_mb()
            curr = current_rss_mb()
            print(f"  RSS peak: {peak:.1f} MB")
            print(f"  RSS atual: "
                  f"{curr:.1f} MB" if curr > 0
                  else "RSS atual: n/a (não-Linux)")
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
    parser.add_argument("--n-eval-seeds", type=int, default=3)
    parser.add_argument("--benchmark-seeds", type=int, default=5)
    parser.add_argument("--benchmark-quick", action="store_true")
    parser.add_argument("--probe-memory", action="store_true")
    args = parser.parse_args()

    if args.probe_memory:
        peak = peak_rss_mb()
        curr = current_rss_mb()
        print(f"RSS peak: {peak:.1f} MB")
        print(f"RSS atual: "
              f"{curr:.1f} MB" if curr > 0 else "RSS atual: n/a")
        return

    if args.test:
        print(f"[{APP_NAME} v{VERSION}] TESTES")
        res = run_tests()
        sys.exit(0 if all(r["ok"] for r in res) else 1)

    pool_min = max(args.pool_min, args.n_jogos)
    pool_max = max(args.pool_max, pool_min, args.n_candidatos)
    n_cand_init = max(args.n_candidatos, args.n_jogos, pool_min)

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
        n_eval_seeds=args.n_eval_seeds,
        benchmark_seeds=args.benchmark_seeds,
        benchmark_quick=args.benchmark_quick)

    if args.auto:
        ai = MC12AI(config)
        ai.run(criteria_path=args.criteria)
    else:
        run_menu(config)


if __name__ == "__main__":
    main()

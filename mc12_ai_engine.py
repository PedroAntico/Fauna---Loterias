#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LOTOFÁCIL — MC12-AI v1.0.1 (integração Facilv30 — corrigido)
=============================================================

CORREÇÕES sobre v1.0 (auditoria):

  [A1] validar_jogo: membership é TUPLE em universo_games_set (não
       dezena individual). Antes rejeitava praticamente todos os jogos.
  [A2] MC12AIIntegration.__init__: filtra jogos do universo que estão
       no histórico, em vez de lançar ValueError. Loga o descarte.
  [A3] import uuid (era usado em gerar_relatorio).
  [A4] CSV: len(row) < 17 (concurso + data + 15 dezenas), não < 16.
  [A5] teste_retrospectivo_3859: SEM fallback para universo aleatório.
       Se universo{modo}.csv não existir, FileNotFoundError explícito.
  [A6] menu_facilv30_integration: tenta globals do Facilv30
       (universo_A, universoA, UNIVERSO_A, ...) antes de recorrer a CSV.
  [B1] _generate_train_draws: rng.choice(25, size=(b,15), replace=False)
       falha para b>1 (b*15 > 25). Substituído por argsort trick.
  [B2] _build_dense_draw_coverage: SWAR popcount vetorizado em blocos.
       Elimina O(n_cand*n_draws) em Python puro.

NOVO:
  [N1] MC12AIIntegration.audit_origin() — rastreabilidade (universo,
       histórico, contagens).
  [N2] registro de origem no relatório (source=CSV|facilv30_globals).

PRESERVADO:
  - Correção crítica do Tabu (v1.6.2): _evaluate_move puro + _commit_move
  - Rollback atômico em _commit_move
  - Verificação de consistência após cada commit
  - Invariantes 0 ≤ n_cov_t ≤ n_draws
  - Isolamento de universos A/B
  - Bloqueio de jogos históricos
  - Não modifica facilv30.py
"""

import os
import sys
import json
import math
import time
import csv
import hashlib
import uuid                                     # [A3]
import argparse
from math import comb
from datetime import datetime
from dataclasses import dataclass, field, asdict
from collections import deque
import numpy as np

# ------------------------------------------------------------------
# Integração com Facilv30 (opcional)
# ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_FACILV30 = None
for _mod_name in ('facilv30', 'facilv30_1', 'facilv30_v50'):
    try:
        _FACILV30 = __import__(_mod_name)
        break
    except ImportError:
        continue


def _has_facilv30():
    return _FACILV30 is not None


# ==================================================================
# Constantes
# ==================================================================
VERSION = "1.0.1"
APP_NAME = "MC12-AI"

ALL_NUMS = tuple(range(1, 26))
N_NUMS = 25
N_GAME = 15
TOTAL_COMBOS = comb(25, 15)
REQUIRED_THRESHOLDS = (12, 13, 14, 15)
OBJECTIVE_KEYS = ("cov_12", "cov_13", "cov_14", "cov_15")
PRIMARY_THRESHOLD = 13


# ==================================================================
# Utilitários: bitmask
# ==================================================================
def numbers_to_mask(nums):
    m = 0
    for d in nums:
        m |= (1 << (int(d) - 1))
    return m


def mask_to_numbers(mask):
    return tuple(d + 1 for d in range(25) if (mask >> d) & 1)


def mask_popcount(mask):
    return bin(int(mask)).count('1')


def _popcount_uint32(arr):
    """[B2] SWAR popcount vetorizado para uint32."""
    x = np.asarray(arr, dtype=np.uint32)
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    x = x + (x >> np.uint32(8))
    x = x + (x >> np.uint32(16))
    return (x & np.uint32(0x3F)).astype(np.int8)


# ==================================================================
# [A1] Índice histórico + validação de jogo
# ==================================================================
def construir_indice_historico(resultados):
    """Constrói set de tuples (15,) a partir de lista de concursos.

    Aceita:
      - dicts {'concurso': int, 'dezenas': iterable}
      - tuples/lists de 15 ints
    """
    historico = set()
    n_invalidos = 0
    for item in resultados:
        try:
            dezenas = item.get('dezenas') if isinstance(item, dict) else item
            nums = tuple(sorted(int(x) for x in dezenas))
            if len(nums) != 15 or len(set(nums)) != 15:
                n_invalidos += 1
                continue
            if not all(1 <= x <= 25 for x in nums):
                n_invalidos += 1
                continue
            historico.add(nums)
        except (TypeError, ValueError):
            n_invalidos += 1
            continue
    if n_invalidos > 0:
        print(f"  [historico] {n_invalidos} inválido(s) ignorado(s)")
    print(f"  [historico] {len(historico)} combinação(ões) únicas indexadas")
    return historico


def validar_jogo(jogo, universo_games_set, historico):
    """[A1] Valida um jogo contra universo (SET DE TUPLAS) e histórico.

    universo_games_set: SET de tuples (15,) — jogos completos do universo
    historico: SET de tuples (15,) — jogos do histórico

    Retorna (ok, motivo).
    """
    try:
        nums = tuple(sorted(int(x) for x in jogo))
    except (TypeError, ValueError):
        return False, "dezena não numérica"

    if len(nums) != 15:
        return False, f"n={len(nums)} != 15"
    if len(set(nums)) != 15:
        return False, "dezenas duplicadas"
    if not all(1 <= x <= 25 for x in nums):
        return False, "dezena fora de [1,25]"

    # [A1] CRÍTICO: membership é TUPLA COMPLETA no universo, não dezena individual
    if nums not in universo_games_set:
        return False, "jogo fora do universo"

    if nums in historico:
        return False, "jogo já sorteado no histórico"

    return True, "ok"


def validar_carteira(carteira, universo, historico):
    """Valida carteira completa. Retorna (ok, relatório)."""
    universo_games_set = set(universo)  # universo é tuple de tuples
    relatorio = {
        'n_jogos': len(carteira),
        'aprovados': 0,
        'bloqueados_historico': 0,
        'fora_universo': 0,
        'duplicatas_internas': 0,
        'invalidos': 0,
        'detalhes': [],
    }
    vistos = set()
    for i, jogo in enumerate(carteira):
        ok, motivo = validar_jogo(jogo, universo_games_set, historico)
        if not ok:
            if 'histórico' in motivo:
                relatorio['bloqueados_historico'] += 1
            elif 'universo' in motivo:
                relatorio['fora_universo'] += 1
            else:
                relatorio['invalidos'] += 1
            relatorio['detalhes'].append(f"jogo {i+1}: {motivo}")
            continue
        nums = tuple(sorted(int(x) for x in jogo))
        if nums in vistos:
            relatorio['duplicatas_internas'] += 1
            relatorio['detalhes'].append(f"jogo {i+1}: duplicata interna")
            continue
        vistos.add(nums)
        relatorio['aprovados'] += 1

    relatorio['ok'] = (relatorio['aprovados'] == len(carteira)
                       and relatorio['duplicatas_internas'] == 0
                       and relatorio['bloqueados_historico'] == 0
                       and relatorio['fora_universo'] == 0
                       and relatorio['invalidos'] == 0)
    return relatorio['ok'], relatorio


# ==================================================================
# Carregamento de CSV
# ==================================================================
def carregar_historico_facilv30(csv_path=None):
    """Carrega resultados_lotofacil.csv no formato facilv30.

    Formato:
      Concurso;Data;B1;B2;...;B15;[rateio14];[rateio15]
    """
    if csv_path is None:
        for cand in (
                'resultados_lotofacil.csv',
                os.path.join(_HERE, 'resultados_lotofacil.csv'),
                os.path.join('data', 'resultados_lotofacil.csv'),
                os.path.join(_HERE, 'data', 'resultados_lotofacil.csv')):
            if os.path.isfile(cand):
                csv_path = cand
                break
        if csv_path is None:
            raise FileNotFoundError(
                "resultados_lotofacil.csv não encontrado. "
                "Coloque no diretório atual ou em data/.")

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {csv_path}")

    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        sample = f.read(2048)
    delim = ';' if sample.count(';') > sample.count(',') else ','

    contests = []
    n_rejected = 0
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.reader(f, delimiter=delim)
        first = next(reader, None)
        if first is None:
            return contests
        # Detecta header
        has_header = not first[0].strip().isdigit() if first else True
        rows = reader if has_header else [first] + list(reader)

        for row in rows:
            # [A4] mínimo 17 colunas: concurso + data + 15 dezenas
            if not row or len(row) < 17:
                n_rejected += 1
                continue
            try:
                conc = int(row[0].strip())
                dezenas = []
                for s in row[2:17]:
                    s = s.strip()
                    if s.isdigit():
                        v = int(s)
                        if 1 <= v <= 25:
                            dezenas.append(v)
                if len(dezenas) != 15 or len(set(dezenas)) != 15:
                    n_rejected += 1
                    continue
                contests.append({
                    'concurso': conc,
                    'data': row[1].strip() if len(row) > 1 else '',
                    'dezenas': sorted(dezenas),
                })
            except (ValueError, IndexError):
                n_rejected += 1
                continue

    contests.sort(key=lambda x: x['concurso'])
    if n_rejected > 0:
        print(f"  [historico] {n_rejected} linha(s) rejeitada(s)")
    print(f"  [historico] {len(contests)} concurso(s) carregado(s) "
          f"de {os.path.basename(csv_path)}")
    return contests


def carregar_universo_facilv30(csv_path):
    """Carrega universoA.csv ou universoB.csv.

    Formato:
      ID;D01;D02;...;D15  (ou vírgula)
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Universo não encontrado: {csv_path}")

    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        sample = f.read(2048)
    delim = ';' if sample.count(';') > sample.count(',') else ','

    games = []
    seen = set()
    n_invalid = 0
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.reader(f, delimiter=delim)
        first = next(reader, None)
        if first is None:
            return tuple()
        # Detecta header
        header = (len(first) > 1 and not first[1].strip().isdigit())
        rows = reader if header else [first] + list(reader)

        for row in rows:
            if not row or len(row) < 16:
                n_invalid += 1
                continue
            try:
                dezenas = []
                for s in row[1:16]:
                    s = s.strip()
                    if s.isdigit():
                        v = int(s)
                        if 1 <= v <= 25:
                            dezenas.append(v)
                if len(dezenas) != 15 or len(set(dezenas)) != 15:
                    n_invalid += 1
                    continue
                t = tuple(sorted(dezenas))
                if t not in seen:
                    seen.add(t)
                    games.append(t)
            except (ValueError, IndexError):
                n_invalid += 1
                continue

    if n_invalid > 0:
        print(f"  [universo] {n_invalid} linha(s) inválida(s) ignorada(s)")
    print(f"  [universo] {len(games)} jogo(s) único(s) de "
          f"{os.path.basename(csv_path)}")
    return tuple(games)


def obter_universo(modo, base_dir=None):
    """Retorna tuple de tuples (15,) do universo A ou B (via CSV)."""
    base = base_dir or _HERE
    modo = modo.upper()
    if modo == "A":
        return carregar_universo_facilv30(os.path.join(base, "universoA.csv"))
    elif modo == "B":
        return carregar_universo_facilv30(os.path.join(base, "universoB.csv"))
    raise ValueError(f"Universo inválido: {modo!r}")


# ==================================================================
# t-Student CI
# ==================================================================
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
    vals_arr = np.asarray(vals, dtype=np.float64)
    n = len(vals_arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "se": 0.0,
                "ci_lo": 0.0, "ci_hi": 0.0, "n": 0, "t_crit": 0.0}
    mean = float(vals_arr.mean())
    if n == 1:
        return {"mean": mean, "std": 0.0, "se": 0.0,
                "ci_lo": mean, "ci_hi": mean, "n": 1, "t_crit": float('inf')}
    std = float(vals_arr.std(ddof=1))
    se = std / math.sqrt(n)
    tc = t_crit_95(n - 1)
    return {"mean": mean, "std": std, "se": se,
            "ci_lo": mean - tc * se, "ci_hi": mean + tc * se,
            "n": n, "t_crit": tc}


# ==================================================================
# AIConfig
# ==================================================================
@dataclass
class AIConfig:
    n_jogos: int = 10
    n_candidatos_inicial: int = 1000
    n_draws_treino: int = 30_000
    n_draws_validacao: int = 30_000
    n_draws_teste: int = 50_000
    block_size: int = 5_000
    seed_master: int = 20261220

    max_loss_12: int = 2
    max_loss_13: int = 1
    max_loss_14: int = 0
    max_loss_15: int = 0

    candidate_shortlist: int = 80
    shortlist_quota_12: float = 0.30
    shortlist_quota_13: float = 0.25
    shortlist_quota_high: float = 0.25

    vns_iterations: int = 30
    vns_max_neighborhood: int = 3
    vns_shake_prob: float = 0.2

    lns_iterations: int = 30
    lns_k_destroy: int = 3
    lns_repair_attempts: int = 3

    tabu_iterations: int = 25
    tabu_tenure: int = 20

    annealing_iterations: int = 30
    annealing_target_acceptance: float = 0.7

    comp_iterations: int = 12
    comp_max_pairs: int = 20

    max_global_iterations: int = 20
    refinement_restarts: int = 3

    pareto_max_size: int = 60
    pareto_max_per_objective: int = 3

    mab_epsilon: float = 0.12
    mab_min_explorations: int = 2

    n_eval_seeds: int = 3

    def __post_init__(self):
        if not isinstance(self.n_jogos, int) or self.n_jogos < 1:
            raise ValueError("n_jogos >= 1")
        if self.n_jogos > 100:
            raise ValueError("n_jogos > 100 é excessivo")
        if self.n_candidatos_inicial < self.n_jogos:
            raise ValueError("n_candidatos_inicial < n_jogos")
        for name in ("n_draws_treino", "n_draws_validacao", "n_draws_teste",
                     "block_size"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} >= 1")
        for name in ("max_loss_12", "max_loss_13", "max_loss_14", "max_loss_15"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} >= 0")
        if self.candidate_shortlist < 2:
            raise ValueError("candidate_shortlist >= 2")
        total_q = (self.shortlist_quota_12 + self.shortlist_quota_13
                   + self.shortlist_quota_high)
        if total_q > 1.0 + 1e-9:
            raise ValueError(f"quotas somam {total_q} > 1.0")
        if not (0.0 < self.annealing_target_acceptance < 1.0):
            raise ValueError("annealing_target_acceptance em (0,1)")
        if self.n_eval_seeds < 1:
            raise ValueError("n_eval_seeds >= 1")
        if not (0.0 <= self.mab_epsilon <= 1.0):
            raise ValueError("mab_epsilon em [0,1]")


# ==================================================================
# [B1] Geração de draws — argsort trick
# ==================================================================
def _generate_train_draws(n_draws, block_size, seed):
    """[B1] Gera n_draws combinações 15-of-25 usando argsort.

    Fix: rng.choice(25, size=(b,15), replace=False) falha quando b*15 > 25.
    Argsort por linha é O(b·25·log25) e sempre funciona.
    """
    if n_draws <= 0:
        return np.array([], dtype=np.uint32)
    rng = np.random.default_rng(seed)
    parts = []
    remaining = n_draws
    while remaining > 0:
        b = min(block_size, remaining)
        raw = rng.random((b, 25))
        order = np.argsort(raw, axis=1)
        chosen = order[:, :15].astype(np.uint32)  # 0..24
        masks = np.zeros(b, dtype=np.uint32)
        for i in range(15):
            masks |= (np.uint32(1) << chosen[:, i])
        parts.append(masks)
        remaining -= b
    return np.concatenate(parts)


# ==================================================================
# [B2] Coverage dense vetorizado
# ==================================================================
def _build_dense_draw_coverage(pool_masks, draws, thresholds):
    """[B2] Matriz booleana (n_cand, n_draws) por threshold.

    SWAR popcount em blocos para reduzir memória temporária.
    """
    n_cand = len(pool_masks)
    n_draws = len(draws)
    coverage = {t: np.zeros((n_cand, n_draws), dtype=bool) for t in thresholds}

    BLOCK = 200
    for c_start in range(0, n_cand, BLOCK):
        c_end = min(c_start + BLOCK, n_cand)
        block = pool_masks[c_start:c_end, None] & draws[None, :]
        hits = _popcount_uint32(block)
        for t in thresholds:
            coverage[t][c_start:c_end] = (hits >= t)
    return coverage


# ==================================================================
# Deltas e mutação
# ==================================================================
def _compute_deltas_only(ws, ce, removals, additions):
    """Calcula deltas SEM mutar ws."""
    deltas = {}
    for t in ce.thresholds:
        cov = ce.coverage[t]
        dc = ws[f"draw_cov_{t}"]
        changes = {}
        for c in removals:
            row = cov[c]
            for j in np.where(row)[0]:
                changes[j] = changes.get(j, 0) - 1
        for c in additions:
            row = cov[c]
            for j in np.where(row)[0]:
                changes[j] = changes.get(j, 0) + 1
        if not changes:
            deltas[t] = 0
            continue
        d = 0
        for j, ch in changes.items():
            old = dc[j]
            new = old + ch
            if old == 0 and new > 0:
                d += 1
            elif old > 0 and new == 0:
                d -= 1
        deltas[t] = d
    return deltas


def _apply_mutation(ws, ce, removals, additions):
    for t in ce.thresholds:
        cov = ce.coverage[t]
        dc = ws[f"draw_cov_{t}"]
        for c in removals:
            dc[cov[c]] -= 1
        for c in additions:
            dc[cov[c]] += 1


def _multiobjective_score(deltas, ce):
    weights = getattr(ce, "threshold_weights", None) or {
        12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
    return sum(float(deltas.get(t, 0)) * float(weights.get(t, 1.0))
               for t in deltas)


def _is_non_dominated_delta(deltas):
    vals = [deltas.get(t, 0) for t in REQUIRED_THRESHOLDS]
    return any(v > 0 for v in vals) and all(v >= 0 for v in vals)


# ==================================================================
# PURE evaluate — nunca muta
# ==================================================================
def _evaluate_move(ws, ce, removals, additions, config,
                   allow_sa=False, temperature=0.0, rng=None,
                   is_tabu=False, aspiration_objectives=None,
                   pareto_objectives=None, extra_criterion=None):
    deltas = _compute_deltas_only(ws, ce, removals, additions)

    # 1. HARD BOUNDS
    for t in REQUIRED_THRESHOLDS:
        if deltas.get(t, 0) < -getattr(config, f"max_loss_{t}"):
            return False, deltas

    # 2. Tabu
    if is_tabu:
        if aspiration_objectives is None and pareto_objectives is None:
            return False, deltas
        new_obj = tuple(ws.get(f"n_cov_{t}", 0) + deltas.get(t, 0)
                        for t in REQUIRED_THRESHOLDS)
        dominated = False
        if pareto_objectives:
            for po in pareto_objectives:
                if (all(a >= b for a, b in zip(new_obj, po))
                        and any(a > b for a, b in zip(new_obj, po))):
                    dominated = True
                    break
        if not dominated and aspiration_objectives is not None:
            if (all(a >= b for a, b in zip(new_obj, aspiration_objectives))
                    and any(a > b for a, b in zip(new_obj, aspiration_objectives))):
                dominated = True
        return dominated, deltas

    # 3. Dominância
    if _is_non_dominated_delta(deltas):
        accepted = True
    else:
        # 4. Score ponderado
        score = _multiobjective_score(deltas, ce)
        if score > 0:
            accepted = True
        # 5. SA
        elif allow_sa and rng is not None and temperature > 0:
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

    return accepted, deltas


# ==================================================================
# ATOMIC commit + verify + rollback
# ==================================================================
def _verify_consistency(ws, ce, candidate_ids=None):
    fresh = ce.build_wallet_state(ws["wallet"],
                                   candidate_ids=candidate_ids)
    for t in ce.thresholds:
        if not np.array_equal(ws[f"draw_cov_{t}"],
                               fresh[f"draw_cov_{t}"]):
            raise RuntimeError(f"Inconsistência draw_cov_{t}")
        if ws[f"n_cov_{t}"] != fresh[f"n_cov_{t}"]:
            raise RuntimeError(
                f"Inconsistência n_cov_{t}: "
                f"{ws[f'n_cov_{t}']} vs {fresh[f'n_cov_{t}']}")
    if candidate_ids is not None and "wallet_ids" in ws:
        if ws["wallet_ids"] != fresh.get("wallet_ids"):
            raise RuntimeError("Inconsistência wallet_ids")


def _commit_move(ws, ce, removals, additions, deltas,
                 wallet_updates=None, candidate_ids=None, verify=True):
    snap_wallet = list(ws["wallet"])
    snap_dc = {t: ws[f"draw_cov_{t}"].copy() for t in ce.thresholds}
    snap_n = {t: ws[f"n_cov_{t}"] for t in ce.thresholds}
    snap_ids = list(ws.get("wallet_ids", []))

    try:
        if wallet_updates:
            for pos, new_val in wallet_updates:
                ws["wallet"][int(pos)] = int(new_val)
        _apply_mutation(ws, ce, removals, additions)
        for t, d in deltas.items():
            ws[f"n_cov_{t}"] += d
        if candidate_ids is not None:
            ws["wallet_ids"] = [int(candidate_ids[c]) for c in ws["wallet"]]
        for t in ce.thresholds:
            ncv = ws[f"n_cov_{t}"]
            if ncv < 0 or ncv > ce.n_draws:
                raise RuntimeError(
                    f"n_cov_{t}={ncv} fora de [0, {ce.n_draws}]")
        if verify:
            _verify_consistency(ws, ce, candidate_ids)
    except BaseException:
        ws["wallet"][:] = snap_wallet
        for t in ce.thresholds:
            ws[f"draw_cov_{t}"][:] = snap_dc[t]
            ws[f"n_cov_{t}"] = snap_n[t]
        if snap_ids:
            ws["wallet_ids"] = snap_ids
        raise


def _find_worst_k(ws, ce, k):
    weights = getattr(ce, "threshold_weights", None) or {
        12: 1.0, 13: 2.0, 14: 4.0, 15: 8.0}
    scores = []
    for pos, c in enumerate(ws["wallet"]):
        contrib = 0.0
        for t in ce.thresholds:
            dc = ws[f"draw_cov_{t}"]
            cov = ce.coverage[t]
            unique = int((dc[cov[c]] == 1).sum())
            contrib += unique * float(weights.get(t, 1.0))
        scores.append((contrib, pos))
    scores.sort()
    return [p[1] for p in scores[:k]]


def _copy_wallet_state(ws, candidate_ids=None):
    w = [int(c) for c in ws["wallet"]]
    if candidate_ids is not None and len(w) > 0:
        ids = [int(candidate_ids[c]) for c in w]
    elif ws.get("wallet_ids"):
        ids = [int(x) for x in ws["wallet_ids"]]
    else:
        ids = list(w)
    return {"wallet": w, "wallet_ids": ids,
            "n_cov_12": int(ws.get("n_cov_12", 0)),
            "n_cov_13": int(ws.get("n_cov_13", 0)),
            "n_cov_14": int(ws.get("n_cov_14", 0)),
            "n_cov_15": int(ws.get("n_cov_15", 0))}


def _wallet_objectives_tuple(ws):
    return (int(ws.get("n_cov_12", 0)), int(ws.get("n_cov_13", 0)),
            int(ws.get("n_cov_14", 0)), int(ws.get("n_cov_15", 0)))


# ==================================================================
# CoverageEngine
# ==================================================================
class CoverageEngine:
    def __init__(self, pool_masks, draws, thresholds=REQUIRED_THRESHOLDS):
        self.pool_masks = pool_masks
        self.draws = draws
        self.n_draws = len(draws)
        self.thresholds = thresholds
        self.n_cand = len(pool_masks)
        self.coverage = _build_dense_draw_coverage(
            pool_masks, draws, thresholds)
        self.threshold_weights = self._compute_weights()

    def _compute_weights(self):
        denom = max(1, self.n_draws)
        raw = {}
        for t in self.thresholds:
            cov = self.coverage[t]
            rate = max(float(cov.sum()) / (self.n_cand * denom), 1e-6)
            raw[t] = 1.0 / math.sqrt(rate)
        max_w = max(raw.values()) if raw else 1.0
        return {t: w / max_w for t, w in raw.items()}

    def build_wallet_state(self, wallet_indices, candidate_ids=None):
        w = [int(c) for c in wallet_indices]
        state = {"wallet": w}
        if candidate_ids is not None:
            state["wallet_ids"] = [int(candidate_ids[c]) for c in w]
        for t in self.thresholds:
            cov = self.coverage[t]
            dc = np.zeros(self.n_draws, dtype=np.int16)
            for c in w:
                dc[cov[c]] += 1
            state[f"draw_cov_{t}"] = dc
            state[f"n_cov_{t}"] = int((dc > 0).sum())
        return state


# ==================================================================
# ParetoArchive
# ==================================================================
class ParetoArchive:
    def __init__(self, max_size=60, max_per_objective=3):
        self.max_size = max_size
        self.max_per_objective = max_per_objective
        self.solutions = []

    @staticmethod
    def _obj_from_state(ws):
        return {"cov_12": int(ws.get("n_cov_12", 0)),
                "cov_13": int(ws.get("n_cov_13", 0)),
                "cov_14": int(ws.get("n_cov_14", 0)),
                "cov_15": int(ws.get("n_cov_15", 0))}

    @staticmethod
    def _obj_tuple(obj):
        return (obj["cov_12"], obj["cov_13"], obj["cov_14"], obj["cov_15"])

    def _dominates(self, a, b):
        ge = all(a.get(k, 0) >= b.get(k, 0) for k in OBJECTIVE_KEYS)
        gt = any(a.get(k, 0) > b.get(k, 0) for k in OBJECTIVE_KEYS)
        return ge and gt

    def add(self, ws, candidate_ids=None):
        obj = self._obj_from_state(ws)
        obj_tuple = self._obj_tuple(obj)
        wallet_sorted = sorted(int(c) for c in ws["wallet"])
        w_ids_sorted = (sorted(int(candidate_ids[c]) for c in wallet_sorted)
                        if candidate_ids is not None else wallet_sorted)
        for sol in self.solutions:
            if self._dominates(sol["objectives"], obj):
                return False
        self.solutions = [s for s in self.solutions
                          if not self._dominates(obj, s["objectives"])]
        for sol in self.solutions:
            if sol["wallet_ids"] == w_ids_sorted:
                return False
        same_obj = [i for i, s in enumerate(self.solutions)
                    if self._obj_tuple(s["objectives"]) == obj_tuple]
        if len(same_obj) < self.max_per_objective:
            self.solutions.append({
                "wallet": wallet_sorted,
                "wallet_ids": w_ids_sorted,
                "objectives": obj})
        else:
            return False
        if len(self.solutions) > self.max_size:
            self.solutions = self.solutions[:self.max_size]
        return True

    def objective_tuples(self):
        return [self._obj_tuple(s["objectives"]) for s in self.solutions]


# ==================================================================
# AdaptiveController
# ==================================================================
class AdaptiveController:
    def __init__(self, operators, epsilon=0.12, min_explorations=2):
        self.operators = list(operators)
        self.n_ops = len(self.operators)
        self.min_explorations = min_explorations
        self.epsilon = epsilon
        self.counts = np.zeros(self.n_ops, dtype=np.int64)
        self.rewards = np.zeros(self.n_ops, dtype=np.float64)
        self.total_time = np.zeros(self.n_ops, dtype=np.float64)
        self.total_pulls = 0

    def select(self, rng):
        if self.min_explorations > 0:
            under = np.where(self.counts < self.min_explorations)[0]
            if len(under) > 0:
                return int(under[np.argmin(self.counts[under])])
        if self.total_pulls == 0:
            return int(rng.integers(0, self.n_ops))
        if rng.random() < self.epsilon:
            return int(rng.integers(0, self.n_ops))
        avg_r = self.rewards / np.maximum(self.counts, 1)
        avg_t = np.maximum(self.total_time / np.maximum(self.counts, 1), 1e-4)
        ucb = avg_r / avg_t + np.sqrt(
            2.0 * math.log(self.total_pulls + 1)
            / np.maximum(self.counts, 1))
        return int(np.argmax(ucb))

    def update(self, op_idx, reward, elapsed_sec=0.0):
        self.counts[op_idx] += 1
        self.rewards[op_idx] += float(reward)
        self.total_time[op_idx] += max(0.0, float(elapsed_sec))
        self.total_pulls += 1

    def stats(self):
        return {
            "operators": self.operators,
            "counts": self.counts.tolist(),
            "avg_reward": (self.rewards / np.maximum(self.counts, 1)).tolist(),
            "total_pulls": int(self.total_pulls)}


# ==================================================================
# Operadores
# ==================================================================
def operator_vns(ws, ce, shortlist, config, rng, candidate_ids=None):
    if not shortlist or not ws["wallet"]:
        return 0
    improvements = 0
    for _ in range(config.vns_iterations):
        if rng.random() < config.vns_shake_prob:
            wallet = ws["wallet"]
            wallet_set = set(wallet)
            pos = int(rng.integers(0, len(wallet)))
            old_c = wallet[pos]
            cand = int(shortlist[int(rng.integers(0, len(shortlist)))])
            if cand not in wallet_set:
                accepted, deltas = _evaluate_move(
                    ws, ce, [old_c], [cand], config)
                if accepted:
                    _commit_move(ws, ce, [old_c], [cand], deltas,
                                 wallet_updates=[(pos, cand)],
                                 candidate_ids=candidate_ids, verify=True)
                    improvements += 1

        wallet = ws["wallet"]
        wallet_set = set(wallet)
        found = False

        worst_pos = _find_worst_k(ws, ce, 1)[0]
        worst_c = wallet[worst_pos]
        for cand in shortlist[:50]:
            cand = int(cand)
            if cand in wallet_set:
                continue
            accepted, deltas = _evaluate_move(
                ws, ce, [worst_c], [cand], config)
            if accepted:
                _commit_move(ws, ce, [worst_c], [cand], deltas,
                             wallet_updates=[(worst_pos, cand)],
                             candidate_ids=candidate_ids, verify=True)
                improvements += 1
                found = True
                break
        if found:
            continue

        if config.vns_max_neighborhood >= 2 and len(wallet) >= 2:
            worst_positions = _find_worst_k(ws, ce, 2)
            c1, c2 = wallet[worst_positions[0]], wallet[worst_positions[1]]
            cands = [int(c) for c in shortlist[:50] if int(c) not in wallet_set]
            tested = 0
            for i in range(len(cands)):
                if tested >= 20:
                    break
                for j in range(i + 1, len(cands)):
                    if tested >= 20:
                        break
                    tested += 1
                    accepted, deltas = _evaluate_move(
                        ws, ce, [c1, c2], [cands[i], cands[j]], config)
                    if accepted:
                        _commit_move(
                            ws, ce, [c1, c2], [cands[i], cands[j]], deltas,
                            wallet_updates=[(worst_positions[0], cands[i]),
                                            (worst_positions[1], cands[j])],
                            candidate_ids=candidate_ids, verify=True)
                        improvements += 1
                        found = True
                        break
                if found:
                    break
    return improvements


def operator_lns(ws, ce, shortlist, config, rng, candidate_ids=None):
    if not shortlist or not ws["wallet"]:
        return 0
    improvements = 0
    n_jogos = len(ws["wallet"])
    k_destroy = min(config.lns_k_destroy, n_jogos)
    weights = ce.threshold_weights

    for _ in range(config.lns_iterations):
        snap_wallet = list(ws["wallet"])
        snap_dc = {t: ws[f"draw_cov_{t}"].copy() for t in ce.thresholds}
        snap_n = {t: ws[f"n_cov_{t}"] for t in ce.thresholds}
        old_obj = _wallet_objectives_tuple(ws)
        old_weighted = sum(float(snap_n.get(t, 0)) * float(weights.get(t, 1.0))
                           for t in ce.thresholds)

        def _restore():
            ws["wallet"][:] = snap_wallet
            for t in ce.thresholds:
                ws[f"draw_cov_{t}"][:] = snap_dc[t]
                ws[f"n_cov_{t}"] = snap_n[t]

        try:
            positions = rng.choice(n_jogos, size=k_destroy, replace=False)
            removed = [int(ws["wallet"][p]) for p in positions]
            best_attempt = None

            for attempt in range(config.lns_repair_attempts):
                _restore()
                for t in ce.thresholds:
                    cov = ce.coverage[t]
                    dc = ws[f"draw_cov_{t}"]
                    for c in removed:
                        dc[cov[c]] -= 1
                    ws[f"n_cov_{t}"] = int((dc > 0).sum())

                wallet_set = set(ws["wallet"]) - set(removed)
                local_shortlist = list(shortlist[:30])
                if attempt > 0:
                    rng.shuffle(local_shortlist)

                repair_ok = True
                used = set()
                for pos in positions:
                    best_cand = None
                    best_score = -1e18
                    for cand in local_shortlist:
                        cand = int(cand)
                        if cand in wallet_set or cand in used:
                            continue
                        score = 0.0
                        for t in ce.thresholds:
                            cov = ce.coverage[t]
                            dc = ws[f"draw_cov_{t}"]
                            gain = int((dc[cov[cand]] == 0).sum())
                            score += gain * float(weights.get(t, 1.0))
                        if score > best_score:
                            best_score = score
                            best_cand = cand
                    if best_cand is None:
                        repair_ok = False
                        break
                    ws["wallet"][pos] = best_cand
                    used.add(best_cand)
                    wallet_set.add(best_cand)
                    for t in ce.thresholds:
                        cov = ce.coverage[t]
                        ws[f"draw_cov_{t}"][cov[best_cand]] += 1

                if not repair_ok:
                    continue

                for t in ce.thresholds:
                    ws[f"n_cov_{t}"] = int((ws[f"draw_cov_{t}"] > 0).sum())

                deltas = {t: int(ws.get(f"n_cov_{t}", 0)) - int(snap_n.get(t, 0))
                          for t in ce.thresholds}

                if any(deltas.get(t, 0) < -getattr(config, f"max_loss_{t}")
                       for t in REQUIRED_THRESHOLDS):
                    continue

                new_weighted = sum(
                    float(ws.get(f"n_cov_{t}", 0)) * float(weights.get(t, 1.0))
                    for t in ce.thresholds)
                new_obj = _wallet_objectives_tuple(ws)
                is_dom = (_is_non_dominated_delta(deltas)
                          and new_obj != old_obj)
                is_better = new_weighted > old_weighted

                if is_dom or is_better:
                    score_tuple = (int(is_dom), new_weighted)
                    if best_attempt is None or score_tuple > best_attempt[0]:
                        best_attempt = (
                            score_tuple,
                            list(ws["wallet"]),
                            {t: ws[f"draw_cov_{t}"].copy() for t in ce.thresholds},
                            {t: ws[f"n_cov_{t}"] for t in ce.thresholds})

            if best_attempt is not None:
                _, best_w, best_dc, best_n = best_attempt
                if tuple(best_n.get(t, 0) for t in REQUIRED_THRESHOLDS) != old_obj:
                    ws["wallet"][:] = best_w
                    for t in ce.thresholds:
                        ws[f"draw_cov_{t}"][:] = best_dc[t]
                        ws[f"n_cov_{t}"] = best_n[t]
                    if candidate_ids is not None:
                        ws["wallet_ids"] = [int(candidate_ids[c])
                                            for c in ws["wallet"]]
                    improvements += 1
                else:
                    _restore()
            else:
                _restore()

            _verify_consistency(ws, ce, candidate_ids)
        except BaseException:
            _restore()
            raise
    return improvements


def operator_tabu(ws, ce, shortlist, config, rng,
                  global_best_objectives=None, pareto_objectives=None,
                  candidate_ids=None):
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

        # PURE evaluate — nenhuma mutação
        for pos in worst_positions:
            c = wallet[pos]
            for cand in shortlist[:15]:
                cand = int(cand)
                if cand in wallet_set:
                    continue
                is_tabu = cand in tabu
                accepted, deltas = _evaluate_move(
                    ws, ce, [c], [cand], config,
                    is_tabu=is_tabu,
                    aspiration_objectives=current_best,
                    pareto_objectives=pareto_objectives)
                if not accepted:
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

        # COMMIT UMA VEZ
        pos, old_c, new_c, deltas = best_move
        _commit_move(ws, ce, [old_c], [new_c], deltas,
                     wallet_updates=[(pos, new_c)],
                     candidate_ids=candidate_ids, verify=True)
        tabu.append(old_c)
        improvements += 1

        new_obj = _wallet_objectives_tuple(ws)
        if current_best is None or (
            all(a >= b for a, b in zip(new_obj, current_best))
            and any(a > b for a, b in zip(new_obj, current_best))):
            current_best = new_obj

    return improvements


def operator_annealing(ws, ce, shortlist, config, rng, candidate_ids=None):
    if not shortlist or not ws["wallet"]:
        return 0
    t0 = max(1.0, float(ce.n_draws) * 0.001)
    tf = t0 * 0.01
    improvements = 0
    n_iter = config.annealing_iterations
    sa_pool = shortlist[:30]
    if not sa_pool:
        return 0
    for it in range(n_iter):
        T = t0 * ((tf / t0) ** (it / max(1, n_iter - 1)))
        wallet = ws["wallet"]
        wallet_set = set(wallet)
        pos = int(rng.integers(0, len(wallet)))
        c = wallet[pos]
        cand = int(sa_pool[int(rng.integers(0, len(sa_pool)))])
        if cand in wallet_set:
            continue
        accepted, deltas = _evaluate_move(
            ws, ce, [c], [cand], config,
            allow_sa=True, temperature=T, rng=rng)
        if accepted:
            _commit_move(ws, ce, [c], [cand], deltas,
                         wallet_updates=[(pos, cand)],
                         candidate_ids=candidate_ids, verify=True)
            if _multiobjective_score(deltas, ce) > 0:
                improvements += 1
    return improvements


def operator_complementarity(ws, ce, shortlist, config, rng,
                              candidate_ids=None):
    if not shortlist or len(ws["wallet"]) < 2:
        return 0
    improvements = 0
    pool = shortlist[:20]
    if len(pool) < 2:
        return 0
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
            if tested >= 25:
                break
            for j in range(i + 1, len(pool)):
                if tested >= 25:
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
        _commit_move(
            ws, ce, [c1_old, c2_old], [cand1, cand2], best_deltas,
            wallet_updates=[(worst_pos[0], cand1), (worst_pos[1], cand2)],
            candidate_ids=candidate_ids, verify=True)
        improvements += 1
    return improvements


# ==================================================================
# Engine
# ==================================================================
class MC12AIEngine:
    def __init__(self, pool_games, config):
        self.pool_games = [tuple(sorted(int(x) for x in g)) for g in pool_games]
        self.pool_masks = np.array([numbers_to_mask(g) for g in self.pool_games],
                                    dtype=np.uint32)
        self.config = config
        self.pool_size = len(self.pool_games)
        if self.pool_size < config.n_jogos:
            raise ValueError(
                f"Pool ({self.pool_size}) < n_jogos ({config.n_jogos})")
        self.ce = None
        self.archive = ParetoArchive(
            max_size=config.pareto_max_size,
            max_per_objective=config.pareto_max_per_objective)
        self.controller = AdaptiveController(
            operators=["vns", "lns", "tabu", "annealing", "complementarity"],
            epsilon=config.mab_epsilon,
            min_explorations=config.mab_min_explorations)
        self.best_by_12 = None
        self.best_by_13 = None
        self.history = []
        self._rng = np.random.default_rng(config.seed_master)
        self.effective_train_draws = config.n_draws_treino
        self.initial_wallets = []

    def build_coverage(self):
        draws = _generate_train_draws(
            self.config.n_draws_treino,
            self.config.block_size,
            self.config.seed_master + 1000)
        self.effective_train_draws = len(draws)
        self.ce = CoverageEngine(self.pool_masks, draws)
        print(f"  [coverage] {len(draws)} draws × {self.pool_size} cands")

    def initialize_wallets(self):
        cov12 = self.ce.coverage[12]
        n_jogos = self.config.n_jogos
        self.initial_wallets = []
        for i in range(self.config.refinement_restarts):
            if i == 0:
                covered = np.zeros(self.ce.n_draws, dtype=bool)
                selected = []
                remaining = list(range(self.pool_size))
                for _ in range(n_jogos):
                    if not remaining:
                        break
                    gains = np.array([
                        int((cov12[c] & ~covered).sum())
                        for c in remaining])
                    best_pos = int(np.argmax(gains))
                    best_c = remaining[best_pos]
                    selected.append(best_c)
                    covered |= cov12[best_c]
                    remaining.pop(best_pos)
                w = selected
            else:
                rng_i = np.random.default_rng(
                    self.config.seed_master + 50_000 + i * 1000)
                perm = rng_i.permutation(self.pool_size)
                selected = []
                covered = np.zeros(self.ce.n_draws, dtype=bool)
                for c in perm:
                    if len(selected) >= n_jogos:
                        break
                    if int((cov12[c] & ~covered).sum()) > 0:
                        selected.append(int(c))
                        covered |= cov12[c]
                while len(selected) < n_jogos:
                    for c in perm:
                        if int(c) not in selected:
                            selected.append(int(c))
                            break
                w = selected[:n_jogos]
            self.initial_wallets.append({
                "wallet": list(w),
                "wallet_ids": list(w)})
        print(f"  [init] {len(self.initial_wallets)} carteira(s) inicial(is)")

    def _build_shortlist_hybrid(self, ws, rng):
        ce = self.ce
        wallet_set = set(ws["wallet"])
        n_total = self.config.candidate_shortlist
        q_12 = max(1, int(n_total * self.config.shortlist_quota_12))
        q_13 = max(1, int(n_total * self.config.shortlist_quota_13))
        q_high = max(1, int(n_total * self.config.shortlist_quota_high))

        w_12 = np.array([int((ce.coverage[12][c] & (ws["draw_cov_12"] == 0)).sum())
                          for c in range(self.pool_size)])
        w_13 = np.array([int((ce.coverage[13][c] & (ws["draw_cov_13"] == 0)).sum())
                          for c in range(self.pool_size)])
        w_14 = np.array([int((ce.coverage[14][c] & (ws["draw_cov_14"] == 0)).sum())
                          for c in range(self.pool_size)])
        w_15 = np.array([int((ce.coverage[15][c] & (ws["draw_cov_15"] == 0)).sum())
                          for c in range(self.pool_size)])

        weights = ce.threshold_weights
        w_high = w_14 * weights.get(14, 4.0) + w_15 * weights.get(15, 8.0)

        shortlist = []
        seen = set()

        def _fill(scores, quota):
            filled = 0
            order = np.argsort(-scores)
            for c in order:
                c = int(c)
                if c in wallet_set or c in seen:
                    continue
                if scores[c] <= 0:
                    break
                seen.add(c)
                shortlist.append(c)
                filled += 1
                if filled >= quota:
                    break
            return filled

        _fill(w_12, q_12)
        _fill(w_13, q_13)
        _fill(w_high, q_high)

        remaining = max(0, n_total - len(shortlist))
        if remaining > 0:
            for c in range(self.pool_size):
                if c in wallet_set or c in seen:
                    continue
                seen.add(c)
                shortlist.append(c)
                if len(shortlist) >= n_total:
                    break
        return shortlist[:n_total]

    def _run_operator(self, op, ws, shortlist):
        rng = self._rng
        if op == "vns":
            return operator_vns(ws, self.ce, shortlist, self.config, rng)
        if op == "lns":
            return operator_lns(ws, self.ce, shortlist, self.config, rng)
        if op == "tabu":
            gb = _wallet_objectives_tuple(self.best_by_12) if self.best_by_12 else None
            pareto = self.archive.objective_tuples()
            return operator_tabu(ws, self.ce, shortlist, self.config, rng,
                                 global_best_objectives=gb,
                                 pareto_objectives=pareto)
        if op == "annealing":
            return operator_annealing(ws, self.ce, shortlist, self.config, rng)
        if op == "complementarity":
            return operator_complementarity(ws, self.ce, shortlist, self.config, rng)
        return 0

    def _update_bests(self, ws):
        if (self.best_by_12 is None
                or ws["n_cov_12"] > self.best_by_12["n_cov_12"]
                or (ws["n_cov_12"] == self.best_by_12["n_cov_12"]
                    and _wallet_objectives_tuple(ws)
                    > _wallet_objectives_tuple(self.best_by_12))):
            self.best_by_12 = _copy_wallet_state(ws)
        if (self.best_by_13 is None
                or ws["n_cov_13"] > self.best_by_13["n_cov_13"]
                or (ws["n_cov_13"] == self.best_by_13["n_cov_13"]
                    and _wallet_objectives_tuple(ws)
                    > _wallet_objectives_tuple(self.best_by_13))):
            self.best_by_13 = _copy_wallet_state(ws)

    def optimize(self):
        for r, entry in enumerate(self.initial_wallets):
            w = entry["wallet"] if isinstance(entry, dict) else entry
            ws = self.ce.build_wallet_state(w)
            self.archive.add(ws)
            self._update_bests(ws)

            for round_i in range(self.config.max_global_iterations):
                op_idx = self.controller.select(self._rng)
                op = self.controller.operators[op_idx]
                shortlist = self._build_shortlist_hybrid(ws, self._rng)
                before_ws = _copy_wallet_state(ws)

                t0 = time.perf_counter()
                imp = self._run_operator(op, ws, shortlist)
                elapsed = time.perf_counter() - t0

                added = self.archive.add(ws)
                reward = (ws["n_cov_12"] - before_ws["n_cov_12"]) * 1.0 \
                         + (ws["n_cov_13"] - before_ws["n_cov_13"]) * 3.0 \
                         + (ws.get("n_cov_14", 0) - before_ws.get("n_cov_14", 0)) * 8.0 \
                         + (ws.get("n_cov_15", 0) - before_ws.get("n_cov_15", 0)) * 20.0 \
                         + (25.0 if added else 0.0)
                self.controller.update(op_idx, reward, elapsed_sec=elapsed)
                self._update_bests(ws)
                self.history.append({
                    "restart": r, "round": round_i, "op": op,
                    "improvements": int(imp),
                    "n_cov_12": int(ws["n_cov_12"]),
                    "n_cov_13": int(ws["n_cov_13"]),
                    "n_cov_14": int(ws.get("n_cov_14", 0)),
                    "n_cov_15": int(ws.get("n_cov_15", 0)),
                    "reward": float(reward)})

    def get_best_wallet(self):
        if self.best_by_13:
            return [self.pool_games[c] for c in self.best_by_13["wallet"]]
        if self.best_by_12:
            return [self.pool_games[c] for c in self.best_by_12["wallet"]]
        return []


# ==================================================================
# [A2] Integration — filtra em vez de lançar
# ==================================================================
class MC12AIIntegration:
    def __init__(self, universo, historico, config, origin_info=None):
        """
        universo: tuple/list de tuples (15,) — universo escolhido (A ou B)
        historico: set de tuples (15,) — jogos já sorteados
        config: AIConfig
        origin_info: dict opcional — {'source': 'csv'|'facilv30_globals',
                                       'path': str, 'modo': 'A'|'B'}
        """
        # Validação estrutural
        universo_normalized = tuple(sorted(
            tuple(sorted(int(x) for x in g)) for g in universo))

        for g in universo_normalized:
            if len(g) != 15:
                raise ValueError(f"Jogo do universo com {len(g)} dezenas: {g}")
            if len(set(g)) != 15:
                raise ValueError(f"Jogo com dezenas duplicadas: {g}")
            if not all(1 <= x <= 25 for x in g):
                raise ValueError(f"Dezena fora de [1,25]: {g}")

        self.universo = universo_normalized
        self.historico = set(historico)
        self.config = config

        # [A2] FILTRA em vez de lançar
        games_in_history = sum(1 for g in self.universo if g in self.historico)
        self.universo_limpo = tuple(g for g in self.universo
                                     if g not in self.historico)
        self.universo_games_set = set(self.universo_limpo)

        if games_in_history > 0:
            print(f"  [integration] {games_in_history} jogo(s) do universo "
                  f"filtrado(s) por já estarem no histórico")

        if len(self.universo_limpo) < config.n_jogos:
            raise ValueError(
                f"Universo limpo ({len(self.universo_limpo)}) < "
                f"n_jogos ({config.n_jogos}) após filtro histórico")

        # [N1] Rastreabilidade
        self.origin_info = origin_info or {
            "source": "unknown",
            "path": None,
            "modo": None,
        }
        self.origin = {
            "universo_total": len(self.universo),
            "universo_limpo": len(self.universo_limpo),
            "games_filtered_history": games_in_history,
            "historico_size": len(self.historico),
            "source": self.origin_info.get("source"),
            "path": self.origin_info.get("path"),
            "modo": self.origin_info.get("modo"),
        }

    def audit_origin(self):
        """[N1] Retorna dicionário com rastreabilidade completa."""
        return {
            "version": VERSION,
            "timestamp": datetime.now().isoformat(),
            "universo_total": len(self.universo),
            "universo_limpo": len(self.universo_limpo),
            "games_filtered_history": self.origin["games_filtered_history"],
            "historico_size": len(self.historico),
            "n_jogos_config": self.config.n_jogos,
            "n_candidatos_config": self.config.n_candidatos_inicial,
            "seed_master": self.config.seed_master,
            "source": self.origin["source"],
            "path": self.origin["path"],
            "modo": self.origin["modo"],
        }

    def gerar_candidatos(self, n_candidatos=None):
        n = n_candidatos or self.config.n_candidatos_inicial
        pool = list(self.universo_limpo)
        if len(pool) <= n:
            return tuple(pool)
        rng = np.random.default_rng(self.config.seed_master)
        idx = rng.choice(len(pool), size=n, replace=False)
        return tuple(pool[i] for i in sorted(idx))

    def validar(self, carteira):
        return validar_carteira(carteira, self.universo_limpo, self.historico)

    def executar(self, verbose=True):
        if verbose:
            print(f"\n{'='*70}")
            print(f"  {APP_NAME} v{VERSION} — Pipeline")
            print(f"{'='*70}")
            print(f"  Universo total: {len(self.universo)}")
            print(f"  Universo limpo: {len(self.universo_limpo)} "
                  f"({self.origin['games_filtered_history']} filtrados)")
            print(f"  Histórico: {len(self.historico)}")
            print(f"  n_jogos: {self.config.n_jogos}")
            print(f"  Source: {self.origin['source']}")

        candidatos = self.gerar_candidatos()
        if verbose:
            print(f"  [candidatos] {len(candidatos)} selecionados")

        if len(candidatos) < self.config.n_jogos:
            raise ValueError(
                f"Candidatos insuficientes: {len(candidatos)} < "
                f"{self.config.n_jogos}")

        engine = MC12AIEngine(candidatos, self.config)
        engine.build_coverage()
        engine.initialize_wallets()
        engine.optimize()
        carteira = engine.get_best_wallet()

        ok, relatorio = self.validar(carteira)
        if verbose:
            print(f"\n  [validação] {'✔ OK' if ok else '✘ FALHA'}")
            print(f"    aprovados: {relatorio['aprovados']}/{relatorio['n_jogos']}")
            if relatorio['bloqueados_historico']:
                print(f"    ⚠ bloqueados histórico: "
                      f"{relatorio['bloqueados_historico']}")
            if relatorio['fora_universo']:
                print(f"    ⚠ fora universo: {relatorio['fora_universo']}")
            if relatorio['duplicatas_internas']:
                print(f"    ⚠ duplicatas: {relatorio['duplicatas_internas']}")
            if relatorio['detalhes']:
                for d in relatorio['detalhes'][:5]:
                    print(f"      {d}")

        if not ok:
            raise RuntimeError("Carteira falhou validação final")

        return {
            'carteira': carteira,
            'engine': engine,
            'relatorio': relatorio,
            'candidatos': candidatos,
            'origin': self.audit_origin(),
        }

    def gerar_relatorio(self, resultado, output_dir="resultados_mc12_ai"):
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{ts}_{uuid.uuid4().hex[:8]}"

        carteira = resultado['carteira']
        engine = resultado['engine']
        rel = resultado['relatorio']

        meta = {
            "version": VERSION,
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "config": asdict(self.config),
            "origin": resultado.get('origin', self.audit_origin()),
        }

        carteira_json = []
        for g in carteira:
            mask = numbers_to_mask(g)
            h = hashlib.sha256(
                ','.join(str(x) for x in g).encode()).hexdigest()[:16]
            carteira_json.append({
                "dezenas": list(g),
                "mask": mask,
                "mask_hex": hex(mask),
                "hash": h,
            })

        payload = {
            "metadata": meta,
            "carteira": carteira_json,
            "validacao": rel,
            "engine_stats": {
                "controller": engine.controller.stats(),
                "best_by_12": engine.best_by_12,
                "best_by_13": engine.best_by_13,
                "archive_size": len(engine.archive.solutions),
                "effective_train_draws": engine.effective_train_draws,
                "history": engine.history,
            },
        }

        json_path = os.path.join(output_dir, f"mc12_ai_{run_id}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

        csv_path = os.path.join(output_dir, f"mc12_ai_{run_id}.csv")
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            w = csv.writer(f, delimiter=';')
            w.writerow(['jogo_id'] + [f'd{i:02d}' for i in range(1, 16)])
            for i, g in enumerate(carteira, 1):
                w.writerow([i] + list(g))

        return json_path, csv_path


# ==================================================================
# [A5] Teste retrospectivo — sem fallback
# ==================================================================
def teste_retrospectivo(
        csv_historico="resultados_lotofacil.csv",
        universo_modo="A",
        n_jogos=10,
        alvo_concurso=3859,
        output_dir="resultados_mc12_ai"):
    """Simula situação ANTERIOR ao concurso alvo.

    [A5] SEM fallback para universo aleatório. Se universo{modo}.csv não
    existir, levanta FileNotFoundError explícito.
    """
    print(f"\n{'='*70}")
    print(f"  TESTE RETROSPECTIVO — Concurso {alvo_concurso}")
    print(f"{'='*70}")

    historico_completo = carregar_historico_facilv30(csv_historico)
    if not historico_completo:
        raise ValueError("Histórico vazio")

    alvo = next((c for c in historico_completo
                 if c['concurso'] == alvo_concurso), None)
    if alvo is None:
        raise ValueError(f"Concurso {alvo_concurso} não encontrado")
    alvo_dezenas = set(alvo['dezenas'])

    historico_truncado = [c for c in historico_completo
                          if c['concurso'] < alvo_concurso]
    print(f"  [retrospectivo] histórico truncado: "
          f"{len(historico_truncado)} concursos")
    print(f"  [retrospectivo] alvo: concurso {alvo_concurso}")
    print(f"  [retrospectivo] dezenas: {sorted(alvo_dezenas)}")

    indice_hist = construir_indice_historico(historico_truncado)

    # [A5] Universo obrigatório — sem fallback
    universo_path = os.path.join(_HERE, f"universo{universo_modo}.csv")
    if not os.path.isfile(universo_path):
        raise FileNotFoundError(
            f"[A5] Universo {universo_modo} não disponível em {universo_path}. "
            f"Crie universo{universo_modo}.csv ou rode o Facilv30 para gerá-lo. "
            f"Fallback para universo aleatório está DESATIVADO por design.")
    universo = obter_universo(universo_modo)
    print(f"  [retrospectivo] universo {universo_modo}: {len(universo)} jogos")

    config = AIConfig(
        n_jogos=n_jogos,
        n_candidatos_inicial=min(500, len(universo)),
        n_draws_treino=30_000,
        seed_master=20261220)

    origin = {
        "source": "csv",
        "path": universo_path,
        "modo": universo_modo,
    }

    integration = MC12AIIntegration(universo, indice_hist, config, origin)
    resultado = integration.executar(verbose=True)
    carteira = resultado['carteira']

    # Hashes ANTES de comparar
    hashes_antes = []
    for g in carteira:
        h = hashlib.sha256(
            ','.join(str(x) for x in g).encode()).hexdigest()[:16]
        hashes_antes.append(h)
    print(f"\n  [hashes salvos ANTES da comparação]:")
    for i, (g, h) in enumerate(zip(carteira, hashes_antes), 1):
        print(f"    jogo {i:2d}: {sorted(g)} → {h}")

    print(f"\n  [COMPARAÇÃO COM RESULTADO REAL]")
    acertos_por_jogo = []
    for i, g in enumerate(carteira, 1):
        acertos = len(set(g) & alvo_dezenas)
        acertos_por_jogo.append(acertos)
        print(f"    jogo {i:2d}: {acertos}/15 acertos")

    from collections import Counter
    dist = Counter(acertos_por_jogo)
    print(f"\n  [DISTRIBUIÇÃO]")
    for k in sorted(dist.keys(), reverse=True):
        print(f"    {k} acertos: {dist[k]} jogo(s)")

    print(f"\n  [RESUMO]")
    print(f"    máximo: {max(acertos_por_jogo)}/15")
    print(f"    11+: {sum(1 for a in acertos_por_jogo if a >= 11)}")
    print(f"    12+: {sum(1 for a in acertos_por_jogo if a >= 12)}")
    print(f"    13+: {sum(1 for a in acertos_por_jogo if a >= 13)}")
    print(f"    14+: {sum(1 for a in acertos_por_jogo if a >= 14)}")
    print(f"    15:  {sum(1 for a in acertos_por_jogo if a == 15)}")

    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    retro_path = os.path.join(
        output_dir, f"retro_{alvo_concurso}_{ts}.json")

    retro_payload = {
        "tipo": "retrospectivo",
        "alvo_concurso": alvo_concurso,
        "alvo_dezenas": sorted(alvo_dezenas),
        "historico_ate": (historico_truncado[-1]['concurso']
                          if historico_truncado else None),
        "universo_modo": universo_modo,
        "universo_path": universo_path,
        "universo_size": len(universo),
        "carteira": [list(g) for g in carteira],
        "hashes_antes_comparacao": hashes_antes,
        "acertos_por_jogo": acertos_por_jogo,
        "distribuicao_acertos": dict(dist),
        "max_acerto": max(acertos_por_jogo),
    }
    with open(retro_path, 'w', encoding='utf-8') as f:
        json.dump(retro_payload, f, ensure_ascii=False, indent=2)

    print(f"\n  [SALVO] {retro_path}")
    return retro_payload


# ==================================================================
# [A6] Menu Facilv30 — tenta globals primeiro
# ==================================================================
def _try_universo_from_facilv30(modo):
    """[A6] Tenta obter universo dos globals do Facilv30."""
    if not _has_facilv30():
        return None
    fv = _FACILV30
    candidates = {
        "A": ('universo_A', 'universoA', 'UNIVERSO_A', 'universo_a',
              'pool_A', 'POOL_A'),
        "B": ('universo_B', 'universoB', 'UNIVERSO_B', 'universo_b',
              'pool_B', 'POOL_B'),
    }
    for attr in candidates.get(modo, []):
        if hasattr(fv, attr):
            val = getattr(fv, attr)
            if val and isinstance(val, (list, tuple, set)):
                # Normaliza
                result = []
                for g in val:
                    try:
                        nums = tuple(sorted(int(x) for x in g))
                        if len(nums) == 15 and len(set(nums)) == 15:
                            result.append(nums)
                    except (TypeError, ValueError):
                        continue
                if result:
                    return tuple(result), f"facilv30.{attr}"
    return None


def menu_standalone():
    while True:
        print("\n" + "=" * 60)
        print(f"       LOTOFÁCIL — {APP_NAME} v{VERSION}")
        print("=" * 60)
        print("1. Gerar carteira (universo A — CSV)")
        print("2. Gerar carteira (universo B — CSV)")
        print("3. Teste retrospectivo (concurso 3859)")
        print("4. Validar carteira manual")
        print("5. Status de integração com Facilv30")
        print("0. Sair")
        print("=" * 60)
        ch = input("Escolha: ").strip()

        if ch == '0':
            break
        elif ch in ('1', '2'):
            modo = "A" if ch == '1' else "B"
            try:
                # [A6] Tenta Facilv30 primeiro
                from_fv = _try_universo_from_facilv30(modo)
                if from_fv:
                    universo, source = from_fv
                    print(f"  [source] {source}")
                    origin_info = {"source": "facilv30_globals",
                                   "path": source, "modo": modo}
                else:
                    universo_path = os.path.join(_HERE, f"universo{modo}.csv")
                    universo = obter_universo(modo)
                    origin_info = {"source": "csv",
                                   "path": universo_path, "modo": modo}

                historico = carregar_historico_facilv30()
                hist_idx = construir_indice_historico(historico)
                n_j = int(input("Número de jogos [10]: ").strip() or "10")
                config = AIConfig(n_jogos=n_j, n_candidatos_inicial=500)
                integ = MC12AIIntegration(
                    universo, hist_idx, config, origin_info)
                res = integ.executar()
                print("\n  CARTEIRA GERADA:")
                for i, g in enumerate(res['carteira'], 1):
                    print(f"    {i:2d}. "
                          f"{' '.join(f'{d:02d}' for d in sorted(g))}")
                json_p, csv_p = integ.gerar_relatorio(res)
                print(f"\n  [JSON] {json_p}")
                print(f"  [CSV]  {csv_p}")
            except FileNotFoundError as e:
                print(f"  [ERRO] {e}")
            except Exception as e:
                print(f"  [ERRO] {e}")
        elif ch == '3':
            try:
                alvo = int(input("Concurso alvo [3859]: ").strip() or "3859")
                u_modo = input("Universo (A/B) [A]: ").strip().upper() or "A"
                n_j = int(input("Número de jogos [10]: ").strip() or "10")
                teste_retrospectivo(
                    alvo_concurso=alvo, universo_modo=u_modo, n_jogos=n_j)
            except Exception as e:
                print(f"  [ERRO] {e}")
        elif ch == '4':
            try:
                print("Digite os jogos (linha vazia para terminar):")
                carteira = []
                while True:
                    line = input().strip()
                    if not line:
                        break
                    nums = [int(x) for x in line.replace(',', ' ').split()
                            if x.strip().isdigit()]
                    if len(nums) == 15:
                        carteira.append(sorted(nums))
                if not carteira:
                    print("  Nenhum jogo fornecido.")
                    continue
                try:
                    universo = obter_universo("A")
                except FileNotFoundError:
                    print("  [AVISO] universoA.csv ausente. "
                          "Use um universo válido.")
                    continue
                historico = carregar_historico_facilv30()
                hist_idx = construir_indice_historico(historico)
                ok, rel = validar_carteira(carteira, universo, hist_idx)
                print(f"\n  {'✔ VÁLIDA' if ok else '✘ INVÁLIDA'}")
                print(f"  aprovados: {rel['aprovados']}/{rel['n_jogos']}")
                if rel['detalhes']:
                    for d in rel['detalhes'][:10]:
                        print(f"    {d}")
            except Exception as e:
                print(f"  [ERRO] {e}")
        elif ch == '5':
            if _has_facilv30():
                print(f"  ✔ Facilv30 detectado: {_FACILV30.__file__}")
                for modo in ('A', 'B'):
                    fv_res = _try_universo_from_facilv30(modo)
                    if fv_res:
                        universo, source = fv_res
                        print(f"  Universo {modo} via {source}: "
                              f"{len(universo)} jogos")
                    else:
                        csv_path = os.path.join(_HERE, f"universo{modo}.csv")
                        if os.path.isfile(csv_path):
                            print(f"  Universo {modo} via CSV: {csv_path}")
                        else:
                            print(f"  Universo {modo} NÃO disponível")
            else:
                print("  ✘ Facilv30 NÃO encontrado no PYTHONPATH")
        else:
            print("  Opção inválida.")
        input("\nENTER...")


def menu_facilv30_integration():
    """Hook para ser chamado pelo menu do facilv30.

    Uso no facilv30.py:
        from mc12_ai_integration import menu_facilv30_integration
        # ...
        elif opcao == 'X':
            menu_facilv30_integration()
    """
    print("\n" + "=" * 60)
    print(f"  {APP_NAME} v{VERSION} — Integração Facilv30")
    print("=" * 60)

    historico = None
    if _has_facilv30():
        fv = _FACILV30
        print(f"  Facilv30: {fv.__file__}")
        if hasattr(fv, 'load_all_contests'):
            try:
                historico = fv.load_all_contests()
                print(f"  [facilv30] {len(historico)} concursos "
                      f"via load_all_contests")
            except Exception as e:
                print(f"  [AVISO] load_all_contests: {e}")
    else:
        print("  Facilv30 não detectado — usando carregamento standalone")

    if historico is None:
        try:
            historico = carregar_historico_facilv30()
        except Exception as e:
            print(f"  [ERRO] {e}")
            return

    hist_idx = construir_indice_historico(historico)

    print("\n  1. Gerar carteira (universo A)")
    print("  2. Gerar carteira (universo B)")
    print("  3. Teste retrospectivo 3859")
    print("  0. Voltar")
    ch = input("  Escolha: ").strip()

    if ch == '0':
        return
    elif ch in ('1', '2'):
        modo = "A" if ch == '1' else "B"
        try:
            from_fv = _try_universo_from_facilv30(modo)
            if from_fv:
                universo, source = from_fv
                print(f"  [source] {source}")
                origin_info = {"source": "facilv30_globals",
                               "path": source, "modo": modo}
            else:
                universo_path = os.path.join(_HERE, f"universo{modo}.csv")
                universo = obter_universo(modo)
                origin_info = {"source": "csv",
                               "path": universo_path, "modo": modo}
            n_j = int(input("  Número de jogos [10]: ").strip() or "10")
            config = AIConfig(n_jogos=n_j, n_candidatos_inicial=500)
            integ = MC12AIIntegration(
                universo, hist_idx, config, origin_info)
            res = integ.executar()
            print("\n  CARTEIRA:")
            for i, g in enumerate(res['carteira'], 1):
                print(f"    {i:2d}. "
                      f"{' '.join(f'{d:02d}' for d in sorted(g))}")
            json_p, csv_p = integ.gerar_relatorio(res)
            print(f"  [JSON] {json_p}")
            print(f"  [CSV]  {csv_p}")
        except Exception as e:
            print(f"  [ERRO] {e}")
    elif ch == '3':
        try:
            alvo = int(input("  Alvo [3859]: ").strip() or "3859")
            u_modo = input("  Universo (A/B) [A]: ").strip().upper() or "A"
            teste_retrospectivo(alvo_concurso=alvo, universo_modo=u_modo)
        except Exception as e:
            print(f"  [ERRO] {e}")


# ==================================================================
# Main
# ==================================================================
def main():
    parser = argparse.ArgumentParser(description=f"{APP_NAME} v{VERSION}")
    parser.add_argument('--menu', action='store_true')
    parser.add_argument('--universo', choices=['A', 'B'], default='A')
    parser.add_argument('--n-jogos', type=int, default=10)
    parser.add_argument('--n-candidatos', type=int, default=500)
    parser.add_argument('--n-draws', type=int, default=30_000)
    parser.add_argument('--seed', type=int, default=20261220)
    parser.add_argument('--retro', action='store_true',
                        help="Teste retrospectivo")
    parser.add_argument('--alvo', type=int, default=3859)
    args = parser.parse_args()

    if args.retro:
        teste_retrospectivo(
            alvo_concurso=args.alvo,
            universo_modo=args.universo,
            n_jogos=args.n_jogos)
        return

    if args.menu:
        menu_standalone()
        return

    # Pipeline padrão
    try:
        from_fv = _try_universo_from_facilv30(args.universo)
        if from_fv:
            universo, source = from_fv
            print(f"  [source] {source}")
            origin_info = {"source": "facilv30_globals",
                           "path": source, "modo": args.universo}
        else:
            universo_path = os.path.join(
                _HERE, f"universo{args.universo}.csv")
            universo = obter_universo(args.universo)
            origin_info = {"source": "csv",
                           "path": universo_path, "modo": args.universo}
    except FileNotFoundError as e:
        print(f"  [ERRO] {e}")
        print(f"  Crie universo{args.universo}.csv ou use --menu")
        return

    try:
        historico = carregar_historico_facilv30()
    except FileNotFoundError as e:
        print(f"  [ERRO] {e}")
        return

    hist_idx = construir_indice_historico(historico)

    config = AIConfig(
        n_jogos=args.n_jogos,
        n_candidatos_inicial=args.n_candidatos,
        n_draws_treino=args.n_draws,
        seed_master=args.seed)

    integ = MC12AIIntegration(universo, hist_idx, config, origin_info)
    res = integ.executar()

    print("\n" + "=" * 60)
    print("  CARTEIRA FINAL")
    print("=" * 60)
    for i, g in enumerate(res['carteira'], 1):
        print(f"  {i:2d}. {' '.join(f'{d:02d}' for d in sorted(g))}")

    json_p, csv_p = integ.gerar_relatorio(res)
    print(f"\n  [JSON] {json_p}")
    print(f"  [CSV]  {csv_p}")


if __name__ == "__main__":
    main()

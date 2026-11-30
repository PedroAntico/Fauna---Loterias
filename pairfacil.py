#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PAIRFACIL — Gerador experimental de carteiras da Lotofácil
Versão 2.0.0

Independente de facilv40.py. Não importa nem altera esse projeto.

Implementa:
  1) Cobertura adaptativa de pares com ganho marginal decrescente.
  2) Cobertura complementar de ternos.
  3) Componente de simulação de sorteios uniformes para avaliar a carteira.
  4) Busca de pesos em validação cronológica, com teste final separado.
  5) Comparação com carteiras aleatórias do mesmo universo candidato.
  6) Relatórios CSV/JSON e auditoria dos dados.

IMPORTANTE:
- A Lotofácil é tratada como sorteio uniforme de 15 dezenas entre 25.
- A simulação não prevê dezenas futuras nem cria vantagem sobre uma aposta
  individual. Ela compara a cobertura conjunta de carteiras.
- O script não calcula ROI real sem valores efetivamente pagos por concurso.
- O ajuste de pesos usa validação histórica; o bloco final de teste não participa
  da escolha dos pesos.
- Resultados históricos não tornam uma combinação mais provável no próximo sorteio.

Uso:
    python pairfacil.py
    python pairfacil.py --csv resultados_lotofacil.csv
    python pairfacil.py --seed 20261130

Dependências:
    pip install numpy

Formato de dados aceito:
    Concurso;Data;Bola1;Bola2;...;Bola15
ou
    concurso,data,d1,d2,...,d15
ou linhas contendo o número do concurso, data opcional e 15 dezenas.

O arquivo CSV deve ficar na mesma pasta do script, salvo se for informado
um caminho completo.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


VERSION = "2.0.0"
N_NUMBERS = 25
N_DRAWN = 15
N_PAIRS_PER_GAME = math.comb(15, 2)       # 105
N_TRIPLES_PER_GAME = math.comb(15, 3)     # 455
DEFAULT_CSV = "resultados_lotofacil.csv"


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------

@dataclass
class Contest:
    number: int
    date: str
    numbers: Tuple[int, ...]


def _detect_delimiter(sample: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=";,|\t")
        return dialect.delimiter
    except Exception:
        # Fallback simples para arquivos comuns da Caixa.
        counts = {d: sample.count(d) for d in (";", ",", "\t", "|")}
        return max(counts, key=counts.get) if max(counts.values()) else ";"


def _parse_date_token(token: str) -> bool:
    token = token.strip()
    if not token:
        return False
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            datetime.strptime(token, fmt)
            return True
        except ValueError:
            pass
    return False


def _ints_in_row(row: Sequence[str]) -> List[int]:
    out = []
    for cell in row:
        s = str(cell).strip()
        if not s:
            continue
        try:
            # Aceita "01", "1.0" e campos numéricos sem separador de milhar.
            x = float(s.replace(",", "."))
            if x.is_integer():
                out.append(int(x))
        except Exception:
            continue
    return out


def load_contests(csv_path: str, verbose: bool = True) -> List[Contest]:
    path = Path(csv_path).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo histórico não encontrado: {path}\n"
            f"Coloque {DEFAULT_CSV} na pasta do pairfacil.py ou informe --csv."
        )

    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    if not raw.strip():
        raise ValueError("O arquivo CSV está vazio.")

    delimiter = _detect_delimiter(raw[:5000])
    rows = list(csv.reader(raw.splitlines(), delimiter=delimiter))
    if not rows:
        raise ValueError("Nenhuma linha encontrada no CSV.")

    header = rows[0]
    header_norm = [str(x).strip().lower() for x in header]
    header_text = " ".join(header_norm)
    has_header = any(w in header_text for w in
                     ("concurso", "data", "bola", "dezena", "d1", "numero"))

    # Quando o cabeçalho identifica explicitamente as colunas das dezenas,
    # usa essas colunas e ignora arrecadação, rateios e demais números extras.
    number_columns = []
    if has_header:
        for j, name in enumerate(header_norm):
            compact = re.sub(r"[^a-z0-9]", "", name)
            if ("bola" in compact or
                ("dezena" in compact and any(ch.isdigit() for ch in compact)) or
                re.fullmatch(r"d0?\d{1,2}", compact) or
                re.fullmatch(r"numero0?\d{1,2}", compact)):
                number_columns.append(j)

    data_rows = rows[1:] if has_header else rows
    contests: List[Contest] = []
    rejected = Counter()
    seen: Dict[int, Tuple[int, ...]] = {}

    for line_no, row in enumerate(data_rows, start=2 if has_header else 1):
        if not row or not any(str(x).strip() for x in row):
            continue

        # Concurso: primeiro campo numérico inteiro da linha.
        number = None
        number_idx = None
        for j, cell in enumerate(row):
            s = str(cell).strip()
            try:
                val = float(s)
                if val.is_integer() and val > 0:
                    number = int(val)
                    number_idx = j
                    break
            except Exception:
                continue

        if number is None:
            rejected["sem_concurso"] += 1
            continue

        # Data opcional.
        date = ""
        for cell in row:
            if _parse_date_token(str(cell)):
                date = str(cell).strip()
                break

        # Coleta números entre 1 e 25, excluindo o número do concurso.
        # O concurso costuma ser muito maior que 25, mas a exclusão explícita
        # evita ambiguidades em históricos antigos.
        values = []
        if len(number_columns) == 15 and max(number_columns) < len(row):
            source_cells = [row[j] for j in number_columns]
        else:
            source_cells = [cell for j, cell in enumerate(row) if j != number_idx]

        for cell in source_cells:
            s = str(cell).strip()
            if not s:
                continue
            try:
                x = float(s.replace(",", "."))
                if x.is_integer() and 1 <= int(x) <= 25:
                    values.append(int(x))
            except Exception:
                continue

        # Fallback para CSVs sem colunas de dezenas identificáveis no cabeçalho:
        # usa as últimas 15 dezenas válidas da linha.
        if len(values) < 15:
            rejected["menos_de_15_dezenas"] += 1
            continue
        nums = tuple(sorted(values[-15:]))

        if len(set(nums)) != 15 or any(x < 1 or x > 25 for x in nums):
            rejected["dezenas_invalidas"] += 1
            continue

        if number in seen:
            if seen[number] != nums:
                raise ValueError(
                    f"Concurso {number} aparece com resultados divergentes "
                    f"(linha {line_no}). Corrija o CSV antes de continuar."
                )
            rejected["duplicata_identica"] += 1
            continue

        seen[number] = nums
        contests.append(Contest(number, date, nums))

    contests.sort(key=lambda c: c.number)

    if len(contests) < 30:
        raise ValueError(
            f"Histórico insuficiente: apenas {len(contests)} concursos válidos. "
            "Use pelo menos 30; para calibração confiável, prefira centenas."
        )

    gaps = [
        contests[i].number - contests[i - 1].number
        for i in range(1, len(contests))
        if contests[i].number - contests[i - 1].number > 1
    ]

    if verbose:
        print("\n📚 AUDITORIA DO HISTÓRICO")
        print(f"Arquivo       : {path}")
        print(f"Delimitador   : {repr(delimiter)}")
        print(f"Concursos     : {len(contests):,}")
        print(f"Primeiro      : {contests[0].number} {contests[0].date}")
        print(f"Último        : {contests[-1].number} {contests[-1].date}")
        print(f"Gaps          : {len(gaps)}")
        if gaps:
            print(f"Maior gap     : {max(gaps) - 1} concurso(s) ausente(s)")
        print(f"Rejeições     : {dict(rejected) if rejected else 'nenhuma'}")
        print("Validação     : 15 dezenas distintas, no intervalo 1–25, por concurso")

    return contests


def contests_to_matrix(contests: Sequence[Contest]) -> np.ndarray:
    """Matriz binária (n_concursos, 25)."""
    mat = np.zeros((len(contests), N_NUMBERS), dtype=np.uint8)
    for i, c in enumerate(contests):
        mat[i, np.asarray(c.numbers, dtype=int) - 1] = 1
    return mat


# ---------------------------------------------------------------------------
# Universo de candidatos
# ---------------------------------------------------------------------------

def parse_number_list(prompt: str) -> List[int]:
    raw = input(prompt).strip()
    if not raw:
        return []
    try:
        vals = sorted(set(int(x) for x in raw.replace(",", " ").split()))
    except ValueError:
        raise ValueError("Digite dezenas inteiras separadas por espaço.")
    if any(x < 1 or x > 25 for x in vals):
        raise ValueError("As dezenas devem estar entre 1 e 25.")
    return vals


def generate_candidate_pool(
    n_candidates: int = 10000,
    seed: int = 42,
    fixed: Sequence[int] = (),
    excluded: Sequence[int] = (),
    max_attempt_factor: int = 100,
) -> np.ndarray:
    fixed_set = set(int(x) for x in fixed)
    excluded_set = set(int(x) for x in excluded)

    if fixed_set & excluded_set:
        raise ValueError("Uma dezena não pode ser fixa e excluída ao mesmo tempo.")
    if len(fixed_set) > 15:
        raise ValueError("Não é possível fixar mais de 15 dezenas.")
    if len(excluded_set) > 10:
        raise ValueError("Não é possível excluir mais de 10 dezenas.")
    available = sorted(set(range(1, 26)) - excluded_set)
    if len(available) < 15:
        raise ValueError("As exclusões deixam menos de 15 dezenas disponíveis.")

    rng = np.random.default_rng(seed)
    fixed_arr = np.array(sorted(fixed_set), dtype=np.uint8)
    free = np.array([x for x in available if x not in fixed_set], dtype=np.uint8)
    need = 15 - len(fixed_arr)

    pool = set()
    attempts = 0
    max_attempts = max(n_candidates * max_attempt_factor, 10000)

    while len(pool) < n_candidates and attempts < max_attempts:
        batch_n = min(max(1000, (n_candidates - len(pool)) * 3), 50000)
        attempts += batch_n
        if need:
            picks = np.argsort(rng.random((batch_n, len(free))), axis=1)[:, :need]
            batch = np.sort(free[picks], axis=1)
            if len(fixed_arr):
                batch = np.concatenate(
                    [np.tile(fixed_arr, (batch_n, 1)), batch], axis=1
                )
                batch.sort(axis=1)
        else:
            batch = np.tile(fixed_arr, (batch_n, 1))

        for row in batch:
            pool.add(tuple(int(x) for x in row))
            if len(pool) >= n_candidates:
                break

    if len(pool) < min(n_candidates, 100):
        raise RuntimeError(
            f"Não foi possível gerar candidatos suficientes ({len(pool)})."
        )

    arr = np.asarray(sorted(pool), dtype=np.uint8)
    if len(arr) > n_candidates:
        idx = rng.choice(len(arr), size=n_candidates, replace=False)
        arr = arr[np.sort(idx)]

    print(f"\n🎯 UNIVERSO CANDIDATO")
    print(f"Solicitados : {n_candidates:,}")
    print(f"Obtidos     : {len(arr):,}")
    print(f"Fixas       : {sorted(fixed_set) if fixed_set else 'nenhuma'}")
    print(f"Excluídas   : {sorted(excluded_set) if excluded_set else 'nenhuma'}")
    print(f"Tentativas  : {attempts:,}")
    return arr


# ---------------------------------------------------------------------------
# Índices combinatórios e métricas da carteira
# ---------------------------------------------------------------------------

PAIR_LIST = list(itertools.combinations(range(N_NUMBERS), 2))
TRIPLE_LIST = list(itertools.combinations(range(N_NUMBERS), 3))
PAIR_INDEX = {p: i for i, p in enumerate(PAIR_LIST)}
TRIPLE_INDEX = {t: i for i, t in enumerate(TRIPLE_LIST)}


def candidate_feature_ids(pool: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Retorna índices de pares (n,105) e ternos (n,455) para cada candidato."""
    pair_ids = np.empty((len(pool), N_PAIRS_PER_GAME), dtype=np.uint16)
    triple_ids = np.empty((len(pool), N_TRIPLES_PER_GAME), dtype=np.uint16)

    for i, game in enumerate(pool):
        z = [int(x) - 1 for x in game]
        pair_ids[i] = [PAIR_INDEX[p] for p in itertools.combinations(z, 2)]
        triple_ids[i] = [TRIPLE_INDEX[t] for t in itertools.combinations(z, 3)]

    return pair_ids, triple_ids


def coverage_summary(portfolio: np.ndarray) -> dict:
    pair_counts = Counter()
    triple_counts = Counter()
    for game in portfolio:
        z = [int(x) for x in game]
        pair_counts.update(itertools.combinations(z, 2))
        triple_counts.update(itertools.combinations(z, 3))

    def concentration(counts: Counter, total_possible: int) -> dict:
        if not counts:
            return {"distinct": 0, "repeat_rate": 0.0, "max_count": 0,
                    "entropy": 0.0, "gini_observed": 0.0}
        vals = np.asarray(list(counts.values()), dtype=float)
        probs = vals / vals.sum()
        entropy = float(-(probs * np.log(probs)).sum())
        max_entropy = math.log(len(vals)) if len(vals) > 1 else 1.0
        sorted_v = np.sort(vals)
        n = len(sorted_v)
        gini = float(
            (2 * np.sum((np.arange(1, n + 1)) * sorted_v) /
             (n * np.sum(sorted_v))) - (n + 1) / n
        ) if np.sum(sorted_v) else 0.0
        total_slots = len(portfolio) * (
            N_PAIRS_PER_GAME if total_possible == math.comb(25, 2)
            else N_TRIPLES_PER_GAME
        )
        return {
            "distinct": len(counts),
            "repeat_rate": float(1.0 - len(counts) / total_slots),
            "max_count": int(vals.max()),
            "entropy": entropy,
            "normalized_entropy": float(entropy / max_entropy) if max_entropy else 0.0,
            "gini_observed": gini,
        }

    return {
        "n_games": int(len(portfolio)),
        "distinct_pairs": len(pair_counts),
        "pair_repetitions": int(len(portfolio) * N_PAIRS_PER_GAME - len(pair_counts)),
        "max_pair_frequency": max(pair_counts.values()) if pair_counts else 0,
        "pair_frequency_distribution": dict(sorted(Counter(pair_counts.values()).items())),
        "distinct_triples": len(triple_counts),
        "triple_repetitions": int(len(portfolio) * N_TRIPLES_PER_GAME - len(triple_counts)),
        "max_triple_frequency": max(triple_counts.values()) if triple_counts else 0,
        "triple_frequency_distribution": dict(sorted(Counter(triple_counts.values()).items())),
        "pair_concentration": concentration(pair_counts, math.comb(25, 2)),
        "triple_concentration": concentration(triple_counts, math.comb(25, 3)),
        "pairs": [{"pair": list(k), "count": int(v)}
                  for k, v in pair_counts.most_common()],
        "triples": [{"triple": list(k), "count": int(v)}
                    for k, v in triple_counts.most_common()],
    }


# ---------------------------------------------------------------------------
# Simulação de sorteios
# ---------------------------------------------------------------------------

def simulate_draws(n_sim: int, seed: int) -> np.ndarray:
    """Matriz binária (n_sim,25), cada linha contém exatamente 15 uns."""
    if n_sim < 100:
        raise ValueError("Use pelo menos 100 sorteios simulados.")
    rng = np.random.default_rng(seed)
    out = np.zeros((n_sim, N_NUMBERS), dtype=np.uint8)
    for i in range(n_sim):
        chosen = rng.choice(N_NUMBERS, size=N_DRAWN, replace=False)
        out[i, chosen] = 1
    return out


# Utilidade crescente, mas não confundida com prêmio ou ROI.
# A função só define uma preferência de engenharia para a simulação.
SIM_UTILITY = np.asarray(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16],
    dtype=np.float32
)


def candidate_hit_matrix(pool: np.ndarray, sim_draws_matrix: np.ndarray) -> np.ndarray:
    """
    Acertos de cada candidato em cada sorteio simulado.
    Shape: (n_candidates, n_sim).
    """
    candidate_binary = np.zeros((len(pool), N_NUMBERS), dtype=np.int16)
    candidate_binary[np.arange(len(pool))[:, None], pool.astype(int) - 1] = 1
    draw_binary = sim_draws_matrix.astype(np.int16).T
    return candidate_binary @ draw_binary


def evaluate_portfolio(
    portfolio: np.ndarray,
    draws_matrix: np.ndarray,
) -> dict:
    if len(portfolio) == 0:
        raise ValueError("Carteira vazia.")
    game_binary = np.zeros((len(portfolio), N_NUMBERS), dtype=np.int16)
    game_binary[np.arange(len(portfolio))[:, None],
                portfolio.astype(int) - 1] = 1
    hits = game_binary @ draws_matrix.astype(np.int16).T
    best = hits.max(axis=0)
    result = {
        "n_draws": int(draws_matrix.shape[0]),
        "n_games": int(len(portfolio)),
        "mean_best_hits": float(best.mean()),
        "median_best_hits": float(np.median(best)),
        "best_hits_distribution": {
            str(k): int(np.sum(best == k))
            for k in range(0, 16) if np.any(best == k)
        },
    }
    for threshold in range(11, 16):
        result[f"p_at_least_{threshold}"] = float(np.mean(best >= threshold))
    result["at_least_11_count"] = int(np.sum(best >= 11))
    result["at_least_12_count"] = int(np.sum(best >= 12))
    result["at_least_13_count"] = int(np.sum(best >= 13))
    result["at_least_14_count"] = int(np.sum(best >= 14))
    result["at_least_15_count"] = int(np.sum(best >= 15))
    return result


def validation_score(metrics: dict) -> float:
    """
    Escore pré-definido para escolher pesos.
    Prioriza 11+ e dá peso progressivamente maior às faixas raras.
    Não é ROI nem probabilidade de lucro.
    """
    return (
        0.35 * metrics["p_at_least_11"] +
        0.25 * metrics["p_at_least_12"] +
        0.20 * metrics["p_at_least_13"] +
        0.15 * metrics["p_at_least_14"] +
        0.05 * metrics["p_at_least_15"]
    )


# ---------------------------------------------------------------------------
# Adaptive Pair + Triple + Simulation
# ---------------------------------------------------------------------------


def bootstrap_mean_ci(values: Sequence[float], seed: int = 1234,
                       repetitions: int = 5000) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        means[i] = rng.choice(arr, size=arr.size, replace=True).mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def paired_sign_permutation_pvalue(differences: Sequence[float], seed: int = 4321,
                                   repetitions: int = 10000) -> float:
    d = np.asarray(differences, dtype=float)
    if d.size == 0:
        return 1.0
    observed = abs(float(d.mean()))
    rng = np.random.default_rng(seed)
    extreme, done = 0, 0
    while done < repetitions:
        n = min(500, repetitions - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n, d.size))
        extreme += int(np.sum(np.abs((signs * d).mean(axis=1)) >= observed))
        done += n
    return float((extreme + 1) / (repetitions + 1))


def paired_comparison_report(a: Sequence[float], b: Sequence[float],
                             seed: int = 1234) -> dict:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.size == 0 or x.size != y.size:
        raise ValueError("Teste pareado exige vetores não vazios de mesmo tamanho.")
    diff = x - y
    lo, hi = bootstrap_mean_ci(diff, seed)
    return {
        "pair_mean": float(x.mean()), "random_mean": float(y.mean()),
        "mean_difference": float(diff.mean()), "ci95_difference": [lo, hi],
        "permutation_p_two_sided": paired_sign_permutation_pvalue(diff, seed + 1),
        "n_contests": int(x.size),
    }


def evaluate_portfolio_per_contest(portfolio: np.ndarray,
                                   draws_matrix: np.ndarray) -> np.ndarray:
    game_binary = np.zeros((len(portfolio), N_NUMBERS), dtype=np.int16)
    game_binary[np.arange(len(portfolio))[:, None],
                portfolio.astype(int) - 1] = 1
    return (game_binary @ draws_matrix.astype(np.int16).T).max(axis=0).astype(float)

@dataclass(frozen=True)
class Weights:
    pair: float
    triple: float
    simulation: float

    def validate(self) -> None:
        vals = (self.pair, self.triple, self.simulation)
        if any(x < 0 or x > 1 for x in vals):
            raise ValueError("Pesos devem estar entre 0 e 1.")
        if not math.isclose(sum(vals), 1.0, abs_tol=1e-6):
            raise ValueError(f"Os pesos devem somar 1.0; soma atual={sum(vals):.6f}")


class PairFacilGenerator:
    def __init__(
        self,
        pool: np.ndarray,
        pair_ids: np.ndarray,
        triple_ids: np.ndarray,
        sim_hits: np.ndarray,
        weights: Weights,
        n_games: int = 5,
        seed: int = 42,
        diversity_weight: float = 0.10,
        overlap_reference: float = 9.0,
    ):
        weights.validate()
        if not 0.0 <= diversity_weight <= 0.50:
            raise ValueError("diversity_weight deve estar entre 0 e 0.50.")
        if not 0.0 <= overlap_reference <= 15.0:
            raise ValueError("overlap_reference deve estar entre 0 e 15.")
        if len(pool) < n_games:
            raise ValueError("Universo candidato menor que o tamanho da carteira.")
        self.pool = pool
        self.pair_ids = pair_ids
        self.triple_ids = triple_ids
        self.sim_hits = sim_hits
        self.weights = weights
        self.n_games = n_games
        self.seed = seed
        self.diversity_weight = float(diversity_weight)
        self.overlap_reference = float(overlap_reference)

    @staticmethod
    def _marginal_gain(counts: np.ndarray) -> np.ndarray:
        """
        Ganho marginal logarítmico:
        c=0 -> log(2); c=1 -> log(3/2); c=2 -> log(4/3), etc.
        Favorece elementos ainda pouco cobertos.
        """
        c = counts.astype(np.float32)
        return np.log((c + 2.0) / (c + 1.0)) / math.log(2.0)

    def generate(self, verbose: bool = True) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        n = len(self.pool)
        pair_counts = np.zeros(math.comb(25, 2), dtype=np.uint16)
        triple_counts = np.zeros(math.comb(25, 3), dtype=np.uint16)
        selected: List[int] = []
        available = np.ones(n, dtype=bool)

        # Melhor pontuação de acertos da carteira atual em cada sorteio simulado.
        best_sim_hits = np.zeros(self.sim_hits.shape[1], dtype=np.int16)
        best_sim_utility = SIM_UTILITY[best_sim_hits]

        for step in range(self.n_games):
            pair_gain = self._marginal_gain(pair_counts)[self.pair_ids].mean(axis=1)
            triple_gain = self._marginal_gain(triple_counts)[self.triple_ids].mean(axis=1)

            # Ganho simulado incremental: melhoria no melhor resultado da carteira.
            # Processa em blocos para não criar matrizes temporárias enormes
            # em celulares/Termux. sim_hits já ocupa n_candidatos x n_sim.
            sim_gain = np.empty(n, dtype=np.float32)
            batch_size = 256
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                candidate_best = np.maximum(
                    self.sim_hits[start:end],
                    best_sim_hits[np.newaxis, :]
                )
                sim_gain[start:end] = (
                    SIM_UTILITY[candidate_best] -
                    best_sim_utility[np.newaxis, :]
                ).mean(axis=1) / float(SIM_UTILITY[-1])

            # Componentes estão normalizados em escala aproximadamente 0–1.
            score = (
                self.weights.pair * pair_gain +
                self.weights.triple * triple_gain +
                self.weights.simulation * sim_gain
            )

            # Penalidade suave para sobreposição média acima de 9 dezenas.
            # 9 é a sobreposição esperada entre dois jogos uniformes 15/25.
            if selected and self.diversity_weight > 0:
                chosen_games = self.pool[np.asarray(selected, dtype=int)]
                overlap = (
                    (self.pool[:, None, :] == chosen_games[None, :, :])
                    .sum(axis=2).mean(axis=1)
                )
                penalty = np.maximum(0.0, overlap - self.overlap_reference) / max(
                    1.0, 15.0 - self.overlap_reference
                )
                score -= self.diversity_weight * penalty

            score[~available] = -np.inf

            # Desempate aleatório minúsculo e determinístico pela seed.
            score += rng.random(n) * 1e-10
            chosen = int(np.argmax(score))
            if not np.isfinite(score[chosen]):
                raise RuntimeError("Não há candidatos disponíveis para completar a carteira.")

            selected.append(chosen)
            available[chosen] = False
            pair_counts[self.pair_ids[chosen]] += 1
            triple_counts[self.triple_ids[chosen]] += 1

            best_sim_hits = np.maximum(best_sim_hits, self.sim_hits[chosen])
            best_sim_utility = SIM_UTILITY[best_sim_hits]

            if verbose:
                print(
                    f"  Jogo {step + 1}/{self.n_games}: candidato {chosen + 1:,} "
                    f"| score={score[chosen]:.6f} "
                    f"| pares novos={int(np.sum(pair_counts > 0))} "
                    f"| ternos novos={int(np.sum(triple_counts > 0))}"
                )

        return self.pool[np.asarray(selected, dtype=int)].copy()


# ---------------------------------------------------------------------------
# Baselines e teste de pesos
# ---------------------------------------------------------------------------

def random_portfolio(pool: np.ndarray, n_games: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.choice(len(pool), size=n_games, replace=False)
    return pool[idx].copy()


def evaluate_random_baseline(
    pool: np.ndarray,
    n_games: int,
    draws_matrix: np.ndarray,
    n_reps: int = 500,
    seed: int = 123,
) -> dict:
    if n_reps < 30:
        raise ValueError("Use pelo menos 30 carteiras aleatórias.")
    rng = np.random.default_rng(seed)
    n_draws = draws_matrix.shape[0]
    accum = {"mean_best_hits": np.zeros(n_draws, dtype=float)}
    accum.update({f"p_at_least_{t}": np.zeros(n_draws, dtype=float)
                  for t in range(11, 16)})
    portfolio_rows = []
    draw_t = draws_matrix.astype(np.int16).T
    for _ in range(n_reps):
        p = random_portfolio(pool, n_games, rng)
        game_binary = np.zeros((len(p), N_NUMBERS), dtype=np.int16)
        game_binary[np.arange(len(p))[:, None], p.astype(int) - 1] = 1
        best = (game_binary @ draw_t).max(axis=0)
        accum["mean_best_hits"] += best / n_reps
        for t in range(11, 16):
            accum[f"p_at_least_{t}"] += (best >= t) / n_reps
        portfolio_rows.append({
            "mean_best_hits": float(best.mean()),
            **{f"p_at_least_{t}": float(np.mean(best >= t)) for t in range(11, 16)}
        })
    result = {}
    for key, per_contest in accum.items():
        vals = np.asarray([r[key] for r in portfolio_rows], dtype=float)
        result[key] = {
            "mean": float(per_contest.mean()),
            "sd_between_portfolios": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()), "max": float(vals.max()),
            "per_contest": per_contest.tolist(),
        }
    result["n_random_portfolios"] = int(n_reps)
    return result

def make_weight_grid(step: float = 0.25) -> List[Weights]:
    if not 0 < step <= 1:
        raise ValueError("Passo de pesos deve estar entre 0 e 1.")
    values = np.round(np.arange(0.0, 1.0 + step / 2, step), 6)
    grid = []
    for wp in values:
        for wt in values:
            ws = round(1.0 - float(wp) - float(wt), 6)
            if ws < -1e-8:
                continue
            if ws < -1e-8 or ws > 1 + 1e-8:
                continue
            grid.append(Weights(float(wp), float(wt), max(0.0, ws)))
    # Remove duplicatas numéricas.
    uniq = {}
    for w in grid:
        uniq[(round(w.pair, 6), round(w.triple, 6), round(w.simulation, 6))] = w
    return list(uniq.values())


def chronological_split(
    contests: Sequence[Contest],
    test_fraction: float = 0.20,
    validation_fraction: float = 0.20,
) -> Tuple[List[Contest], List[Contest], List[Contest]]:
    n = len(contests)
    n_test = max(1, int(round(n * test_fraction)))
    n_val = max(1, int(round(n * validation_fraction)))
    n_train = n - n_test - n_val
    if n_train < 100:
        raise ValueError(
            "Histórico insuficiente para separar treino/validação/teste "
            "com pelo menos 100 concursos no treino."
        )
    return (
        list(contests[:n_train]),
        list(contests[n_train:n_train + n_val]),
        list(contests[n_train + n_val:]),
    )


def tune_weights(
    pool: np.ndarray,
    pair_ids: np.ndarray,
    triple_ids: np.ndarray,
    sim_hits: np.ndarray,
    validation_draws: np.ndarray,
    n_games: int,
    seed: int = 42,
    step: float = 0.25,
) -> Tuple[Weights, List[dict]]:
    grid = make_weight_grid(step)
    n_folds = min(4, max(2, validation_draws.shape[0] // 25))
    folds = [x for x in np.array_split(validation_draws, n_folds) if len(x)]
    if len(folds) < 2:
        raise ValueError("Validação curta demais para múltiplas janelas temporais.")
    results = []
    print(f"\\n🧪 CALIBRAÇÃO TEMPORAL: {len(grid)} pesos x {len(folds)} janelas")
    for i, w in enumerate(grid, start=1):
        fold_rows = []
        for fi, fold in enumerate(folds, start=1):
            gen = PairFacilGenerator(
                pool, pair_ids, triple_ids, sim_hits, w,
                n_games=n_games, seed=seed + i * 100 + fi
            )
            portfolio = gen.generate(verbose=False)
            m = evaluate_portfolio(portfolio, fold)
            fold_rows.append({
                "fold": fi, "n": int(len(fold)), "score": validation_score(m),
                "mean_best_hits": m["mean_best_hits"],
                **{f"p_at_least_{t}": m[f"p_at_least_{t}"] for t in range(11, 16)}
            })
        score_values = np.asarray([r["score"] for r in fold_rows])
        total_n = sum(r["n"] for r in fold_rows)
        aggregate = {}
        for key in ["mean_best_hits"] + [f"p_at_least_{t}" for t in range(11, 16)]:
            aggregate[key] = float(sum(r[key] * r["n"] for r in fold_rows) / total_n)
        results.append({
            "pair_weight": w.pair, "triple_weight": w.triple,
            "simulation_weight": w.simulation,
            "validation_score": float(score_values.mean()),
            "validation_score_sd": float(score_values.std(ddof=1)) if len(score_values) > 1 else 0.0,
            "metrics": aggregate, "folds": fold_rows,
        })
        print(
            f"  {i:>3}/{len(grid)} P={w.pair:.2f} T={w.triple:.2f} "
            f"S={w.simulation:.2f} | score={score_values.mean():.6f} "
            f"±{score_values.std(ddof=1):.6f} | P(11+)={aggregate['p_at_least_11']:.4f}"
        )
    results.sort(key=lambda r: (
        r["validation_score"], -r["validation_score_sd"],
        r["metrics"]["mean_best_hits"]
    ), reverse=True)
    best = Weights(results[0]["pair_weight"], results[0]["triple_weight"],
                   results[0]["simulation_weight"])
    print(f"\\n🏆 PESOS SELECIONADOS: P={best.pair:.2f} T={best.triple:.2f} S={best.simulation:.2f}")
    print("Escolha baseada em várias janelas de validação; teste final permanece separado.")
    return best, results

def print_metrics(title: str, metrics: dict) -> None:
    print(f"\n📊 {title}")
    print(f"Concursos avaliados       : {metrics['n_draws']:,}")
    print(f"Jogos por carteira        : {metrics['n_games']}")
    print(f"Média do melhor resultado: {metrics['mean_best_hits']:.4f}")
    print(f"Mediana do melhor resultado: {metrics['median_best_hits']:.1f}")
    for k in range(11, 16):
        print(
            f"P(pelo menos um jogo com {k:2d} acertos): "
            f"{metrics[f'p_at_least_{k}']:.4%} "
            f"({metrics[f'at_least_{k}_count']:,}/{metrics['n_draws']:,})"
        )
    print(f"Distribuição do melhor resultado: {metrics['best_hits_distribution']}")


def print_coverage(coverage: dict) -> None:
    print("\n🧩 COBERTURA COMBINATÓRIA")
    print(
        f"Pares distintos: {coverage['distinct_pairs']:,} / 300 "
        f"| repetições: {coverage['pair_repetitions']:,} "
        f"| frequência máxima: {coverage['max_pair_frequency']}"
    )
    print(
        f"Ternos distintos: {coverage['distinct_triples']:,} / 2.300 "
        f"| repetições: {coverage['triple_repetitions']:,} "
        f"| frequência máxima: {coverage['max_triple_frequency']}"
    )
    print(f"Distribuição de frequência dos pares: {coverage['pair_frequency_distribution']}")
    print(f"Distribuição de frequência dos ternos: {coverage['triple_frequency_distribution']}")


def save_outputs(
    portfolio: np.ndarray,
    weights: Weights,
    metrics: Optional[dict],
    coverage: dict,
    prefix: str = "pairfacil",
    extra: Optional[dict] = None,
) -> Tuple[Path, Path]:
    base = Path(__file__).resolve().parent
    csv_path = base / f"{prefix}_carteira.csv"
    json_path = base / f"{prefix}_relatorio.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["jogo"] + [f"d{i}" for i in range(1, 16)])
        for i, game in enumerate(portfolio, start=1):
            writer.writerow([i] + [int(x) for x in game])

    report = {
        "script": "pairfacil.py",
        "version": VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "weights": {
            "pair": weights.pair,
            "triple": weights.triple,
            "simulation": weights.simulation,
        },
        "portfolio": portfolio.astype(int).tolist(),
        "metrics": metrics,
        "coverage": coverage,
        "extra": extra or {},
        "statistical_warning": (
            "Cobertura e simulação não tornam uma combinação individual mais provável. "
            "Métricas históricas são descritivas e podem variar por acaso."
        ),
    }
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return csv_path, json_path


def compare_with_random(
    portfolio_metrics: dict,
    baseline: dict,
) -> None:
    print("\n⚖️ COMPARAÇÃO COM CARTEIRAS ALEATÓRIAS")
    print(
        f"{'Métrica':<22} {'PairFacil':>12} "
        f"{'Aleatório μ':>12} {'DP entre carteiras':>18}"
    )
    print("-" * 68)
    keys = [
        ("média melhor acerto", "mean_best_hits"),
        ("P(11+)", "p_at_least_11"),
        ("P(12+)", "p_at_least_12"),
        ("P(13+)", "p_at_least_13"),
        ("P(14+)", "p_at_least_14"),
        ("P(15)", "p_at_least_15"),
    ]
    for label, key in keys:
        print(
            f"{label:<22} {portfolio_metrics[key]:>12.5f} "
            f"{baseline[key]['mean']:>12.5f} "
            f"{baseline[key]['sd_between_portfolios']:>18.5f}"
        )
    print(
        "\nNota: o desvio é entre carteiras aleatórias, não um intervalo "
        "de confiança formal da vantagem do algoritmo."
    )


# ---------------------------------------------------------------------------
# Fluxos principais
# ---------------------------------------------------------------------------

def run_generation(
    pool: np.ndarray,
    pair_ids: np.ndarray,
    triple_ids: np.ndarray,
    n_games: int,
    weights: Weights,
    n_sim: int,
    seed: int,
    contests_test: Optional[Sequence[Contest]] = None,
    n_random: int = 100,
) -> np.ndarray:
    print("\n🎲 Preparando sorteios simulados uniformes...")
    sim = simulate_draws(n_sim, seed + 1000)
    sim_hits = candidate_hit_matrix(pool, sim)

    generator = PairFacilGenerator(
        pool, pair_ids, triple_ids, sim_hits,
        weights, n_games=n_games, seed=seed
    )
    portfolio = generator.generate(verbose=True)
    print("\n🎟️ CARTEIRA GERADA")
    for i, game in enumerate(portfolio, start=1):
        print(f"Jogo {i}: " + " ".join(f"{int(x):02d}" for x in game))

    coverage = coverage_summary(portfolio)
    print_coverage(coverage)

    sim_metrics = evaluate_portfolio(portfolio, sim)
    print_metrics("DESEMPENHO NOS SORTEIOS SIMULADOS", sim_metrics)

    extra = {"simulation_seed": seed + 1000, "n_simulations": n_sim}
    if contests_test:
        test_mat = contests_to_matrix(contests_test)
        historical_metrics = evaluate_portfolio(portfolio, test_mat)
        print_metrics("TESTE HISTÓRICO CRONOLÓGICO (NÃO USADO NA GERAÇÃO)", historical_metrics)
        baseline = evaluate_random_baseline(
            pool, n_games, test_mat, n_reps=n_random, seed=seed + 2000
        )
        compare_with_random(historical_metrics, baseline)
        pair_best = evaluate_portfolio_per_contest(portfolio, test_mat)
        paired = {}
        for threshold in range(11, 16):
            paired[f"p_at_least_{threshold}"] = paired_comparison_report(
                (pair_best >= threshold).astype(float),
                baseline[f"p_at_least_{threshold}"]["per_contest"],
                seed + threshold
            )
        paired["mean_best_hits"] = paired_comparison_report(
            pair_best, baseline["mean_best_hits"]["per_contest"], seed + 99
        )
        extra["paired_tests"] = paired
        print("\\n📐 TESTES PAREADOS — diferença PairFacil menos aleatório")
        for key, r in paired.items():
            print(f"  {key}: Δ={r['mean_difference']:+.5f} "
                  f"| IC95% [{r['ci95_difference'][0]:+.5f}, {r['ci95_difference'][1]:+.5f}] "
                  f"| p={r['permutation_p_two_sided']:.5f}")
        extra["historical_test"] = historical_metrics
        extra["random_baseline"] = baseline

    csv_path, json_path = save_outputs(
        portfolio, weights, sim_metrics, coverage,
        extra=extra
    )
    print(f"\n💾 Arquivos salvos:\n  {csv_path}\n  {json_path}")
    return portfolio


def run_weight_calibration(
    contests: Sequence[Contest],
    pool: np.ndarray,
    pair_ids: np.ndarray,
    triple_ids: np.ndarray,
    n_games: int,
    n_sim: int,
    seed: int,
    grid_step: float,
    n_random: int,
) -> None:
    train, validation, test = chronological_split(contests)
    print("\n🧭 DIVISÃO CRONOLÓGICA")
    print(
        f"Treino: {len(train)} concursos "
        f"({train[0].number}–{train[-1].number})"
    )
    print(
        f"Validação: {len(validation)} concursos "
        f"({validation[0].number}–{validation[-1].number})"
    )
    print(
        f"Teste final: {len(test)} concursos "
        f"({test[0].number}–{test[-1].number})"
    )
    print(
        "O treino é reservado para contexto e auditoria; a busca escolhe pesos "
        "na validação. O bloco de teste final fica intocado até a avaliação final."
    )

    # Sorteios simulados uniformes são usados como componente de engenharia,
    # não como amostra de resultados históricos.
    sim = simulate_draws(n_sim, seed + 3000)
    sim_hits = candidate_hit_matrix(pool, sim)
    validation_matrix = contests_to_matrix(validation)
    test_matrix = contests_to_matrix(test)

    best_weights, grid_results = tune_weights(
        pool, pair_ids, triple_ids, sim_hits, validation_matrix,
        n_games=n_games, seed=seed, step=grid_step
    )

    # Avalia no teste final uma única vez com os pesos escolhidos na validação.
    print("\n🔒 AVALIAÇÃO FINAL — PESOS CONGELADOS")
    final_portfolio = PairFacilGenerator(
        pool, pair_ids, triple_ids, sim_hits,
        best_weights, n_games=n_games, seed=seed + 999
    ).generate(verbose=False)

    print("\nCarteira escolhida:")
    for i, game in enumerate(final_portfolio, start=1):
        print(f"Jogo {i}: " + " ".join(f"{int(x):02d}" for x in game))

    final_metrics = evaluate_portfolio(final_portfolio, test_matrix)
    print_metrics("TESTE FINAL FORA DA AMOSTRA", final_metrics)

    baseline = evaluate_random_baseline(
        pool, n_games, test_matrix, n_reps=n_random, seed=seed + 4000
    )
    compare_with_random(final_metrics, baseline)
    final_best = evaluate_portfolio_per_contest(final_portfolio, test_matrix)
    paired = {}
    for threshold in range(11, 16):
        paired[f"p_at_least_{threshold}"] = paired_comparison_report(
            (final_best >= threshold).astype(float),
            baseline[f"p_at_least_{threshold}"]["per_contest"],
            seed + threshold
        )
    paired["mean_best_hits"] = paired_comparison_report(
        final_best, baseline["mean_best_hits"]["per_contest"], seed + 99
    )
    print("\\n📐 TESTES PAREADOS — diferença PairFacil menos aleatório")
    for key, r in paired.items():
        print(f"  {key}: Δ={r['mean_difference']:+.5f} "
              f"| IC95% [{r['ci95_difference'][0]:+.5f}, {r['ci95_difference'][1]:+.5f}] "
              f"| p={r['permutation_p_two_sided']:.5f}")

    coverage = coverage_summary(final_portfolio)
    print_coverage(coverage)

    # Ranking de todos os pesos na validação.
    print("\n🏁 TOP 10 PESOS NA VALIDAÇÃO")
    for rank, row in enumerate(grid_results[:10], start=1):
        print(
            f"{rank:2d}. P={row['pair_weight']:.2f} "
            f"T={row['triple_weight']:.2f} "
            f"S={row['simulation_weight']:.2f} "
            f"| score={row['validation_score']:.6f} "
            f"| P(11+)={row['metrics']['p_at_least_11']:.4f} "
            f"| média={row['metrics']['mean_best_hits']:.4f}"
        )

    # Registra todos os pesos testados, não apenas o vencedor.
    out = Path(__file__).resolve().parent / "pairfacil_calibracao.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([
            "peso_pares", "peso_ternos", "peso_simulacao",
            "score_validacao", "p11_validacao", "p12_validacao",
            "p13_validacao", "p14_validacao", "p15_validacao",
            "media_melhor_acerto"
        ])
        for row in grid_results:
            m = row["metrics"]
            writer.writerow([
                row["pair_weight"], row["triple_weight"],
                row["simulation_weight"], row["validation_score"],
                m["p_at_least_11"], m["p_at_least_12"],
                m["p_at_least_13"], m["p_at_least_14"],
                m["p_at_least_15"], m["mean_best_hits"]
            ])

    csv_path, json_path = save_outputs(
        final_portfolio, best_weights, final_metrics, coverage,
        prefix="pairfacil_calibrado",
        extra={
            "validation_best_score": grid_results[0]["validation_score"],
            "validation_best_metrics": grid_results[0]["metrics"],
            "test_metrics": final_metrics,
            "random_baseline_test": baseline,
            "paired_tests": paired,
            "n_grid": len(grid_results),
            "chronological_split": {
                "train_first": train[0].number,
                "train_last": train[-1].number,
                "validation_first": validation[0].number,
                "validation_last": validation[-1].number,
                "test_first": test[0].number,
                "test_last": test[-1].number,
            },
            "weights_grid": [
                {
                    "pair": r["pair_weight"],
                    "triple": r["triple_weight"],
                    "simulation": r["simulation_weight"],
                    "validation_score": r["validation_score"],
                    "validation_metrics": r["metrics"],
                } for r in grid_results
            ],
        }
    )
    print(f"\n💾 Calibração salva: {out}")
    print(f"💾 Carteira: {csv_path}")
    print(f"💾 Relatório: {json_path}")

    print(
        "\n⚠️ INTERPRETAÇÃO: se o PairFacil superar carteiras aleatórias no teste, "
        "isso é evidência sobre esta amostra e este desenho. Não prova vantagem "
        "permanente nem ROI positivo. Para ROI real, é necessário incorporar "
        "os rateios/prêmios pagos em cada concurso e o custo efetivo das apostas."
    )


# ---------------------------------------------------------------------------
# CLI / Menu
# ---------------------------------------------------------------------------

def ask_int(prompt: str, default: int, minimum: int, maximum: int) -> int:
    raw = input(f"{prompt} [{default}]: ").strip()
    value = default if not raw else int(raw)
    if not minimum <= value <= maximum:
        raise ValueError(f"Valor deve estar entre {minimum} e {maximum}.")
    return value


def ask_weights() -> Weights:
    print("\nPesos devem somar 1.00.")
    p = float(input("Peso dos pares [0.50]: ").strip() or "0.50")
    t = float(input("Peso dos ternos [0.25]: ").strip() or "0.25")
    s = float(input("Peso da simulação [0.25]: ").strip() or "0.25")
    w = Weights(p, t, s)
    w.validate()
    return w


def main() -> int:
    parser = argparse.ArgumentParser(description="PAIRFACIL — gerador de carteiras Lotofácil")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Caminho do histórico CSV")
    parser.add_argument("--seed", type=int, default=20261130, help="Semente aleatória")
    args = parser.parse_args()

    print("=" * 76)
    print(f"PAIRFACIL v{VERSION} — GERADOR ADAPTATIVO DE CARTEIRAS")
    print("=" * 76)
    print("Pares adaptativos + ternos + simulação + diversidade + validação temporal")
    print("Sem promessa de previsão: cada combinação individual continua equiprovável.")
    print("NOTA: com 1 jogo, qualquer combinação tem 105 pares e 455 ternos;")
    print("cobertura de pares/ternos só diferencia carteiras com 2 ou mais jogos.")

    try:
        contests = load_contests(args.csv, verbose=True)
    except Exception as exc:
        print(f"\n❌ ERRO AO CARREGAR HISTÓRICO: {type(exc).__name__}: {exc}")
        return 2

    print("\nMenu:")
    print("1. Gerar carteira com pesos informados")
    print("2. Encontrar pesos e avaliar no teste cronológico")
    print("3. Gerar carteira com pesos padrão (0.50 / 0.25 / 0.25)")
    print("0. Sair")

    while True:
        try:
            choice = input("\nEscolha: ").strip()
            if choice == "0":
                print("Encerrado.")
                return 0

            if choice not in {"1", "2", "3"}:
                print("Opção inválida.")
                continue

            n_games = ask_int("Quantidade de jogos", 5, 1, 100)
            n_candidates = ask_int("Quantidade de candidatos", 10000, max(100, n_games), 100000)
            n_sim = ask_int("Sorteios simulados", 3000, 100, 100000)
            n_random = ask_int("Carteiras aleatórias para comparação", 100, 10, 5000)

            fixed = parse_number_list("Dezenas fixas (ENTER = nenhuma): ")
            excluded = parse_number_list("Dezenas excluídas (ENTER = nenhuma): ")
            if set(fixed) & set(excluded):
                raise ValueError("Há dezenas simultaneamente fixas e excluídas.")

            pool = generate_candidate_pool(
                n_candidates=n_candidates,
                seed=args.seed,
                fixed=fixed,
                excluded=excluded,
            )
            print("\nCalculando índices de pares e ternos...")
            t0 = time.time()
            pair_ids, triple_ids = candidate_feature_ids(pool)
            print(f"Índices prontos em {time.time() - t0:.2f}s.")

            if choice == "1":
                weights = ask_weights()
                # Teste histórico usa apenas os 20% finais; não é usado para gerar.
                test_n = max(1, int(round(len(contests) * 0.20)))
                test_contests = contests[-test_n:]
                run_generation(
                    pool, pair_ids, triple_ids, n_games, weights,
                    n_sim, args.seed, contests_test=test_contests,
                    n_random=n_random
                )

            elif choice == "2":
                step = float(input("Passo da grade de pesos [0.25]: ").strip() or "0.25")
                if step not in (0.1, 0.2, 0.25, 0.5, 1.0):
                    print("Passo incomum; será aceito, mas a grade pode ficar grande.")
                run_weight_calibration(
                    contests, pool, pair_ids, triple_ids,
                    n_games, n_sim, args.seed, step, n_random
                )

            elif choice == "3":
                weights = Weights(0.50, 0.25, 0.25)
                run_generation(
                    pool, pair_ids, triple_ids, n_games, weights,
                    n_sim, args.seed, contests_test=contests[-max(1, len(contests)//5):],
                    n_random=n_random
                )

        except KeyboardInterrupt:
            print("\nInterrompido pelo usuário.")
            return 130
        except Exception as exc:
            print(f"\n❌ ERRO: {type(exc).__name__}: {exc}")
            print("Ajuste os parâmetros/dados e tente novamente.")


if __name__ == "__main__":
    raise SystemExit(main())

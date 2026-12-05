#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LAB EXACT COVERAGE — Laboratório independente de carteiras Lotofácil.

Não altera facilv40.py, pairfacil.py ou labfacil.py.

Métodos de seleção:
  random              carteira aleatória do mesmo pool
  pair                cobertura gulosa clássica de pares
  pair_adaptive       cobertura de pares com ganho marginal decrescente
  joint               pares + ternos + exposição de dezenas
  exact_coverage      cobertura gulosa dos sorteios possíveis com >=11 acertos,
                      calculada exatamente quando o pool é pequeno; para pools
                      grandes usa amostra comum de sorteios e identifica isso
                      explicitamente no relatório.

Avaliação final:
  enumera TODAS as C(25,15)=3.268.760 combinações possíveis em blocos e mede
  distribuição do máximo de acertos da carteira, P(max >= 11..15), média de
  jogos com 11+, 12+, ... e sobreposição interna.

Filtro histórico:
  rejeita somente uma combinação idêntica a qualquer concurso histórico.
  Não rejeita jogos que tenham 14 ou menos dezenas em comum com resultados
  anteriores. O filtro é uma restrição operacional, não uma vantagem preditiva.

Dependências: Python 3.10+ e NumPy.
Uso:
  python lab_exact_coverage.py --csv resultados_lotofacil.csv --games 5 10
  python lab_exact_coverage.py --universe AB --pool-size 5000 --games 5 10
  python lab_exact_coverage.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

try:
    import numpy as np
except ImportError:
    print("ERRO: NumPy não encontrado. Instale com: pip install numpy", file=sys.stderr)
    raise


N_NUMBERS = 25
GAME_SIZE = 15
TOTAL_OUTCOMES = math.comb(N_NUMBERS, GAME_SIZE)
PAIR_COUNT = math.comb(N_NUMBERS, 2)
TRIPLE_COUNT = math.comb(N_NUMBERS, 3)


def game_to_mask(game: Sequence[int]) -> int:
    """Converte dezenas 1..25 em máscara inteira."""
    mask = 0
    for n in game:
        if not 1 <= int(n) <= 25:
            raise ValueError(f"Dezena fora de 1..25: {n}")
        mask |= 1 << (int(n) - 1)
    return mask


def mask_to_game(mask: int) -> tuple[int, ...]:
    return tuple(i + 1 for i in range(25) if (mask >> i) & 1)


def normalize_game(values: Iterable[int]) -> tuple[int, ...]:
    g = tuple(sorted(int(x) for x in values))
    if len(g) != 15 or len(set(g)) != 15 or g[0] < 1 or g[-1] > 25:
        raise ValueError(f"Jogo inválido: {g}")
    return g


def load_history(path: str | Path) -> list[tuple[int, ...]]:
    """Lê CSV histórico com delimitador ; ou , e 15 colunas de dezenas."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Arquivo histórico não encontrado: {p}")
    rows: list[tuple[int, ...]] = []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delimiter = ";" if sample.count(";") >= sample.count(",") else ","
        reader = csv.reader(f, delimiter=delimiter)
        header = next(reader, None)
        if not header:
            raise ValueError("CSV histórico vazio.")
        for line_no, row in enumerate(reader, start=2):
            if not row or all(not x.strip() for x in row):
                continue
            nums: list[int] = []
            # Formato conhecido: Concurso;Data;bola 1...bola 15.
            # Fallback: extrai inteiros e usa os últimos 15 campos numéricos.
            for token in row:
                t = token.strip()
                if t.isdigit():
                    nums.append(int(t))
            if len(nums) < 15:
                raise ValueError(f"Linha {line_no}: menos de 15 dezenas numéricas.")
            game = normalize_game(nums[-15:])
            rows.append(game)
    if not rows:
        raise ValueError("Nenhum concurso válido foi carregado.")
    return rows


def historical_filter(pool: Iterable[Sequence[int]],
                      history: Sequence[Sequence[int]]) -> tuple[list[tuple[int, ...]], dict]:
    """Remove duplicatas e jogos idênticos a qualquer resultado histórico."""
    hist = {tuple(sorted(map(int, g))) for g in history}
    accepted: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    duplicate_pool = 0
    historical_excluded = 0
    invalid = 0
    max_intersection = 0
    for raw in pool:
        try:
            g = normalize_game(raw)
        except Exception:
            invalid += 1
            continue
        if g in seen:
            duplicate_pool += 1
            continue
        seen.add(g)
        if g in hist:
            historical_excluded += 1
            continue
        accepted.append(g)
        if hist:
            # Auditoria: maior interseção com qualquer concurso histórico.
            m = max(len(set(g).intersection(h)) for h in hist)
            max_intersection = max(max_intersection, m)
    audit = {
        "candidates_seen": len(seen) + duplicate_pool + invalid,
        "historical_contests_checked": len(history),
        "historical_unique_combinations": len(hist),
        "historical_exact_exclusions": historical_excluded,
        "duplicate_candidates": duplicate_pool,
        "invalid_candidates": invalid,
        "remaining_candidates": len(accepted),
        "max_intersection_accepted_vs_history": max_intersection,
        "rule": "reject only exact 15/15 historical duplicates",
    }
    if max_intersection > 14:
        raise AssertionError("Falha no filtro: jogo aceito repetiu resultado histórico.")
    return accepted, audit


def sample_universe_files(paths: Sequence[str | Path], limit: int,
                          seed: int) -> tuple[list[tuple[int, ...]], dict]:
    """Reservoir sampling em fluxo: lê universos grandes sem carregá-los na RAM."""
    rng = random.Random(seed)
    reservoir: list[tuple[int, ...]] = []
    seen = 0
    for path in paths:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Universo não encontrado: {p}")
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            sample = f.read(4096)
            f.seek(0)
            delim = ";" if sample.count(";") > sample.count(",") else ","
            reader = csv.reader(f, delimiter=delim)
            header = next(reader, None)
            if not header:
                raise ValueError(f"Universo vazio: {p}")
            for line_no, row in enumerate(reader, start=2):
                if len(row) < 16:
                    raise ValueError(f"{p}:{line_no}: esperado ID + 15 dezenas.")
                try:
                    game = normalize_game(int(x) for x in row[-15:])
                except Exception as exc:
                    raise ValueError(f"{p}:{line_no}: jogo inválido: {exc}") from exc
                seen += 1
                if len(reservoir) < limit:
                    reservoir.append(game)
                else:
                    j = rng.randrange(seen)
                    if j < limit:
                        reservoir[j] = game
    return reservoir, {"universe_rows_read": seen, "universe_sample_size": len(reservoir),
                       "sampling": "reservoir_uniform_without_replacement"}


def generate_random_candidates(n: int, seed: int) -> list[tuple[int, ...]]:
    """Amostra uniforme sem reposição do universo combinatório."""
    rng = random.Random(seed)
    ranks = rng.sample(range(TOTAL_OUTCOMES), min(n, TOTAL_OUTCOMES))
    # Unranking lexicográfico de combinações 0-based.
    result = []
    for rank in ranks:
        result.append(unrank_combination(rank))
    return result


def unrank_combination(rank: int) -> tuple[int, ...]:
    if not 0 <= rank < TOTAL_OUTCOMES:
        raise ValueError("Rank combinatório fora do universo.")
    n, k = 25, 15
    chosen = []
    start = 0
    for pos in range(k):
        remaining = k - pos - 1
        for x in range(start, n):
            count = math.comb(n - x - 1, remaining) if n - x - 1 >= remaining else 0
            if rank < count:
                chosen.append(x + 1)
                start = x + 1
                break
            rank -= count
    return tuple(chosen)


def pair_indices(game: Sequence[int]) -> tuple[int, ...]:
    return tuple((a - 1) * 25 + (b - 1) for a, b in itertools.combinations(game, 2))


def triple_indices(game: Sequence[int]) -> tuple[int, ...]:
    # Índice combinatório estável para ternos.
    return tuple((a - 1) * 625 + (b - 1) * 25 + (c - 1)
                 for a, b, c in itertools.combinations(game, 3))


def random_generator(pool: Sequence[tuple[int, ...]], n_games: int,
                     seed: int) -> list[tuple[int, ...]]:
    if len(pool) < n_games:
        raise ValueError("Pool menor que o número de jogos solicitado.")
    return random.Random(seed).sample(list(pool), n_games)


def greedy_pair_generator(pool: Sequence[tuple[int, ...]], n_games: int,
                          adaptive: bool = False) -> list[tuple[int, ...]]:
    """Maximiza cobertura de pares; adaptativo penaliza pares já muito expostos."""
    if len(pool) < n_games:
        raise ValueError("Pool menor que o número de jogos solicitado.")
    pair_sets = [set(pair_indices(g)) for g in pool]
    counts: Counter[int] = Counter()
    chosen: list[tuple[int, ...]] = []
    available = set(range(len(pool)))
    while len(chosen) < n_games:
        best_i, best_score = None, -1.0
        for i in available:
            ps = pair_sets[i]
            if adaptive:
                score = sum(1.0 / (1.0 + counts[p]) for p in ps)
            else:
                score = sum(1 for p in ps if counts[p] == 0)
            if score > best_score:
                best_i, best_score = i, score
        assert best_i is not None
        chosen.append(pool[best_i])
        counts.update(pair_sets[best_i])
        available.remove(best_i)
    return chosen


def joint_generator(pool: Sequence[tuple[int, ...]], n_games: int) -> list[tuple[int, ...]]:
    """Heurística conjunta: pares, ternos e equilíbrio da exposição de dezenas."""
    pair_sets = [set(pair_indices(g)) for g in pool]
    triple_sets = [set(triple_indices(g)) for g in pool]
    digit_sets = [set(g) for g in pool]
    pc: Counter[int] = Counter()
    tc: Counter[int] = Counter()
    dc: Counter[int] = Counter()
    chosen = []
    available = set(range(len(pool)))
    for step in range(n_games):
        best_i, best_score = None, -1e30
        for i in available:
            p_gain = sum(1.0 / (1 + pc[x]) for x in pair_sets[i])
            t_gain = sum(1.0 / (1 + tc[x]) for x in triple_sets[i])
            d_gain = sum(1.0 / (1 + dc[x]) for x in digit_sets[i])
            score = p_gain + 0.08 * t_gain + 2.0 * d_gain
            if score > best_score:
                best_i, best_score = i, score
        chosen.append(pool[best_i])
        pc.update(pair_sets[best_i])
        tc.update(triple_sets[best_i])
        dc.update(digit_sets[best_i])
        available.remove(best_i)
    return chosen


def all_outcomes_ge11() -> np.ndarray:
    """Todas as combinações com pelo menos 11 acertos para um jogo fixo."""
    # Geradas relativamente ao jogo 1..15: escolhe k dentro e 15-k fora.
    base = tuple(range(1, 16))
    outside = tuple(range(16, 26))
    rows = []
    for hits in range(11, 16):
        for inside in itertools.combinations(base, hits):
            for outside_part in itertools.combinations(outside, 15 - hits):
                rows.append(inside + outside_part)
    return np.asarray(rows, dtype=np.uint8)


def all_outcome_masks(block_size: int = 50000) -> np.ndarray:
    """Máscaras dos 3.268.760 resultados possíveis, em ordem combinatória."""
    chunks = []
    for draws in enumerate_outcomes_block(block_size):
        masks = np.zeros(len(draws), dtype=np.uint32)
        for col in range(15):
            masks |= (np.uint32(1) << (draws[:, col].astype(np.uint32) - 1))
        chunks.append(masks)
    return np.concatenate(chunks)


def outcome_sample(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Amostra sem reposição de ranks, depois converte para jogos.
    ranks = rng.choice(TOTAL_OUTCOMES, size=min(n, TOTAL_OUTCOMES), replace=False)
    return np.asarray([unrank_combination(int(r)) for r in ranks], dtype=np.uint8)


def coverage_greedy_generator(pool: Sequence[tuple[int, ...]], n_games: int,
                              seed: int, exact_limit: int = 50,
                              sample_size: int = 30000) -> tuple[list[tuple[int, ...]], dict]:
    """
    Seleciona por cobertura de resultados com >=11 acertos.
    Exato para pools <= exact_limit; acima disso usa amostra fixa comum.
    A mesma amostra é usada em todas as iterações da seleção.
    """
    exact = len(pool) <= exact_limit
    if exact:
        outcome_masks = all_outcome_masks()
    else:
        outcomes = outcome_sample(sample_size, seed)
        outcome_masks = np.zeros(len(outcomes), dtype=np.uint32)
        for col in range(15):
            outcome_masks |= (np.uint32(1) << (outcomes[:, col].astype(np.uint32) - 1))
    masks = np.zeros(len(pool), dtype=np.uint32)
    for i, g in enumerate(pool):
        m = 0
        for x in g:
            m |= 1 << (x - 1)
        masks[i] = m
    chosen_idx = []
    covered = np.zeros(len(outcome_masks), dtype=bool)
    pop8 = np.asarray([int(i).bit_count() for i in range(256)], dtype=np.uint8)
    def popcount32(values):
        return (pop8[values & 255] + pop8[(values >> 8) & 255] +
                pop8[(values >> 16) & 255] + pop8[(values >> 24) & 255])
    available = np.ones(len(pool), dtype=bool)
    for _ in range(n_games):
        best_i, best_gain = None, -1
        for i, m in enumerate(masks):
            if not available[i]:
                continue
            hits = popcount32(outcome_masks & m)
            gain = int(np.count_nonzero((hits >= 11) & (~covered)))
            if gain > best_gain:
                best_i, best_gain = i, gain
        if best_i is None:
            break
        chosen_idx.append(best_i)
        hits = popcount32(outcome_masks & masks[best_i])
        covered |= hits >= 11
        available[best_i] = False
    return [pool[i] for i in chosen_idx], {
        "selection_objective": "P(at least one portfolio game has >=11 hits)",
        "selection_evaluation": "exact" if exact else "sampled",
        "selection_outcomes": int(len(outcome_masks)),
        "exact_universe_outcomes": TOTAL_OUTCOMES if exact else None,
    }


def enumerate_outcomes_block(block_size: int = 50000):
    """Gera o universo completo em blocos, sem manter 3,27M linhas na RAM."""
    buf = []
    for c in itertools.combinations(range(1, 26), 15):
        buf.append(c)
        if len(buf) >= block_size:
            yield np.asarray(buf, dtype=np.uint8)
            buf.clear()
    if buf:
        yield np.asarray(buf, dtype=np.uint8)


def evaluate_exhaustive(portfolio: Sequence[Sequence[int]],
                        block_size: int = 50000) -> dict:
    """Avaliação correta: interseção de conjuntos via máscaras de 25 bits."""
    if not portfolio:
        raise ValueError("Carteira vazia.")
    portfolio_masks = np.asarray([game_to_mask(g) for g in portfolio], dtype=np.uint32)
    # Lookup table para popcount de bytes: evita comparar dezenas por posição.
    lut = np.asarray([int(i).bit_count() for i in range(256)], dtype=np.uint8)
    max_hist = np.zeros(16, dtype=np.int64)
    count_ge = np.zeros(16, dtype=np.int64)
    sum_games_ge = np.zeros(16, dtype=np.int64)
    processed = 0

    for draws in enumerate_outcomes_block(block_size):
        draw_masks = np.zeros(len(draws), dtype=np.uint32)
        for col in range(GAME_SIZE):
            draw_masks |= (np.uint32(1) << (draws[:, col].astype(np.uint32) - 1))

        intersections = np.bitwise_and(draw_masks[:, None], portfolio_masks[None, :])
        b0 = (intersections & 255).astype(np.uint8)
        b1 = ((intersections >> 8) & 255).astype(np.uint8)
        b2 = ((intersections >> 16) & 255).astype(np.uint8)
        b3 = ((intersections >> 24) & 255).astype(np.uint8)
        hits = (lut[b0] + lut[b1] + lut[b2] + lut[b3]).astype(np.uint8)

        maxima = hits.max(axis=1)
        processed += len(draws)
        max_hist += np.bincount(maxima, minlength=16)
        for threshold in range(11, 16):
            ge = hits >= threshold
            count_ge[threshold] += np.count_nonzero(ge.any(axis=1))
            sum_games_ge[threshold] += int(ge.sum())

    if processed != TOTAL_OUTCOMES:
        raise AssertionError(f"Universo incompleto: {processed} != {TOTAL_OUTCOMES}")
    probs = {str(k): count_ge[k] / TOTAL_OUTCOMES for k in range(11, 16)}
    hist = {str(k): int(v) for k, v in enumerate(max_hist) if v}
    expected_games = {str(k): sum_games_ge[k] / TOTAL_OUTCOMES for k in range(11, 16)}
    return {
        "outcomes_evaluated": processed,
        "max_hits_distribution": hist,
        "probability_at_least_one_game": probs,
        "expected_number_of_games_at_threshold": expected_games,
        "mean_max_hits": sum(k * int(v) for k, v in enumerate(max_hist)) / TOTAL_OUTCOMES,
    }


def portfolio_overlap(portfolio: Sequence[Sequence[int]]) -> dict:
    pairwise = []
    for i, j in itertools.combinations(range(len(portfolio)), 2):
        pairwise.append(len(set(portfolio[i]).intersection(portfolio[j])))
    return {
        "pairs": len(pairwise),
        "mean_shared_numbers": statistics.mean(pairwise) if pairwise else 0.0,
        "max_shared_numbers": max(pairwise) if pairwise else 0,
        "min_shared_numbers": min(pairwise) if pairwise else 0,
    }


def portfolio_report(portfolio: Sequence[Sequence[int]], method: str,
                     selection_meta: dict | None = None) -> dict:
    t0 = time.perf_counter()
    exhaustive = evaluate_exhaustive(portfolio)
    return {
        "method": method,
        "games": [list(g) for g in portfolio],
        "overlap": portfolio_overlap(portfolio),
        "exhaustive": exhaustive,
        "selection": selection_meta or {},
        "evaluation_seconds": round(time.perf_counter() - t0, 3),
    }


@dataclass
class GeneratorResult:
    method: str
    portfolio: list[tuple[int, ...]]
    selection: dict


def generate_portfolio(method: str, pool: Sequence[tuple[int, ...]],
                       n_games: int, seed: int) -> GeneratorResult:
    if method == "random":
        p = random_generator(pool, n_games, seed)
        meta = {"selection_evaluation": "random sample"}
    elif method == "pair":
        p = greedy_pair_generator(pool, n_games, adaptive=False)
        meta = {"selection_evaluation": "greedy pair coverage"}
    elif method == "pair_adaptive":
        p = greedy_pair_generator(pool, n_games, adaptive=True)
        meta = {"selection_evaluation": "adaptive pair marginal gain"}
    elif method == "joint":
        p = joint_generator(pool, n_games)
        meta = {"selection_evaluation": "pairs + triples + number exposure"}
    elif method == "exact_coverage":
        p, meta = coverage_greedy_generator(pool, n_games, seed)
    else:
        raise ValueError(f"Método desconhecido: {method}")
    return GeneratorResult(method, p, meta)


def run_self_tests() -> None:
    # 1. Universo e combinatória.
    assert TOTAL_OUTCOMES == 3_268_760
    assert len(all_outcomes_ge11()) == 346_126
    # 2. Conversão máscara.
    g = tuple(range(1, 16))
    assert mask_to_game(game_to_mask(g)) == g
    # 3. Unranking: ranks iniciais e final.
    assert unrank_combination(0) == tuple(range(1, 16))
    assert unrank_combination(TOTAL_OUTCOMES - 1) == tuple(range(11, 26))
    # 4. Filtro histórico: só exclui igualdade exata.
    hist = [tuple(range(1, 16)), tuple(range(2, 17))]
    candidates = [tuple(range(1, 16)), tuple(range(1, 15)) + (16,),
                  tuple(range(3, 18))]
    accepted, audit = historical_filter(candidates, hist)
    assert tuple(range(1, 16)) not in accepted
    assert tuple(range(1, 15)) + (16,) in accepted
    assert audit["historical_exact_exclusions"] == 1
    assert audit["max_intersection_accepted_vs_history"] <= 14
    # 5. Todos geradores produzem N jogos distintos e válidos.
    pool = generate_random_candidates(120, seed=7)
    for method in ("random", "pair", "pair_adaptive", "joint", "exact_coverage"):
        res = generate_portfolio(method, pool, 3, seed=11)
        assert len(res.portfolio) == 3
        assert len(set(res.portfolio)) == 3
        assert all(len(g) == 15 and len(set(g)) == 15 for g in res.portfolio)
    exact_portfolio, exact_meta = coverage_greedy_generator(pool[:12], 2, 11, exact_limit=20)
    assert len(exact_portfolio) == 2 and exact_meta["selection_evaluation"] == "exact"
    assert exact_meta["selection_outcomes"] == TOTAL_OUTCOMES
    # 6. Avaliação exaustiva: total e probabilidades monotônicas.
    tiny = [tuple(range(1, 16))]
    # Usa a avaliação real completa: um jogo isolado tem distribuição hipergeométrica.
    report = evaluate_exhaustive(tiny, block_size=100000)
    assert report["outcomes_evaluated"] == TOTAL_OUTCOMES
    probs = [report["probability_at_least_one_game"][str(k)] for k in range(11, 16)]
    assert probs == sorted(probs, reverse=True)
    # Teórico hipergeométrico como validação cruzada.
    expected = sum(math.comb(15, k) * math.comb(10, 15-k)
                   for k in range(11, 16)) / TOTAL_OUTCOMES
    assert abs(probs[0] - expected) < 1e-12
    print("SELF-TEST: 6 grupos aprovados.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Laboratório independente de cobertura Lotofácil.")
    ap.add_argument("--csv", default="resultados_lotofacil.csv")
    ap.add_argument("--universe", choices=("random", "A", "B", "AB"), default="random")
    ap.add_argument("--universe-a", default="universoA.csv")
    ap.add_argument("--universe-b", default="universoB.csv")
    ap.add_argument("--pool-size", type=int, default=3000,
                    help="Tamanho do pool quando --universe=random.")
    ap.add_argument("--games", nargs="+", type=int, default=[5, 10])
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--methods", nargs="+",
                    default=["random", "pair", "pair_adaptive", "joint", "exact_coverage"],
                    choices=["random", "pair", "pair_adaptive", "joint", "exact_coverage"])
    ap.add_argument("--out", default="resultados_lab_exact_coverage")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        return 0

    history = load_history(args.csv)
    if args.universe == "random":
        raw_pool = generate_random_candidates(args.pool_size * 2, args.seed)
    elif args.universe == "A":
        raw_pool, universe_audit = sample_universe_files([args.universe_a], args.pool_size * 2, args.seed)
    elif args.universe == "B":
        raw_pool, universe_audit = sample_universe_files([args.universe_b], args.pool_size * 2, args.seed)
    else:
        raw_pool, universe_audit = sample_universe_files(
            [args.universe_a, args.universe_b], args.pool_size * 2, args.seed)

    pool, audit = historical_filter(raw_pool, history)
    if len(pool) > args.pool_size:
        pool = pool[:args.pool_size]
    if args.universe != "random":
        audit["universe_sampling"] = universe_audit
    if not pool:
        raise RuntimeError("Nenhum candidato restou após o filtro histórico.")
    print(f"Histórico: {len(history)} concursos | pool válido: {len(pool)}")
    print("Auditoria do filtro:", json.dumps(audit, ensure_ascii=False))

    all_reports = []
    for n_games in args.games:
        if n_games <= 0 or n_games > len(pool):
            raise ValueError(f"Número de jogos inválido para o pool: {n_games}")
        for repeat in range(args.repeats):
            seed = args.seed + repeat
            for method in args.methods:
                t0 = time.perf_counter()
                result = generate_portfolio(method, pool, n_games, seed)
                report = portfolio_report(result.portfolio, method, result.selection)
                report.update({"n_games": n_games, "repeat": repeat + 1, "seed": seed,
                               "pool_size": len(pool), "generation_seconds": round(time.perf_counter()-t0, 3)})
                all_reports.append(report)
                print(f"{n_games:2d} jogos | repetição {repeat+1} | {method:15s} | "
                      f"P(>=11)={report['exhaustive']['probability_at_least_one_game']['11']:.6f} | "
                      f"P(>=15)={report['exhaustive']['probability_at_least_one_game']['15']:.9f} | "
                      f"máx. interseção={report['overlap']['max_shared_numbers']}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "relatorio_completo.json"
    csv_path = out / "resumo_comparativo.csv"
    json_path.write_text(json.dumps({"filter_audit": audit, "reports": all_reports},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fields = ["n_games", "repeat", "seed", "method", "pool_size",
                  "p_ge_11", "p_ge_12", "p_ge_13", "p_ge_14", "p_ge_15",
                  "mean_max_hits", "mean_overlap", "max_overlap",
                  "generation_seconds", "evaluation_seconds"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_reports:
            ex = r["exhaustive"]
            w.writerow({
                "n_games": r["n_games"], "repeat": r["repeat"], "seed": r["seed"],
                "method": r["method"], "pool_size": r["pool_size"],
                **{f"p_ge_{k}": ex["probability_at_least_one_game"][str(k)] for k in range(11, 16)},
                "mean_max_hits": ex["mean_max_hits"],
                "mean_overlap": r["overlap"]["mean_shared_numbers"],
                "max_overlap": r["overlap"]["max_shared_numbers"],
                "generation_seconds": r["generation_seconds"],
                "evaluation_seconds": r["evaluation_seconds"],
            })
    print(f"\nArquivos salvos em: {out.resolve()}")
    print(f"- {json_path.name}\n- {csv_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

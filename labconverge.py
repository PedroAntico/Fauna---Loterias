#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LABCONVERGE v3.1 — laboratório independente de carteiras Lotofácil.

GERADORES:
  random              controle aleatório
  pair_adaptive       cobertura marginal adaptativa de pares
  joint               pares + ternos + equilíbrio da exposição das dezenas
  exact_coverage      greedy da cobertura de resultados com >=11 acertos
  exact_local_search  Exact Coverage + busca local de substituição (1-for-1)

TESTE PADRÃO:
  5, 10 e 20 jogos; 3 repetições; amostra comum de 100.000 sorteios
  para seleção; avaliação final exaustiva dos 3.268.760 resultados.

IMPORTANTE:
  A seleção Exact Coverage e a busca local usam amostra de sorteios.
  A avaliação final das carteiras é exaustiva.
  O filtro histórico exclui somente combinações idênticas a concursos passados.
  Isso é uma restrição definida pelo usuário, não uma vantagem preditiva.

CSV HISTÓRICO:
  Detecta delimitador ; ou , e procura colunas "bola 1"..."bola 15",
  "dezena 1"..."dezena 15" ou variantes. Linhas incompletas/malformadas são
  ignoradas com aviso e contabilizadas. Não usa concurso/data como dezenas.
  Se não identificar as 15 colunas pelo cabeçalho, usa fallback conservador:
  os últimos 15 campos numéricos da linha, exigindo exatamente 15 valores
  numéricos após remover campos iniciais não numéricos.

UNIVERSOS:
  Arquivos CSV com ID + 15 dezenas. A amostragem reservoir percorre o arquivo
  inteiro e mantém uma amostra uniforme sem carregar tudo na memória.

DEPENDÊNCIA: numpy
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

try:
    import numpy as np
except ImportError:
    print("ERRO: NumPy não encontrado. Instale com: pip install numpy", file=sys.stderr)
    raise

N, K = 25, 15
TOTAL = math.comb(N, K)
THRESHOLDS = range(11, 16)
POPCOUNT8 = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def normalize_header(value: str) -> str:
    value = unicodedata.normalize("NFKD", value.strip().lower())
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", value)


def normalize_game(values: Iterable[int]) -> tuple[int, ...]:
    game = tuple(sorted(int(value) for value in values))
    if (len(game) != K or len(set(game)) != K or
            game[0] < 1 or game[-1] > N):
        raise ValueError(f"Jogo inválido: {game}")
    return game


def game_mask(game: Sequence[int]) -> np.uint32:
    mask = 0
    for number in game:
        number = int(number)
        if not 1 <= number <= N:
            raise ValueError(f"Dezena inválida: {number}")
        mask |= 1 << (number - 1)
    return np.uint32(mask)


def popcount32(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.uint32, copy=False)
    return (POPCOUNT8[values & 255] +
            POPCOUNT8[(values >> 8) & 255] +
            POPCOUNT8[(values >> 16) & 255] +
            POPCOUNT8[(values >> 24) & 255])


def unrank_combination(rank: int) -> tuple[int, ...]:
    if not 0 <= rank < TOTAL:
        raise ValueError(f"Rank fora do universo: {rank}")
    chosen = []
    start = 0
    for position in range(K):
        remaining = K - position - 1
        for candidate in range(start, N):
            count = (math.comb(N - candidate - 1, remaining)
                     if N - candidate - 1 >= remaining else 0)
            if rank < count:
                chosen.append(candidate + 1)
                start = candidate + 1
                break
            rank -= count
    if len(chosen) != K:
        raise AssertionError("Falha no unranking combinatório.")
    return tuple(chosen)


def detect_history_columns(header: Sequence[str]) -> list[int] | None:
    """Identifica explicitamente as 15 colunas das dezenas pelo cabeçalho."""
    normalized = [normalize_header(cell) for cell in header]
    found: dict[int, int] = {}
    for index, name in enumerate(normalized):
        # Aceita bola1, bola01, dezena1, dezena01, numero1, numero01.
        match = re.fullmatch(r"(?:bola|dezena|numero|num)(0?[1-9]|1[0-5])", name)
        if match:
            number = int(match.group(1))
            if 1 <= number <= 15:
                found[number] = index
    if len(found) == 15 and set(found) == set(range(1, 16)):
        return [found[number] for number in range(1, 16)]
    return None


def parse_history_row(row: Sequence[str], columns: list[int] | None) -> tuple[int, ...]:
    if columns is not None:
        if len(row) <= max(columns):
            raise ValueError(f"linha truncada: esperadas pelo menos {max(columns)+1} colunas")
        raw = [row[index].strip() for index in columns]
        if any(not re.fullmatch(r"\d{1,2}", token) for token in raw):
            raise ValueError("uma ou mais colunas de dezenas estão vazias ou não numéricas")
        return normalize_game(int(token) for token in raw)

    # Fallback: exige exatamente 15 inteiros no fim da linha. Não tenta
    # interpretar concurso/data como dezenas quando há campos extras.
    numeric = [token.strip() for token in row if re.fullmatch(r"\d{1,2}", token.strip())]
    if len(numeric) < K:
        raise ValueError(f"menos de 15 campos numéricos encontrados ({len(numeric)})")
    return normalize_game(int(token) for token in numeric[-K:])


def load_history(path: str | Path, strict: bool = False) -> tuple[list[tuple[int, ...]], dict]:
    """
    Carrega histórico robustamente.
    Linhas inválidas são contabilizadas e ignoradas (ou causam erro com strict=True).
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Histórico não encontrado: {file_path}")

    with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        delimiter = ";" if sample.count(";") >= sample.count(",") else ","
        reader = csv.reader(handle, delimiter=delimiter)
        header = next(reader, None)
        if not header:
            raise ValueError("CSV histórico vazio.")

        columns = detect_history_columns(header)
        valid: list[tuple[int, ...]] = []
        rejected: list[dict] = []
        for line_number, row in enumerate(reader, start=2):
            if not row or all(not cell.strip() for cell in row):
                rejected.append({"line": line_number, "reason": "linha vazia"})
                continue
            try:
                valid.append(parse_history_row(row, columns))
            except ValueError as exc:
                item = {"line": line_number, "reason": str(exc)}
                rejected.append(item)
                if strict:
                    raise ValueError(f"Linha {line_number}: {exc}") from exc

    if not valid:
        raise ValueError("Nenhum concurso válido foi carregado.")

    audit = {
        "file": str(file_path),
        "delimiter": delimiter,
        "header_columns_detected": columns is not None,
        "history_rows_loaded": len(valid),
        "history_rows_rejected": len(rejected),
        "rejected_rows": rejected[:100],
        "rejected_rows_truncated": len(rejected) > 100,
        "strict_mode": strict,
    }
    return valid, audit


def historical_filter(pool, history):
    historical = {tuple(sorted(map(int, game))) for game in history}
    accepted, seen = [], set()
    duplicate_count = exact_exclusions = invalid_count = 0
    max_intersection = 0
    historical_masks = np.asarray(
        [game_mask(game) for game in historical], dtype=np.uint32
    )
    for raw_game in pool:
        try:
            game = normalize_game(raw_game)
        except (TypeError, ValueError):
            invalid_count += 1
            continue
        if game in seen:
            duplicate_count += 1
            continue
        seen.add(game)
        if game in historical:
            exact_exclusions += 1
            continue
        accepted.append(game)
        if historical_masks.size:
            intersections = popcount32(
                np.bitwise_and(historical_masks, game_mask(game))
            )
            max_intersection = max(max_intersection, int(intersections.max()))

    audit = {
        "candidates_seen": len(seen) + duplicate_count + invalid_count,
        "historical_contests_checked": len(history),
        "historical_unique_combinations": len(historical),
        "historical_exact_exclusions": exact_exclusions,
        "duplicate_candidates": duplicate_count,
        "invalid_candidates": invalid_count,
        "remaining_candidates": len(accepted),
        "max_intersection_accepted_vs_history": max_intersection,
        "rule": "reject only exact 15/15 historical duplicates",
    }
    if max_intersection > 14:
        raise AssertionError("Filtro histórico aceitou combinação histórica exata.")
    return accepted, audit


def sample_universe_files(paths: Sequence[str | Path], limit: int, seed: int):
    rng = random.Random(seed)
    reservoir: list[tuple[int, ...]] = []
    rows_seen = 0
    per_file = []
    for path in paths:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Universo não encontrado: {file_path}")
        before = rows_seen
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            sample = handle.read(8192)
            handle.seek(0)
            delimiter = ";" if sample.count(";") > sample.count(",") else ","
            reader = csv.reader(handle, delimiter=delimiter)
            header = next(reader, None)
            if not header:
                raise ValueError(f"Universo vazio: {file_path}")
            for line_number, row in enumerate(reader, start=2):
                if len(row) < K:
                    raise ValueError(
                        f"{file_path}:{line_number}: esperadas ID + 15 dezenas"
                    )
                try:
                    game = normalize_game(int(value.strip()) for value in row[-K:])
                except Exception as exc:
                    raise ValueError(
                        f"{file_path}:{line_number}: jogo inválido: {exc}"
                    ) from exc
                rows_seen += 1
                if len(reservoir) < limit:
                    reservoir.append(game)
                else:
                    index = rng.randrange(rows_seen)
                    if index < limit:
                        reservoir[index] = game
        per_file.append({"file": str(file_path), "rows": rows_seen - before})

    return reservoir, {
        "universe_rows_read": rows_seen,
        "universe_sample_size": len(reservoir),
        "sampling": "reservoir_uniform_without_replacement",
        "files": per_file,
    }


def generate_random_candidates(count: int, seed: int):
    rng = random.Random(seed)
    ranks = rng.sample(range(TOTAL), min(count, TOTAL))
    return [unrank_combination(rank) for rank in ranks]


def pair_features(game):
    return (tuple(itertools.combinations(game, 2)),
            tuple(itertools.combinations(game, 3)))


def random_generator(pool, n_games, seed):
    if len(pool) < n_games:
        raise ValueError("Pool menor que a carteira solicitada.")
    return random.Random(seed).sample(list(pool), n_games)


def pair_adaptive_generator(pool, n_games):
    pair_sets = [set(pair_features(game)[0]) for game in pool]
    counts = Counter()
    available = set(range(len(pool)))
    chosen = []
    for _ in range(n_games):
        best = max(
            available,
            key=lambda index: (
                sum(1.0 / (1.0 + counts[pair]) for pair in pair_sets[index]),
                -index,
            ),
        )
        chosen.append(pool[best])
        counts.update(pair_sets[best])
        available.remove(best)
    return chosen


def joint_generator(pool, n_games):
    features = [pair_features(game) for game in pool]
    pair_counts, triple_counts, number_counts = Counter(), Counter(), Counter()
    available = set(range(len(pool)))
    chosen = []
    for _ in range(n_games):
        def score(index):
            pairs, triples = features[index]
            return (
                sum(1.0 / (1 + pair_counts[item]) for item in pairs)
                + 0.08 * sum(1.0 / (1 + triple_counts[item]) for item in triples)
                + 2.0 * sum(1.0 / (1 + number_counts[item]) for item in pool[index])
            )
        best = max(available, key=lambda index: (score(index), -index))
        chosen.append(pool[best])
        pairs, triples = features[best]
        pair_counts.update(pairs)
        triple_counts.update(triples)
        number_counts.update(pool[best])
        available.remove(best)
    return chosen


def sample_draw_masks(n_samples: int, seed: int):
    if n_samples <= 0:
        raise ValueError("--coverage-sample precisa ser positivo.")
    rng = np.random.default_rng(seed)
    ranks = rng.choice(TOTAL, size=min(n_samples, TOTAL), replace=False)
    draws = np.asarray(
        [unrank_combination(int(rank)) for rank in ranks], dtype=np.uint8
    )
    masks = np.zeros(len(draws), dtype=np.uint32)
    for column in range(K):
        masks |= np.uint32(1) << (draws[:, column].astype(np.uint32) - 1)
    return masks


def candidate_coverage_bits(pool, draw_masks, threshold=11):
    packed = []
    for game in pool:
        hits = popcount32(np.bitwise_and(draw_masks, game_mask(game)))
        packed.append(np.packbits(hits >= threshold, bitorder="little"))
    return np.asarray(packed, dtype=np.uint8)


def bitset_union_count(bitset):
    return int(POPCOUNT8[bitset].sum())


def coverage_greedy(pool, n_games, draw_masks, threshold=11):
    if len(pool) < n_games:
        raise ValueError("Pool menor que a carteira solicitada.")
    candidate_bits = candidate_coverage_bits(pool, draw_masks, threshold)
    covered = np.zeros(candidate_bits.shape[1], dtype=np.uint8)
    available = np.ones(len(pool), dtype=bool)
    chosen_indices = []

    for _ in range(n_games):
        inverse_covered = np.bitwise_not(covered)
        gains = np.empty(len(pool), dtype=np.int64)
        for index in range(len(pool)):
            gains[index] = bitset_union_count(
                np.bitwise_and(candidate_bits[index], inverse_covered)
            )
        gains[~available] = -1
        best_index = int(np.argmax(gains))
        if gains[best_index] < 0:
            break
        chosen_indices.append(best_index)
        covered |= candidate_bits[best_index]
        available[best_index] = False

    portfolio = [pool[index] for index in chosen_indices]
    return portfolio, {
        "selection_objective": f"maximize P(at least one game >= {threshold})",
        "selection_evaluation": "common sampled draw universe",
        "selection_outcomes": len(draw_masks),
    }


def local_swap_search(pool, initial, n_games, draw_masks,
                      shortlist_size=300, max_passes=2, threshold=11, seed=90210):
    if len(initial) != n_games:
        raise ValueError("Carteira inicial incompleta para busca local.")
    current = list(initial)
    current_set = set(current)
    remaining = [game for game in pool if game not in current_set]
    rng = np.random.default_rng(seed + len(pool) + n_games)
    take = min(shortlist_size, len(remaining))
    shortlist = list(current)
    if take:
        indices = rng.choice(len(remaining), size=take, replace=False)
        shortlist.extend(remaining[int(index)] for index in indices)
    shortlist = list(dict.fromkeys(shortlist))

    bits = candidate_coverage_bits(shortlist, draw_masks, threshold)
    lookup = {game: index for index, game in enumerate(shortlist)}
    chosen = [lookup[game] for game in current]

    def union_for(indices):
        union = np.zeros(bits.shape[1], dtype=np.uint8)
        for index in indices:
            union |= bits[index]
        return union

    current_union = union_for(chosen)
    current_score = bitset_union_count(current_union)
    accepted_swaps = 0

    for _ in range(max_passes):
        pass_improved = False
        for slot in range(n_games):
            base_indices = [value for pos, value in enumerate(chosen) if pos != slot]
            base_union = union_for(base_indices)
            best_index = chosen[slot]
            best_score = bitset_union_count(base_union | bits[best_index])

            base_set = set(base_indices)
            for candidate_index in range(len(shortlist)):
                if candidate_index in base_set:
                    continue
                score = bitset_union_count(base_union | bits[candidate_index])
                if score > best_score:
                    best_score = score
                    best_index = candidate_index

            if best_index != chosen[slot]:
                chosen[slot] = best_index
                current_score = best_score
                accepted_swaps += 1
                pass_improved = True
        if not pass_improved:
            break

    result = [shortlist[index] for index in chosen]
    if len(set(result)) != n_games:
        raise AssertionError("Busca local produziu jogos repetidos.")
    final_union = union_for(chosen)
    return result, {
        "local_search": "one-for-one swap",
        "shortlist_size": len(shortlist),
        "passes_max": max_passes,
        "accepted_swaps": accepted_swaps,
        "sampled_coverage_count": bitset_union_count(final_union),
        "selection_outcomes": len(draw_masks),
    }


def enumerate_draw_blocks(block_size):
    buffer = []
    for combination in itertools.combinations(range(1, N + 1), K):
        buffer.append(combination)
        if len(buffer) >= block_size:
            yield np.asarray(buffer, dtype=np.uint8)
            buffer.clear()
    if buffer:
        yield np.asarray(buffer, dtype=np.uint8)


def evaluate_exhaustive(portfolio, block_size=50000):
    if not portfolio:
        raise ValueError("Carteira vazia.")
    if block_size <= 0:
        raise ValueError("block_size precisa ser positivo.")
    portfolio_masks = np.asarray(
        [game_mask(game) for game in portfolio], dtype=np.uint32
    )
    max_histogram = np.zeros(16, dtype=np.int64)
    at_least_one = np.zeros(16, dtype=np.int64)
    expected_game_counts = np.zeros(16, dtype=np.int64)
    processed = 0

    for draws in enumerate_draw_blocks(block_size):
        draw_masks = np.zeros(len(draws), dtype=np.uint32)
        for column in range(K):
            draw_masks |= (
                np.uint32(1) << (draws[:, column].astype(np.uint32) - 1)
            )
        intersections = np.bitwise_and(
            draw_masks[:, None], portfolio_masks[None, :]
        )
        hits = popcount32(intersections)
        maxima = hits.max(axis=1)
        processed += len(draws)
        max_histogram += np.bincount(maxima, minlength=16)

        for threshold in THRESHOLDS:
            winning = hits >= threshold
            at_least_one[threshold] += np.count_nonzero(winning.any(axis=1))
            expected_game_counts[threshold] += int(winning.sum())

    if processed != TOTAL:
        raise AssertionError(f"Universo incompleto: {processed}/{TOTAL}")

    return {
        "outcomes_evaluated": processed,
        "max_hits_distribution": {
            str(index): int(value)
            for index, value in enumerate(max_histogram) if value
        },
        "probability_at_least_one_game": {
            str(threshold): at_least_one[threshold] / TOTAL
            for threshold in THRESHOLDS
        },
        "expected_number_of_games_at_threshold": {
            str(threshold): expected_game_counts[threshold] / TOTAL
            for threshold in THRESHOLDS
        },
        "mean_max_hits": (
            sum(index * int(value) for index, value in enumerate(max_histogram))
            / TOTAL
        ),
    }


def overlap_report(portfolio):
    overlaps = [
        len(set(first).intersection(second))
        for first, second in itertools.combinations(portfolio, 2)
    ]
    return {
        "pairs": len(overlaps),
        "mean_shared_numbers": statistics.mean(overlaps) if overlaps else 0.0,
        "max_shared_numbers": max(overlaps) if overlaps else 0,
        "min_shared_numbers": min(overlaps) if overlaps else 0,
    }


def build_method_portfolios(pool, n_games, seed, draw_masks,
                            local_shortlist, local_passes):
    results = {
        "random": (
            random_generator(pool, n_games, seed),
            {"selection": "random control"},
        ),
        "pair_adaptive": (
            pair_adaptive_generator(pool, n_games),
            {"selection": "adaptive marginal pair coverage"},
        ),
        "joint": (
            joint_generator(pool, n_games),
            {"selection": "pairs + triples + number balance"},
        ),
    }
    exact_portfolio, exact_meta = coverage_greedy(pool, n_games, draw_masks)
    results["exact_coverage"] = (exact_portfolio, exact_meta)

    local_portfolio, local_meta = local_swap_search(
        pool, exact_portfolio, n_games, draw_masks,
        shortlist_size=local_shortlist, max_passes=local_passes,
        seed=seed + 90210,
    )
    results["exact_local_search"] = (
        local_portfolio, {**exact_meta, **local_meta}
    )
    return results


def run_self_tests():
    assert TOTAL == 3_268_760
    assert unrank_combination(0) == tuple(range(1, 16))
    assert unrank_combination(TOTAL - 1) == tuple(range(11, 26))

    one_game = tuple(range(1, 16))
    assert int(game_mask(one_game)).bit_count() == 15

    history = [one_game, tuple(range(2, 17))]
    accepted, audit = historical_filter(
        [one_game, tuple(range(1, 15)) + (16,), tuple(range(3, 18))],
        history,
    )
    assert one_game not in accepted
    assert audit["historical_exact_exclusions"] == 1
    assert audit["max_intersection_accepted_vs_history"] <= 14

    pool = generate_random_candidates(100, 17)
    sampled_masks = sample_draw_masks(2000, 77)
    portfolios = [
        random_generator(pool, 5, 1),
        pair_adaptive_generator(pool, 5),
        joint_generator(pool, 5),
        coverage_greedy(pool, 5, sampled_masks)[0],
    ]
    for portfolio in portfolios:
        assert len(portfolio) == 5
        assert len(set(portfolio)) == 5
        assert all(len(game) == 15 for game in portfolio)

    initial, _ = coverage_greedy(pool, 5, sampled_masks)
    improved, _ = local_swap_search(pool, initial, 5, sampled_masks, 30, 1)
    assert len(improved) == 5 and len(set(improved)) == 5

    # Parser: CSV normal, linha incompleta e linha vazia.
    import tempfile
    with tempfile.TemporaryDirectory() as temp_dir:
        csv_path = Path(temp_dir) / "history.csv"
        header = ["Concurso", "Data"] + [f"bola {i}" for i in range(1, 16)]
        good = ["1", "01/01/2000"] + [str(i) for i in range(1, 16)]
        bad = ["2", "02/01/2000", "1", "2", "3"]
        csv_path.write_text(
            ";".join(header) + "\n" + ";".join(good) + "\n" +
            ";".join(bad) + "\n",
            encoding="utf-8",
        )
        loaded, load_audit = load_history(csv_path)
        assert loaded == [one_game]
        assert load_audit["history_rows_rejected"] == 1

    # Referência hipergeométrica para um jogo: P(11+) = 10,588908%.
    theoretical = sum(
        math.comb(15, hits) * math.comb(10, 15 - hits)
        for hits in range(11, 16)
    ) / TOTAL
    assert abs(theoretical - 0.10588908332211604) < 1e-14

    print("SELF-TEST: 8 grupos aprovados.")


def main():
    parser = argparse.ArgumentParser(
        description="Laboratório independente Exact Coverage Lotofácil v3.0"
    )
    parser.add_argument("--csv", default="resultados_lotofacil.csv")
    parser.add_argument("--universe", choices=["random", "A", "B", "AB"], default="random")
    parser.add_argument("--universe-a", default="universoA.csv")
    parser.add_argument("--universe-b", default="universoB.csv")
    parser.add_argument("--pool-size", type=int, default=3000)
    parser.add_argument("--games", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--coverage-sample", type=int, default=100000)
    parser.add_argument("--local-shortlist", type=int, default=300)
    parser.add_argument("--local-passes", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=50000)
    parser.add_argument("--strict-history", action="store_true")
    parser.add_argument(
        "--methods", nargs="+",
        choices=["random", "pair_adaptive", "joint", "exact_coverage", "exact_local_search"],
        default=["random", "pair_adaptive", "joint", "exact_coverage", "exact_local_search"],
    )
    parser.add_argument("--out", default="resultados_lab_exact_coverage_v3")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        return 0
    if not args.games or any(game_count <= 0 for game_count in args.games):
        raise ValueError("--games precisa conter quantidades positivas.")
    if args.pool_size < max(args.games):
        raise ValueError("--pool-size precisa ser >= maior carteira.")
    if args.repeats <= 0:
        raise ValueError("--repeats precisa ser positivo.")
    if args.local_shortlist < 0 or args.local_passes < 0:
        raise ValueError("Parâmetros da busca local não podem ser negativos.")

    history, history_audit = load_history(args.csv, strict=args.strict_history)
    print(
        f"Histórico carregado: {len(history)} concursos | "
        f"linhas rejeitadas: {history_audit['history_rows_rejected']}"
    )
    if history_audit["history_rows_rejected"]:
        print("Avisos do histórico:", json.dumps(
            history_audit["rejected_rows"], ensure_ascii=False
        ))

    if args.universe == "random":
        raw_pool = generate_random_candidates(args.pool_size * 2, args.seed)
        universe_audit = {"sampling": "random combinatorial"}
    else:
        files = (
            [args.universe_a] if args.universe == "A" else
            [args.universe_b] if args.universe == "B" else
            [args.universe_a, args.universe_b]
        )
        raw_pool, universe_audit = sample_universe_files(
            files, args.pool_size * 2, args.seed
        )

    pool, filter_audit = historical_filter(raw_pool, history)
    pool = pool[:args.pool_size]
    filter_audit["universe_sampling"] = universe_audit
    filter_audit["history_load_audit"] = history_audit

    if len(pool) < max(args.games):
        raise RuntimeError(
            f"Pool filtrado tem {len(pool)} jogos; "
            f"necessário pelo menos {max(args.games)}."
        )

    print(f"Pool válido: {len(pool)}")
    print("Auditoria:", json.dumps(filter_audit, ensure_ascii=False))

    reports = []
    for n_games in args.games:
        for repetition in range(args.repeats):
            seed = args.seed + repetition
            # Amostra idêntica para todos os métodos nesta repetição.
            draw_masks = sample_draw_masks(args.coverage_sample, seed + 700000)
            method_results = build_method_portfolios(
                pool, n_games, seed, draw_masks,
                args.local_shortlist, args.local_passes,
            )

            for method in args.methods:
                portfolio, selection_meta = method_results[method]
                started = time.perf_counter()
                exhaustive = evaluate_exhaustive(
                    portfolio, block_size=args.block_size
                )
                elapsed = time.perf_counter() - started

                report = {
                    "method": method,
                    "games": [list(game) for game in portfolio],
                    "n_games": n_games,
                    "repeat": repetition + 1,
                    "seed": seed,
                    "pool_size": len(pool),
                    "selection": selection_meta,
                    "overlap": overlap_report(portfolio),
                    "exhaustive": exhaustive,
                    "evaluation_seconds": round(elapsed, 3),
                }
                reports.append(report)
                probabilities = exhaustive["probability_at_least_one_game"]
                print(
                    f"{n_games:2d} jogos | repetição {repetition+1} | "
                    f"{method:18s} | P11+={probabilities['11']:.6f} | "
                    f"P12+={probabilities['12']:.6f} | "
                    f"P13+={probabilities['13']:.6f} | "
                    f"P14+={probabilities['14']:.8f} | "
                    f"P15+={probabilities['15']:.9f} | "
                    f"máx. interseção={report['overlap']['max_shared_numbers']}"
                )

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "relatorio_completo.json"
    csv_path = output_dir / "resumo_comparativo.csv"

    payload = {
        "version": "3.0",
        "history_audit": history_audit,
        "filter_audit": filter_audit,
        "configuration": vars(args),
        "reports": reports,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fields = [
        "n_games", "repeat", "seed", "method", "pool_size",
        "p_ge_11", "p_ge_12", "p_ge_13", "p_ge_14", "p_ge_15",
        "mean_max_hits", "mean_overlap", "max_overlap", "evaluation_seconds",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            exhaustive = report["exhaustive"]
            writer.writerow({
                "n_games": report["n_games"],
                "repeat": report["repeat"],
                "seed": report["seed"],
                "method": report["method"],
                "pool_size": report["pool_size"],
                **{
                    f"p_ge_{threshold}":
                        exhaustive["probability_at_least_one_game"][str(threshold)]
                    for threshold in THRESHOLDS
                },
                "mean_max_hits": exhaustive["mean_max_hits"],
                "mean_overlap": report["overlap"]["mean_shared_numbers"],
                "max_overlap": report["overlap"]["max_shared_numbers"],
                "evaluation_seconds": report["evaluation_seconds"],
            })

    print(f"\nRelatórios salvos em: {output_dir.resolve()}")
    print(f"- {json_path.name}")
    print(f"- {csv_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

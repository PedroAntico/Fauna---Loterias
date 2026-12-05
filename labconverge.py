#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LABCONVERGE v4.0 — laboratório de carteiras Lotofácil.

Padrão da nova bateria:
  universos A e B separados; 10 repetições independentes por universo;
  pool de 10.000 candidatos por repetição; carteiras 5, 10 e 20;
  amostra comum de 300.000 sorteios para seleção;
  shortlist de 1.000 candidatos e até 5 passagens de busca local.

Métodos:
  random, pair_adaptive, joint,
  exact_coverage_11 / exact_local_search_11,
  exact_coverage_12 / exact_local_search_12,
  exact_coverage_13 / exact_local_search_13.

A seleção é amostral. A avaliação final é exaustiva em C(25,15)=3.268.760
resultados. O filtro histórico exclui somente jogos idênticos a concursos
passados; não muda a probabilidade de sorteios futuros.

Requer: numpy
Uso:
  python labconverge.py --csv resultados_lotofacil.csv \
    --universe A B --pool-size 10000 --games 5 10 20 --repeats 10 \
    --coverage-sample 300000 --local-shortlist 1000 --local-passes 5

Memória:
  bitsets de seleção são criados em arquivo temporário mapeado em disco,
  evitando manter toda a matriz de candidatos na RAM. O espaço temporário
  aproximado é pool_size * ceil(coverage_sample/8) bytes por objetivo.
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
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

try:
    import numpy as np
except ImportError:
    raise SystemExit("NumPy ausente. Instale com: pip install numpy")

N, K = 25, 15
TOTAL = math.comb(N, K)
OBJECTIVES = (11, 12, 13)
EVAL_THRESHOLDS = (11, 12, 13, 14, 15)
POPCOUNT8 = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def norm_header(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.strip().lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s)


def normalize_game(values: Iterable[int]) -> tuple[int, ...]:
    g = tuple(sorted(int(v) for v in values))
    if len(g) != K or len(set(g)) != K or g[0] < 1 or g[-1] > N:
        raise ValueError(f"jogo inválido: {g}")
    return g


def game_mask(game: Sequence[int]) -> np.uint32:
    m = 0
    for x in game:
        x = int(x)
        if not 1 <= x <= N:
            raise ValueError(f"dezena fora de 1..25: {x}")
        m |= 1 << (x - 1)
    return np.uint32(m)


def popcount32(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint32, copy=False)
    return (POPCOUNT8[a & 255] + POPCOUNT8[(a >> 8) & 255] +
            POPCOUNT8[(a >> 16) & 255] + POPCOUNT8[(a >> 24) & 255])


def unrank_combination(rank: int) -> tuple[int, ...]:
    if not 0 <= rank < TOTAL:
        raise ValueError("rank fora do universo")
    out, start = [], 0
    for pos in range(K):
        rem = K - pos - 1
        for x in range(start, N):
            count = math.comb(N - x - 1, rem) if N - x - 1 >= rem else 0
            if rank < count:
                out.append(x + 1)
                start = x + 1
                break
            rank -= count
    if len(out) != K:
        raise AssertionError("unranking falhou")
    return tuple(out)


def history_columns(header: Sequence[str]) -> list[int] | None:
    found = {}
    for i, cell in enumerate(header):
        name = norm_header(cell)
        m = re.fullmatch(r"(?:bola|dezena|numero|num)0?(1[0-5]|[1-9])", name)
        if m:
            found[int(m.group(1))] = i
    if set(found) == set(range(1, 16)):
        return [found[i] for i in range(1, 16)]
    return None


def parse_history_row(row: Sequence[str], cols: list[int] | None) -> tuple[int, ...]:
    if cols is not None:
        if len(row) <= max(cols):
            raise ValueError("linha truncada")
        vals = [row[i].strip() for i in cols]
        if any(not re.fullmatch(r"\d{1,2}", x) for x in vals):
            raise ValueError("coluna de dezena vazia ou não numérica")
        return normalize_game(int(x) for x in vals)

    # Fallback estrito: remove campos iniciais de concurso/data e usa os
    # últimos 15 campos inteiros, sem aceitar 16+ números ambíguos.
    numeric = [x.strip() for x in row if re.fullmatch(r"\d{1,2}", x.strip())]
    if len(numeric) != 15:
        raise ValueError(f"fallback encontrou {len(numeric)} campos numéricos; esperava 15")
    return normalize_game(int(x) for x in numeric)


def load_history(path: str | Path, strict: bool = False):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"histórico não encontrado: {p}")
    with p.open(encoding="utf-8-sig", newline="") as f:
        sample = f.read(8192)
        f.seek(0)
        delim = ";" if sample.count(";") >= sample.count(",") else ","
        reader = csv.reader(f, delimiter=delim)
        header = next(reader, None)
        if not header:
            raise ValueError("CSV histórico vazio")
        cols = history_columns(header)
        games, rejected = [], []
        for line, row in enumerate(reader, 2):
            if not row or all(not x.strip() for x in row):
                rejected.append({"line": line, "reason": "linha vazia"})
                continue
            try:
                games.append(parse_history_row(row, cols))
            except ValueError as e:
                item = {"line": line, "reason": str(e)}
                rejected.append(item)
                if strict:
                    raise ValueError(f"Linha {line}: {e}") from e
    if not games:
        raise ValueError("nenhum concurso válido foi carregado")
    audit = {
        "file": str(p), "delimiter": delim, "header_columns_detected": cols is not None,
        "history_rows_loaded": len(games), "history_rows_rejected": len(rejected),
        "rejected_rows": rejected[:200], "rejected_rows_truncated": len(rejected) > 200,
    }
    return games, audit


def historical_filter(pool, history):
    hist = {tuple(g) for g in history}
    hist_masks = np.asarray([game_mask(g) for g in hist], dtype=np.uint32)
    accepted, seen = [], set()
    exact, dup, invalid, max_inter = 0, 0, 0, 0
    for raw in pool:
        try:
            g = normalize_game(raw)
        except (ValueError, TypeError):
            invalid += 1
            continue
        if g in seen:
            dup += 1
            continue
        seen.add(g)
        if g in hist:
            exact += 1
            continue
        accepted.append(g)
        if len(hist_masks):
            max_inter = max(max_inter, int(popcount32(hist_masks & game_mask(g)).max()))
    audit = {
        "candidates_seen": len(pool), "historical_contests_checked": len(history),
        "historical_unique_combinations": len(hist), "historical_exact_exclusions": exact,
        "duplicate_candidates": dup, "invalid_candidates": invalid,
        "remaining_candidates_before_pool_cut": len(accepted),
        "max_intersection_accepted_vs_history": max_inter,
        "rule": "reject only exact 15/15 historical duplicates",
    }
    if max_inter > 14:
        raise AssertionError("filtro histórico falhou")
    return accepted, audit


def reservoir_universe(path: str | Path, sample_size: int, seed: int):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"arquivo de universo não encontrado: {p}")
    rng = random.Random(seed)
    reservoir, seen, invalid = [], 0, 0
    with p.open(encoding="utf-8-sig", newline="") as f:
        sample = f.read(8192)
        f.seek(0)
        delim = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.reader(f, delimiter=delim)
        header = next(reader, None)
        if not header:
            raise ValueError(f"universo vazio: {p}")
        for line, row in enumerate(reader, 2):
            try:
                if len(row) < K:
                    raise ValueError("menos de 15 colunas")
                g = normalize_game(int(x.strip()) for x in row[-K:])
            except Exception as e:
                invalid += 1
                raise ValueError(f"{p}, linha {line}: {e}") from e
            seen += 1
            if len(reservoir) < sample_size:
                reservoir.append(g)
            else:
                j = rng.randrange(seen)
                if j < sample_size:
                    reservoir[j] = g
    return reservoir, {
        "file": str(p), "rows_read": seen, "invalid_rows": invalid,
        "sample_size": len(reservoir), "sampling": "reservoir uniform",
    }


def random_candidates(count: int, seed: int):
    rng = random.Random(seed)
    return [unrank_combination(r) for r in rng.sample(range(TOTAL), min(count, TOTAL))]


def sample_draw_masks(count: int, seed: int):
    if count <= 0:
        raise ValueError("coverage sample precisa ser positivo")
    rng = np.random.default_rng(seed)
    ranks = rng.choice(TOTAL, size=min(count, TOTAL), replace=False)
    draws = np.asarray([unrank_combination(int(r)) for r in ranks], dtype=np.uint8)
    masks = np.zeros(len(draws), dtype=np.uint32)
    for col in range(K):
        masks |= np.uint32(1) << (draws[:, col].astype(np.uint32) - 1)
    return masks


def pair_adaptive(pool, n):
    pairsets = [tuple(itertools.combinations(g, 2)) for g in pool]
    counts, available, chosen = Counter(), set(range(len(pool))), []
    for _ in range(n):
        idx = max(available, key=lambda i: (sum(1/(1+counts[p]) for p in pairsets[i]), -i))
        chosen.append(pool[idx]); counts.update(pairsets[idx]); available.remove(idx)
    return chosen


def joint_generator(pool, n):
    pairsets = [tuple(itertools.combinations(g, 2)) for g in pool]
    triples = [tuple(itertools.combinations(g, 3)) for g in pool]
    pc, tc, dc = Counter(), Counter(), Counter()
    available, chosen = set(range(len(pool))), []
    for _ in range(n):
        def score(i):
            return (sum(1/(1+pc[x]) for x in pairsets[i]) +
                    .08*sum(1/(1+tc[x]) for x in triples[i]) +
                    2.0*sum(1/(1+dc[x]) for x in pool[i]))
        i = max(available, key=lambda j: (score(j), -j))
        chosen.append(pool[i]); pc.update(pairsets[i]); tc.update(triples[i])
        dc.update(pool[i]); available.remove(i)
    return chosen


def packed_row_coverage(game, draw_masks, threshold):
    hits = popcount32(draw_masks & game_mask(game))
    return np.packbits(hits >= threshold, bitorder="little")


class CoverageMatrix:
    """Matriz de bitsets em disco: pool x resultados amostrados."""
    def __init__(self, pool, draw_masks, threshold, temp_dir=None):
        self.pool = pool
        self.width = (len(draw_masks) + 7) // 8
        self._tmp = tempfile.NamedTemporaryFile(prefix="labcov_", suffix=".bin",
                                                dir=temp_dir, delete=False)
        self.path = self._tmp.name
        self._tmp.close()
        self.data = np.memmap(self.path, dtype=np.uint8, mode="w+",
                              shape=(len(pool), self.width))
        for i, game in enumerate(pool):
            self.data[i, :] = packed_row_coverage(game, draw_masks, threshold)
        self.data.flush()

    def close(self):
        try:
            self.data.flush()
            mmap = getattr(self.data, "_mmap", None)
            if mmap is not None:
                mmap.close()
        finally:
            try: os.unlink(self.path)
            except OSError: pass


def bit_count_bytes(row):
    return int(POPCOUNT8[row].sum())


def greedy_from_matrix(matrix: CoverageMatrix, n_games: int):
    data = matrix.data
    n, width = data.shape
    covered = np.zeros(width, dtype=np.uint8)
    available = np.ones(n, dtype=bool)
    chosen, gains_log = [], []
    for _ in range(n_games):
        inv = np.bitwise_not(covered)
        best_i, best_gain = -1, -1
        for i in range(n):
            if not available[i]:
                continue
            gain = bit_count_bytes(np.bitwise_and(data[i], inv))
            if gain > best_gain:
                best_i, best_gain = i, gain
        if best_i < 0:
            break
        chosen.append(best_i)
        gains_log.append(best_gain)
        covered |= data[best_i]
        available[best_i] = False
    return chosen, {"marginal_gains": gains_log,
                    "sampled_covered_outcomes": bit_count_bytes(covered)}


def local_swap(matrix: CoverageMatrix, initial_indices, n_games, max_passes):
    chosen = list(initial_indices)
    n = matrix.data.shape[0]
    swaps = 0
    def union(ids):
        u = np.zeros(matrix.data.shape[1], dtype=np.uint8)
        for ix in ids:
            u |= matrix.data[ix]
        return u
    current = bit_count_bytes(union(chosen))
    for _ in range(max_passes):
        improved = False
        for slot in range(n_games):
            base = chosen[:slot] + chosen[slot+1:]
            base_union = union(base)
            best_idx = chosen[slot]
            best_score = bit_count_bytes(base_union | matrix.data[best_idx])
            base_set = set(base)
            for candidate in range(n):
                if candidate in base_set:
                    continue
                score = bit_count_bytes(base_union | matrix.data[candidate])
                if score > best_score:
                    best_idx, best_score = candidate, score
            if best_idx != chosen[slot]:
                chosen[slot] = best_idx
                current = best_score
                swaps += 1
                improved = True
        if not improved:
            break
    return chosen, {"accepted_swaps": swaps, "sampled_covered_outcomes": current,
                    "local_passes_max": max_passes}


def make_portfolios_multi(pool, game_counts, seed, draw_masks, shortlist_size,
                         local_passes, objectives=OBJECTIVES, temp_dir=None):
    """
    Constrói uma vez as estruturas de seleção por repetição.
    As carteiras 5/10/20 são prefixos dos mesmos rankings greedy, garantindo
    comparação consistente e evitando recalcular a matriz de 10k candidatos.
    A busca local é executada separadamente para cada tamanho de carteira.
    Retorna {n_jogos: {método: carteira}} e metadados correspondentes.
    """
    max_games = max(game_counts)
    portfolios_by_n = {n: {} for n in game_counts}
    metadata_by_n = {n: {} for n in game_counts}

    random_order = random.Random(seed).sample(pool, max_games)
    adaptive_order = pair_adaptive(pool, max_games)
    joint_order = joint_generator(pool, max_games)

    for n in game_counts:
        portfolios_by_n[n]["random"] = random_order[:n]
        metadata_by_n[n]["random"] = {"selection": "random control"}
        portfolios_by_n[n]["pair_adaptive"] = adaptive_order[:n]
        metadata_by_n[n]["pair_adaptive"] = {"selection": "adaptive pair coverage"}
        portfolios_by_n[n]["joint"] = joint_order[:n]
        metadata_by_n[n]["joint"] = {"selection": "pairs + triples + number balance"}

    for objective in objectives:
        matrix = CoverageMatrix(pool, draw_masks, objective, temp_dir)
        try:
            greedy_ids, greedy_meta = greedy_from_matrix(matrix, max_games)
            for n in game_counts:
                greedy_ids_n = greedy_ids[:n]
                greedy = [pool[i] for i in greedy_ids_n]
                key = f"exact_coverage_{objective}"
                portfolios_by_n[n][key] = greedy
                metadata_by_n[n][key] = {
                    "objective_threshold": objective,
                    **greedy_meta,
                    "selected_games": n,
                    "selection_outcomes": len(draw_masks),
                }

                remaining = [i for i in range(len(pool)) if i not in set(greedy_ids_n)]
                rng = random.Random(seed + 91_000 + objective * 101 + n)
                take = min(shortlist_size, len(remaining))
                short_ids = greedy_ids_n + rng.sample(remaining, take)
                sub = np.asarray(matrix.data[short_ids], dtype=np.uint8)

                class SubMatrix:
                    pass
                sm = SubMatrix()
                sm.data = sub
                local_ids, local_meta = local_swap(
                    sm, list(range(n)), n, local_passes
                )
                local_pool_ids = [short_ids[i] for i in local_ids]
                local = [pool[i] for i in local_pool_ids]
                key_local = f"exact_local_search_{objective}"
                portfolios_by_n[n][key_local] = local
                metadata_by_n[n][key_local] = {
                    "objective_threshold": objective,
                    **greedy_meta,
                    **local_meta,
                    "shortlist_size": len(short_ids),
                    "selection_outcomes": len(draw_masks),
                }
        finally:
            matrix.close()

    return portfolios_by_n, metadata_by_n

def enumerate_blocks(block_size):
    buf = []
    for combo in itertools.combinations(range(1, 26), 15):
        buf.append(combo)
        if len(buf) >= block_size:
            yield np.asarray(buf, dtype=np.uint8)
            buf.clear()
    if buf:
        yield np.asarray(buf, dtype=np.uint8)


def evaluate_portfolios_exhaustive(portfolios: dict[str, list[tuple[int, ...]]],
                                   block_size=50000):
    """Avalia todas as carteiras numa única passagem pelo universo."""
    names = list(portfolios)
    masks = [np.asarray([game_mask(g) for g in portfolios[name]], dtype=np.uint32)
             for name in names]
    hist = {name: np.zeros(16, dtype=np.int64) for name in names}
    atleast = {name: np.zeros(16, dtype=np.int64) for name in names}
    expected = {name: np.zeros(16, dtype=np.int64) for name in names}
    processed = 0
    for draws in enumerate_blocks(block_size):
        dm = np.zeros(len(draws), dtype=np.uint32)
        for col in range(K):
            dm |= np.uint32(1) << (draws[:, col].astype(np.uint32) - 1)
        for name, pm in zip(names, masks):
            hits = popcount32(dm[:, None] & pm[None, :])
            maxima = hits.max(axis=1)
            hist[name] += np.bincount(maxima, minlength=16)
            for t in EVAL_THRESHOLDS:
                win = hits >= t
                atleast[name][t] += np.count_nonzero(win.any(axis=1))
                expected[name][t] += int(win.sum())
        processed += len(draws)
    if processed != TOTAL:
        raise AssertionError(f"avaliação incompleta {processed}/{TOTAL}")
    result = {}
    for name in names:
        result[name] = {
            "outcomes_evaluated": processed,
            "max_hits_distribution": {str(i): int(v) for i, v in enumerate(hist[name]) if v},
            "probability_at_least_one_game": {str(t): atleast[name][t]/TOTAL for t in EVAL_THRESHOLDS},
            "expected_number_of_games_at_threshold": {str(t): expected[name][t]/TOTAL for t in EVAL_THRESHOLDS},
            "mean_max_hits": sum(i*int(v) for i,v in enumerate(hist[name]))/TOTAL,
        }
    return result


def overlap_report(games):
    values = [len(set(a) & set(b)) for a,b in itertools.combinations(games,2)]
    return {"pairs":len(values), "mean_shared_numbers":statistics.mean(values) if values else 0,
            "max_shared_numbers":max(values) if values else 0,
            "min_shared_numbers":min(values) if values else 0}


def run_self_tests():
    assert TOTAL == 3_268_760
    assert unrank_combination(0) == tuple(range(1,16))
    assert unrank_combination(TOTAL-1) == tuple(range(11,26))
    assert int(game_mask(tuple(range(1,16))).bit_count()) == 15
    import tempfile as tf
    with tf.TemporaryDirectory() as d:
        f = Path(d)/"hist.csv"
        header = ["Concurso","Data"] + [f"bola {i}" for i in range(1,16)]
        valid = ["1","01/01/2000"] + [str(i) for i in range(1,16)]
        f.write_text(";".join(header)+"\n"+";".join(valid)+"\n"+";"*16+"\n",encoding="utf-8")
        h,a = load_history(f)
        assert len(h)==1 and a["history_rows_rejected"]==1
    hist = [tuple(range(1,16)),tuple(range(2,17))]
    cand = tuple(range(1,15))+(16,)
    accepted,a = historical_filter([hist[0],cand],hist)
    assert accepted == [cand] and a["historical_exact_exclusions"]==1
    pool = random_candidates(80,17)
    draws = sample_draw_masks(1000,33)
    for p in [random.Random(1).sample(pool,5),pair_adaptive(pool,5),
              joint_generator(pool,5)]:
        assert len(p)==5 and len(set(p))==5
    with tempfile.TemporaryDirectory() as d:
        m = CoverageMatrix(pool[:20],draws,11,d)
        try:
            ids,meta=greedy_from_matrix(m,5)
            ids2,lmeta=local_swap(m,ids,5,1)
            assert len(ids2)==5 and len(set(ids2))==5
        finally:
            m.close()
    p11 = sum(math.comb(15,k)*math.comb(10,15-k) for k in range(11,16))/TOTAL
    assert abs(p11-0.10588908332211604)<1e-14
    print("SELF-TEST: 8 grupos aprovados.")


def main():
    ap=argparse.ArgumentParser(description="LABCONVERGE v4.0")
    ap.add_argument("--csv",default="resultados_lotofacil.csv")
    ap.add_argument("--universe",nargs="+",choices=["A","B","random"],default=["A","B"])
    ap.add_argument("--universe-a",default="universoA.csv")
    ap.add_argument("--universe-b",default="universoB.csv")
    ap.add_argument("--pool-size",type=int,default=10000)
    ap.add_argument("--games",nargs="+",type=int,default=[5,10,20])
    ap.add_argument("--repeats",type=int,default=10)
    ap.add_argument("--seed",type=int,default=20261205)
    ap.add_argument("--coverage-sample",type=int,default=300000)
    ap.add_argument("--local-shortlist",type=int,default=1000)
    ap.add_argument("--local-passes",type=int,default=5)
    ap.add_argument("--block-size",type=int,default=25000)
    ap.add_argument("--temp-dir",default=None)
    ap.add_argument("--strict-history",action="store_true")
    ap.add_argument("--out",default="resultados_lab_exact_coverage_v4")
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test:
        run_self_tests(); return 0
    if len(set(args.universe)) != len(args.universe):
        raise ValueError("Não repita universos na opção --universe.")
    if any(x<=0 for x in args.games) or args.pool_size<max(args.games):
        raise ValueError("quantidade de jogos/pool inválida")
    if args.repeats<=0 or args.local_shortlist<0 or args.local_passes<0:
        raise ValueError("repetições e parâmetros locais inválidos")
    if args.coverage_sample<=0 or args.block_size<=0:
        raise ValueError("coverage-sample e block-size precisam ser positivos")
    history,hist_audit=load_history(args.csv,args.strict_history)
    print(f"Histórico: {len(history)} concursos | linhas rejeitadas: {hist_audit['history_rows_rejected']}")
    if hist_audit["history_rows_rejected"]:
        print("Linhas rejeitadas:",json.dumps(hist_audit["rejected_rows"],ensure_ascii=False))
    paths={"A":args.universe_a,"B":args.universe_b}
    all_reports=[]
    for universe in args.universe:
        if universe=="random":
            print("\nUNIVERSO: random combinatorial")
        else:
            if not Path(paths[universe]).is_file():
                raise FileNotFoundError(
                    f"Falta {paths[universe]}. Confira o caminho do universo {universe}."
                )
            print(f"\nUNIVERSO: {universe} ({paths[universe]})")
        for rep in range(args.repeats):
            seed=args.seed + rep*1009 + (0 if universe=="A" else 500000 if universe=="B" else 900000)
            if universe=="random":
                raw=random_candidates(args.pool_size*2,seed)
                universe_audit={"sampling":"random combinatorial","rows_read":None}
            else:
                raw,universe_audit=reservoir_universe(paths[universe],args.pool_size*2,seed)
            filtered,filter_audit=historical_filter(raw,history)
            pool=filtered[:args.pool_size]
            if len(pool)<max(args.games):
                raise RuntimeError(
                    f"{universe} repetição {rep+1}: pool filtrado {len(pool)} insuficiente"
                )
            draw_masks=sample_draw_masks(args.coverage_sample,seed+700001)
            print(f"\n{universe} | repetição {rep+1}/{args.repeats} | pool={len(pool)} | seed={seed}")
            print("Universo:",json.dumps(universe_audit,ensure_ascii=False))
            print("Filtro:",json.dumps(filter_audit,ensure_ascii=False))

            portfolios_by_n, metadata_by_n = make_portfolios_multi(
                pool,args.games,seed,draw_masks,args.local_shortlist,
                args.local_passes,temp_dir=args.temp_dir
            )
            for ng in args.games:
                portfolios=portfolios_by_n[ng]
                evaluations=evaluate_portfolios_exhaustive(portfolios,args.block_size)
                for method,games in portfolios.items():
                    ev=evaluations[method]
                    report={
                        "universe":universe,"repeat":rep+1,"seed":seed,
                        "n_games":ng,"method":method,
                        "games":[list(g) for g in games],
                        "pool_size":len(pool),
                        "universe_audit":universe_audit,
                        "history_audit":hist_audit,
                        "filter_audit":filter_audit,
                        "overlap":overlap_report(games),
                        "selection":metadata_by_n[ng][method],
                        "exhaustive":ev,
                    }
                    all_reports.append(report)
                    p=ev["probability_at_least_one_game"]
                    print(
                        f"{ng:2d} jogos | {method:24s} | "
                        f"P11+={p['11']:.6f} | P12+={p['12']:.6f} | "
                        f"P13+={p['13']:.6f} | P14+={p['14']:.8f} | "
                        f"P15+={p['15']:.9f} | "
                        f"max_overlap={report['overlap']['max_shared_numbers']}"
                    )
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    payload={
        "version":"4.0","history_audit":hist_audit,
        "configuration":vars(args),"reports":all_reports
    }
    (out/"relatorio_completo.json").write_text(
        json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8"
    )
    fields=[
        "universe","repeat","seed","n_games","method","pool_size",
        "p_ge_11","p_ge_12","p_ge_13","p_ge_14","p_ge_15",
        "mean_max_hits","mean_overlap","max_overlap"
    ]
    with (out/"resumo_comparativo.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in all_reports:
            ev=r["exhaustive"];p=ev["probability_at_least_one_game"]
            w.writerow({
                "universe":r["universe"],"repeat":r["repeat"],"seed":r["seed"],
                "n_games":r["n_games"],"method":r["method"],
                "pool_size":r["pool_size"],
                **{f"p_ge_{t}":p[str(t)] for t in EVAL_THRESHOLDS},
                "mean_max_hits":ev["mean_max_hits"],
                "mean_overlap":r["overlap"]["mean_shared_numbers"],
                "max_overlap":r["overlap"]["max_shared_numbers"],
            })
    print(f"\nRelatórios gravados em: {out.resolve()}")
    print("- relatorio_completo.json\n- resumo_comparativo.csv")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
